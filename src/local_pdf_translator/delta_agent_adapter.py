from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from openai import OpenAI


@dataclass(frozen=True)
class DeltaAgentConfig:
    repo_dir: Path
    base_url: str
    api_key: str
    model: str
    language: str = "en-ko"
    summary_step: int = 20
    long_window: int = 20
    top_k: int = 2
    context_window: int = 3
    output_file: Path | None = None
    recency_weight: float = 0.0
    similarity_weight: float = 10.0


class DeltaAgentTranslator:
    """DocMTAgent/DelTA-shaped memory with deterministic gates around a weak local LLM.

    The forked DocMTAgent source remains in vendor/DocMTAgent. This adapter keeps
    DelTA's four memory slots but deliberately removes LLM-driven memory decisions:
    Qwen2B translates only, while retrieval/entity/summary/commit are deterministic.
    """

    _known_terms = {
        "Agentic Design Patterns": "에이전트형 설계 패턴",
        "Prompt Chaining": "프롬프트 체이닝",
        "Context Engineering": "컨텍스트 엔지니어링",
        "LangChain": "LangChain",
        "LangGraph": "LangGraph",
        "Crew AI": "Crew AI",
        "Google Agent Development Kit": "Google Agent Development Kit",
        "ADK": "ADK",
        "LCEL": "LCEL",
        "LLM": "LLM",
        "LLMs": "LLM",
        "JSON": "JSON",
        "XML": "XML",
        "API": "API",
        "OpenAI": "OpenAI",
        "ChatOpenAI": "ChatOpenAI",
        "StrOutputParser": "StrOutputParser",
    }
    _stop_terms = {
        "The",
        "This",
        "That",
        "These",
        "For",
        "With",
        "Without",
        "When",
        "While",
        "Where",
        "Figure",
        "Table",
        "Chapter",
        "Prompt",
        "Output",
        "Processing",
    }
    _target_names = {"ko": "Korean", "en": "English"}
    _source_names = {"en": "English", "ko": "Korean"}

    def __init__(self, config: DeltaAgentConfig) -> None:
        self.config = config
        self.src_lang, self.tgt_lang = config.language.split("-", 1)
        self.client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=180,
        )
        self.lock = Lock()
        self.records: list[dict] = []
        self.entity_dict: dict[str, str] = dict(self._known_terms)
        self.output_file = config.output_file
        if self.output_file is not None:
            self.output_file.parent.mkdir(parents=True, exist_ok=True)
            if self.output_file.exists():
                self.records = json.loads(self.output_file.read_text(encoding="utf-8"))
                self._replay_records()

    def propose(self, source: str) -> str:
        with self.lock:
            prompt = self._build_prompt(source)
        completion = self.client.chat.completions.create(
            model=self.config.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            top_p=0.9,
            max_tokens=self._max_tokens_for(source),
        )
        return self._clean(completion.choices[0].message.content or "")

    def commit(self, source: str, target: str) -> None:
        if not self._memory_eligible(source, target):
            return
        with self.lock:
            rel_src, rel_tgt = self._retrieve(source)
            record = {
                "idx": len(self.records),
                "src": source,
                "hyp": target,
                "rel_src": rel_src,
                "rel_tgt": rel_tgt,
                "hist_info": self._history_for(source),
            }
            for source_term, target_term in self._proper_terms(source):
                self.entity_dict.setdefault(source_term, target_term)
            record["entity_dict"] = {
                key: self.entity_dict[key]
                for key in sorted(self.entity_dict)
                if key in source or key in self._known_terms
            }
            record["src_summary"] = self._source_summary()
            record["tgt_summary"] = self._target_summary()
            self.records.append(record)
            self._flush()

    def _build_prompt(self, source: str) -> str:
        src_name = self._source_names.get(self.src_lang, self.src_lang)
        tgt_name = self._target_names.get(self.tgt_lang, self.tgt_lang)
        rel_src, rel_tgt = self._retrieve(source)
        relevant = "N/A"
        if rel_src:
            pairs = []
            for src, tgt in zip(rel_src, rel_tgt, strict=False):
                pairs.append(f"<{src_name} source> {src}\n<{tgt_name} translation> {tgt}")
            relevant = "\n".join(pairs)
        src_context, tgt_context = self._short_context()
        return (
            f"You are an {src_name}-{tgt_name} technical translator.\n"
            "Translate only the current source block. Do not explain, summarize, or add notes.\n"
            "Preserve XML/style tags, placeholders like {v1}, code identifiers, URLs, file paths, and JSON keys exactly.\n"
            "Never output Chinese/Japanese Han characters or Arabic script. Use natural Korean sentences.\n\n"
            "Bilingual Summary:\n"
            f"<{src_name} summary> {self._source_summary()}\n"
            f"<{tgt_name} summary> {self._target_summary()}\n\n"
            "Proper Noun Records:\n"
            f"{self._history_for(source) or 'N/A'}\n\n"
            "Short-Term Memory:\n"
            f"<{src_name} text> {src_context or 'N/A'}\n"
            f"<{tgt_name} text> {tgt_context or 'N/A'}\n\n"
            "Long-Term Memory:\n"
            f"{relevant}\n\n"
            f"Now translate the following {src_name} source block to {tgt_name}.\n"
            f"<{src_name} source> {source}\n"
            f"<{tgt_name} translation>"
        )

    def _retrieve(self, query: str) -> tuple[list[str], list[str]]:
        eligible = [record for record in self.records if self._memory_source_eligible(record["src"])]
        if not eligible or self.config.top_k <= 0:
            return [], []
        query_words = self._word_set(query)
        scored = []
        for index, record in enumerate(eligible):
            words = self._word_set(record["src"])
            if not words:
                continue
            similarity = len(query_words & words) / max(1, len(query_words | words))
            recency = index / max(1, len(eligible) - 1)
            score = self.config.similarity_weight * similarity + self.config.recency_weight * recency
            if score > 0:
                scored.append((score, record))
        scored.sort(key=lambda item: item[0], reverse=True)
        selected = [record for _score, record in scored[: self.config.top_k]]
        return [record["src"] for record in selected], [record["hyp"] for record in selected]

    def _short_context(self) -> tuple[str, str]:
        eligible = [record for record in self.records if self._memory_source_eligible(record["src"])]
        recent = eligible[-self.config.context_window :] if self.config.context_window else []
        return (
            " ".join(record["src"] for record in recent),
            " ".join(record["hyp"] for record in recent),
        )

    def _history_for(self, source: str) -> str:
        entries = []
        for source_term, target_term in self.entity_dict.items():
            if source_term in source:
                entries.append(f'"{source_term}" - "{target_term}"')
        for source_term, target_term in self._proper_terms(source):
            if source_term not in self.entity_dict:
                entries.append(f'"{source_term}" - "{target_term}"')
        return ", ".join(entries[:30])

    def _proper_terms(self, source: str) -> list[tuple[str, str]]:
        terms: list[tuple[str, str]] = []
        for source_term, target_term in self._known_terms.items():
            if source_term in source:
                terms.append((source_term, target_term))
        for match in re.finditer(r"\b[A-Z][A-Za-z0-9]+(?:[- ][A-Z][A-Za-z0-9]+){0,4}\b", source):
            term = match.group(0)
            if term in self._stop_terms or len(term) < 3:
                continue
            terms.append((term, self._known_terms.get(term, term)))
        deduped: dict[str, str] = {}
        for source_term, target_term in terms:
            deduped.setdefault(source_term, target_term)
        return list(deduped.items())[:40]

    def _source_summary(self) -> str:
        eligible = [record["src"] for record in self.records if self._summary_eligible(record["src"])]
        if not eligible:
            return "N/A"
        text = " ".join(eligible[-20:])
        return self._compact(text, 900)

    def _target_summary(self) -> str:
        eligible = [record["hyp"] for record in self.records if self._summary_eligible(record["src"])]
        if not eligible:
            return "N/A"
        text = " ".join(eligible[-20:])
        return self._compact(text, 900)

    def _memory_eligible(self, source: str, target: str) -> bool:
        if not self._memory_source_eligible(source):
            return False
        if re.search(r"[\u4e00-\u9fff\u0600-\u06ff]", target):
            return False
        if any(marker in target for marker in ("TRANSLATE_BLOCKS", "DOC_CONTEXT", "<parameter")):
            return False
        if re.search(
            r"</?\s*(english source|english translation|korean source|korean translation|source text|target text)\s*>",
            target,
            re.IGNORECASE,
        ):
            return False
        return True

    def _memory_source_eligible(self, source: str) -> bool:
        stripped = source.strip()
        if len(stripped) < 30:
            return False
        code_markers = (
            "```",
            "import ",
            "from ",
            "def ",
            "class ",
            "return ",
            "print(",
            "pip install",
            "python ",
            "git ",
            "docker ",
            "ChatOpenAI",
            "ChatPromptTemplate",
            "StrOutputParser",
            ".invoke",
            "JSON",
            "{v",
            "=>",
        )
        if sum(marker in stripped for marker in code_markers) >= 2:
            return False
        if re.search(r"https?://|www\.", stripped):
            return False
        if re.search(r'["\']\w+["\']\s*:', stripped):
            return False
        if re.search(r'["\']?[A-Za-z_]+[{]v\d+[}]', stripped):
            return False
        if "{v" in stripped and len(stripped) < 160:
            return False
        if stripped.startswith(("#", "$", ">>>", "{", "}", "[", "]")):
            return False
        symbol_count = sum(1 for char in stripped if char in "{}[]()<>=;|\\")
        if symbol_count / max(1, len(stripped)) > 0.08:
            return False
        return True

    def _summary_eligible(self, source: str) -> bool:
        return self._memory_source_eligible(source) and not source.lstrip().startswith("●")

    def _word_set(self, text: str) -> set[str]:
        return {
            word.lower()
            for word in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", text)
            if word not in self._stop_terms
        }

    def _replay_records(self) -> None:
        accepted = []
        for record in self.records:
            if self._memory_eligible(record.get("src", ""), record.get("hyp", "")):
                accepted.append(record)
            for key, value in record.get("entity_dict", {}).items():
                self.entity_dict.setdefault(key, value)
        self.records = accepted

    def _flush(self) -> None:
        if self.output_file is None:
            return
        self.output_file.write_text(
            json.dumps(self.records, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def _max_tokens_for(self, source: str) -> int:
        return min(1024, max(128, len(source) // 2 + 192))

    def _clean(self, text: str) -> str:
        text = (text or "").strip()
        text = re.sub(r"^<Korean translation>\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"^<[^>]+translation>\s*", "", text, flags=re.IGNORECASE)
        text = text.strip().strip('"')
        return text.strip()

    def _compact(self, text: str, limit: int) -> str:
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) <= limit:
            return text
        return text[: limit - 3].rstrip() + "..."
