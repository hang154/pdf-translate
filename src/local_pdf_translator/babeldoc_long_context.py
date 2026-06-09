from __future__ import annotations

import html
import logging
import re
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from threading import Lock

import Levenshtein
from tqdm import tqdm

from babeldoc.format.pdf.document_il import Document
from babeldoc.format.pdf.document_il import Page
from babeldoc.format.pdf.document_il import PdfFont
from babeldoc.format.pdf.document_il import PdfParagraph
from babeldoc.format.pdf.document_il.midend.il_translator import (
    DocumentTranslateTracker,
)
from babeldoc.format.pdf.document_il.midend.il_translator import (
    ParagraphTranslateTracker,
)
from babeldoc.format.pdf.document_il.midend.il_translator_llm_only import (
    BatchParagraph,
)
from babeldoc.format.pdf.document_il.midend.il_translator_llm_only import (
    ILTranslatorLLMOnly,
)
from babeldoc.format.pdf.document_il.utils.paragraph_helper import is_cid_paragraph
from babeldoc.format.pdf.document_il.utils.paragraph_helper import (
    is_placeholder_only_paragraph,
)
from babeldoc.format.pdf.document_il.utils.paragraph_helper import (
    is_pure_numeric_paragraph,
)
from babeldoc.utils.priority_thread_pool_executor import PriorityThreadPoolExecutor
from local_pdf_translator.delta_agent_adapter import DeltaAgentConfig
from local_pdf_translator.delta_agent_adapter import DeltaAgentTranslator

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LongContextSettings:
    batch_input_target_tokens: int = 64000
    batch_input_hard_limit: int = 100000
    output_reserve_tokens: int = 24000
    max_retry_batch_tokens: int = 12000
    context_pages_before: int = 32
    context_pages_after: int = 16
    max_blocks_per_batch: int = 12
    full_pdf_context_pages: list[tuple[int, str]] = field(default_factory=list)
    selected_page_numbers: list[int] = field(default_factory=list)
    context_scope: str = "surrounding"
    delta_repo_dir: Path = Path("vendor/DocMTAgent")
    delta_output_file: Path | None = None
    delta_summary_step: int = 20
    delta_long_window: int = 20
    delta_top_k: int = 2
    delta_context_window: int = 3


@dataclass
class PreparedInput:
    local_id: int
    stable_id: str
    text: str
    translate_input: object
    paragraph: PdfParagraph
    page: Page
    tracker: ParagraphTranslateTracker
    llm_tracker: object
    original_unicode: str


def looks_pass_through(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    if re.fullmatch(r"https?://\S+|www\.\S+|\S+@\S+\.\S+", stripped):
        return True
    if re.fullmatch(r"[\w./~:+-]+\.(py|js|ts|json|ya?ml|toml|md|pdf|csv|txt)", stripped):
        return True
    if re.fullmatch(r"(\$|>>>|pip |python |uv |git |npm |npx |docker |curl ).*", stripped):
        return True
    if re.fullmatch(r"(from\s+\S+\s+import\s+.+|import\s+\S+.*)", stripped):
        return True
    if stripped.startswith(("```", "{", "}", "[", "]")):
        return True
    code_markers = (
        " = ",
        "==",
        "=>",
        "def ",
        "class ",
        "return ",
        "print(",
        "ChatPromptTemplate",
        "ChatOpenAI",
        "StrOutputParser",
        ".invoke",
        "pip install",
        "```",
        "|",
    )
    if "\n" in stripped and sum(marker in stripped for marker in code_markers) >= 2:
        return True
    if sum(marker in stripped for marker in code_markers) >= 3:
        return True
    if re.search(r'["\']\w+["\']\s*:', stripped):
        return True
    if re.search(r'["\']?[A-Za-z_]+[{]v\d+[}]', stripped):
        return True
    if "{v" in stripped and len(stripped) < 160:
        return True
    if stripped.startswith(("#", "$", ">>>")):
        return True
    symbol_count = sum(1 for char in stripped if char in "{}[]()<>=;|\\")
    if symbol_count / max(1, len(stripped)) > 0.12:
        return True
    if re.fullmatch(r"[\W\d_]+", stripped):
        return True
    ascii_words = re.findall(r"[A-Za-z]{2,}", stripped)
    if ascii_words and len(ascii_words) <= 3 and len(stripped) <= 80:
        codeish = re.fullmatch(r"[A-Za-z0-9_./:()#<>{}\\[\\], -]+", stripped)
        if codeish and any(token in stripped for token in ("()", "::", "/", "\\", "_", "#")):
            return True
    return False


class LongContextILTranslator(ILTranslatorLLMOnly):
    """BabelDOC LLM translator with large tagged batches instead of JSON micro-batches."""

    def __init__(self, *args, long_context_settings: LongContextSettings | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        config_settings = getattr(self.translation_config, "long_context_settings", None)
        self.long_context_settings = (
            long_context_settings or config_settings or LongContextSettings()
        )
        self._delta_agent: DeltaAgentTranslator | None = None
        self._delta_agent_lock = Lock()

    def translate(self, docs: Document) -> None:
        self.il_translator.docs = docs
        self._docs_pages = list(docs.page)
        self._page_index_by_id = {id(page): index for index, page in enumerate(self._docs_pages)}
        tracker = DocumentTranslateTracker()
        self.mid = 0

        if not self.translation_config.shared_context_cross_split_part.first_paragraph:
            title_paragraph = self.find_title_paragraph(docs)
            self.translation_config.shared_context_cross_split_part.first_paragraph = (
                self.shared_context_cross_split_part.snapshot_title_paragraph(
                    title_paragraph
                )
            )
            self.translation_config.shared_context_cross_split_part.recent_title_paragraph = (
                self.shared_context_cross_split_part.snapshot_title_paragraph(
                    title_paragraph
                )
            )

        work_items = self._collect_work_items(docs, tracker)
        total = len(work_items)
        with self.translation_config.progress_monitor.stage_start(
            self.stage_name,
            total,
        ) as pbar:
            with PriorityThreadPoolExecutor(
                max_workers=self.translation_config.pool_max_workers,
            ) as executor:
                with PriorityThreadPoolExecutor(
                    max_workers=self.translation_config.pool_max_workers,
                ) as fallback_executor:
                    for batch in self._make_batches(work_items):
                        pages = [item[1] for item in batch]
                        page_tracker = tracker.new_page()
                        self.mid += 1
                        token_count = sum(
                            self.calc_token_count(item[0].unicode or "")
                            for item in batch
                        )
                        executor.submit(
                            self.translate_paragraph,
                            BatchParagraph(
                                [item[0] for item in batch],
                                pages,
                                page_tracker,
                            ),
                            pbar,
                            *self._merged_font_maps(pages),
                            self.translation_config.shared_context_cross_split_part.first_paragraph,
                            self.translation_config.shared_context_cross_split_part.recent_title_paragraph,
                            fallback_executor,
                            priority=1048576 - token_count,
                            paragraph_token_count=token_count,
                            mp_id=self.mid,
                        )

        path = self.translation_config.get_working_file_path("translate_tracking.json")
        if self.translation_config.debug or self.translation_config.working_dir is not None:
            with Path(path).open("w", encoding="utf-8") as f:
                f.write(tracker.to_json())
        logger.info(
            "Long-context translation completed. Total: %s, Successful: %s, Fallback: %s",
            self.total_count,
            self.ok_count,
            self.fallback_count,
        )

    def _collect_work_items(
        self,
        docs: Document,
        tracker: DocumentTranslateTracker,
    ) -> list[tuple[PdfParagraph, Page]]:
        items: list[tuple[PdfParagraph, Page]] = []
        for page in docs.page:
            for paragraph in page.pdf_paragraph:
                if paragraph.debug_id is None or paragraph.unicode is None:
                    continue
                if is_cid_paragraph(paragraph):
                    continue
                if len(paragraph.unicode) < self.translation_config.min_text_length:
                    continue
                if is_pure_numeric_paragraph(paragraph):
                    continue
                if is_placeholder_only_paragraph(paragraph):
                    continue
                items.append((paragraph, page))
                if paragraph.layout_label == "title":
                    self.shared_context_cross_split_part.recent_title_paragraph = (
                        self.shared_context_cross_split_part.snapshot_title_paragraph(
                            paragraph
                        )
                    )
        return items

    def _make_batches(
        self,
        items: list[tuple[PdfParagraph, Page]],
    ) -> list[list[tuple[PdfParagraph, Page]]]:
        batches: list[list[tuple[PdfParagraph, Page]]] = []
        current: list[tuple[PdfParagraph, Page]] = []
        current_tokens = 0
        limit = self.long_context_settings.batch_input_target_tokens
        hard_limit = self.long_context_settings.batch_input_hard_limit
        max_blocks = self.long_context_settings.max_blocks_per_batch
        for item in items:
            tokens = max(1, self.calc_token_count(item[0].unicode or ""))
            if current and (
                current_tokens + tokens > limit
                or current_tokens + tokens > hard_limit
                or len(current) >= max_blocks
            ):
                batches.append(current)
                current = []
                current_tokens = 0
            current.append(item)
            current_tokens += tokens
        if current:
            batches.append(current)
        return batches

    def _merged_font_maps(
        self,
        pages: list[Page],
    ) -> tuple[dict[str, PdfFont], dict[int, dict[str, PdfFont]]]:
        page_font_map: dict[str, PdfFont] = {}
        page_xobj_font_map: dict[int, dict[str, PdfFont]] = {}
        for page in pages:
            pfm, pxm = self._build_font_maps(page)
            page_font_map.update(pfm)
            page_xobj_font_map.update(pxm)
        return page_font_map, page_xobj_font_map

    def translate_paragraph(
        self,
        batch_paragraph: BatchParagraph,
        pbar: tqdm | None = None,
        page_font_map: dict[str, PdfFont] | None = None,
        xobj_font_map: dict[int, dict[str, PdfFont]] | None = None,
        title_paragraph=None,
        local_title_paragraph=None,
        executor: PriorityThreadPoolExecutor | None = None,
        paragraph_token_count: int = 0,
        mp_id: int = 0,
    ):
        self.translation_config.raise_if_cancelled()
        prepared = self._prepare_inputs(
            batch_paragraph,
            page_font_map or {},
            xobj_font_map or {},
            mp_id,
        )
        if not prepared:
            return

        translatable = []
        for item in prepared:
            if looks_pass_through(item.text):
                self.il_translator.post_translate_paragraph(
                    item.paragraph,
                    item.tracker,
                    item.translate_input,
                    item.text,
                )
                item.llm_tracker.set_input("pass-through")
                item.llm_tracker.set_output(item.text)
                self.ok_count += 1
                self.total_count += 1
                if pbar:
                    pbar.advance(1)
            else:
                translatable.append(item)

        if not translatable:
            return

        if self.long_context_settings.context_scope == "delta":
            self._translate_with_delta(
                translatable,
                batch_paragraph,
                pbar,
                page_font_map,
                xobj_font_map,
                executor,
            )
            return

        prompt = self._build_tagged_prompt(
            translatable,
            title_paragraph=title_paragraph,
            local_title_paragraph=local_title_paragraph,
        )
        logger.info(
            "Long-context prompt mp_id=%s blocks=%s prompt_tokens=%s prompt_chars=%s context_pages=%s",
            mp_id,
            len(translatable),
            self.calc_token_count(prompt),
            len(prompt),
            len(re.findall(r"<context_page\b", prompt)),
        )
        for item in translatable:
            item.llm_tracker.set_input(prompt)

        try:
            output = self.translate_engine.llm_translate(
                prompt,
                rate_limit_params={"paragraph_token_count": paragraph_token_count},
            ).strip()
        except Exception as exc:
            logger.warning("Long-context tagged batch failed before parse: %s", exc)
            self._fallback_items(translatable, batch_paragraph, pbar, page_font_map, xobj_font_map, executor)
            return

        for item in translatable:
            item.llm_tracker.set_output(output)

        parsed = self._parse_tagged_output(output)
        failed = []
        for item in translatable:
            translated = parsed.get(item.stable_id)
            if translated is None:
                failed.append(item)
                item.llm_tracker.set_error_message("missing tagged translation")
                continue
            translated = self._clean_translated_text(translated)
            if not self._accept_translation(item, translated):
                failed.append(item)
                continue
            self.il_translator.post_translate_paragraph(
                item.paragraph,
                item.tracker,
                item.translate_input,
                translated,
            )
            self.ok_count += 1
            self.total_count += 1
            if pbar:
                pbar.advance(1)

        if failed:
            retry_ok, retry_failed = self._retry_failed_items(failed)
            for item, translated in retry_ok:
                self.il_translator.post_translate_paragraph(
                    item.paragraph,
                    item.tracker,
                    item.translate_input,
                    translated,
                )
                self.ok_count += 1
                self.total_count += 1
                if pbar:
                    pbar.advance(1)
            if retry_failed:
                self._fallback_items(
                    retry_failed,
                    batch_paragraph,
                    pbar,
                    page_font_map,
                    xobj_font_map,
                    executor,
                )

    def _translate_with_delta(
        self,
        items: list[PreparedInput],
        batch_paragraph: BatchParagraph,
        pbar,
        page_font_map,
        xobj_font_map,
        executor: PriorityThreadPoolExecutor | None,
    ) -> None:
        failed = []
        delta_agent = self._get_delta_agent()
        for item in items:
            try:
                item.llm_tracker.set_input("DocMTAgent DelTA")
                translated = delta_agent.propose(item.text)
                item.llm_tracker.set_output(translated)
            except Exception as exc:
                item.llm_tracker.set_error_message(f"delta failed: {exc}")
                failed.append(item)
                continue
            translated = self._clean_translated_text(translated)
            if not self._accept_translation(item, translated):
                failed.append(item)
                continue
            self.il_translator.post_translate_paragraph(
                item.paragraph,
                item.tracker,
                item.translate_input,
                translated,
            )
            delta_agent.commit(item.text, translated)
            self.ok_count += 1
            self.total_count += 1
            if pbar:
                pbar.advance(1)
        if failed:
            self._fallback_items(
                failed,
                batch_paragraph,
                pbar,
                page_font_map,
                xobj_font_map,
                executor,
            )

    def _get_delta_agent(self) -> DeltaAgentTranslator:
        with self._delta_agent_lock:
            if self._delta_agent is not None:
                return self._delta_agent
            translator = self.translate_engine
            client = getattr(translator, "client", None)
            base_url = str(getattr(client, "base_url", "http://localhost:8000/v1"))
            api_key = getattr(client, "api_key", None) or "EMPTY"
            output_file = self.long_context_settings.delta_output_file
            if output_file is None:
                output_file = Path(
                    self.translation_config.get_working_file_path("delta_records.json")
                )
            self._delta_agent = DeltaAgentTranslator(
                DeltaAgentConfig(
                    repo_dir=self.long_context_settings.delta_repo_dir,
                    base_url=base_url,
                    api_key=api_key,
                    model=getattr(translator, "model", "qwen35-2b-fp8kv"),
                    language=f"{self.translation_config.lang_in}-{self.translation_config.lang_out}",
                    summary_step=self.long_context_settings.delta_summary_step,
                    long_window=self.long_context_settings.delta_long_window,
                    top_k=self.long_context_settings.delta_top_k,
                    context_window=self.long_context_settings.delta_context_window,
                    output_file=output_file,
                )
            )
            return self._delta_agent

    def _prepare_inputs(
        self,
        batch_paragraph: BatchParagraph,
        page_font_map: dict[str, PdfFont],
        xobj_font_map: dict[int, dict[str, PdfFont]],
        mp_id: int,
    ) -> list[PreparedInput]:
        prepared: list[PreparedInput] = []
        for index, paragraph in enumerate(batch_paragraph.paragraphs):
            tracker = batch_paragraph.trackers[index]
            text, translate_input = self.il_translator.pre_translate_paragraph(
                paragraph,
                tracker,
                page_font_map,
                xobj_font_map,
            )
            if text is None:
                continue
            tracker.record_multi_paragraph_id(mp_id)
            tracker.record_multi_paragraph_index(index)
            llm_tracker = tracker.new_llm_translate_tracker()
            prepared.append(
                PreparedInput(
                    local_id=index,
                    stable_id=f"b{mp_id:05d}_{index:04d}",
                    text=text,
                    translate_input=translate_input,
                    paragraph=paragraph,
                    page=batch_paragraph.pages[index],
                    tracker=tracker,
                    llm_tracker=llm_tracker,
                    original_unicode=paragraph.unicode,
                )
            )
        return prepared

    def _build_tagged_prompt(self, items: list[PreparedInput], **kwargs) -> str:
        role = getattr(self.translation_config, "custom_system_prompt", None) or (
            f"당신은 전문 {self.translation_config.lang_out} 기술 번역가입니다."
        )
        context_lines = []
        if kwargs.get("title_paragraph"):
            context_lines.append(f"Document title: {kwargs['title_paragraph'].unicode}")
        if kwargs.get("local_title_paragraph"):
            context_lines.append(f"Recent title: {kwargs['local_title_paragraph'].unicode}")
        glossary = self.il_translator._build_glossary_block(
            "\n".join(item.text for item in items)
        )
        blocks = "\n".join(
            f'<block id="{item.stable_id}" label="{html.escape(str(item.paragraph.layout_label or ""))}">\n'
            f"{item.text}\n</block>"
            for item in items
        )
        doc_context = self._build_surrounding_context(items, blocks)
        return (
            f"{role}\n\n"
            "규칙:\n"
            "- TRANSLATE_BLOCKS 안의 각 block을 같은 id의 translated 태그로만 반환하십시오.\n"
            "- JSON을 쓰지 마십시오. markdown fence를 쓰지 마십시오.\n"
            "- block을 합치거나 나누거나 순서를 바꾸지 마십시오.\n"
            "- 코드, URL, import, shell command, JSON/YAML/TOML, 파일 경로, 수식 placeholder는 그대로 두십시오.\n"
            "- 일반 영어 문장은 자연스러운 한국어로 완역하십시오.\n"
            "- 출력 형식은 반드시 <translated id=\"...\">번역문</translated> 입니다.\n\n"
            + ("\n".join(context_lines) + "\n\n" if context_lines else "")
            + (glossary + "\n\n" if glossary else "")
            + (doc_context + "\n\n" if doc_context else "")
            + "<TRANSLATE_BLOCKS>\n"
            + blocks
            + "\n</TRANSLATE_BLOCKS>"
        )

    def _build_surrounding_context(self, items: list[PreparedInput], blocks: str) -> str:
        external_pages = self.long_context_settings.full_pdf_context_pages
        if external_pages:
            return self._build_external_surrounding_context(items, blocks, external_pages)
        pages = getattr(self, "_docs_pages", [])
        page_index_by_id = getattr(self, "_page_index_by_id", {})
        if not pages or not page_index_by_id:
            return ""
        indexes = [page_index_by_id[id(item.page)] for item in items if id(item.page) in page_index_by_id]
        if not indexes:
            return ""
        start = min(indexes)
        end = max(indexes)
        before = self.long_context_settings.context_pages_before
        after = self.long_context_settings.context_pages_after
        candidates: list[tuple[str, int]] = []
        for index in range(start - 1, max(-1, start - before - 1), -1):
            if index >= 0:
                candidates.append(("previous", index))
        for index in range(end + 1, min(len(pages), end + after + 1)):
            candidates.append(("next", index))

        hard_limit = self.long_context_settings.batch_input_hard_limit
        block_tokens = self.calc_token_count(blocks)
        prompt_budget = max(0, hard_limit - self.long_context_settings.output_reserve_tokens)
        remaining = max(0, prompt_budget - block_tokens - 2048)
        if remaining <= 0:
            return ""

        chunks: list[str] = []
        used = 0
        for direction, index in candidates:
            text = self._page_context_text(pages[index])
            if not text:
                continue
            chunk = f"<context_page n=\"{index + 1}\" direction=\"{direction}\">\n{text}\n</context_page>"
            tokens = self.calc_token_count(chunk)
            if used + tokens > remaining:
                continue
            chunks.append(chunk)
            used += tokens
        if not chunks:
            return ""
        return (
            "<DOC_CONTEXT>\n"
            "아래 문맥은 용어와 흐름 참고용입니다. 출력에 번역하거나 요약해서 넣지 마십시오.\n"
            + "\n".join(chunks)
            + "\n</DOC_CONTEXT>"
        )

    def _build_external_surrounding_context(
        self,
        items: list[PreparedInput],
        blocks: str,
        external_pages: list[tuple[int, str]],
    ) -> str:
        page_index_by_id = getattr(self, "_page_index_by_id", {})
        selected_numbers = self.long_context_settings.selected_page_numbers
        indexes = [page_index_by_id[id(item.page)] for item in items if id(item.page) in page_index_by_id]
        if not indexes:
            return ""
        target_page_numbers = []
        for index in range(min(indexes), max(indexes) + 1):
            if index < len(selected_numbers):
                target_page_numbers.append(selected_numbers[index])
            else:
                target_page_numbers.append(index + 1)
        if not target_page_numbers:
            return ""

        page_text = {page_number: text for page_number, text in external_pages if text.strip()}
        all_numbers = sorted(page_text)
        before = self.long_context_settings.context_pages_before
        after = self.long_context_settings.context_pages_after
        start = min(target_page_numbers)
        end = max(target_page_numbers)
        candidates: list[tuple[str, int]] = []
        exclude_set = set(target_page_numbers)
        if self.long_context_settings.context_scope == "chapter":
            candidates.extend(
                ("chapter", page_number)
                for page_number in selected_numbers
                if page_number in page_text
            )
            chapter_start = min(selected_numbers) if selected_numbers else start
            chapter_end = max(selected_numbers) if selected_numbers else end
            exclude_set = set(selected_numbers)
            for page_number in range(chapter_start - 1, chapter_start - before - 1, -1):
                if page_number in page_text and page_number not in exclude_set:
                    candidates.append(("previous", page_number))
            for page_number in range(chapter_end + 1, chapter_end + after + 1):
                if page_number in page_text and page_number not in exclude_set:
                    candidates.append(("next", page_number))
        else:
            for page_number in range(start - 1, start - before - 1, -1):
                if page_number in page_text and page_number not in exclude_set:
                    candidates.append(("previous", page_number))
            for page_number in range(end + 1, end + after + 1):
                if page_number in page_text and page_number not in exclude_set:
                    candidates.append(("next", page_number))
        if not candidates and all_numbers:
            candidates = [
                ("next" if page_number > end else "previous", page_number)
                for page_number in all_numbers
                if page_number not in exclude_set
            ]

        hard_limit = self.long_context_settings.batch_input_hard_limit
        prompt_budget = max(0, hard_limit - self.long_context_settings.output_reserve_tokens)
        block_tokens = self.calc_token_count(blocks)
        remaining = max(0, prompt_budget - block_tokens - 2048)
        if remaining <= 0:
            return ""

        chunks: list[str] = []
        used = 0
        for direction, page_number in candidates:
            text = page_text.get(page_number, "")
            chunk = f"<context_page n=\"{page_number}\" direction=\"{direction}\">\n{text}\n</context_page>"
            tokens = self.calc_token_count(chunk)
            if used + tokens > remaining:
                continue
            chunks.append(chunk)
            used += tokens
        if not chunks:
            return ""
        return (
            "<DOC_CONTEXT>\n"
            "아래 문맥은 용어와 흐름 참고용입니다. 출력에 번역하거나 요약해서 넣지 마십시오.\n"
            + "\n".join(chunks)
            + "\n</DOC_CONTEXT>"
        )

    def _page_context_text(self, page: Page) -> str:
        parts = []
        for paragraph in page.pdf_paragraph:
            text = getattr(paragraph, "unicode", None)
            if text:
                parts.append(text)
        return "\n".join(parts).strip()

    def _parse_tagged_output(self, output: str) -> dict[str, str]:
        result: dict[str, str] = {}
        pattern = re.compile(
            r"<translated\s+id=[\"']([^\"']+)[\"']\s*>(.*?)</translated>",
            re.DOTALL | re.IGNORECASE,
        )
        for match in pattern.finditer(output):
            result[match.group(1)] = match.group(2).strip()
        return result

    def _accept_translation(self, item: PreparedInput, translated: str) -> bool:
        translated = re.sub(r"[. 。…，]{20,}", ".", translated)
        input_tokens = max(1, self.calc_token_count(re.sub(r"[. 。…，]{20,}", ".", item.text)))
        output_tokens = max(1, self.calc_token_count(translated))
        if item.text == translated and input_tokens > 10 and not self.translation_config.disable_same_text_fallback:
            item.llm_tracker.set_error_message("same as input")
            return False
        if not (0.25 < output_tokens / input_tokens < 3.5):
            item.llm_tracker.set_error_message(
                f"bad length ratio input={input_tokens} output={output_tokens}"
            )
            return False
        if re.search(r"[\u4e00-\u9fff\u0600-\u06ff]", translated):
            item.llm_tracker.set_error_message("unwanted non-korean script")
            return False
        leakage_markers = (
            "TRANSLATE_BLOCKS",
            "DOC_CONTEXT",
            "<parameter",
            "</parameter>",
            "출력 형식은 반드시",
            "같은 id의 translated",
        )
        if any(marker in translated for marker in leakage_markers):
            item.llm_tracker.set_error_message("prompt leakage")
            return False
        if re.search(
            r"</?\s*(english source|english translation|korean source|korean translation|source text|target text)\s*>",
            translated,
            re.IGNORECASE,
        ):
            item.llm_tracker.set_error_message("prompt leakage")
            return False
        repeated = re.search(r"(.{8,80}?)(?:\s*\1){4,}", translated, re.DOTALL)
        if repeated:
            item.llm_tracker.set_error_message("repeated phrase")
            return False
        if not self.translation_config.disable_same_text_fallback:
            distance = Levenshtein.distance(item.text, translated)
            if distance < 5 and input_tokens > 20:
                item.llm_tracker.set_error_message(f"edit distance too small: {distance}")
                return False
        return True

    def _retry_failed_items(
        self,
        failed: list[PreparedInput],
    ) -> tuple[list[tuple[PreparedInput, str]], list[PreparedInput]]:
        ok: list[tuple[PreparedInput, str]] = []
        still_failed: list[PreparedInput] = []
        for item in failed:
            prompt = self._build_tagged_prompt([item])
            try:
                output = self.translate_engine.llm_translate(
                    prompt,
                    rate_limit_params={"paragraph_token_count": self.calc_token_count(item.text)},
                )
                parsed = self._parse_tagged_output(output)
                translated = parsed.get(item.stable_id)
                if translated is not None:
                    translated = self._clean_translated_text(translated)
                if translated is not None and self._accept_translation(item, translated):
                    ok.append((item, translated))
                    continue
            except Exception as exc:
                item.llm_tracker.set_error_message(f"retry failed: {exc}")
            still_failed.append(item)
        return ok, still_failed

    def _clean_translated_text(self, text: str) -> str:
        text = re.sub(r"</?translated(?:\s+[^>]*)?>", "", text, flags=re.IGNORECASE)
        text = re.sub(r"</?block(?:\s+[^>]*)?>", "", text, flags=re.IGNORECASE)
        return text.strip()

    def _fallback_items(
        self,
        items: list[PreparedInput],
        batch_paragraph: BatchParagraph,
        pbar,
        page_font_map,
        xobj_font_map,
        executor: PriorityThreadPoolExecutor | None,
    ) -> None:
        for item in items:
            self.total_count += 1
            self.fallback_count += 1
            item.llm_tracker.set_fallback_to_translate()
            if self.long_context_settings.context_scope == "delta":
                self.il_translator.post_translate_paragraph(
                    item.paragraph,
                    item.tracker,
                    item.translate_input,
                    item.text,
                )
                item.llm_tracker.set_output(item.text)
                if pbar:
                    pbar.advance(1)
                continue
            item.paragraph.unicode = item.original_unicode
            paragraph_token_count = self.calc_token_count(item.paragraph.unicode)
            try:
                self.il_translator.translate_paragraph(
                    item.paragraph,
                    item.page,
                    pbar,
                    item.tracker,
                    page_font_map,
                    xobj_font_map,
                    paragraph_token_count=paragraph_token_count,
                )
            except Exception as exc:
                logger.warning(
                    "Synchronous fallback failed for paragraph %s: %s",
                    getattr(item.paragraph, "debug_id", None),
                    exc,
                )
