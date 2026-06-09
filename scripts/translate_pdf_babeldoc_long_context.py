from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import fitz
import typer

from babeldoc.docvision.doclayout import DocLayoutModel
from babeldoc.format.pdf import high_level
from babeldoc.format.pdf.translation_config import TranslationConfig
from babeldoc.format.pdf.translation_config import WatermarkOutputMode
from babeldoc.translator.translator import OpenAITranslator
from babeldoc.translator.translator import set_translate_rate_limiter

from local_pdf_translator.babeldoc_long_context import LongContextILTranslator
from local_pdf_translator.babeldoc_long_context import LongContextSettings

app = typer.Typer()


def _system_prompt() -> str:
    return """당신은 기술서와 PDF를 한국어로 옮기는 전문 번역가입니다.

문맥을 활용해 자연스럽고 일관된 한국어로 완역하십시오.
요약, 생략, 재배열, 설명 추가를 하지 마십시오.
코드, URL, import, shell command, JSON/YAML/TOML, 파일 경로, 수식 placeholder, 태그는 원문 그대로 보존하십시오.
원문에 없는 중국어/일본어 한자나 아랍 문자를 절대 쓰지 마십시오.
目录는 목차, 致谢는 감사의 말처럼 반드시 한글 한국어로 쓰십시오.
일반 영어 문장과 설명은 한국어로 옮기고, 고유명사와 제품명, 코드 식별자는 유지하십시오."""


def _extract_full_pdf_context(input_file: Path) -> list[tuple[int, str]]:
    doc = fitz.open(input_file)
    try:
        return [
            (index + 1, page.get_text("text").strip())
            for index, page in enumerate(doc)
        ]
    finally:
        doc.close()


def _selected_page_numbers(pages: str | None, page_count: int) -> list[int]:
    if not pages:
        return list(range(1, page_count + 1))
    selected: list[int] = []
    for part in pages.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            start_number = int(start) if start else 1
            end_number = int(end) if end else page_count
            selected.extend(range(start_number, min(end_number, page_count) + 1))
        else:
            page_number = int(part)
            if 1 <= page_number <= page_count:
                selected.append(page_number)
    return selected


@app.command()
def main(
    input: Path = typer.Option(..., exists=True, dir_okay=False),
    output_dir: Path = Path("artifacts_babeldoc_long_context"),
    working_dir: Path = Path("work/babeldoc_long_context"),
    base_url: str = "http://localhost:8000/v1",
    model: str = "qwen35-2b-fp8kv",
    source_lang: str = "en",
    target_lang: str = "ko",
    pages: str | None = None,
    qps: int = typer.Option(2, min=1),
    pool_max_workers: int = typer.Option(2, min=1),
    batch_input_target_tokens: int = typer.Option(64000, min=1024),
    batch_input_hard_limit: int = typer.Option(100000, min=1024),
    output_reserve_tokens: int = typer.Option(24000, min=1024),
    max_retry_batch_tokens: int = typer.Option(12000, min=512),
    context_pages_before: int = typer.Option(32, min=0),
    context_pages_after: int = typer.Option(16, min=0),
    context_scope: str = typer.Option("surrounding"),
    max_blocks_per_batch: int = typer.Option(12, min=1),
    delta_repo_dir: Path = Path("vendor/DocMTAgent"),
    delta_summary_step: int = typer.Option(20, min=1),
    delta_long_window: int = typer.Option(20, min=1),
    delta_top_k: int = typer.Option(2, min=0),
    delta_context_window: int = typer.Option(3, min=0),
    max_pages_per_part: int | None = typer.Option(None, min=1),
    debug: bool = False,
    no_dual: bool = True,
    no_mono: bool = False,
    watermark_mode: str = typer.Option("no_watermark"),
) -> None:
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    working_dir.mkdir(parents=True, exist_ok=True)
    if context_scope not in {"surrounding", "chapter", "delta"}:
        raise typer.BadParameter("context_scope must be 'surrounding', 'chapter', or 'delta'")
    set_translate_rate_limiter(qps)

    full_pdf_context_pages = _extract_full_pdf_context(input)
    selected_page_numbers = _selected_page_numbers(pages, len(full_pdf_context_pages))

    settings = LongContextSettings(
        batch_input_target_tokens=batch_input_target_tokens,
        batch_input_hard_limit=batch_input_hard_limit,
        output_reserve_tokens=output_reserve_tokens,
        max_retry_batch_tokens=max_retry_batch_tokens,
        context_pages_before=context_pages_before,
        context_pages_after=context_pages_after,
        max_blocks_per_batch=max_blocks_per_batch,
        full_pdf_context_pages=full_pdf_context_pages,
        selected_page_numbers=selected_page_numbers,
        context_scope=context_scope,
        delta_repo_dir=delta_repo_dir,
        delta_output_file=working_dir / "delta_records.json",
        delta_summary_step=delta_summary_step,
        delta_long_window=delta_long_window,
        delta_top_k=delta_top_k,
        delta_context_window=delta_context_window,
    )

    # Replace only the LLM-only translation stage. The rest of BabelDOC stays intact.
    high_level.ILTranslatorLLMOnly = LongContextILTranslator

    translator = OpenAITranslator(
        lang_in=source_lang,
        lang_out=target_lang,
        model=model,
        base_url=base_url,
        api_key="EMPTY",
        ignore_cache=True,
        enable_json_mode_if_requested=False,
        send_temperature=True,
    )

    watermark_output_mode = {
        "watermarked": WatermarkOutputMode.Watermarked,
        "no_watermark": WatermarkOutputMode.NoWatermark,
        "both": WatermarkOutputMode.Both,
    }[watermark_mode]

    split_strategy = None
    if max_pages_per_part:
        split_strategy = TranslationConfig.create_max_pages_per_part_split_strategy(
            max_pages_per_part
        )

    config = TranslationConfig(
        translator=translator,
        term_extraction_translator=translator,
        input_file=input,
        lang_in=source_lang,
        lang_out=target_lang,
        doc_layout_model=DocLayoutModel.load_onnx(),
        pages=pages,
        output_dir=output_dir,
        working_dir=working_dir,
        debug=debug,
        no_dual=no_dual,
        no_mono=no_mono,
        qps=qps,
        split_short_lines=False,
        pool_max_workers=pool_max_workers,
        watermark_output_mode=watermark_output_mode,
        split_strategy=split_strategy,
        custom_system_prompt=_system_prompt(),
        add_formula_placehold_hint=True,
        auto_extract_glossary=False,
        disable_same_text_fallback=False,
        min_text_length=5,
    )
    config.long_context_settings = settings

    manifest = {
        "started_at_utc": datetime.now(UTC).isoformat(),
        "input": str(input),
        "output_dir": str(output_dir),
        "working_dir": str(working_dir),
        "model": model,
        "base_url": base_url,
        "source_lang": source_lang,
        "target_lang": target_lang,
        "pages": pages,
        "qps": qps,
        "pool_max_workers": pool_max_workers,
        "settings": {
            "batch_input_target_tokens": batch_input_target_tokens,
            "batch_input_hard_limit": batch_input_hard_limit,
            "output_reserve_tokens": output_reserve_tokens,
            "max_retry_batch_tokens": max_retry_batch_tokens,
            "context_pages_before": context_pages_before,
            "context_pages_after": context_pages_after,
            "context_scope": context_scope,
            "max_blocks_per_batch": max_blocks_per_batch,
            "delta_repo_dir": str(delta_repo_dir),
            "delta_summary_step": delta_summary_step,
            "delta_long_window": delta_long_window,
            "delta_top_k": delta_top_k,
            "delta_context_window": delta_context_window,
        },
        "full_pdf_context_page_count": len(full_pdf_context_pages),
        "selected_page_numbers": selected_page_numbers,
        "split_short_lines": False,
        "max_pages_per_part": max_pages_per_part,
    }
    (output_dir / "long_context_babeldoc_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    result = None

    async def run_translate():
        nonlocal result
        async for event in high_level.async_translate(config):
            logging.info("BabelDOC event: %s", event)
            if isinstance(event, dict):
                if event.get("type") == "finish":
                    result = event.get("translate_result")
                    break
            elif getattr(event, "translate_result", None) is not None:
                result = event.translate_result
                break

    asyncio.run(run_translate())
    if result is not None:
        typer.echo(result)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    app()
