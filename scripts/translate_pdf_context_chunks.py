from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import typer

from local_pdf_translator.config import DEFAULT_PROFILE, get_server_profile
from local_pdf_translator.context_translator import (
    build_context_chunks,
    extract_page_texts,
    translate_context_chunk,
)

app = typer.Typer()


def _system_prompt() -> str:
    return """You are a professional Korean translator for technical books and PDFs.

Translate English into natural, coherent Korean using the full surrounding context.
Do not summarize, omit, or add new content.
Preserve headings, lists, citations, figure/table references, numbers, equations, and page markers.
Do not translate source code, shell commands, Python imports, JSON, YAML, XML, markdown fences, URLs, email addresses, file paths, package names, variable names, function names, class names, placeholders, or inline code. Copy them exactly.
For code-heavy or URL-only paragraphs, return the original text unchanged.
Use formal Korean technical style.
Return only the Korean translation in markdown-compatible plain text."""


@app.command()
def main(
    input: Path = typer.Option(..., exists=True, dir_okay=False),
    output_dir: Path = Path("artifacts_context_translation"),
    base_url: str = "http://localhost:8000/v1",
    model: str = "qwen35-2b-fp8kv",
    server_profile: str = typer.Option(DEFAULT_PROFILE, "--server-profile"),
    input_token_budget: int | None = typer.Option(None, min=1024),
    max_output_tokens: int = typer.Option(49152, min=512),
    workers: int | None = typer.Option(None, min=1),
    timeout: float = typer.Option(1800.0, min=30.0),
    limit_chunks: int | None = typer.Option(None, min=1),
) -> None:
    profile = get_server_profile(server_profile)
    selected_workers = workers or profile.workers
    budget = input_token_budget or max(4096, profile.max_model_len - max_output_tokens - 4096)
    output_dir.mkdir(parents=True, exist_ok=True)
    chunk_dir = output_dir / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    pages = extract_page_texts(input)
    chunks = build_context_chunks(pages, input_token_budget=budget)
    if limit_chunks is not None:
        chunks = chunks[:limit_chunks]

    manifest = {
        "started_at_utc": datetime.now(UTC).isoformat(),
        "input": str(input),
        "server_profile": profile.name,
        "model": model,
        "base_url": base_url,
        "input_token_budget": budget,
        "max_output_tokens": max_output_tokens,
        "workers": selected_workers,
        "chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "token_estimate": chunk.token_estimate,
            }
            for chunk in chunks
        ],
    }
    (output_dir / "context_translation_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    def run_one(chunk_index: int) -> tuple[int, str, float]:
        chunk = chunks[chunk_index]
        path = chunk_dir / f"{chunk.chunk_id}_p{chunk.page_start:03d}-p{chunk.page_end:03d}.ko.md"
        if path.exists() and path.stat().st_size > 0:
            return chunk_index, path.read_text(encoding="utf-8"), 0.0
        started = time.perf_counter()
        translated = translate_context_chunk(
            base_url=base_url,
            model=model,
            system_prompt=_system_prompt(),
            chunk=chunk,
            max_tokens=max_output_tokens,
            timeout=timeout,
        )
        elapsed = time.perf_counter() - started
        header = f"# {chunk.chunk_id} (pages {chunk.page_start}-{chunk.page_end})\n\n"
        path.write_text(header + translated.strip() + "\n", encoding="utf-8")
        return chunk_index, path.read_text(encoding="utf-8"), elapsed

    results: dict[int, str] = {}
    timings: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=selected_workers) as executor:
        future_map = {executor.submit(run_one, index): index for index in range(len(chunks))}
        for future in as_completed(future_map):
            index, text, elapsed = future.result()
            chunk = chunks[index]
            results[index] = text
            timings.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "seconds": elapsed,
                }
            )
            typer.echo(
                f"done {chunk.chunk_id} pages {chunk.page_start}-{chunk.page_end} "
                f"in {elapsed:.1f}s"
            )

    combined = "\n\n".join(results[index].strip() for index in sorted(results))
    (output_dir / "translated_ko.md").write_text(combined + "\n", encoding="utf-8")
    (output_dir / "timings.json").write_text(
        json.dumps(timings, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    app()
