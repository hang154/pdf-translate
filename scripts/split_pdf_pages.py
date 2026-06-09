from __future__ import annotations

from pathlib import Path

import typer

from local_pdf_translator.chunk_manifest import build_manifest, write_manifest
from local_pdf_translator.pdf_splitter import split_pdf_pages

app = typer.Typer()


@app.command()
def main(
    input: Path = typer.Option(..., exists=True, dir_okay=False),
    output_dir: Path = typer.Option(Path("work/page_chunks")),
    pages_per_chunk: int = typer.Option(2, min=1),
    manifest: Path = typer.Option(Path("artifacts/translation_chunks.jsonl")),
    backend: str = "manual",
    model: str = "qwen35-2b-fp8kv",
) -> None:
    chunks = split_pdf_pages(input, output_dir, pages_per_chunk)
    write_manifest(build_manifest(chunks, backend, model), manifest)
    typer.echo(f"Created {len(chunks)} chunks")


if __name__ == "__main__":
    app()
