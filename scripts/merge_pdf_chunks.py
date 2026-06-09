from __future__ import annotations

from pathlib import Path

import typer

from local_pdf_translator.chunk_manifest import read_manifest
from local_pdf_translator.pdf_splitter import merge_pdf_chunks

app = typer.Typer()


@app.command()
def main(
    manifest: Path = typer.Option(..., exists=True, dir_okay=False),
    output: Path = typer.Option(..., dir_okay=False),
) -> None:
    records = read_manifest(manifest)
    missing = [record.chunk_id for record in records if not record.translated_pdf]
    if missing:
        raise typer.BadParameter(f"Missing translated_pdf for chunks: {', '.join(missing)}")
    paths = [Path(record.translated_pdf or "") for record in records]
    merge_pdf_chunks(paths, output)
    typer.echo(f"Merged {len(paths)} chunks into {output}")


if __name__ == "__main__":
    app()

