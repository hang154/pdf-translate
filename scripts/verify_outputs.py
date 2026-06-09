from __future__ import annotations

from pathlib import Path

import typer

from local_pdf_translator.validators import verify_outputs

app = typer.Typer()


@app.command()
def main(
    input: Path = typer.Option(..., exists=True, dir_okay=False),
    output: Path = typer.Option(..., dir_okay=False),
    manifest: Path = typer.Option(..., exists=True, dir_okay=False),
    report: Path = typer.Option(Path("artifacts/sha256_report.json")),
) -> None:
    result = verify_outputs(input, output, manifest, report)
    typer.echo(f"Validation result: {result['page_count_matches'] and result['all_chunks_done']}")


if __name__ == "__main__":
    app()

