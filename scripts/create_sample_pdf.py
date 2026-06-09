from __future__ import annotations

from pathlib import Path

import fitz
import typer

app = typer.Typer()


@app.command()
def main(output: Path = typer.Option(Path("tests/fixtures/sample.pdf"))) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with fitz.open() as doc:
        for page_no in range(1, 4):
            page = doc.new_page()
            text = (
                f"Section {page_no}. Sample Technical Page\n"
                "Equation: E = mc^2, alpha + beta = gamma.\n"
                f"Figure {page_no}: A schematic placeholder.\n"
                f"Table {page_no}: Accuracy and latency measurements.\n"
                "The method preserves citations such as [12] and units such as 10 ms."
            )
            page.insert_text((72, 72), text, fontsize=12)
        doc.save(output)
    typer.echo(output)


if __name__ == "__main__":
    app()
