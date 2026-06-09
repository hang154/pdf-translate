from pathlib import Path

import fitz

from local_pdf_translator.pdf_splitter import merge_pdf_chunks, page_count, split_pdf_pages


def make_pdf(path: Path, pages: int = 3) -> None:
    with fitz.open() as doc:
        for index in range(pages):
            page = doc.new_page()
            page.insert_text((72, 72), f"Page {index + 1}")
        doc.save(path)


def test_split_and_merge_preserves_page_count(tmp_path: Path) -> None:
    input_pdf = tmp_path / "input.pdf"
    make_pdf(input_pdf, pages=3)

    chunks = split_pdf_pages(input_pdf, tmp_path / "chunks", pages_per_chunk=2)

    assert [chunk.page_start for chunk in chunks] == [1, 3]
    assert [chunk.page_end for chunk in chunks] == [2, 3]
    assert all(chunk.source_pdf.exists() for chunk in chunks)

    output_pdf = tmp_path / "merged.pdf"
    merge_pdf_chunks([chunk.source_pdf for chunk in chunks], output_pdf)

    assert page_count(output_pdf) == page_count(input_pdf)

