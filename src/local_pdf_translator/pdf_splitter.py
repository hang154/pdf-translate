from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import fitz


@dataclass(frozen=True)
class PdfChunk:
    chunk_id: str
    source_pdf: Path
    page_start: int
    page_end: int


def page_count(pdf: Path) -> int:
    with fitz.open(pdf) as doc:
        return doc.page_count


def split_pdf_pages(input_pdf: Path, output_dir: Path, pages_per_chunk: int) -> list[PdfChunk]:
    if pages_per_chunk < 1:
        raise ValueError("pages_per_chunk must be >= 1")
    output_dir.mkdir(parents=True, exist_ok=True)
    chunks: list[PdfChunk] = []
    with fitz.open(input_pdf) as src:
        total_pages = src.page_count
        for index, start in enumerate(range(0, total_pages, pages_per_chunk), start=1):
            end = min(start + pages_per_chunk, total_pages)
            chunk_id = f"chunk_{index:04d}"
            path = output_dir / f"{chunk_id}_p{start + 1:03d}-p{end:03d}.pdf"
            with fitz.open() as dst:
                dst.insert_pdf(src, from_page=start, to_page=end - 1)
                dst.save(path)
            chunks.append(PdfChunk(chunk_id, path, start + 1, end))
    return chunks


def merge_pdf_chunks(chunk_paths: list[Path], output_pdf: Path) -> None:
    if not chunk_paths:
        raise ValueError("No chunk PDFs to merge")
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    with fitz.open() as merged:
        for chunk_path in chunk_paths:
            if not chunk_path.exists():
                raise FileNotFoundError(chunk_path)
            with fitz.open(chunk_path) as chunk:
                merged.insert_pdf(chunk)
        merged.save(output_pdf)

