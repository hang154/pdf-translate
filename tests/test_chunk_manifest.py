from pathlib import Path

import fitz

from local_pdf_translator.chunk_manifest import build_manifest, read_manifest, write_manifest
from local_pdf_translator.pdf_splitter import split_pdf_pages


def test_manifest_round_trip(tmp_path: Path) -> None:
    input_pdf = tmp_path / "input.pdf"
    with fitz.open() as doc:
        doc.new_page().insert_text((72, 72), "hello")
        doc.save(input_pdf)

    chunks = split_pdf_pages(input_pdf, tmp_path / "chunks", 1)
    records = build_manifest(chunks, "babeldoc", "qwen35-2b-fp8kv")
    manifest = tmp_path / "translation_chunks.jsonl"

    write_manifest(records, manifest)
    loaded = read_manifest(manifest)

    assert loaded[0].chunk_id == "chunk_0001"
    assert loaded[0].status == "planned"
    assert loaded[0].source_sha256
