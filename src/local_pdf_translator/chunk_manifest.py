from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from .hashing import sha256_file
from .pdf_splitter import PdfChunk


class ChunkRecord(BaseModel):
    chunk_id: str
    source_pdf: str
    page_start: int
    page_end: int
    source_sha256: str
    translated_pdf: str | None = None
    status: Literal["planned", "done", "failed"] = "planned"
    backend: str
    model: str
    created_at_utc: str
    error_message: str | None = None


def build_manifest(chunks: list[PdfChunk], backend: str, model: str) -> list[ChunkRecord]:
    now = datetime.now(UTC).isoformat()
    return [
        ChunkRecord(
            chunk_id=chunk.chunk_id,
            source_pdf=str(chunk.source_pdf),
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            source_sha256=sha256_file(chunk.source_pdf),
            backend=backend,
            model=model,
            created_at_utc=now,
        )
        for chunk in chunks
    ]


def write_manifest(records: list[ChunkRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(record.model_dump_json() + "\n")


def read_manifest(path: Path) -> list[ChunkRecord]:
    with path.open("r", encoding="utf-8") as handle:
        return [ChunkRecord.model_validate(json.loads(line)) for line in handle if line.strip()]

