from __future__ import annotations

import json
from pathlib import Path

from .chunk_manifest import read_manifest
from .hashing import sha256_file
from .pdf_splitter import page_count


def verify_outputs(input_pdf: Path, output_pdf: Path, manifest_path: Path, report_path: Path) -> dict:
    records = read_manifest(manifest_path)
    result = {
        "input_pdf": {"path": str(input_pdf), "sha256": sha256_file(input_pdf)},
        "output_pdf": {"path": str(output_pdf), "exists": output_pdf.exists()},
        "manifest": str(manifest_path),
        "all_chunks_done": all(record.status == "done" for record in records),
        "failed_chunks": [record.chunk_id for record in records if record.status == "failed"],
    }
    if output_pdf.exists():
        result["output_pdf"]["sha256"] = sha256_file(output_pdf)
        result["page_count_matches"] = page_count(input_pdf) == page_count(output_pdf)
        result["output_pdf"]["bytes"] = output_pdf.stat().st_size
    else:
        result["page_count_matches"] = False
        result["output_pdf"]["bytes"] = 0
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result

