from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def build_babeldoc_command(
    *,
    input_pdf: Path,
    working_dir: Path,
    output_dir: Path,
    source_lang: str,
    target_lang: str,
    base_url: str,
    model: str,
    prompt_file: Path,
    chunk_pages: int,
    workers: int,
    enhance_compatibility: bool = False,
    ocr_workaround: bool = False,
    split_short_lines: bool = False,
    glossary_file: Path | None = None,
) -> list[str]:
    cmd = [
        "babeldoc",
        "--files",
        str(input_pdf.resolve()),
        "--lang-in",
        source_lang,
        "--lang-out",
        target_lang,
        "--openai",
        "--openai-model",
        model,
        "--openai-base-url",
        base_url,
        "--openai-api-key",
        "EMPTY",
        "--max-pages-per-part",
        str(chunk_pages),
        "--qps",
        str(workers),
        "--pool-max-workers",
        str(workers),
        "--watermark-output-mode",
        "no_watermark",
        "--custom-system-prompt",
        prompt_file.read_text(encoding="utf-8"),
        "--working-dir",
        str(working_dir),
        "--output",
        str(output_dir),
        "--skip-scanned-detection",
        "--no-auto-extract-glossary",
    ]
    if enhance_compatibility:
        cmd.append("--enhance-compatibility")
    if ocr_workaround:
        cmd.append("--ocr-workaround")
    if split_short_lines:
        cmd.append("--split-short-lines")
    if glossary_file is not None:
        cmd.extend(["--glossary-files", str(glossary_file)])
    cmd.extend(["--primary-font-family", "sans-serif"])
    return cmd


def run_babeldoc(command: list[str], log_path: Path) -> subprocess.CompletedProcess:
    if shutil.which("babeldoc") is None:
        raise FileNotFoundError("babeldoc executable not found")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        return subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, text=True, check=False)
