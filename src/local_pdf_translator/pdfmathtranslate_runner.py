from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path


def write_pdf2zh_config(path: Path, base_url: str, model: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "OPENAI_BASE_URL": base_url,
                "OPENAI_API_KEY": "EMPTY",
                "MODEL": model,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def build_pdf2zh_command(
    *,
    input_pdf: Path,
    output_dir: Path,
    source_lang: str,
    target_lang: str,
    prompt_file: Path,
    workers: int,
    config_path: Path,
) -> list[str]:
    return [
        "pdf2zh",
        str(input_pdf.resolve()),
        "-li",
        source_lang,
        "-lo",
        target_lang,
        "-s",
        "openai",
        "--prompt",
        str(prompt_file),
        "-o",
        str(output_dir),
        "-t",
        str(workers),
        "--config",
        str(config_path),
    ]


def run_pdf2zh(command: list[str], log_path: Path) -> subprocess.CompletedProcess:
    if shutil.which("pdf2zh") is None:
        raise FileNotFoundError("pdf2zh executable not found")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        return subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, text=True, check=False)
