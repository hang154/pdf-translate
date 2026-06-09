from __future__ import annotations

import json
import shlex
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import typer

from local_pdf_translator.babeldoc_runner import build_babeldoc_command, run_babeldoc
from local_pdf_translator.chunk_manifest import build_manifest, write_manifest
from local_pdf_translator.config import Backend, DEFAULT_PROFILE, get_server_profile, six_gb_safe_workers
from local_pdf_translator.openai_client import healthcheck
from local_pdf_translator.pdf_splitter import page_count, split_pdf_pages
from local_pdf_translator.pdfmathtranslate_runner import (
    build_pdf2zh_command,
    run_pdf2zh,
    write_pdf2zh_config,
)
from local_pdf_translator.validators import verify_outputs
from local_pdf_translator.vllm_server import resolve_calculate_kv_scales

app = typer.Typer()


def _write_run_report(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Run Report", ""]
    for key, value in data.items():
        lines.append(f"- {key}: {value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _find_pdf(output_dir: Path, preferred_name: str) -> Path | None:
    if (output_dir / preferred_name).exists():
        return output_dir / preferred_name
    pdfs = sorted(output_dir.rglob("*.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)
    return pdfs[0] if pdfs else None


def _find_named_pdf(output_dir: Path, suffix: str) -> Path | None:
    matches = sorted(output_dir.rglob(f"*{suffix}"), key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0] if matches else None


@app.command()
def main(
    input: Path = typer.Option(..., exists=True, dir_okay=False),
    output_dir: Path = Path("artifacts"),
    source_lang: str = "en",
    target_lang: str = "ko",
    chunk_pages: int = typer.Option(2, min=1),
    server_profile: str = typer.Option(DEFAULT_PROFILE, "--server-profile"),
    workers: int | None = typer.Option(None, min=1),
    max_model_len: int | None = typer.Option(None, min=512),
    backend: Backend = "auto",
    base_url: str = "http://localhost:8000/v1",
    model: str = "qwen35-2b-fp8kv",
    start_server: bool = True,
    ignore_cache: bool = False,
    ocr_workaround: bool = False,
    enhance_compatibility: bool = False,
    dry_run: bool = False,
    gpu_memory_utilization: float | None = typer.Option(None, min=0.1, max=0.95),
    kv_cache_dtype: str | None = None,
    calculate_kv_scales: bool = typer.Option(
        False,
        "--calculate-kv-scales/--no-calculate-kv-scales",
    ),
    force_calculate_kv_scales: bool = typer.Option(False, "--force-calculate-kv-scales"),
    split_short_lines: bool = False,
    glossary_file: Path | None = None,
) -> None:
    del ignore_cache
    try:
        profile = get_server_profile(server_profile)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    selected_workers = workers or profile.workers
    selected_max_model_len = max_model_len or profile.max_model_len
    selected_gpu_memory_utilization = gpu_memory_utilization or profile.gpu_memory_utilization
    selected_kv_cache_dtype = kv_cache_dtype or profile.kv_cache_dtype
    requested_calculate_kv_scales = calculate_kv_scales or force_calculate_kv_scales
    actual_calculate_kv_scales, scale_warning = resolve_calculate_kv_scales(
        model_id="Qwen/Qwen3.5-2B",
        requested=requested_calculate_kv_scales,
        force=force_calculate_kv_scales,
    )
    if scale_warning:
        typer.echo(f"WARNING: {scale_warning}", err=True)
    started_at = datetime.now(UTC).isoformat()
    effective_workers = six_gb_safe_workers(selected_workers)
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path("work")
    chunks = split_pdf_pages(input, work_dir / "page_chunks", chunk_pages)
    manifest_path = output_dir / "translation_chunks.jsonl"
    manifest_backend = "babeldoc" if backend == "auto" else backend
    manifest_records = build_manifest(chunks, manifest_backend, model)
    write_manifest(manifest_records, manifest_path)

    prompt_file = Path("prompts/system_translate_ko.txt")
    babel_work = work_dir / "babeldoc"
    pdf2zh_output = output_dir / "pdfmathtranslate_output"
    pdf2zh_config = Path("configs/pdf2zh_openai_local.json")
    write_pdf2zh_config(pdf2zh_config, base_url, model)

    babel_cmd = build_babeldoc_command(
        input_pdf=input,
        working_dir=babel_work,
        output_dir=output_dir,
        source_lang=source_lang,
        target_lang=target_lang,
        base_url=base_url,
        model=model,
        prompt_file=prompt_file,
        chunk_pages=chunk_pages,
        workers=effective_workers,
        enhance_compatibility=enhance_compatibility,
        ocr_workaround=ocr_workaround,
        split_short_lines=split_short_lines,
        glossary_file=glossary_file,
    )
    pdf2zh_cmd = build_pdf2zh_command(
        input_pdf=input,
        output_dir=pdf2zh_output,
        source_lang=source_lang,
        target_lang=target_lang,
        prompt_file=prompt_file,
        workers=effective_workers,
        config_path=pdf2zh_config,
    )

    health = "skipped"
    if not dry_run:
        if start_server:
            cmd = [
                "python",
                "scripts/start_vllm_fp8_server.py",
                "--max-model-len",
                str(selected_max_model_len),
                "--gpu-memory-utilization",
                str(selected_gpu_memory_utilization),
                "--server-profile",
                profile.name,
            ]
            if selected_kv_cache_dtype:
                cmd.extend(["--kv-cache-dtype", selected_kv_cache_dtype])
            if calculate_kv_scales:
                cmd.append("--calculate-kv-scales")
            if force_calculate_kv_scales:
                cmd.append("--force-calculate-kv-scales")
            subprocess.Popen(cmd)
        try:
            health = healthcheck(base_url, model)
        except Exception as exc:
            health = f"failed: {exc}"
            if not start_server:
                raise

    report_data = {
        "Run started at UTC": started_at,
        "Input PDF": input,
        "Output dir": output_dir,
        "Backend": backend,
        "Model": model,
        "vLLM endpoint": base_url,
        "Selected server profile": profile.name,
        "Max model len": selected_max_model_len,
        "GPU memory utilization": selected_gpu_memory_utilization,
        "KV cache dtype": selected_kv_cache_dtype,
        "Calculate KV scales requested": requested_calculate_kv_scales,
        "Calculate KV scales actual": actual_calculate_kv_scales,
        "Chunk pages": chunk_pages,
        "Workers requested": workers if workers is not None else f"profile default ({selected_workers})",
        "Workers effective 6GB cap": effective_workers,
        "Total pages": page_count(input),
        "Manifest": manifest_path,
        "Healthcheck": health,
        "BabelDOC command": shlex.join(babel_cmd),
        "PDFMathTranslate command": shlex.join(pdf2zh_cmd),
    }

    if dry_run:
        _write_run_report(Path("reports/RUN_REPORT.md"), report_data | {"Dry run": True})
        typer.echo(json.dumps(report_data, ensure_ascii=False, indent=2, default=str))
        return

    backend_order = ["babeldoc", "pdf2zh"] if backend == "auto" else [backend]
    completed: subprocess.CompletedProcess | None = None
    used_backend = ""
    for candidate in backend_order:
        try:
            if candidate == "babeldoc":
                completed = run_babeldoc(babel_cmd, Path("logs/babeldoc.log"))
            else:
                completed = run_pdf2zh(pdf2zh_cmd, Path("logs/pdfmathtranslate.log"))
            used_backend = candidate
            if completed.returncode == 0:
                break
        except FileNotFoundError as exc:
            report_data[f"{candidate} error"] = str(exc)
    if completed is None or completed.returncode != 0:
        _write_run_report(Path("reports/RUN_REPORT.md"), report_data | {"Validation result": "failed"})
        raise typer.Exit(1)

    output_pdf = _find_named_pdf(output_dir, ".ko.mono.pdf")
    dual_pdf = _find_named_pdf(output_dir, ".ko.dual.pdf")
    if output_pdf is None:
        output_pdf = _find_pdf(output_dir, "translated_ko.pdf")
    if output_pdf is None and used_backend == "babeldoc":
        output_pdf = _find_named_pdf(babel_work, ".ko.mono.pdf") or _find_pdf(babel_work, "translated_ko.pdf")
        dual_pdf = dual_pdf or _find_named_pdf(babel_work, ".ko.dual.pdf")
    if output_pdf is None:
        _write_run_report(Path("reports/RUN_REPORT.md"), report_data | {"Validation result": "missing output PDF"})
        raise typer.Exit(1)
    final_pdf = output_dir / "translated_ko.pdf"
    if output_pdf != final_pdf:
        final_pdf.write_bytes(output_pdf.read_bytes())
    if dual_pdf is not None:
        translated_dual = output_dir / "translated_dual.pdf"
        if dual_pdf != translated_dual:
            translated_dual.write_bytes(dual_pdf.read_bytes())
    for record in manifest_records:
        record.status = "done"
        record.translated_pdf = str(final_pdf)
        record.backend = used_backend
    write_manifest(manifest_records, manifest_path)
    result = verify_outputs(input, final_pdf, manifest_path, output_dir / "sha256_report.json")
    _write_run_report(Path("reports/RUN_REPORT.md"), report_data | {"Used backend": used_backend, "Validation result": result})


if __name__ == "__main__":
    app()
