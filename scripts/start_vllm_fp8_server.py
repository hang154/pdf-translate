from __future__ import annotations

import shlex
import re
import subprocess
import time
from pathlib import Path

import typer

from local_pdf_translator.config import DEFAULT_PROFILE, get_server_profile
from local_pdf_translator.openai_client import healthcheck
from local_pdf_translator.vllm_server import (
    build_vllm_command,
    resolve_calculate_kv_scales,
    start_vllm_process,
)

app = typer.Typer()


def _append_log(log_path: Path, lines: list[str]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log_file:
        for line in lines:
            log_file.write(line.rstrip() + "\n")


def _gpu_vram() -> tuple[str, str]:
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            text=True,
            capture_output=True,
        )
    except Exception:
        return "unknown", "unknown"
    first_line = completed.stdout.strip().splitlines()[0]
    used, free = [part.strip() for part in first_line.split(",", 1)]
    return used, free


def _last_vllm_cache_summary(log_path: Path, start_offset: int) -> tuple[str, str]:
    if not log_path.exists():
        return "unknown", "unknown"
    data = log_path.read_bytes()[start_offset:].decode("utf-8", errors="ignore")
    cache_matches = re.findall(r"GPU KV cache size:\s*([0-9,]+ tokens)", data)
    concurrency_matches = re.findall(r"Maximum concurrency for\s*([^:]+):\s*([0-9.]+x)", data)
    cache_size = cache_matches[-1] if cache_matches else "unknown"
    concurrency = (
        f"{concurrency_matches[-1][0].strip()} -> {concurrency_matches[-1][1]}"
        if concurrency_matches
        else "unknown"
    )
    return cache_size, concurrency


def _fallback_lengths(selected: int) -> list[int]:
    candidates = [selected]
    for fallback in (131072, 65536, 8192, 4096):
        if fallback < selected:
            candidates.append(fallback)
    deduped: list[int] = []
    for candidate in candidates:
        if candidate not in deduped:
            deduped.append(candidate)
    return deduped


@app.command()
def main(
    model_id: str = "Qwen/Qwen3.5-2B",
    served_model_name: str = "qwen35-2b-fp8kv",
    host: str = "127.0.0.1",
    port: int = 8000,
    server_profile: str = typer.Option(DEFAULT_PROFILE, "--server-profile"),
    max_model_len: int | None = typer.Option(None, min=512),
    gpu_memory_utilization: float | None = typer.Option(None, min=0.1, max=0.95),
    kv_cache_dtype: str | None = None,
    calculate_kv_scales: bool = typer.Option(
        False,
        "--calculate-kv-scales/--no-calculate-kv-scales",
    ),
    force_calculate_kv_scales: bool = typer.Option(False, "--force-calculate-kv-scales"),
    enforce_eager: bool = typer.Option(True, "--enforce-eager/--no-enforce-eager"),
    log_path: Path = Path("logs/vllm_server.log"),
) -> None:
    try:
        profile = get_server_profile(server_profile)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc

    selected_max_model_len = max_model_len or profile.max_model_len
    selected_gpu_memory_utilization = gpu_memory_utilization or profile.gpu_memory_utilization
    selected_kv_cache_dtype = kv_cache_dtype or profile.kv_cache_dtype
    requested_calculate_kv_scales = calculate_kv_scales or force_calculate_kv_scales
    actual_calculate_kv_scales, scale_warning = resolve_calculate_kv_scales(
        model_id=model_id,
        requested=requested_calculate_kv_scales,
        force=force_calculate_kv_scales,
    )
    if scale_warning:
        typer.echo(f"WARNING: {scale_warning}", err=True)

    attempts = [
        *[(model_len, "fp8", True) for model_len in _fallback_lengths(selected_max_model_len)],
        (4096, "fp8", False),
        (4096, None, False),
    ]
    for model_len, quantization, language_model_only in attempts:
        effective_calculate_kv_scales = (
            actual_calculate_kv_scales and bool(selected_kv_cache_dtype) and bool(quantization)
        )
        cmd = build_vllm_command(
            model_id=model_id,
            served_model_name=served_model_name,
            host=host,
            port=port,
            max_model_len=model_len,
            gpu_memory_utilization=selected_gpu_memory_utilization,
            quantization=quantization,
            kv_cache_dtype=selected_kv_cache_dtype if quantization else None,
            calculate_kv_scales=effective_calculate_kv_scales,
            language_model_only=language_model_only,
            enforce_eager=enforce_eager,
        )
        vram_before_used, vram_before_free = _gpu_vram()
        _append_log(
            log_path,
            [
                "STARTUP_PROFILE "
                f"selected_profile={profile.name} "
                f"profile_workers={profile.workers} "
                f"max_model_len={model_len} "
                f"gpu_memory_utilization={selected_gpu_memory_utilization} "
                f"kv_cache_dtype={selected_kv_cache_dtype if quantization else 'none'} "
                f"calculate_kv_scales_requested={requested_calculate_kv_scales} "
                f"calculate_kv_scales_actual={effective_calculate_kv_scales} "
                f"force_calculate_kv_scales={force_calculate_kv_scales} "
                f"enforce_eager={enforce_eager}",
                f"STARTUP_VRAM_BEFORE used_mib={vram_before_used} free_mib={vram_before_free}",
            ],
        )
        log_offset = log_path.stat().st_size if log_path.exists() else 0
        typer.echo(shlex.join(cmd))
        proc = start_vllm_process(cmd, log_path)
        base_url = f"http://{host}:{port}/v1"
        for _ in range(180):
            time.sleep(2)
            if proc.poll() is not None:
                break
            try:
                response = healthcheck(base_url, served_model_name, timeout=10)
                typer.echo(response)
                vram_after_used, vram_after_free = _gpu_vram()
                cache_size, concurrency = _last_vllm_cache_summary(log_path, log_offset)
                _append_log(
                    log_path,
                    [
                        "STARTUP_SUMMARY "
                        f"selected_profile={profile.name} "
                        f"kv_cache_dtype={selected_kv_cache_dtype if quantization else 'none'} "
                        f"calculate_kv_scales_actual={effective_calculate_kv_scales} "
                        f"startup_vram_used_mib={vram_after_used} "
                        f"startup_vram_free_mib={vram_after_free} "
                        f"gpu_kv_cache_size={cache_size} "
                        f"maximum_concurrency={concurrency}",
                    ],
                )
                typer.echo(f"vLLM serving ready at {base_url}")
                return
            except Exception:
                continue
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=15)
    raise typer.Exit(1)


if __name__ == "__main__":
    app()
