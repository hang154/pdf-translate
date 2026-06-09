from __future__ import annotations

import subprocess
import os
from pathlib import Path


def is_qwen35_model(model_id: str) -> bool:
    normalized = model_id.lower().replace("_", ".")
    return "qwen3.5" in normalized or "qwen3-5" in normalized


def resolve_calculate_kv_scales(
    *,
    model_id: str,
    requested: bool,
    force: bool,
) -> tuple[bool, str | None]:
    if not requested and not force:
        return False, None
    if is_qwen35_model(model_id) and not force:
        return (
            False,
            "Qwen3.5 hybrid models disable --calculate-kv-scales by default; "
            "use --force-calculate-kv-scales to override.",
        )
    return True, None


def build_vllm_command(
    *,
    model_id: str = "Qwen/Qwen3.5-2B",
    served_model_name: str = "qwen35-2b-fp8kv",
    host: str = "127.0.0.1",
    port: int = 8000,
    max_model_len: int = 131072,
    gpu_memory_utilization: float = 0.92,
    quantization: str | None = "fp8",
    kv_cache_dtype: str | None = "fp8",
    calculate_kv_scales: bool = False,
    language_model_only: bool = True,
    enforce_eager: bool = True,
) -> list[str]:
    cmd = [
        "vllm",
        "serve",
        model_id,
        "--host",
        host,
        "--port",
        str(port),
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        str(max_model_len),
        "--dtype",
        "auto",
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--served-model-name",
        served_model_name,
    ]
    if quantization:
        cmd.extend(["--quantization", quantization])
    if kv_cache_dtype:
        cmd.extend(["--kv-cache-dtype", kv_cache_dtype])
    if calculate_kv_scales:
        cmd.append("--calculate-kv-scales")
    if language_model_only:
        cmd.append("--language-model-only")
    cmd.append("--no-enable-flashinfer-autotune")
    if enforce_eager:
        cmd.append("--enforce-eager")
    return cmd


def start_vllm_process(command: list[str], log_path: Path) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("a", encoding="utf-8")
    env = os.environ.copy()
    env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return subprocess.Popen(
        command,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        start_new_session=True,
    )
