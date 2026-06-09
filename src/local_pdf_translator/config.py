from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


Backend = Literal["auto", "babeldoc", "pdf2zh"]
ProfileName = Literal["translation_default", "long_context", "max_context_test"]


class ServerProfile(BaseModel):
    name: ProfileName
    max_model_len: int = Field(ge=512)
    gpu_memory_utilization: float = Field(ge=0.1, le=0.95)
    workers: int = Field(ge=1)
    kv_cache_dtype: str = "fp8"
    calculate_kv_scales: bool = False


SERVER_PROFILES: dict[str, ServerProfile] = {
    "translation_default": ServerProfile(
        name="translation_default",
        max_model_len=65536,
        gpu_memory_utilization=0.90,
        workers=2,
    ),
    "long_context": ServerProfile(
        name="long_context",
        max_model_len=131072,
        gpu_memory_utilization=0.92,
        workers=1,
    ),
    "max_context_test": ServerProfile(
        name="max_context_test",
        max_model_len=262144,
        gpu_memory_utilization=0.95,
        workers=1,
    ),
}

DEFAULT_PROFILE = "long_context"


def get_server_profile(name: str) -> ServerProfile:
    try:
        return SERVER_PROFILES[name]
    except KeyError as exc:
        valid = ", ".join(SERVER_PROFILES)
        raise ValueError(f"Unknown server profile '{name}'. Valid profiles: {valid}") from exc


class PipelineConfig(BaseModel):
    input_pdf: Path
    output_dir: Path = Path("artifacts")
    source_lang: str = "en"
    target_lang: str = "ko"
    chunk_pages: int = Field(default=2, ge=1)
    server_profile: ProfileName = DEFAULT_PROFILE
    workers: int = Field(default=1, ge=1)
    max_model_len: int = Field(default=131072, ge=512)
    backend: Backend = "auto"
    base_url: str = "http://localhost:8000/v1"
    model: str = "qwen35-2b-fp8kv"
    gpu_memory_utilization: float = Field(default=0.92, ge=0.1, le=0.95)
    kv_cache_dtype: str = "fp8"
    calculate_kv_scales: bool = False
    start_server: bool = True
    dry_run: bool = False
    ocr_workaround: bool = False
    enhance_compatibility: bool = False


def six_gb_safe_workers(workers: int) -> int:
    """Keep default concurrency conservative on 6GB GPUs."""
    return max(1, min(workers, 2))
