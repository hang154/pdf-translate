from local_pdf_translator.config import get_server_profile
from local_pdf_translator.vllm_server import build_vllm_command, resolve_calculate_kv_scales


def test_long_context_profile_defaults() -> None:
    profile = get_server_profile("long_context")

    assert profile.max_model_len == 131072
    assert profile.gpu_memory_utilization == 0.92
    assert profile.workers == 1
    assert profile.kv_cache_dtype == "fp8"
    assert profile.calculate_kv_scales is False


def test_qwen35_calculate_kv_scales_requires_force() -> None:
    actual, warning = resolve_calculate_kv_scales(
        model_id="Qwen/Qwen3.5-2B",
        requested=True,
        force=False,
    )

    assert actual is False
    assert warning


def test_force_calculate_kv_scales_adds_flag() -> None:
    actual, warning = resolve_calculate_kv_scales(
        model_id="Qwen/Qwen3.5-2B",
        requested=True,
        force=True,
    )
    cmd = build_vllm_command(calculate_kv_scales=actual)

    assert warning is None
    assert "--calculate-kv-scales" in cmd
