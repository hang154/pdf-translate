# PDF Translation Pipeline

This repo wraps an existing layout-preserving PDF translation engine instead of
building a typesetting engine from scratch.

Default path:

1. Start local vLLM serving for `Qwen/Qwen3.5-2B`.
2. Use BabelDOC against `http://localhost:8000/v1`.
3. Use `translate_pdf_context_windows.py` when the goal is 131k coherent
   Markdown translation rather than PDF layout preservation.
4. Use PDFMathTranslate (`pdf2zh`) only as fallback or explicit backend.
5. Save chunk manifest and SHA-256 validation artifacts.

The implementation intentionally omits `translation_cache.sqlite`. The current
tracking artifacts are:

- `artifacts/translation_chunks.jsonl`
- `artifacts/sha256_report.json`
- `reports/RUN_REPORT.md`

6GB RTX 4050 profiles:

- `translation_default`: `max_model_len=65536`, GPU memory `0.90`, workers `2`, KV cache `fp8`, KV scales `false`
- `long_context`: `max_model_len=131072`, GPU memory `0.92`, workers `1`, KV cache `fp8`, KV scales `false`
- `max_context_test`: `max_model_len=262144`, GPU memory `0.95`, workers `1`, KV cache `fp8`, KV scales `false`
- default profile: `long_context`
- Qwen3.5 requires `--force-calculate-kv-scales` to pass `--calculate-kv-scales`

Run a dry-run:

```bash
python scripts/run_pipeline.py \
  --input tests/fixtures/sample.pdf \
  --output-dir artifacts \
  --no-start-server \
  --dry-run
```

Run against an existing local vLLM server:

```bash
python scripts/translate_pdf_with_existing_server.py \
  --input data/input.pdf \
  --output-dir artifacts \
  --base-url http://localhost:8000/v1 \
  --model qwen35-2b-fp8kv \
  --backend babeldoc
```

Run long-context Markdown translation:

```bash
python scripts/translate_pdf_context_windows.py \
  --input Agentic_Design_Patterns.pdf \
  --output-dir artifacts_agentic_context_windows_131k \
  --server-profile long_context \
  --target-pages 2 \
  --workers 2
```

This path sends a large reference context per request and translates only a
small target page window. It records context page range, target page range,
token estimates, elapsed seconds, and missing page markers in `timings.json`.
