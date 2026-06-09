# Local PDF Translator

Local PDF translation pipeline for an RTX 4050 Laptop GPU 6GB target:

1. Serve `Qwen/Qwen3.5-2B` through vLLM as an OpenAI-compatible local endpoint.
2. Send PDF translation/typesetting work to BabelDOC first.
3. Use the context-window translator when the goal is to spend the 131k
   context on coherent Markdown translation instead of preserving PDF layout.
4. Fall back to PDFMathTranslate (`pdf2zh`) when requested or when auto mode retries.
5. Keep chunk manifests and output hashes for reproducibility.

This project intentionally does not use external translation APIs. It also does
not implement a translation cache database; reruns are tracked by manifest and
hash reports only.

## Install

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e ".[test]"
pip install -e ".[server]"  # optional, for local vLLM serving
```

BabelDOC is expected to be installed separately:

```bash
uv tool install --python 3.12 BabelDOC
babeldoc --help
```

PDFMathTranslate fallback:

```bash
pip install pdf2zh
pdf2zh --help
```

WSL2 Ubuntu is recommended over Windows native execution.

## Start vLLM

```bash
python scripts/start_vllm_fp8_server.py --server-profile long_context
```

The default operating profile is `long_context`: `max_model_len=131072`, GPU
memory utilization `0.92`, one worker, FP8 weights, and FP8 KV cache. Qwen3.5
hybrid models do not calculate KV scales by default; `--calculate-kv-scales`
prints a warning and is ignored unless `--force-calculate-kv-scales` is also
set. If serving fails, the helper retries with lower context lengths, then
retries without the version-sensitive
`--language-model-only` flag.

Profiles:

| Profile | max_model_len | GPU memory | Workers | KV cache | KV scales |
| --- | ---: | ---: | ---: | --- | --- |
| `translation_default` | 65536 | 0.90 | 2 | fp8 | false |
| `long_context` | 131072 | 0.92 | 1 | fp8 | false |
| `max_context_test` | 262144 | 0.95 | 1 | fp8 | false |

## Dry Run

```bash
python scripts/run_pipeline.py \
  --input tests/fixtures/sample.pdf \
  --output-dir artifacts \
  --no-start-server \
  --dry-run
```

## Translate With Existing Server

```bash
python scripts/translate_pdf_with_existing_server.py \
  --input data/input.pdf \
  --output-dir artifacts \
  --base-url http://localhost:8000/v1 \
  --model qwen35-2b-fp8kv \
  --source-lang en \
  --target-lang ko \
  --chunk-pages 2 \
  --workers 2 \
  --backend babeldoc
```

Outputs are written under `artifacts/`, with run details in
`reports/RUN_REPORT.md`.

## Translate With 131k Context

BabelDOC translates and validates small layout fragments, so it cannot spend a
131k prompt on one coherent chapter-level translation. For long-context
translation, use the context-window path:

```bash
python scripts/translate_pdf_context_windows.py \
  --input Agentic_Design_Patterns.pdf \
  --output-dir artifacts_agentic_context_windows_131k \
  --server-profile long_context \
  --target-pages 2 \
  --workers 2
```

Each request sends a large reference context, then translates only the target
pages. A stop sequence prevents output from leaking into the next page. Outputs
are Markdown files under `windows/` plus a combined `translated_ko.md`.

For `Qwen/Qwen3.5-2B`, `--target-pages 6` is not recommended: local probes
showed missing page markers and summary-like output. `--target-pages 2` is
slower but passed marker validation in the probe.
