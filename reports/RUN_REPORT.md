# Run Report

- Run started at UTC: 2026-06-08T13:59:11.887561+00:00
- Input PDF: /tmp/pytest-of-user-btc/pytest-38/test_dry_run_pipeline_smoke0/sample.pdf
- Output dir: /tmp/pytest-of-user-btc/pytest-38/test_dry_run_pipeline_smoke0/artifacts
- Backend: auto
- Model: qwen35-2b-fp8kv
- vLLM endpoint: http://localhost:8000/v1
- Selected server profile: long_context
- Max model len: 131072
- GPU memory utilization: 0.92
- KV cache dtype: fp8
- Calculate KV scales requested: False
- Calculate KV scales actual: False
- Chunk pages: 2
- Workers requested: profile default (1)
- Workers effective 6GB cap: 1
- Total pages: 3
- Manifest: /tmp/pytest-of-user-btc/pytest-38/test_dry_run_pipeline_smoke0/artifacts/translation_chunks.jsonl
- Healthcheck: skipped
- BabelDOC command: babeldoc --files /tmp/pytest-of-user-btc/pytest-38/test_dry_run_pipeline_smoke0/sample.pdf --lang-in en --lang-out ko --openai --openai-model qwen35-2b-fp8kv --openai-base-url http://localhost:8000/v1 --openai-api-key EMPTY --max-pages-per-part 2 --qps 1 --pool-max-workers 1 --watermark-output-mode no_watermark --custom-system-prompt 'You are a professional academic and technical document translation engine.

Translate the given English PDF text into Korean.

Rules:
1. Preserve all meaning. Do not summarize.
2. Preserve equations, variables, numbers, units, citations, figure numbers, table numbers, section numbers, and references.
3. Preserve placeholders exactly as given.
4. Use formal Korean academic/technical style.
5. For uncertain technical terms, write Korean translation followed by the original English term in parentheses.
6. Do not add explanations, comments, markdown fences, or extra notes.
7. Output only the translated Korean text.
8. Do not enter long reasoning mode. Produce the final translation directly.
9. Preserve line breaks when the input is clearly line-oriented.
10. Translate labels consistently: Section = 절, Equation = 식, Figure = 그림, Table = 표.
11. Do not translate source code, pseudocode, shell commands, Python imports, JSON, YAML, XML, markdown fences, URLs, email addresses, file paths, package names, variable names, function names, class names, placeholders, or inline code. Copy them exactly.
12. For code-heavy or URL-only paragraphs, return the original text unchanged.
13. Preserve escaped characters, quotes, braces, brackets, indentation, and placeholder markers exactly.
' --working-dir work/babeldoc --output /tmp/pytest-of-user-btc/pytest-38/test_dry_run_pipeline_smoke0/artifacts --skip-scanned-detection --no-auto-extract-glossary --primary-font-family sans-serif
- PDFMathTranslate command: pdf2zh /tmp/pytest-of-user-btc/pytest-38/test_dry_run_pipeline_smoke0/sample.pdf -li en -lo ko -s openai --prompt prompts/system_translate_ko.txt -o /tmp/pytest-of-user-btc/pytest-38/test_dry_run_pipeline_smoke0/artifacts/pdfmathtranslate_output -t 1 --config configs/pdf2zh_openai_local.json
- Dry run: True
