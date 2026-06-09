from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import typer

from local_pdf_translator.config import DEFAULT_PROFILE, get_server_profile
from local_pdf_translator.context_translator import (
    ContextWindowTask,
    build_context_window_tasks,
    extract_page_texts,
    translate_context_window,
)

app = typer.Typer()


def _system_prompt() -> str:
    return """당신은 기술서와 PDF를 한국어로 옮기는 전문 번역가입니다.

TARGET_PAGES의 원문을 빠짐없이 자연스러운 한국어로 완역하십시오.
요약, 생략, 압축, 재배열, 설명 추가를 하지 마십시오.
CONTEXT_REFERENCE는 용어와 문맥 일관성을 위한 참고자료로만 사용하고 출력하지 마십시오.
제목, 목록, 인용, 그림/표 참조, 숫자, 수식, 페이지 마커를 보존하십시오.
소스 코드, 셸 명령, Python import, JSON, YAML, XML, markdown fence, URL, 이메일, 파일 경로, 패키지명, 변수명, 함수명, 클래스명, placeholder, inline code는 번역하지 말고 정확히 복사하십시오.
코드 중심 문단이나 URL만 있는 문단은 원문 그대로 반환하십시오.
원문에 없는 중국어 문자를 쓰지 마십시오.
일반 영어 단어와 문장은 한국어로 옮기고, 고유명사와 제품명, 코드 식별자만 영어로 유지하십시오.
문체는 정중하고 명확한 한국어 기술 문체를 사용하십시오.
출력은 번역된 TARGET_PAGES만 markdown 호환 일반 텍스트로 반환하십시오."""


def _missing_page_markers(text: str, task: ContextWindowTask) -> list[int]:
    return [
        page_number
        for page_number in range(task.target_page_start, task.target_page_end + 1)
        if f"<!-- page:{page_number} -->" not in text
    ]


def _unexpected_page_markers(text: str, task: ContextWindowTask) -> list[int]:
    markers = {int(match) for match in re.findall(r"<!-- page:(\d+) -->", text)}
    return sorted(
        marker
        for marker in markers
        if marker < task.target_page_start or marker > task.target_page_end
    )


def _duplicate_page_markers(text: str, task: ContextWindowTask) -> list[int]:
    duplicates: list[int] = []
    for page_number in range(task.target_page_start, task.target_page_end + 1):
        if text.count(f"<!-- page:{page_number} -->") > 1:
            duplicates.append(page_number)
    return duplicates


@app.command()
def main(
    input: Path = typer.Option(..., exists=True, dir_okay=False),
    output_dir: Path = Path("artifacts_context_window_translation"),
    base_url: str = "http://localhost:8000/v1",
    model: str = "qwen35-2b-fp8kv",
    server_profile: str = typer.Option(DEFAULT_PROFILE, "--server-profile"),
    context_token_budget: int | None = typer.Option(None, min=1024),
    target_pages: int = typer.Option(2, min=1),
    max_output_tokens: int = typer.Option(4096, min=512),
    workers: int | None = typer.Option(None, min=1),
    timeout: float = typer.Option(1200.0, min=30.0),
    limit_tasks: int | None = typer.Option(None, min=1),
) -> None:
    profile = get_server_profile(server_profile)
    selected_workers = workers or profile.workers
    budget = context_token_budget or max(4096, profile.max_model_len - max_output_tokens - 4096)
    output_dir.mkdir(parents=True, exist_ok=True)
    window_dir = output_dir / "windows"
    window_dir.mkdir(parents=True, exist_ok=True)

    pages = extract_page_texts(input)
    tasks = build_context_window_tasks(
        pages,
        context_token_budget=budget,
        target_pages=target_pages,
    )
    if limit_tasks is not None:
        tasks = tasks[:limit_tasks]

    manifest = {
        "started_at_utc": datetime.now(UTC).isoformat(),
        "input": str(input),
        "server_profile": profile.name,
        "model": model,
        "base_url": base_url,
        "context_token_budget": budget,
        "target_pages": target_pages,
        "max_output_tokens": max_output_tokens,
        "workers": selected_workers,
        "tasks": [
            {
                "task_id": task.task_id,
                "context_chunk_id": task.context_chunk_id,
                "context_page_start": task.context_page_start,
                "context_page_end": task.context_page_end,
                "target_page_start": task.target_page_start,
                "target_page_end": task.target_page_end,
                "context_token_estimate": task.context_token_estimate,
                "target_token_estimate": task.target_token_estimate,
            }
            for task in tasks
        ],
    }
    (output_dir / "context_window_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    def run_one(task_index: int) -> tuple[int, str, float, list[int]]:
        task = tasks[task_index]
        path = window_dir / (
            f"{task.task_id}_p{task.target_page_start:03d}-p{task.target_page_end:03d}.ko.md"
        )
        if path.exists() and path.stat().st_size > 0:
            text = path.read_text(encoding="utf-8")
            return (
                task_index,
                text,
                0.0,
                _missing_page_markers(text, task),
                _unexpected_page_markers(text, task),
                _duplicate_page_markers(text, task),
            )

        started = time.perf_counter()
        translated = translate_context_window(
            base_url=base_url,
            model=model,
            system_prompt=_system_prompt(),
            task=task,
            max_tokens=max_output_tokens,
            timeout=timeout,
        )
        elapsed = time.perf_counter() - started
        header = (
            f"# {task.task_id} "
            f"(target pages {task.target_page_start}-{task.target_page_end}, "
            f"context pages {task.context_page_start}-{task.context_page_end})\n\n"
        )
        text = header + translated.strip() + "\n"
        path.write_text(text, encoding="utf-8")
        return (
            task_index,
            text,
            elapsed,
            _missing_page_markers(text, task),
            _unexpected_page_markers(text, task),
            _duplicate_page_markers(text, task),
        )

    results: dict[int, str] = {}
    timings: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=selected_workers) as executor:
        future_map = {executor.submit(run_one, index): index for index in range(len(tasks))}
        for future in as_completed(future_map):
            index, text, elapsed, missing_pages, unexpected_pages, duplicate_pages = future.result()
            task = tasks[index]
            results[index] = text
            timings.append(
                {
                    "task_id": task.task_id,
                    "context_chunk_id": task.context_chunk_id,
                    "context_page_start": task.context_page_start,
                    "context_page_end": task.context_page_end,
                    "target_page_start": task.target_page_start,
                    "target_page_end": task.target_page_end,
                    "context_token_estimate": task.context_token_estimate,
                    "target_token_estimate": task.target_token_estimate,
                    "seconds": elapsed,
                    "missing_page_markers": missing_pages,
                    "unexpected_page_markers": unexpected_pages,
                    "duplicate_page_markers": duplicate_pages,
                }
            )
            marker_note = f" missing_markers={missing_pages}" if missing_pages else ""
            if unexpected_pages:
                marker_note += f" unexpected_markers={unexpected_pages}"
            if duplicate_pages:
                marker_note += f" duplicate_markers={duplicate_pages}"
            typer.echo(
                f"done {task.task_id} target pages {task.target_page_start}-{task.target_page_end} "
                f"context pages {task.context_page_start}-{task.context_page_end} "
                f"in {elapsed:.1f}s{marker_note}"
            )

    combined = "\n\n".join(results[index].strip() for index in sorted(results))
    (output_dir / "translated_ko.md").write_text(combined + "\n", encoding="utf-8")
    (output_dir / "timings.json").write_text(
        json.dumps(timings, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    app()
