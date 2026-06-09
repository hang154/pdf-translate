from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import fitz
from openai import OpenAI


@dataclass(frozen=True)
class PageText:
    page_number: int
    text: str


@dataclass(frozen=True)
class ContextChunk:
    chunk_id: str
    page_start: int
    page_end: int
    text: str
    token_estimate: int


@dataclass(frozen=True)
class ContextWindowTask:
    task_id: str
    context_chunk_id: str
    context_page_start: int
    context_page_end: int
    target_page_start: int
    target_page_end: int
    context_text: str
    target_text: str
    context_token_estimate: int
    target_token_estimate: int


def extract_page_texts(input_pdf: Path) -> list[PageText]:
    pages: list[PageText] = []
    with fitz.open(input_pdf) as doc:
        for index, page in enumerate(doc, start=1):
            text = page.get_text("text", sort=True).strip()
            if text:
                pages.append(PageText(index, text))
    return pages


def estimate_tokens(text: str) -> int:
    # Conservative enough for routing chunks without requiring tokenizer downloads.
    return max(1, len(text) // 3)


def format_page(page: PageText) -> str:
    return f"\n\n<!-- page:{page.page_number} -->\n\n{page.text.strip()}\n"


def build_context_chunks(
    pages: list[PageText],
    *,
    input_token_budget: int,
) -> list[ContextChunk]:
    if input_token_budget < 1024:
        raise ValueError("input_token_budget must be >= 1024")
    chunks: list[ContextChunk] = []
    current_pages: list[PageText] = []
    current_texts: list[str] = []
    current_tokens = 0

    def flush() -> None:
        nonlocal current_pages, current_texts, current_tokens
        if not current_pages:
            return
        index = len(chunks) + 1
        chunks.append(
            ContextChunk(
                chunk_id=f"context_chunk_{index:04d}",
                page_start=current_pages[0].page_number,
                page_end=current_pages[-1].page_number,
                text="".join(current_texts).strip(),
                token_estimate=current_tokens,
            )
        )
        current_pages = []
        current_texts = []
        current_tokens = 0

    for page in pages:
        page_text = format_page(page)
        page_tokens = estimate_tokens(page_text)
        if current_pages and current_tokens + page_tokens > input_token_budget:
            flush()
        current_pages.append(page)
        current_texts.append(page_text)
        current_tokens += page_tokens
    flush()
    return chunks


def _pages_in_range(pages: list[PageText], page_start: int, page_end: int) -> list[PageText]:
    return [page for page in pages if page_start <= page.page_number <= page_end]


def build_context_window_tasks(
    pages: list[PageText],
    *,
    context_token_budget: int,
    target_pages: int,
) -> list[ContextWindowTask]:
    if target_pages < 1:
        raise ValueError("target_pages must be >= 1")
    context_chunks = build_context_chunks(pages, input_token_budget=context_token_budget)
    tasks: list[ContextWindowTask] = []
    for context_chunk in context_chunks:
        chunk_pages = _pages_in_range(pages, context_chunk.page_start, context_chunk.page_end)
        for offset in range(0, len(chunk_pages), target_pages):
            target = chunk_pages[offset : offset + target_pages]
            if not target:
                continue
            target_text = "".join(format_page(page) for page in target).strip()
            index = len(tasks) + 1
            tasks.append(
                ContextWindowTask(
                    task_id=f"context_window_{index:04d}",
                    context_chunk_id=context_chunk.chunk_id,
                    context_page_start=context_chunk.page_start,
                    context_page_end=context_chunk.page_end,
                    target_page_start=target[0].page_number,
                    target_page_end=target[-1].page_number,
                    context_text=context_chunk.text,
                    target_text=target_text,
                    context_token_estimate=context_chunk.token_estimate,
                    target_token_estimate=estimate_tokens(target_text),
                )
            )
    return tasks


def translate_context_chunk(
    *,
    base_url: str,
    model: str,
    system_prompt: str,
    chunk: ContextChunk,
    max_tokens: int,
    timeout: float,
) -> str:
    client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=timeout)
    user_prompt = (
        f"Translate the following PDF chunk into natural Korean.\n"
        f"Chunk: {chunk.chunk_id}, pages {chunk.page_start}-{chunk.page_end}.\n"
        f"Keep page markers like <!-- page:N --> exactly.\n\n"
        f"{chunk.text}"
    )
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content or ""


def translate_context_window(
    *,
    base_url: str,
    model: str,
    system_prompt: str,
    task: ContextWindowTask,
    max_tokens: int,
    timeout: float,
) -> str:
    client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=timeout)
    stop_marker = f"<!-- page:{task.target_page_end + 1} -->"
    user_prompt = (
        f"TARGET_PAGES pages {task.target_page_start}-{task.target_page_end}:\n"
        f"{task.target_text}\n\n"
        "CONTEXT_REFERENCE는 용어, 인명, 장 제목, 앞뒤 흐름을 맞추기 위한 참고문맥입니다. "
        "출력에는 CONTEXT_REFERENCE를 번역하거나 요약해서 넣지 마십시오.\n\n"
        f"CONTEXT_REFERENCE pages {task.context_page_start}-{task.context_page_end} "
        f"({task.context_chunk_id}):\n"
        f"{task.context_text}\n\n"
        "TARGET_PAGES만 빠짐없이 자연스러운 한국어로 완역하십시오. "
        f"출력은 반드시 <!-- page:{task.target_page_start} --> 마커로 시작하십시오. "
        "각 <!-- page:N --> 마커는 정확히 유지하십시오. "
        "출력은 번역된 TARGET_PAGES만 포함하십시오."
    )
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
        max_tokens=max_tokens,
        stop=[stop_marker],
    )
    return response.choices[0].message.content or ""
