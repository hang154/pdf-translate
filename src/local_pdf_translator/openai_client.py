from __future__ import annotations

from openai import OpenAI


def healthcheck(base_url: str, model: str, timeout: float = 20.0) -> str:
    client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=timeout)
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Translate to Korean: Hello world."}],
        temperature=0.1,
        max_tokens=64,
    )
    return resp.choices[0].message.content or ""

