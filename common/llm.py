"""Client for the Transformers chat-completions API."""

import os

import aiohttp


async def generate_text(url: str, prompt: str, max_tokens: int) -> str:
    model = os.getenv("HF_MODEL_ID", "Qwen/Qwen3.5-0.8B")
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as session:
        async with session.post(
            url.rstrip("/") + "/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0,
            },
        ) as response:
            response.raise_for_status()
            result = await response.json()
    try:
        text = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("LLM returned an invalid chat completion") from exc
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("LLM returned an empty chat completion")
    return text.strip()
