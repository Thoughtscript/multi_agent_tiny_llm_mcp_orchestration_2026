"""Hugging Face Qwen3.5 text-generation service."""

import asyncio
import os
from typing import Any

from aiohttp import web
from huggingface_hub.constants import HF_HUB_CACHE
from transformers import AutoModelForImageTextToText, AutoTokenizer


MODEL_ID = web.AppKey("model_id", str)
TOKENIZER = web.AppKey("tokenizer", Any)
MODEL = web.AppKey("model", Any)
GENERATION_LOCK = web.AppKey("generation_lock", asyncio.Lock)


async def health(request: web.Request) -> web.Response:
    return web.json_response({
        "status": "ok",
        "model": request.app[MODEL_ID],
        "hub_cache": HF_HUB_CACHE,
        "cache_available": os.path.isdir(HF_HUB_CACHE),
    })


def load_model(model_id: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        device_map="auto" if os.getenv("HF_DEVICE", "cpu").lower() != "cpu" else None,
        dtype="auto",
    )
    model.eval()
    return tokenizer, model


async def generate(request: web.Request) -> web.Response:
    try:
        payload = await request.json()
    except Exception as exc:
        return web.json_response({"error": f"invalid JSON: {exc}"}, status=400)

    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return web.json_response({"error": "prompt must be a non-empty string"}, status=400)

    max_new_tokens = payload.get("max_new_tokens", 256)
    if not isinstance(max_new_tokens, int) or not 1 <= max_new_tokens <= 2048:
        return web.json_response({"error": "max_new_tokens must be between 1 and 2048"}, status=400)

    async with request.app[GENERATION_LOCK]:
        generated = await asyncio.to_thread(
            generate_text, request.app[TOKENIZER], request.app[MODEL], prompt, max_new_tokens
        )
    return web.json_response({"text": generated, "model": request.app[MODEL_ID]})


def generate_text(tokenizer, model, prompt: str, max_new_tokens: int) -> str:
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(text, return_tensors="pt")
    if os.getenv("HF_DEVICE", "cpu").lower() == "cpu":
        inputs = {name: value.cpu() for name, value in inputs.items()}
    else:
        inputs = {name: value.to(model.device) for name, value in inputs.items()}

    import torch

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    generated = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    return generated.strip()


def create_app(model_id: str | None = None) -> web.Application:
    model_id = model_id or os.getenv("HF_MODEL_ID", "Qwen/Qwen3.5-0.8B")
    tokenizer, model = load_model(model_id)
    app = web.Application()
    app[MODEL_ID] = model_id
    app[TOKENIZER] = tokenizer
    app[MODEL] = model
    app[GENERATION_LOCK] = asyncio.Lock()
    app.add_routes([
        web.get("/health", health),
        web.post("/generate", generate),
    ])
    return app


if __name__ == "__main__":
    web.run_app(create_app(), host="0.0.0.0", port=8002)
