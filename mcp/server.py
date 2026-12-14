"""Small MCP-compatible HTTP JSON-RPC server for support tools."""

import os
from typing import Any

import aiohttp
from aiohttp import web

SUPPORT_API_URL = web.AppKey("support_api_url", str)
LLM_URL = web.AppKey("llm_url", str)

TOOLS = [
    {
        "name": "get_order",
        "description": "Retrieve support order details.",
        "inputSchema": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_return_policy",
        "description": "Retrieve the fictional support return policy.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "summarize_support",
        "description": "Summarize order and policy context with Qwen3.5.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "order": {"type": "object"},
                "policy": {"type": "string"},
            },
            "required": ["order", "policy"],
            "additionalProperties": False,
        },
    },
]


async def health(request: web.Request) -> web.Response:
    return web.json_response({"status": "ok"})


async def call_support(request: web.Request, endpoint: str, params: dict[str, str] | None = None) -> dict[str, Any]:
    timeout = aiohttp.ClientTimeout(total=30)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(request.app[SUPPORT_API_URL].rstrip("/") + endpoint, params=params) as response:
            response.raise_for_status()
            return await response.json()


async def dispatch_tool(request: web.Request, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name == "get_order":
        order_id = arguments.get("order_id")
        if not isinstance(order_id, str) or not order_id.strip():
            raise ValueError("order_id must be a non-empty string")
        return await call_support(request, "/api/orders", {"order_id": order_id})
    if name == "get_return_policy":
        return await call_support(request, "/api/return-policy")
    if name == "summarize_support":
        prompt = (
            "Summarize this customer-support result in 2-3 sentences.\n"
            f"Order: {arguments['order']}\n"
            f"Policy: {arguments['policy']}"
        )
        timeout = aiohttp.ClientTimeout(total=180)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                request.app[LLM_URL].rstrip("/") + "/generate",
                json={"prompt": prompt, "max_new_tokens": 256},
            ) as response:
                response.raise_for_status()
                return await response.json()
    raise ValueError(f"Unknown tool: {name}")


async def rpc(request: web.Request) -> web.Response:
    try:
        payload = await request.json()
    except Exception as exc:
        return web.json_response({
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32700, "message": f"Parse error: {exc}"},
        }, status=400)

    request_id = payload.get("id")
    method = payload.get("method")
    params = payload.get("params") or {}
    try:
        if method == "initialize":
            result = {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "support-mcp", "version": "1.0.0"},
                "capabilities": {"tools": {}},
            }
        elif method == "tools/list":
            result = {"tools": TOOLS}
        elif method == "tools/call":
            name = params.get("name")
            arguments = params.get("arguments") or {}
            if not isinstance(name, str) or not isinstance(arguments, dict):
                raise ValueError("tools/call requires name and arguments")
            output = await dispatch_tool(request, name, arguments)
            result = {"content": [{"type": "text", "text": str(output)}], "structuredContent": output}
        else:
            return web.json_response({
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            })
        return web.json_response({"jsonrpc": "2.0", "id": request_id, "result": result})
    except Exception as exc:
        return web.json_response({
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": -32603, "message": str(exc)},
        })


def create_app(support_api_url: str | None = None, llm_url: str | None = None) -> web.Application:
    app = web.Application()
    app[SUPPORT_API_URL] = support_api_url or os.getenv("SUPPORT_API_URL", "http://localhost:8000")
    app[LLM_URL] = llm_url or os.getenv("LLM_URL", "http://localhost:8002")
    app.add_routes([
        web.get("/health", health),
        web.post("/mcp", rpc),
    ])
    return app


if __name__ == "__main__":
    web.run_app(create_app(), host="0.0.0.0", port=8003)
