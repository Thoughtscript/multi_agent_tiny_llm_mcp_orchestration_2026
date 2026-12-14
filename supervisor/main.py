"""A LangGraph supervisor coordinating two remote agents."""

import asyncio
import contextlib
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Literal, TypedDict

import aiohttp
from aiohttp import web
from langgraph.graph import END, START, StateGraph

PROMPTS = (
    {"id": "order-and-returns", "text": "What is the status of my order and what is the return policy?"},
    {"id": "order-status", "text": "Where is order ORD-1002?"},
    {"id": "delivery", "text": "When will order ORD-1001 arrive?"},
    {"id": "returns", "text": "What is your return policy?"},
)
INDEX_HTML = Path(__file__).with_name("index.html")
GRAPH = web.AppKey("graph", Any)
DEFAULT_ORDER_ID = web.AppKey("default_order_id", str)


class Order(TypedDict):
    order_id: str
    item: str
    status: str
    delivery: str


class State(TypedDict, total=False):
    order_id: str
    prompt: str
    order: Order
    policy: str
    order_answer: str
    policy_answer: str
    agents: list[str]
    next_agent: Literal["order", "policy", "done"]

async def call_agent(url: str, task: dict) -> dict:
    timeout = aiohttp.ClientTimeout(total=240)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with asyncio.timeout(240), session.ws_connect(url) as ws:
            await ws.send_json(task)
            async for message in ws:
                if message.type != aiohttp.WSMsgType.TEXT:
                    raise RuntimeError(f"Unexpected WebSocket message: {message.type}")
                event = message.json()
                if event.get("type") == "progress":
                    print(f"  [stream] {event['message']}", flush=True)
                elif event.get("type") == "error":
                    raise RuntimeError(f"Agent failed: {event['message']}")
                elif event.get("type") == "result":
                    data = event.get("data")
                    if not isinstance(data, dict):
                        raise RuntimeError("Agent returned an invalid result")
                    return data
                else:
                    raise RuntimeError(f"Unknown agent event: {event}")
    raise RuntimeError("Agent disconnected without a result")


async def summarize_support(mcp_url: str | None, order: dict, policy: str) -> str | None:
    if not mcp_url:
        return None
    timeout = aiohttp.ClientTimeout(total=180)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(mcp_url, json={
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "summarize_support",
                "arguments": {"order": order, "policy": policy},
            },
        }) as response:
            response.raise_for_status()
            rpc = await response.json()
    if "error" in rpc:
        raise RuntimeError(rpc["error"]["message"])
    return rpc["result"]["structuredContent"].get("text")


def build_graph(order_url: str, policy_url: str, llm_url: str | None = None):
    async def supervise(state: State) -> State:
        agents = state.get("agents")
        if agents is None and "prompt" in state:
            if not llm_url:
                raise ValueError("An LLM URL is required for prompt routing")
            prompt = state["prompt"]
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("prompt must be a non-empty string")
            instruction = (
                'Choose the support agents needed. Only choose order for order status '
                'or delivery. Only choose policy for return rules. Return JSON with an '
                'agents array. Examples: Where is my order? -> {"agents":["order"]}; '
                'What is your return policy? -> {"agents":["policy"]}; '
                'Where is my order and what is your return policy? -> '
                '{"agents":["order","policy"]}.\n'
                f"Customer request: {json.dumps(prompt)}"
            )
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as session:
                async with session.post(
                    llm_url.rstrip("/") + "/generate",
                    json={"prompt": instruction, "max_new_tokens": 128},
                ) as response:
                    response.raise_for_status()
                    output = await response.json()
            text = output.get("text")
            if not isinstance(text, str) or not text.strip():
                raise RuntimeError("LLM returned an empty routing response")
            try:
                route = json.loads(text)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"LLM returned invalid routing JSON: {text}") from exc
            agents = route.get("agents") if isinstance(route, dict) else None
            if (
                not isinstance(agents, list)
                or any(not isinstance(item, str) or item not in ("order", "policy") for item in agents)
                or len(set(agents)) != len(agents)
            ):
                raise RuntimeError(f"LLM returned an invalid routing plan: {route}")
            if not agents:
                raise RuntimeError("No support specialist can handle this request")
        elif agents is None:
            agents = ["order", "policy"]

        if "order" in agents and "order" not in state:
            next_agent = "order"
        elif "policy" in agents and "policy" not in state:
            next_agent = "policy"
        else:
            next_agent = "done"
        print(f"[supervisor] routing to {next_agent}", flush=True)
        return {"next_agent": next_agent, "agents": agents}

    async def get_order(state: State) -> State:
        task = {"order_id": state["order_id"]}
        if "prompt" in state:
            task["prompt"] = state["prompt"]
        result = await call_agent(order_url, task)
        order = result.get("order")
        if not isinstance(order, dict) or order.get("order_id") != state["order_id"] or any(
            not isinstance(order.get(field), str) or not order[field]
            for field in ("item", "status", "delivery")
        ):
            raise RuntimeError("Order agent returned an invalid order")
        if "prompt" in state:
            answer = result.get("answer")
            if not isinstance(answer, str) or not answer.strip():
                raise RuntimeError("Order agent returned an invalid answer")
            return {"order": order, "order_answer": answer}
        return {"order": order}

    async def get_policy(state: State) -> State:
        task = {"order_id": state["order_id"]}
        if "prompt" in state:
            task["prompt"] = state["prompt"]
        result = await call_agent(policy_url, task)
        if not isinstance(result.get("policy"), str) or not result["policy"]:
            raise RuntimeError("Policy agent did not return a policy string")
        if "prompt" in state:
            answer = result.get("answer")
            if not isinstance(answer, str) or not answer.strip():
                raise RuntimeError("Policy agent returned an invalid answer")
            return {"policy": result["policy"], "policy_answer": answer}
        return {"policy": result["policy"]}

    # Construct LangGraph StateGraph
    graph = StateGraph(State)
    graph.add_node("supervisor", supervise)
    graph.add_node("order", get_order)
    graph.add_node("policy", get_policy)
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor", lambda state: state["next_agent"],
        {"order": "order", "policy": "policy", "done": END},
    )
    graph.add_edge("order", "supervisor")
    graph.add_edge("policy", "supervisor")
    return graph.compile()


def resolve_order_id(prompt: str, default: str) -> str:
    order_ids = {match.upper() for match in re.findall(r"\bORD-\d+\b", prompt, flags=re.IGNORECASE)}
    if len(order_ids) > 1:
        raise ValueError("Only one order ID per request is supported")
    return order_ids.pop() if order_ids else default


async def answer_prompt(graph, prompt: str, default_order_id: str) -> dict:
    order_id = resolve_order_id(prompt, default_order_id)
    result = await graph.ainvoke({"order_id": order_id, "prompt": prompt})
    return {
        "order_id": order_id,
        "agents": result["agents"],
        "answers": [result[key] for key in ("order_answer", "policy_answer") if key in result],
    }


async def index(request: web.Request) -> web.FileResponse:
    return web.FileResponse(INDEX_HTML)


async def ui_health(request: web.Request) -> web.Response:
    return web.json_response({"status": "ok"})


async def list_prompts(request: web.Request) -> web.Response:
    return web.json_response({"prompts": PROMPTS})


async def run_prompt(request: web.Request) -> web.Response:
    try:
        payload = await request.json()
    except json.JSONDecodeError:
        raise web.HTTPBadRequest(text="Request body must be JSON")
    prompt_id = payload.get("prompt_id") if isinstance(payload, dict) else None
    prompt = next((item["text"] for item in PROMPTS if item["id"] == prompt_id), None)
    if prompt is None:
        raise web.HTTPBadRequest(text="Unknown prompt_id")
    try:
        result = await answer_prompt(request.app[GRAPH], prompt, request.app[DEFAULT_ORDER_ID])
    except Exception as exc:
        logging.exception("Prompt %s failed", prompt_id)
        return web.json_response({"prompt": prompt, "error": str(exc)}, status=502)
    return web.json_response({"prompt": prompt, **result})


async def run_examples(graph, prompts: list[str], default_order_id: str) -> None:
    for prompt in prompts:
        try:
            result = await answer_prompt(graph, prompt, default_order_id)
        except Exception:
            logging.exception("Example prompt failed: %s", prompt)
            continue
        print(f"\n[example] {prompt}\n" + "\n".join(result["answers"]), flush=True)
    print("\n[supervisor] examples complete; UI remains available", flush=True)


def create_ui_app(
    graph, default_order_id: str = "ORD-1001", example_prompts: list[str] | None = None
) -> web.Application:
    app = web.Application()
    app[GRAPH] = graph
    app[DEFAULT_ORDER_ID] = default_order_id

    async def examples_ctx(app: web.Application):
        task = asyncio.create_task(run_examples(graph, example_prompts, default_order_id))
        yield
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    if example_prompts:
        app.cleanup_ctx.append(examples_ctx)
    app.add_routes([
        web.get("/", index),
        web.get("/health", ui_health),
        web.get("/api/prompts", list_prompts),
        web.post("/api/run", run_prompt),
    ])
    return app


def default_order_id() -> str:
    order_id = os.getenv("ORDER_ID", "ORD-1001").strip()
    if not order_id:
        raise ValueError("ORDER_ID must not be empty")
    return order_id


def serve() -> None:
    graph = build_graph(
        os.getenv("ORDER_AGENT_URL", "http://localhost:8001/ws"),
        os.getenv("POLICY_AGENT_URL", "http://localhost:8002/ws"),
        os.getenv("LLM_URL", "http://localhost:8002"),
    )
    prompt = os.getenv("PROMPT", "").strip()
    examples = [prompt] if prompt else [item["text"] for item in PROMPTS]
    web.run_app(
        create_ui_app(graph, default_order_id(), examples),
        host="0.0.0.0",
        port=int(os.getenv("UI_PORT", "8080")),
    )


async def main() -> None:
    order_id = default_order_id()
    prompt = os.getenv("PROMPT", "").strip()
    if prompt:
        order_id = resolve_order_id(prompt, order_id)
    graph = build_graph(
        os.getenv("ORDER_AGENT_URL", "http://localhost:8001/ws"),
        os.getenv("POLICY_AGENT_URL", "http://localhost:8002/ws"),
        os.getenv("LLM_URL", "http://localhost:8002") if prompt else None,
    )
    initial: State = {"order_id": order_id}
    if prompt:
        initial["prompt"] = prompt
    result = await graph.ainvoke(initial)
    if prompt:
        for key in ("order_answer", "policy_answer"):
            if key in result:
                print(f"\n{result[key]}", flush=True)
        return
    order = result["order"]
    summary = await summarize_support(
        os.getenv("MCP_URL"),
        order,
        result["policy"],
    )
    print(
        f"\nOrder {order['order_id']}: {order['item']}\n"
        f"Status: {order['status']} ({order['delivery']})\n"
        f"Return policy: {result['policy']}",
        flush=True,
    )
    if summary:
        print(f"\nQwen summary:\n{summary}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["serve"]:
        logging.basicConfig(level=logging.INFO)
        serve()
    else:
        asyncio.run(main())
