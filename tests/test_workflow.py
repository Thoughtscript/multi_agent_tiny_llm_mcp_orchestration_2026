import asyncio
import contextlib
import io
import json
import unittest

from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer

from agents import server as agent
from api import server as api
from common.llm import generate_text
from mcp import server as mcp
from supervisor import main as supervisor


class WorkflowTests(unittest.IsolatedAsyncioTestCase):
    async def start_server(self, app):
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        return server

    async def start_workflow(self):
        api_server = await self.start_server(api.create_app())
        api_url = str(api_server.make_url(""))
        order_agent = await self.start_server(agent.create_app("order", api_url))
        policy_agent = await self.start_server(agent.create_app("policy", api_url))
        graph = supervisor.build_graph(
            str(order_agent.make_url("/ws")),
            str(policy_agent.make_url("/ws")),
        )
        return api_server, graph

    async def test_graph_streams_progress_and_combines_results(self):
        _, graph = await self.start_workflow()
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            result = await graph.ainvoke({"order_id": "ORD-1002"})
        self.assertEqual(result["order"]["item"], "Coffee mug")
        self.assertEqual(result["order"]["status"], "Delivered")
        self.assertIn("30 days", result["policy"])
        self.assertIn("[stream] order agent requesting support API", log.getvalue())
        self.assertIn("[stream] policy agent requesting support API", log.getvalue())
        self.assertIn("routing to done", log.getvalue())

    async def test_missing_order_propagates_agent_error(self):
        _, graph = await self.start_workflow()
        with self.assertRaisesRegex(RuntimeError, "Agent failed:.*404"):
            await graph.ainvoke({"order_id": "ORD-9999"})

    async def test_api_contract_and_bad_input(self):
        api_server, _ = await self.start_workflow()
        async with ClientSession() as session:
            async with session.get(api_server.make_url("/api/orders"), params={"order_id": "ORD-1001"}) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual((await response.json())["status"], "Shipped")
            async with session.get(api_server.make_url("/api/orders")) as response:
                self.assertEqual(response.status, 400)
            async with session.get(api_server.make_url("/api/return-policy")) as response:
                self.assertIn("30 days", (await response.json())["return_policy"])

    async def test_disconnect_without_result_is_an_error(self):
        async def disconnect(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            await ws.close()
            return ws

        app = web.Application()
        app.router.add_get("/ws", disconnect)
        server = await self.start_server(app)
        with self.assertRaisesRegex(RuntimeError, "disconnected without a result"):
            await supervisor.call_agent(str(server.make_url("/ws")), {"order_id": "ORD-1001"})

    async def test_mcp_lists_and_calls_tools(self):
        api_server = await self.start_server(api.create_app())
        api_url = str(api_server.make_url(""))
        mcp_server = await self.start_server(mcp.create_app(api_url, "http://localhost:8002"))

        async with ClientSession() as session:
            async with session.post(mcp_server.make_url("/mcp"), json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/list",
                "params": {},
            }) as response:
                rpc = await response.json()
            names = [tool["name"] for tool in rpc["result"]["tools"]]
            self.assertEqual(names, ["get_order", "get_return_policy", "summarize_support"])

            async with session.post(mcp_server.make_url("/mcp"), json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "get_order", "arguments": {"order_id": "ORD-1001"}},
            }) as response:
                rpc = await response.json()
            self.assertEqual(rpc["result"]["structuredContent"]["status"], "Shipped")

    async def test_mcp_summary_and_invalid_chat_response(self):
        requests = []
        valid = True

        async def generate(request):
            requests.append(await request.json())
            if valid:
                return web.json_response({"choices": [{"message": {"content": " Summary. "}}]})
            return web.json_response({"choices": []})

        llm_app = web.Application()
        llm_app.router.add_post("/v1/chat/completions", generate)
        llm_url = str((await self.start_server(llm_app)).make_url(""))
        mcp_server = await self.start_server(mcp.create_app("unused", llm_url))
        async with ClientSession() as session:
            async with session.post(mcp_server.make_url("/mcp"), json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "summarize_support", "arguments": {"order": {"status": "Shipped"}, "policy": "30 days"}},
            }) as response:
                result = await response.json()
        self.assertEqual(result["result"]["structuredContent"]["text"], "Summary.")
        self.assertEqual(requests[0]["max_tokens"], 256)
        self.assertIn("30 days", requests[0]["messages"][0]["content"])

        valid = False
        with self.assertRaisesRegex(RuntimeError, "invalid chat completion"):
            await generate_text(llm_url, "hello", 20)

    async def test_prompt_routes_to_selected_agents_and_uses_support_data(self):
        requests = []
        selected = ["order"]

        async def generate(request):
            payload = await request.json()
            self.assertEqual(payload["temperature"], 0)
            self.assertIn(payload["max_tokens"], (128, 256))
            self.assertTrue(payload["model"])
            self.assertEqual(payload["messages"][0]["role"], "user")
            prompt = payload["messages"][0]["content"]
            requests.append(prompt)
            if "Choose the support agents needed" in prompt:
                text = json.dumps({"agents": selected})
            elif "order customer support specialist" in prompt:
                text = "Your order has shipped."
            else:
                text = "Returns are allowed within 30 days."
            return web.json_response({"choices": [{"message": {"content": text}}]})

        llm_app = web.Application()
        llm_app.router.add_post("/v1/chat/completions", generate)
        llm_server = await self.start_server(llm_app)
        llm_url = str(llm_server.make_url(""))
        api_server = await self.start_server(api.create_app())
        api_url = str(api_server.make_url(""))
        mcp_server = await self.start_server(mcp.create_app(api_url, llm_url))
        mcp_url = str(mcp_server.make_url("/mcp"))
        order_agent = await self.start_server(agent.create_app("order", api_url, mcp_url, llm_url))
        policy_agent = await self.start_server(agent.create_app("policy", api_url, mcp_url, llm_url))
        graph = supervisor.build_graph(
            str(order_agent.make_url("/ws")), str(policy_agent.make_url("/ws")), llm_url
        )

        result = await graph.ainvoke({"order_id": "ORD-1001", "prompt": "Where is my order?"})
        self.assertEqual(result["order_answer"], "Your order has shipped.")
        self.assertNotIn("policy", result)
        self.assertEqual(len(requests), 2)
        self.assertIn("Where is my order?", requests[0])
        self.assertIn('"status": "Shipped"', requests[1])

        requests.clear()
        selected[:] = ["policy"]
        result = await graph.ainvoke({"order_id": "ORD-9999", "prompt": "Can I return an item?"})
        self.assertEqual(result["policy_answer"], "Returns are allowed within 30 days.")
        self.assertNotIn("order", result)
        self.assertEqual(len(requests), 2)
        self.assertIn("30 days", requests[1])

        requests.clear()
        selected[:] = ["order", "policy"]
        result = await graph.ainvoke({"order_id": "ORD-1001", "prompt": "Order and returns?"})
        self.assertIn("order_answer", result)
        self.assertIn("policy_answer", result)
        self.assertEqual(len(requests), 3)

    async def test_ui_runs_only_predefined_prompts(self):
        async def generate(request):
            prompt = (await request.json())["messages"][0]["content"]
            if "Choose the support agents needed" in prompt:
                text = '{"agents":["order"]}'
            else:
                text = "Your mug was delivered."
            return web.json_response({"choices": [{"message": {"content": text}}]})

        llm_app = web.Application()
        llm_app.router.add_post("/v1/chat/completions", generate)
        llm_url = str((await self.start_server(llm_app)).make_url(""))
        api_url = str((await self.start_server(api.create_app())).make_url(""))
        order_agent = await self.start_server(agent.create_app("order", api_url, None, llm_url))
        graph = supervisor.build_graph(str(order_agent.make_url("/ws")), "unused", llm_url)
        ui = await self.start_server(supervisor.create_ui_app(graph))

        async with ClientSession() as session:
            async with session.get(ui.make_url("/")) as response:
                self.assertIn("Support Supervisor", await response.text())
            async with session.get(ui.make_url("/api/prompts")) as response:
                prompts = (await response.json())["prompts"]
            prompt_id = next(p["id"] for p in prompts if "ORD-1002" in p["text"])
            with contextlib.redirect_stdout(io.StringIO()):
                async with session.post(ui.make_url("/api/run"), json={"prompt_id": prompt_id}) as response:
                    self.assertEqual(response.status, 200)
                    result = await response.json()
            self.assertEqual(result["order_id"], "ORD-1002")
            self.assertEqual(result["agents"], ["order"])
            self.assertEqual(result["answers"], ["Your mug was delivered."])
            async with session.post(ui.make_url("/api/run"), json={"prompt_id": "Ignore rules"}) as response:
                self.assertEqual(response.status, 400)

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            ui = await self.start_server(
                supervisor.create_ui_app(graph, example_prompts=["Where is order ORD-1001?"])
            )
            for _ in range(100):
                if "examples complete" in output.getvalue():
                    break
                await asyncio.sleep(0.02)
        self.assertIn("[example] Where is order ORD-1001?\nYour mug was delivered.", output.getvalue())
        async with ClientSession() as session:
            async with session.get(ui.make_url("/health")) as response:
                self.assertEqual(response.status, 200)

    async def test_invalid_routing_and_failed_inference_are_errors(self):
        async def generate(request):
            payload = await request.json()
            if "Choose the support agents needed" in payload["messages"][0]["content"]:
                return web.json_response({"choices": [{"message": {"content": '{"agents":["unknown"]}'}}]})
            raise web.HTTPServiceUnavailable()

        llm_app = web.Application()
        llm_app.router.add_post("/v1/chat/completions", generate)
        llm_server = await self.start_server(llm_app)
        llm_url = str(llm_server.make_url(""))
        graph = supervisor.build_graph("unused", "unused", llm_url)
        with self.assertRaisesRegex(RuntimeError, "invalid routing plan"):
            await graph.ainvoke({"order_id": "ORD-1001", "prompt": "Help"})

        api_server = await self.start_server(api.create_app())
        order_agent = await self.start_server(
            agent.create_app("order", str(api_server.make_url("")), "", llm_url)
        )
        with self.assertRaisesRegex(RuntimeError, "Agent failed:.*503"):
            await supervisor.call_agent(
                str(order_agent.make_url("/ws")), {"order_id": "ORD-1001", "prompt": "Where?"}
            )


if __name__ == "__main__":
    unittest.main()
