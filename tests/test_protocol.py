"""Integration tests for the WebSocket bridge and task operations."""

from __future__ import annotations

import asyncio
import base64
import json
import os
from pathlib import Path
import socket
import sys
import unittest
from typing import Any
from unittest.mock import patch

from websockets.asyncio.client import connect

import harness
import taskbridge
from ple_agent.model_client import ModelReply
from ple_agent.tools import TaskTools


def unused_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class ProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def start_server(self, handler: Any) -> tuple[asyncio.Task, str]:
        port = unused_port()
        server = asyncio.create_task(taskbridge.serve_forever(handler, port))
        url = f"ws://127.0.0.1:{port}"
        deadline = asyncio.get_running_loop().time() + 5
        while True:
            try:
                async with connect(url, open_timeout=0.1):
                    pass
                break
            except OSError:
                if asyncio.get_running_loop().time() >= deadline:
                    server.cancel()
                    self.fail("WebSocket server did not start")
                await asyncio.sleep(0.02)
        return server, url

    async def stop_server(self, server: asyncio.Task) -> None:
        server.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await server

    async def test_real_harness_accepts_task_and_returns_model_answer(self) -> None:
        class FakeModel:
            model = "test-model"

            async def complete(self, messages, *, tools=None):
                self.messages = messages
                self.tools = tools
                return ModelReply(
                    {"role": "assistant", "content": "Task completed."},
                    "stop",
                    5,
                    2,
                    0,
                )

        fake_model = FakeModel()
        with patch("harness.ModelClient", return_value=fake_model):
            server, url = await self.start_server(harness.solve)
            try:
                async with connect(url, ping_interval=None) as ws:
                    await ws.send(json.dumps({
                        "type": "task",
                        "protocol": 1,
                        "session": "test-session",
                        "instruction": "Do a test task.",
                        "workdir": "/app",
                        "limits": {"agent_timeout_sec": 30},
                        "mcp_servers": [],
                    }))
                    while True:
                        message = json.loads(await ws.recv())
                        if message["type"] == "done":
                            break
                    self.assertEqual(message["final_message"], "Task completed.")
                    self.assertEqual(fake_model.messages[1]["content"], "Do a test task.")
            finally:
                await self.stop_server(server)

    async def test_harness_tool_call_round_trip_through_protocol(self) -> None:
        class FakeModel:
            model = "test-model"

            def __init__(self) -> None:
                self.messages: list[list[dict[str, Any]]] = []
                self.turn = 0

            async def complete(self, messages, *, tools=None):
                self.messages.append(json.loads(json.dumps(messages)))
                self.turn += 1
                if self.turn == 1:
                    return ModelReply(
                        {
                            "role": "assistant",
                            "content": None,
                            "provider_signature": "keep-this",
                            "tool_calls": [{
                                "id": "protocol-call-1",
                                "type": "function",
                                "function": {
                                    "name": "bash",
                                    "arguments": '{"command":"printf PLE_OK"}',
                                },
                            }],
                        },
                        "tool_calls",
                        10,
                        3,
                        0,
                    )
                return ModelReply(
                    {
                        "role": "assistant",
                        "content": "Command completed; output was PLE_OK.",
                    },
                    "stop",
                    12,
                    4,
                    0,
                )

        fake_model = FakeModel()
        with patch("harness.ModelClient", return_value=fake_model):
            server, url = await self.start_server(harness.solve)
            try:
                async with connect(url, ping_interval=None) as ws:
                    await ws.send(json.dumps({
                        "type": "task",
                        "protocol": 1,
                        "session": "tool-round-trip",
                        "instruction": "Run a check command and summarize its result.",
                        "workdir": "/app",
                        "limits": {"agent_timeout_sec": 30},
                        "mcp_servers": [],
                    }))
                    while True:
                        message = json.loads(await ws.recv())
                        if message["type"] == "exec":
                            self.assertEqual(
                                message["command"], "printf PLE_OK"
                            )
                            await ws.send(json.dumps({
                                "type": "result",
                                "id": message["id"],
                                "exit_code": 0,
                                "output": "PLE_OK",
                                "truncated": False,
                                "timed_out": False,
                            }))
                        elif message["type"] == "done":
                            break
                        else:
                            self.assertIn(message["type"], ("log", "usage"))

                    self.assertEqual(
                        message["final_message"],
                        "Command completed; output was PLE_OK.",
                    )
                    self.assertEqual(len(fake_model.messages), 2)
                    second_turn = fake_model.messages[1]
                    assistant_call = second_turn[-2]
                    tool_result = second_turn[-1]
                    self.assertEqual(
                        assistant_call["provider_signature"], "keep-this"
                    )
                    self.assertEqual(tool_result["tool_call_id"], "protocol-call-1")
                    self.assertIn("PLE_OK", tool_result["content"])
            finally:
                await self.stop_server(server)

    async def test_entrypoint_listens_on_port_environment_variable(self) -> None:
        port = unused_port()
        env = {**os.environ, "PORT": str(port)}
        entry = Path(__file__).resolve().parents[1] / "serve.py"
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            str(entry),
            env=env,
            cwd=entry.parent,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            url = f"ws://127.0.0.1:{port}"
            deadline = asyncio.get_running_loop().time() + 5
            while True:
                try:
                    async with connect(
                        url, open_timeout=0.1, ping_interval=None
                    ) as ws:
                        await ws.send(json.dumps({
                            "type": "not-a-task",
                        }))
                        message = json.loads(await ws.recv())
                    self.assertEqual(message["type"], "error")
                    self.assertIn("expected a task", message["message"])
                    break
                except OSError:
                    if process.returncode is not None:
                        self.fail(f"serve.py exited with {process.returncode}")
                    if asyncio.get_running_loop().time() >= deadline:
                        self.fail("serve.py did not accept a WebSocket connection")
                    await asyncio.sleep(0.02)
        finally:
            if process.returncode is None:
                process.terminate()
            await asyncio.wait_for(process.wait(), 3)

    async def test_task_write_and_correlated_completion(self) -> None:
        async def handler(session: taskbridge.Session) -> str:
            await session.write_file("/app/hello.txt", "HELLO\n")
            return "Created /app/hello.txt."

        server, url = await self.start_server(handler)
        try:
            async with connect(url, ping_interval=None) as ws:
                await ws.send(json.dumps({
                    "type": "task",
                    "protocol": 1,
                    "session": "test-session",
                    "instruction": "fixture",
                    "workdir": "/app",
                    "limits": {"agent_timeout_sec": 30},
                    "mcp_servers": [],
                }))
                request = json.loads(await ws.recv())
                self.assertEqual(request["type"], "write_file")
                self.assertTrue(request["id"])
                self.assertEqual(
                    base64.b64decode(request["content_b64"]), b"HELLO\n"
                )
                await ws.send(json.dumps({
                    "type": "result",
                    "id": request["id"],
                    "ok": True,
                    "size": 6,
                }))
                done = json.loads(await ws.recv())
                self.assertEqual(done["type"], "done")
                self.assertIn("/app/hello.txt", done["final_message"])
        finally:
            await self.stop_server(server)

    async def test_concurrent_results_match_their_request_ids(self) -> None:
        async def handler(session: taskbridge.Session) -> str:
            results = await asyncio.gather(
                session.exec("first"),
                session.exec("second"),
            )
            return ",".join(result["output"] for result in results)

        server, url = await self.start_server(handler)
        try:
            async with connect(url, ping_interval=None) as ws:
                await ws.send(json.dumps({
                    "type": "task",
                    "instruction": "fixture",
                    "workdir": "/app",
                }))
                requests = [
                    json.loads(await ws.recv()),
                    json.loads(await ws.recv()),
                ]
                self.assertEqual({r["type"] for r in requests}, {"exec"})
                self.assertEqual(len({r["id"] for r in requests}), 2)
                for request in reversed(requests):
                    await ws.send(json.dumps({
                        "type": "result",
                        "id": request["id"],
                        "exit_code": 0,
                        "output": f"result-for-{request['command']}",
                        "truncated": False,
                        "timed_out": False,
                    }))
                done = json.loads(await ws.recv())
                self.assertEqual(
                    done["final_message"],
                    "result-for-first,result-for-second",
                )
        finally:
            await self.stop_server(server)

    async def test_local_timeouts_remove_pending_bridge_requests(self) -> None:
        class FakeWebSocket:
            def __init__(self) -> None:
                self.frames = []

            async def send(self, frame: str) -> None:
                self.frames.append(frame)

        operations = (
            ("bash", lambda session: session.exec("sleep 30")),
            ("read_file", lambda session: session.read_file("/app/input")),
            (
                "write_file",
                lambda session: session.write_file("/app/output", "hello"),
            ),
        )
        for name, operation in operations:
            with self.subTest(name=name):
                ws = FakeWebSocket()
                session = taskbridge.Session(
                    ws,
                    {
                        "instruction": "fixture",
                        "workdir": "/app",
                        "limits": {},
                        "mcp_servers": [],
                    },
                )
                with self.assertRaises(asyncio.TimeoutError):
                    await asyncio.wait_for(operation(session), 0.01)
                self.assertEqual(session._waiting, {})
                self.assertEqual(len(ws.frames), 1)

    async def test_advertised_mcp_then_file_write(self) -> None:
        async def handler(session: taskbridge.Session) -> str:
            tools = TaskTools(session)
            client = tools.mcp_client("apps")
            await client.initialize()
            catalog = await client.list_tools()
            self.assertEqual(catalog[0]["name"], "secret_word")
            result = await client.call_tool("secret_word", {})
            word = result["content"][0]["text"]
            await tools.write_file("/app/mcp.txt", word)
            return "Created /app/mcp.txt from the task MCP tool."

        server, url = await self.start_server(handler)
        try:
            async with connect(url, ping_interval=None) as ws:
                await ws.send(json.dumps({
                    "type": "task",
                    "protocol": 1,
                    "session": "test-session",
                    "instruction": "fixture",
                    "workdir": "/app",
                    "limits": {"agent_timeout_sec": 30},
                    "mcp_servers": [{
                        "name": "apps",
                        "url": "http://127.0.0.1:8000/mcp/",
                        "transport": "streamable-http",
                    }],
                }))
                wrote = False
                while True:
                    request = json.loads(await ws.recv())
                    if request["type"] == "write_file":
                        wrote = True
                        self.assertEqual(
                            base64.b64decode(request["content_b64"]),
                            b"PLE-TEST-WORD",
                        )
                        result = {
                            "type": "result",
                            "id": request["id"],
                            "ok": True,
                            "size": len(b"PLE-TEST-WORD"),
                        }
                    else:
                        self.assertEqual(request["type"], "http")
                        self.assertEqual(
                            request["url"], "http://127.0.0.1:8000/mcp/"
                        )
                        rpc = json.loads(
                            base64.b64decode(request["body_b64"])
                        )
                        method = rpc["method"]
                        if method in ("tools/list", "tools/call"):
                            self.assertEqual(
                                request["headers"]["Mcp-Session-Id"],
                                "fixture-session",
                            )
                            self.assertEqual(
                                request["headers"]["MCP-Protocol-Version"],
                                "2025-06-18",
                            )
                        if method == "initialize":
                            payload: dict[str, Any] = {
                                "protocolVersion": "2025-06-18"
                            }
                            headers = {
                                "Mcp-Protocol-Version": "2025-06-18",
                                "Mcp-Session-Id": "fixture-session",
                            }
                        elif method == "tools/list":
                            payload = {"tools": [{"name": "secret_word"}]}
                            headers = {}
                        elif method == "tools/call":
                            payload = {
                                "content": [{
                                    "type": "text",
                                    "text": "PLE-TEST-WORD",
                                }]
                            }
                            headers = {}
                        else:
                            self.assertEqual(
                                method, "notifications/initialized"
                            )
                            result = {
                                "type": "result",
                                "id": request["id"],
                                "ok": True,
                                "status": 202,
                                "headers": {},
                                "body_b64": "",
                                "truncated": False,
                            }
                            await ws.send(json.dumps(result))
                            continue
                        result = {
                            "type": "result",
                            "id": request["id"],
                            "ok": True,
                            "status": 200,
                            "headers": headers,
                            "body_b64": base64.b64encode(json.dumps({
                                "jsonrpc": "2.0",
                                "id": rpc.get("id"),
                                "result": payload,
                            }).encode()).decode(),
                            "truncated": False,
                        }
                    await ws.send(json.dumps(result))
                    if wrote:
                        done = json.loads(await ws.recv())
                        self.assertEqual(done["type"], "done")
                        break
        finally:
            await self.stop_server(server)

    async def test_handler_failure_sends_error(self) -> None:
        async def handler(_session: taskbridge.Session) -> str:
            raise RuntimeError("fixture failure")

        server, url = await self.start_server(handler)
        try:
            async with connect(url, ping_interval=None) as ws:
                await ws.send(json.dumps({
                    "type": "task",
                    "instruction": "fixture",
                    "workdir": "/app",
                }))
                message = json.loads(await ws.recv())
                self.assertEqual(message["type"], "error")
                self.assertIn("fixture failure", message["message"])
        finally:
            await self.stop_server(server)

    async def test_invalid_initial_message_gets_protocol_error(self) -> None:
        server, url = await self.start_server(harness.solve)
        try:
            async with connect(url, ping_interval=None) as ws:
                await ws.send(json.dumps({
                    "type": "not-a-task",
                    "instruction": "fixture",
                }))
                message = json.loads(await ws.recv())
                self.assertEqual(message["type"], "error")
                self.assertIn("expected a task message", message["message"])
        finally:
            await self.stop_server(server)

    async def test_cancelled_request_finishes_with_done(self) -> None:
        async def handler(session: taskbridge.Session) -> str:
            await session.write_file("/app/cancel.txt", "started")
            return "finished"

        server, url = await self.start_server(handler)
        try:
            async with connect(url, ping_interval=None) as ws:
                await ws.send(json.dumps({
                    "type": "task",
                    "instruction": "fixture",
                    "workdir": "/app",
                }))
                request = json.loads(await ws.recv())
                self.assertEqual(request["type"], "write_file")
                await ws.send(json.dumps({
                    "type": "cancel",
                    "reason": "timeout",
                }))
                message = json.loads(await asyncio.wait_for(ws.recv(), 3))
                self.assertEqual(message["type"], "done")
        finally:
            await self.stop_server(server)


if __name__ == "__main__":
    unittest.main()
