"""Unit tests for the model-driven agent loop without network access."""

from __future__ import annotations

import asyncio
import copy
import json
import unittest
from unittest.mock import patch

from openai import APIError

from ple_agent.loop import TOOL_SCHEMAS, ToolCallingAgent
from ple_agent.model_client import ModelReply
from ple_agent.task_state import TaskState


def reply(
    message: dict,
    finish_reason: str | None = "stop",
) -> ModelReply:
    return ModelReply(message, finish_reason, 11, 4, 2)


def tool_call(
    call_id: str,
    name: str,
    arguments: str,
) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


class FakeModel:
    model = "test-model"

    def __init__(self, responses: list[ModelReply | Exception]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[list[dict], list[dict] | None]] = []

    async def complete(self, messages: list[dict], *, tools=None) -> ModelReply:
        self.calls.append((copy.deepcopy(messages), copy.deepcopy(tools)))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeTools:
    def __init__(self) -> None:
        self.exec_results: list[dict] = []
        self.files: dict[str, bytes] = {}
        self.calls: list[tuple] = []

    async def exec(self, command: str, timeout_sec: int = 120) -> dict:
        self.calls.append(("bash", command, timeout_sec))
        if self.exec_results:
            return self.exec_results.pop(0)
        return {
            "exit_code": 0,
            "output": "ok",
            "timed_out": False,
            "truncated": False,
        }

    async def read_file(self, path: str) -> bytes:
        self.calls.append(("read_file", path))
        return self.files[path]

    async def write_file(
        self, path: str, content: str, append: bool = False
    ) -> int:
        self.calls.append(("write_file", path, content, append))
        existing = self.files.get(path, b"") if append else b""
        self.files[path] = existing + content.encode()
        return len(self.files[path])


class FakeTelemetry:
    def __init__(self) -> None:
        self.usages: list[tuple] = []
        self.logs: list[str] = []

    async def usage(self, *args) -> None:
        self.usages.append(args)

    async def log(self, message: str) -> None:
        self.logs.append(message)


class FakeSession:
    instruction = "Create the requested result in /app."
    workdir = "/app"
    limits: dict = {"agent_timeout_sec": 60}
    mcp_servers: list = []
    final_message = ""

    def __init__(self, remaining: float | None = None) -> None:
        self.remaining = remaining
        self.remaining_values: list[float] = []

    def time_left(self) -> float | None:
        if self.remaining_values:
            return self.remaining_values.pop(0)
        return self.remaining


class AgentLoopTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.session = FakeSession()
        self.state = TaskState.from_session(self.session)
        self.tools = FakeTools()
        self.telemetry = FakeTelemetry()

    def make_agent(self, model: FakeModel) -> ToolCallingAgent:
        return ToolCallingAgent(model, self.tools, self.telemetry)

    async def test_final_answer_without_tool_calls(self) -> None:
        model = FakeModel([reply({
            "role": "assistant",
            "content": "Completed /app/result.txt.",
            "tool_calls": None,
        })])

        result = await self.make_agent(model).run(self.state)

        self.assertEqual(result, "Completed /app/result.txt.")
        self.assertEqual(len(model.calls), 1)
        messages, schemas = model.calls[0]
        self.assertEqual(messages[1]["content"], self.session.instruction)
        self.assertIn("/app", messages[0]["content"])
        self.assertEqual(
            [schema["function"]["name"] for schema in schemas],
            ["bash", "read_file", "write_file"],
        )
        self.assertEqual(self.telemetry.usages, [("test-model", 11, 4, 2)])

    async def test_shell_tool_round_trip_preserves_call_and_message_order(self) -> None:
        assistant = {
            "role": "assistant",
            "content": None,
            "provider_signature": "preserve-me",
            "tool_calls": [
                tool_call("call-shell", "bash", '{"command":"pwd"}')
            ],
        }
        model = FakeModel([
            reply(assistant),
            reply({"role": "assistant", "content": "Work completed."}),
        ])

        result = await self.make_agent(model).run(self.state)

        self.assertEqual(result, "Work completed.")
        self.assertEqual(self.tools.calls[0][0:2], ("bash", "pwd"))
        follow_up = model.calls[1][0]
        self.assertEqual(
            [message["role"] for message in follow_up],
            ["system", "user", "assistant", "tool"],
        )
        self.assertEqual(follow_up[2], assistant)
        self.assertEqual(follow_up[3]["tool_call_id"], "call-shell")
        self.assertIn("exit_code: 0", follow_up[3]["content"])
        self.assertEqual(model.calls[0][1], TOOL_SCHEMAS)

    async def test_multiple_calls_in_one_turn_execute_sequentially(self) -> None:
        model = FakeModel([
            reply({
                "role": "assistant",
                "tool_calls": [
                    tool_call("first", "bash", '{"command":"first"}'),
                    tool_call("second", "bash", '{"command":"second"}'),
                ],
            }),
            reply({"role": "assistant", "content": "Both commands ran."}),
        ])

        await self.make_agent(model).run(self.state)

        self.assertEqual(
            [call[1] for call in self.tools.calls],
            ["first", "second"],
        )
        history = model.calls[1][0]
        self.assertEqual(
            [(message["role"], message.get("tool_call_id")) for message in history[-3:]],
            [
                ("assistant", None),
                ("tool", "first"),
                ("tool", "second"),
            ],
        )

    async def test_file_write_then_read_and_multiple_turns(self) -> None:
        model = FakeModel([
            reply({
                "role": "assistant",
                "tool_calls": [
                    tool_call(
                        "write-1",
                        "write_file",
                        json.dumps({"path": "/app/out.txt", "content": "hello"}),
                    )
                ],
            }),
            reply({
                "role": "assistant",
                "tool_calls": [
                    tool_call(
                        "read-2",
                        "read_file",
                        '{"path":"/app/out.txt"}',
                    )
                ],
            }),
            reply({"role": "assistant", "content": "Verified /app/out.txt."}),
        ])

        result = await self.make_agent(model).run(self.state)

        self.assertEqual(result, "Verified /app/out.txt.")
        self.assertEqual(self.tools.files["/app/out.txt"], b"hello")
        second_turn = model.calls[2][0]
        self.assertEqual(second_turn[-1]["tool_call_id"], "read-2")
        self.assertIn("hello", second_turn[-1]["content"])
        self.assertEqual(
            [call[0] for call in self.tools.calls],
            ["write_file", "read_file"],
        )
        self.assertEqual(self.telemetry.usages, [("test-model", 11, 4, 2)] * 3)

    async def test_malformed_json_and_missing_arguments_are_feedback(self) -> None:
        cases = [
            ("bad-json", "bash", "{"),
            ("missing-command", "bash", "{}"),
            ("wrong-type", "bash", '{"command":12}'),
            ("extra-field", "bash", '{"command":"pwd","extra":true}'),
        ]
        for call_id, name, arguments in cases:
            with self.subTest(call_id=call_id):
                model = FakeModel([
                    reply({
                        "role": "assistant",
                        "tool_calls": [tool_call(call_id, name, arguments)],
                    }),
                    reply({"role": "assistant", "content": "Stopped safely."}),
                ])

                await self.make_agent(model).run(self.state)

                tool_message = model.calls[1][0][-1]
                self.assertEqual(tool_message["tool_call_id"], call_id)
                self.assertIn("Tool error", tool_message["content"])
                self.assertEqual(self.tools.calls, [])

    async def test_unknown_tool_is_returned_as_tool_error(self) -> None:
        model = FakeModel([
            reply({
                "role": "assistant",
                "tool_calls": [tool_call("unknown-1", "delete_everything", "{}")],
            }),
            reply({"role": "assistant", "content": "Finished."}),
        ])

        await self.make_agent(model).run(self.state)

        self.assertEqual(
            model.calls[1][0][-1],
            {
                "role": "tool",
                "tool_call_id": "unknown-1",
                "content": "Tool error: unknown tool 'delete_everything'.",
            },
        )
        self.assertEqual(self.tools.calls, [])

    async def test_nonzero_shell_exit_and_timeout_are_reported(self) -> None:
        for result, expected in (
            (
                {
                    "exit_code": 2,
                    "output": "failed",
                    "timed_out": False,
                    "truncated": False,
                },
                "exit_code: 2",
            ),
            (
                {
                    "exit_code": 124,
                    "output": "command timed out",
                    "timed_out": True,
                    "truncated": True,
                },
                "timed_out: True",
            ),
        ):
            with self.subTest(expected=expected):
                self.tools.exec_results = [result]
                model = FakeModel([
                    reply({
                        "role": "assistant",
                        "tool_calls": [
                            tool_call("shell-1", "bash", '{"command":"check"}')
                        ],
                    }),
                    reply({"role": "assistant", "content": "Task checked."}),
                ])

                await self.make_agent(model).run(self.state)

                output = model.calls[1][0][-1]["content"]
                self.assertIn(expected, output)
                self.assertIn(f"truncated: {result['truncated']}", output)

    async def test_deadline_reached_before_model_call(self) -> None:
        self.session.remaining = 0.1
        model = FakeModel([])

        result = await self.make_agent(model).run(self.state)

        self.assertEqual(model.calls, [])
        self.assertIn("deadline reached", result)

    async def test_deadline_reached_before_follow_up_model_call(self) -> None:
        self.session.remaining_values = [60, 60, 60, 60, 0.1]
        model = FakeModel([
            reply({
                "role": "assistant",
                "tool_calls": [tool_call("last-tool", "bash", '{"command":"check"}')],
            })
        ])

        result = await self.make_agent(model).run(self.state)

        self.assertEqual(len(model.calls), 1)
        self.assertIn("deadline reached", result)

    async def test_file_tool_times_out_at_deadline_reserve(self) -> None:
        self.session.remaining_values = [60, 60, 60, 6.1, 6.1]

        async def stalled_read(path: str) -> bytes:
            await asyncio.Event().wait()
            return b""

        with patch.object(self.tools, "read_file", side_effect=stalled_read):
            model = FakeModel([
                reply({
                    "role": "assistant",
                    "tool_calls": [
                        tool_call("stalled-read", "read_file", '{"path":"/app/input"}')
                    ],
                }),
                reply({"role": "assistant", "content": "Stopped at the deadline."}),
            ])

            result = await self.make_agent(model).run(self.state)

        self.assertEqual(result, "Stopped at the deadline.")
        tool_result = model.calls[1][0][-1]
        self.assertEqual(tool_result["tool_call_id"], "stalled-read")
        self.assertIn("timed out", tool_result["content"])

    async def test_bash_bridge_never_arriving_times_out_locally(self) -> None:
        async def stalled_exec(command: str, timeout_sec: int = 120) -> dict:
            await asyncio.Event().wait()
            return {}

        self.session.remaining = 2.1
        with patch.object(self.tools, "exec", side_effect=stalled_exec):
            with patch("ple_agent.loop.MIN_DEADLINE_REMAINING_SEC", 0.1):
                with self.assertRaises(asyncio.TimeoutError):
                    await asyncio.wait_for(
                        self.make_agent(FakeModel([]))._execute(
                            self.state,
                            "bash",
                            '{"command":"sleep 30"}',
                            0.1,
                        ),
                        timeout=2,
                    )

    async def test_model_api_failure_is_explicitly_incomplete(self) -> None:
        model = FakeModel([
            APIError("simulated failure", request=None, body=None)
        ])

        result = await self.make_agent(model).run(self.state)

        self.assertIn("Task incomplete: model API failure (APIError)", result)

    async def test_unexpected_model_client_exception_is_incomplete_and_logged(self) -> None:
        model = FakeModel([RuntimeError("model adapter exploded")])

        result = await self.make_agent(model).run(self.state)

        self.assertIn("unexpected model-client exception (RuntimeError)", result)
        self.assertTrue(any(
            "unexpected model-client exception: RuntimeError" in message
            for message in self.telemetry.logs
        ))

    async def test_unexpected_tool_exception_is_reported_to_follow_up(self) -> None:
        async def broken_exec(command: str, timeout_sec: int = 120) -> dict:
            raise RuntimeError("tool implementation exploded")

        with patch.object(self.tools, "exec", side_effect=broken_exec):
            model = FakeModel([
                reply({
                    "role": "assistant",
                    "tool_calls": [
                        tool_call("broken-tool", "bash", '{"command":"boom"}')
                    ],
                }),
                reply({"role": "assistant", "content": "Stopped safely."}),
            ])

            result = await self.make_agent(model).run(self.state)

        self.assertEqual(result, "Stopped safely.")
        self.assertIn("unexpected RuntimeError", model.calls[1][0][-1]["content"])
        self.assertTrue(any(
            "unexpected exception in tool bash: RuntimeError" in message
            for message in self.telemetry.logs
        ))

    async def test_malformed_tool_call_list_is_explicitly_incomplete(self) -> None:
        model = FakeModel([
            reply({
                "role": "assistant",
                "tool_calls": "not-a-list",
            }),
        ])

        result = await self.make_agent(model).run(self.state)

        self.assertIn("malformed model response", result)

    async def test_empty_model_response_stops_after_bounded_retries(self) -> None:
        empty = reply({"role": "assistant", "content": None})
        model = FakeModel([empty, empty])

        result = await self.make_agent(model).run(self.state)

        self.assertEqual(len(model.calls), 2)
        self.assertIn("did not produce a final answer", result)

    async def test_tool_output_and_total_context_are_bounded(self) -> None:
        self.tools.exec_results = [{
            "exit_code": 0,
            "output": "x" * 100,
            "timed_out": False,
            "truncated": False,
        }]
        model = FakeModel([
            reply({
                "role": "assistant",
                "tool_calls": [
                    tool_call("long-output", "bash", '{"command":"large"}')
                ],
            }),
            reply({"role": "assistant", "content": "Done."}),
        ])

        with patch("ple_agent.loop.MAX_TOOL_OUTPUT_CHARS", 40):
            await self.make_agent(model).run(self.state)

        tool_content = model.calls[1][0][-1]["content"]
        self.assertIn("[tool output truncated;", tool_content)
        self.assertLessEqual(len(tool_content), 120)

        self.session.remaining = None
        context_model = FakeModel([])
        with patch("ple_agent.loop.MAX_CONTEXT_CHARS", 1):
            result = await self.make_agent(context_model).run(self.state)
        self.assertEqual(context_model.calls, [])
        self.assertIn("context limit reached", result)


if __name__ == "__main__":
    unittest.main()
