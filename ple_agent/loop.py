"""Deadline-aware, single-agent model and tool orchestration."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Protocol

from openai import APIError

import taskbridge
from ple_agent.context import Context
from ple_agent.model_client import (
    ModelClient,
    ModelResponseError,
    normalize_assistant_message,
)
from ple_agent.task_state import TaskState
from ple_agent.telemetry import Telemetry
from ple_agent.tools import TaskTools

MAX_MODEL_TURNS = 80
MAX_TOOL_CALLS = 100
MAX_TOOLS_PER_TURN = 8
MAX_TOOL_OUTPUT_CHARS = 10_000
MAX_CONTEXT_CHARS = 500_000
MAX_MODEL_CALL_SEC = 1_800
MIN_DEADLINE_REMAINING_SEC = 0.5
MAX_EMPTY_RESPONSES = 2
MAX_CONTINUATIONS = 2

SYSTEM_PROMPT = """You are an expert engineering agent working in a task container.
The working directory is {workdir}. Read the task instruction carefully and
inspect relevant files before making changes. Create every requested
deliverable in the specified location and format. Use the available tools to
perform the work, run appropriate checks, and read important outputs back to
verify them. Do not claim a deliverable was created or verified unless your
tool results support that claim. Finish with a concise, truthful summary of
what you produced, its path, and any important verification results."""

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Run a bash command in the task container's working directory. "
                "Commands run in a fresh shell. Use this to inspect files, "
                "perform engineering work, and run checks."
            ),
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the task container.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Create or overwrite a text file in the task container. "
                "Parent directories are created automatically."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        },
    },
]

_ARGUMENTS = {
    "bash": {"command"},
    "read_file": {"path"},
    "write_file": {"path", "content"},
}


class AgentLoop(Protocol):
    """Interface for running a task against a model and task tools."""

    async def run(self, state: TaskState) -> str:
        """Run a task and return a final or explicitly incomplete summary."""
        ...


class ToolCallingAgent:
    """Run a bounded model/tool loop using the existing task components."""

    def __init__(
        self,
        model: ModelClient,
        tools: TaskTools,
        telemetry: Telemetry,
    ) -> None:
        self.model = model
        self.tools = tools
        self.telemetry = telemetry

    async def run(self, state: TaskState) -> str:
        session = state.session
        session.final_message = (
            "Task incomplete: execution started; no deliverable has been "
            "verified yet."
        )
        context = Context(
            SYSTEM_PROMPT.format(workdir=state.workdir),
            state.instruction,
        )
        initial_time_left = state.time_left()
        reserve_sec = (
            min(60.0, max(5.0, initial_time_left * 0.1))
            if initial_time_left is not None
            else 0.0
        )
        written_paths: list[str] = []
        tool_call_count = 0
        turn_count = 0
        empty_count = 0
        continuation_count = 0
        finalizing = False

        while turn_count < MAX_MODEL_TURNS:
            time_left = state.time_left()
            if time_left is not None and time_left <= MIN_DEADLINE_REMAINING_SEC:
                return self._incomplete(
                    state, "task deadline reached before another model call",
                    written_paths,
                )
            if self._context_size(context.messages) >= MAX_CONTEXT_CHARS:
                return self._incomplete(
                    state, "conversation context limit reached",
                    written_paths,
                )

            if (
                time_left is not None
                and time_left <= reserve_sec
                and not finalizing
            ):
                context.append({
                    "role": "user",
                    "content": (
                        "Time is nearly up. Stop all task work and provide "
                        "your concise, truthful summary now."
                    ),
                })
                finalizing = True

            time_left = state.time_left()
            call_timeout = MAX_MODEL_CALL_SEC
            if time_left is not None:
                margin = (
                    MIN_DEADLINE_REMAINING_SEC
                    if finalizing
                    else reserve_sec
                )
                call_timeout = min(call_timeout, time_left - margin)
            if call_timeout <= 0:
                return self._incomplete(
                    state, "insufficient time for another model call",
                    written_paths,
                )

            turn_count += 1
            try:
                reply = await asyncio.wait_for(
                    self.model.complete(
                        context.messages,
                        tools=None if finalizing else TOOL_SCHEMAS,
                    ),
                    timeout=call_timeout,
                )
            except asyncio.TimeoutError:
                if (
                    not finalizing
                    and state.time_left() is not None
                    and state.time_left() > MIN_DEADLINE_REMAINING_SEC
                ):
                    finalizing = True
                    context.append({
                        "role": "user",
                        "content": (
                            "The previous request reached its time budget. "
                            "Stop task work and provide your current summary."
                        ),
                    })
                    continue
                return self._incomplete(
                    state, "model call timed out", written_paths
                )
            except APIError as exc:
                await self._log_exception(
                    "model API failure", exc
                )
                return self._incomplete(
                    state,
                    f"model API failure ({type(exc).__name__})",
                    written_paths,
                )
            except Exception as exc:
                await self._log_exception(
                    "unexpected model-client exception", exc
                )
                if isinstance(exc, ModelResponseError):
                    return self._incomplete(
                        state,
                        f"malformed model response ({exc})",
                        written_paths,
                    )
                return self._incomplete(
                    state,
                    f"unexpected model-client exception ({type(exc).__name__})",
                    written_paths,
                )

            try:
                await self.telemetry.usage(
                    self.model.model,
                    reply.input_tokens,
                    reply.output_tokens,
                    reply.cache_read_tokens,
                )
            except Exception as exc:
                await self._log_exception("telemetry usage failure", exc)

            try:
                message = normalize_assistant_message(getattr(reply, "message", None))
            except ModelResponseError as exc:
                await self._log_exception("malformed model response", exc)
                return self._incomplete(
                    state,
                    f"malformed model response ({exc})",
                    written_paths,
                )
            except Exception as exc:
                await self._log_exception("malformed model response", exc)
                return self._incomplete(
                    state,
                    f"malformed model response ({type(exc).__name__})",
                    written_paths,
                )
            tool_calls = message.get("tool_calls")
            if tool_calls is None:
                tool_calls = []
            if not isinstance(tool_calls, list):
                return self._incomplete(
                    state, "model returned malformed tool calls", written_paths
                )

            if not tool_calls:
                content = message.get("content")
                if content is not None and not isinstance(content, str):
                    await self._log_exception(
                        "malformed model response",
                        TypeError("assistant content is not text or null"),
                    )
                    return self._incomplete(
                        state,
                        "malformed model response (assistant content is not text)",
                        written_paths,
                    )
                content = content if isinstance(content, str) else ""
                if content and (
                    getattr(reply, "finish_reason", None) != "length"
                    or finalizing
                ):
                    session.final_message = content[:1_000_000]
                    return session.final_message

                context.append(message)
                empty_count += 1
                continuation_count += 1
                if (
                    empty_count >= MAX_EMPTY_RESPONSES
                    or continuation_count > MAX_CONTINUATIONS
                ):
                    return self._incomplete(
                        state, "model did not produce a final answer",
                        written_paths,
                    )
                context.append({
                    "role": "user",
                    "content": (
                        "Your response was empty or cut off. Continue the task "
                        "and finish with a concise summary."
                    ),
                })
                continue

            if not all(
                isinstance(call, dict)
                and isinstance(call.get("id"), str)
                and call["id"]
                for call in tool_calls
            ) or len({call["id"] for call in tool_calls}) != len(tool_calls):
                await self._log_exception(
                    "malformed model tool calls",
                    ValueError("tool call missing or duplicate ID"),
                )
                return self._incomplete(
                    state, "model returned a tool call without a unique ID",
                    written_paths,
                )

            context.append(message)
            empty_count = 0
            stop_after_tools = finalizing
            for index, call in enumerate(tool_calls):
                call_id = call["id"]
                if index >= MAX_TOOLS_PER_TURN:
                    result = "Tool error: at most 8 calls are accepted per turn."
                elif finalizing:
                    result = (
                        "Tool not executed: the deadline reserve is active; "
                        "provide the best summary you can."
                    )
                elif tool_call_count >= MAX_TOOL_CALLS:
                    result = (
                        "Tool not executed: the task tool-call budget is "
                        "exhausted."
                    )
                    stop_after_tools = True
                else:
                    function = call.get("function")
                    name = (
                        function.get("name")
                        if isinstance(function, dict)
                        else None
                    )
                    await self.telemetry.log(
                        f"Model requested tool {name or 'unknown'}."
                    )
                    try:
                        result, written_path = await self._execute(
                            state,
                            name,
                            function.get("arguments")
                            if isinstance(function, dict)
                            else None,
                            reserve_sec,
                        )
                        tool_call_count += 1
                        if written_path is not None:
                            written_paths.append(written_path)
                            session.final_message = self._progress(written_paths)
                    except taskbridge.Cancelled:
                        return self._incomplete(
                            state, "task was cancelled", written_paths
                        )
                    except asyncio.TimeoutError:
                        result = (
                            "Tool error: operation timed out before the "
                            "task deadline reserve."
                        )
                    except (taskbridge.TaskError, ValueError, TypeError) as exc:
                        result = f"Tool error ({type(exc).__name__}): {exc}"
                    except Exception as exc:
                        await self._log_exception(
                            f"unexpected exception in tool {name or 'unknown'}",
                            exc,
                        )
                        result = (
                            "Tool error: unexpected "
                            f"{type(exc).__name__}: {exc}"
                        )

                context.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": self._clip(result),
                })

            if stop_after_tools:
                return self._incomplete(
                    state, "tool execution stopped at a safety limit",
                    written_paths,
                )
        return self._incomplete(
            state, "model turn limit reached", written_paths
        )

    async def _execute(
        self,
        state: TaskState,
        name: Any,
        raw_arguments: Any,
        reserve_sec: float,
    ) -> tuple[str, str | None]:
        if not isinstance(name, str) or name not in _ARGUMENTS:
            return f"Tool error: unknown tool {name!r}.", None
        arguments, error = self._parse_arguments(name, raw_arguments)
        if error is not None:
            return f"Tool error: {error}", None

        time_left = state.time_left()
        if time_left is not None and time_left <= reserve_sec:
            return (
                "Tool not executed: the deadline reserve is active.",
                None,
            )

        if name == "bash":
            timeout_sec = 120
            if time_left is not None:
                available = int(time_left - reserve_sec - 1)
                if available < 1:
                    return (
                        "Tool not executed: insufficient time remains to run "
                        "a shell command safely.",
                        None,
                    )
                timeout_sec = min(timeout_sec, available)
            # Give the evaluator's own timeout a small opportunity to return a
            # correlated result before cancelling this local bridge wait.
            local_timeout = timeout_sec + 0.25
            if time_left is not None:
                local_timeout = min(
                    local_timeout,
                    max(0.1, time_left - reserve_sec),
                )
            result = await asyncio.wait_for(
                self.tools.exec(
                    arguments["command"], timeout_sec=timeout_sec
                ),
                timeout=local_timeout,
            )
            output = result.get("output", "")
            output = output if isinstance(output, str) else str(output)
            return (
                f"exit_code: {result.get('exit_code', 'unknown')}\n"
                f"timed_out: {bool(result.get('timed_out', False))}\n"
                f"truncated: {bool(result.get('truncated', False))}\n"
                f"output:\n{output}",
                None,
            )

        if name == "read_file":
            data = await self._run_file_operation(
                state,
                reserve_sec,
                self.tools.read_file(arguments["path"]),
            )
            text = data.decode("utf-8", errors="replace")
            return (
                f"Read {len(data)} bytes from {arguments['path']}.\n{text}",
                None,
            )

        path = arguments["path"]
        size = await self._run_file_operation(
            state,
            reserve_sec,
            self.tools.write_file(path, arguments["content"]),
        )
        return f"Wrote {size} bytes to {path}.", path

    @staticmethod
    async def _run_file_operation(
        state: TaskState,
        reserve_sec: float,
        operation: Any,
    ) -> Any:
        time_left = state.time_left()
        if time_left is None:
            return await operation
        timeout = time_left - reserve_sec
        if timeout <= 0:
            operation.close()
            raise asyncio.TimeoutError
        return await asyncio.wait_for(operation, timeout=timeout)

    @staticmethod
    def _parse_arguments(
        name: str, raw_arguments: Any
    ) -> tuple[dict[str, str], str | None]:
        if not isinstance(raw_arguments, str):
            return {}, "tool arguments must be a JSON string"

        def reject_constant(value: str) -> None:
            raise ValueError(f"invalid JSON constant {value}")

        try:
            arguments = json.loads(raw_arguments, parse_constant=reject_constant)
        except (json.JSONDecodeError, ValueError) as exc:
            return {}, f"arguments are not valid JSON ({exc})"
        if not isinstance(arguments, dict):
            return {}, "arguments must be a JSON object"

        required = _ARGUMENTS[name]
        missing = required - arguments.keys()
        extra = arguments.keys() - required
        if missing:
            return {}, f"missing required argument(s): {', '.join(sorted(missing))}"
        if extra:
            return {}, f"unexpected argument(s): {', '.join(sorted(extra))}"
        if any(not isinstance(value, str) for value in arguments.values()):
            return {}, "all tool arguments must be strings"
        for key in required - {"content"}:
            if not arguments[key]:
                return {}, f"{key} must not be empty"
        if any("\x00" in arguments[key] for key in required - {"content"}):
            return {}, "path and command arguments must not contain NUL bytes"
        return arguments, None

    @staticmethod
    def _clip(text: str) -> str:
        if len(text) <= MAX_TOOL_OUTPUT_CHARS:
            return text
        omitted = len(text) - MAX_TOOL_OUTPUT_CHARS
        return (
            text[:MAX_TOOL_OUTPUT_CHARS]
            + f"\n[tool output truncated; {omitted} characters omitted]"
        )

    async def _log_exception(self, context: str, exc: Exception) -> None:
        try:
            await self.telemetry.log(
                f"{context}: {type(exc).__name__}: {exc}"
            )
        except Exception:
            # Telemetry must not replace the agent's explicit incomplete result.
            pass

    @staticmethod
    def _context_size(messages: list[dict[str, Any]]) -> int:
        return sum(len(str(message)) for message in messages)

    @staticmethod
    def _progress(written_paths: list[str]) -> str:
        paths = ", ".join(dict.fromkeys(written_paths))
        return (
            f"Task incomplete: wrote {paths}; verification and final "
            "completion are pending."
        )

    def _incomplete(
        self,
        state: TaskState,
        reason: str,
        written_paths: list[str],
    ) -> str:
        progress = (
            f" {self._progress(written_paths)}"
            if written_paths
            else " No completed deliverable has been verified."
        )
        state.session.final_message = f"Task incomplete: {reason}.{progress}"
        return state.session.final_message
