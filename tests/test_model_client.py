"""Tests for the model adapter without making a network request."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ple_agent.model_client import ModelClient, ModelResponseError


class FakeMessage:
    def model_dump(self, *, exclude_none: bool) -> dict:
        return {
            "role": "assistant",
            "content": "ready",
            "tool_calls": None if exclude_none else [],
        }


class FakeCompletions:
    def __init__(self) -> None:
        self.request = None

    async def create(self, **request):
        self.request = request
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=FakeMessage(),
                finish_reason="stop",
            )],
            usage=SimpleNamespace(
                prompt_tokens=12,
                completion_tokens=3,
                prompt_tokens_details=SimpleNamespace(cached_tokens=4),
            ),
        )


class ModelClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_complete_normalizes_model_response_and_usage(self) -> None:
        completions = FakeCompletions()
        with patch.dict("os.environ", {"MODEL_NAME": "test-model"}):
            client = ModelClient(
                SimpleNamespace(
                    chat=SimpleNamespace(completions=completions)
                )
            )
        reply = await client.complete([{"role": "user", "content": "hello"}])

        self.assertEqual(completions.request["model"], "test-model")
        self.assertEqual(reply.message["content"], "ready")
        self.assertEqual(reply.finish_reason, "stop")
        self.assertEqual(reply.input_tokens, 12)
        self.assertEqual(reply.output_tokens, 3)
        self.assertEqual(reply.cache_read_tokens, 4)

    async def test_empty_choices_is_explicit_model_response_error(self) -> None:
        class EmptyCompletions:
            async def create(self, **request):
                return SimpleNamespace(choices=[], usage=None)

        with patch.dict("os.environ", {"MODEL_NAME": "test-model"}):
            client = ModelClient(
                SimpleNamespace(
                    chat=SimpleNamespace(completions=EmptyCompletions())
                )
            )

        with self.assertRaisesRegex(ModelResponseError, "empty choices"):
            await client.complete([{"role": "user", "content": "hello"}])

    async def test_missing_message_is_explicit_model_response_error(self) -> None:
        class MissingMessageCompletions:
            async def create(self, **request):
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=None, finish_reason="stop")],
                    usage=None,
                )

        with patch.dict("os.environ", {"MODEL_NAME": "test-model"}):
            client = ModelClient(
                SimpleNamespace(
                    chat=SimpleNamespace(completions=MissingMessageCompletions())
                )
            )

        with self.assertRaisesRegex(ModelResponseError, "without a message"):
            await client.complete([{"role": "user", "content": "hello"}])

    async def test_provider_fields_and_tool_calls_are_preserved(self) -> None:
        class ProviderMessage:
            def model_dump(self, *, exclude_none: bool) -> dict:
                return {
                    "role": "assistant",
                    "content": None,
                    "provider_signature": "gemini-signature",
                    "thought_signature": "thought-signature",
                    "tool_calls": [{
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "bash",
                            "arguments": '{"command":"pwd"}',
                        },
                        "provider_call_metadata": {"part": 3},
                    }],
                }

        class ProviderCompletions:
            async def create(self, **request):
                return SimpleNamespace(
                    choices=[SimpleNamespace(
                        message=ProviderMessage(),
                        finish_reason="tool_calls",
                    )],
                    usage={
                        "prompt_tokens": 8,
                        "completion_tokens": 2,
                        "prompt_tokens_details": {"cached_tokens": 1},
                    },
                )

        with patch.dict("os.environ", {"MODEL_NAME": "gemini-compatible-model"}):
            client = ModelClient(
                SimpleNamespace(
                    chat=SimpleNamespace(completions=ProviderCompletions())
                )
            )

        reply = await client.complete(
            [{"role": "user", "content": "hello"}],
            tools=[{"type": "function", "function": {"name": "bash"}}],
        )

        self.assertEqual(reply.message["role"], "assistant")
        self.assertEqual(reply.message["provider_signature"], "gemini-signature")
        self.assertEqual(reply.message["thought_signature"], "thought-signature")
        self.assertEqual(
            reply.message["tool_calls"][0]["provider_call_metadata"]["part"], 3
        )


if __name__ == "__main__":
    unittest.main()
