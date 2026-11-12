"""Tests for the model adapter without making a network request."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ple_agent.model_client import ModelClient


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


if __name__ == "__main__":
    unittest.main()
