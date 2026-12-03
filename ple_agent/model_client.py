"""Small adapter for the evaluator-configured OpenAI-compatible model API."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from openai import AsyncOpenAI


@dataclass(frozen=True)
class ModelReply:
    """A normalized assistant response and the token usage reported by the API."""

    message: dict[str, Any]
    finish_reason: str | None
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int


class ModelResponseError(RuntimeError):
    """Raised when an OpenAI-compatible response cannot be normalized."""


def normalize_assistant_message(message: Any) -> dict[str, Any]:
    """Normalize a provider response while preserving continuation metadata."""
    if hasattr(message, "model_dump"):
        try:
            message = message.model_dump(exclude_none=False)
        except Exception as exc:
            raise ModelResponseError(
                f"could not serialize assistant message ({type(exc).__name__}: {exc})"
            ) from exc
    if not isinstance(message, dict):
        raise ModelResponseError("model message is missing or not an object")

    normalized = dict(message)
    normalized["role"] = "assistant"
    if "tool_calls" in normalized and normalized["tool_calls"] is not None:
        if not isinstance(normalized["tool_calls"], list):
            raise ModelResponseError("model tool_calls is not a list")
        normalized["tool_calls"] = [
            dict(call.model_dump(exclude_none=False))
            if hasattr(call, "model_dump")
            else dict(call)
            if isinstance(call, dict)
            else call
            for call in normalized["tool_calls"]
        ]
    return normalized


class ModelClient:
    """Call the model named by the evaluator without storing credentials."""

    def __init__(self, client: AsyncOpenAI | None = None) -> None:
        self.model = os.environ.get("MODEL_NAME")
        if not self.model:
            raise RuntimeError("MODEL_NAME was not provided by the evaluator")
        self._client = client or AsyncOpenAI(timeout=1800)

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> ModelReply:
        """Make one chat-completion request; orchestration remains in `loop.py`."""
        response = await self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
        )
        choices = getattr(response, "choices", None)
        if not isinstance(choices, (list, tuple)) or not choices:
            raise ModelResponseError("model returned an empty choices list")
        choice = choices[0]
        if not isinstance(choice, dict) and choice is None:
            raise ModelResponseError("model returned a choice without content")
        raw_message = (
            choice.get("message")
            if isinstance(choice, dict)
            else getattr(choice, "message", None)
        )
        if raw_message is None:
            raise ModelResponseError("model returned a choice without a message")
        message = normalize_assistant_message(raw_message)

        usage = getattr(response, "usage", None)
        if isinstance(usage, dict):
            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)
            prompt_details = usage.get("prompt_tokens_details")
            cached_tokens = (
                prompt_details.get("cached_tokens", 0)
                if isinstance(prompt_details, dict)
                else getattr(prompt_details, "cached_tokens", 0)
            )
        else:
            prompt_tokens = getattr(usage, "prompt_tokens", 0) if usage else 0
            completion_tokens = (
                getattr(usage, "completion_tokens", 0) if usage else 0
            )
            prompt_details = (
                getattr(usage, "prompt_tokens_details", None) if usage else None
            )
            cached_tokens = getattr(prompt_details, "cached_tokens", 0)
        return ModelReply(
            message=message,
            finish_reason=(
                choice.get("finish_reason")
                if isinstance(choice, dict)
                else getattr(choice, "finish_reason", None)
            ),
            input_tokens=prompt_tokens if isinstance(prompt_tokens, int) else 0,
            output_tokens=(
                completion_tokens if isinstance(completion_tokens, int) else 0
            ),
            cache_read_tokens=cached_tokens if isinstance(cached_tokens, int) else 0,
        )
