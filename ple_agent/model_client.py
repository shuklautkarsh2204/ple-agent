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
        choice = response.choices[0]
        usage = response.usage
        prompt_details = getattr(usage, "prompt_tokens_details", None)
        return ModelReply(
            message=choice.message.model_dump(exclude_none=True),
            finish_reason=choice.finish_reason,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            cache_read_tokens=(
                getattr(prompt_details, "cached_tokens", 0) or 0
                if prompt_details
                else 0
            ),
        )
