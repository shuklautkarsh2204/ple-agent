"""Thin wrappers around evaluator progress and token-usage messages."""

from __future__ import annotations

import taskbridge


class Telemetry:
    def __init__(self, session: taskbridge.Session) -> None:
        self.session = session

    async def log(self, message: str) -> None:
        await self.session.log(message)

    async def usage(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int = 0,
    ) -> None:
        await self.session.usage(
            model, input_tokens, output_tokens, cache_read_tokens
        )
