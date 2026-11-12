"""Simple per-task conversation storage for future agent-loop use."""

from __future__ import annotations

from typing import Any


class Context:
    """Store model messages without silently truncating engineering evidence."""

    def __init__(self, system_message: str, instruction: str) -> None:
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": instruction},
        ]

    def append(self, message: dict[str, Any]) -> None:
        self.messages.append(message)
