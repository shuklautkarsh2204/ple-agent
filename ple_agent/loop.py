"""Agent-loop interface; no autonomous reasoning loop is implemented yet."""

from __future__ import annotations

from typing import Any, Protocol


class AgentLoop(Protocol):
    """Interface for the future model/tool orchestration loop."""

    async def run(self, state: Any) -> str:
        """Run a task and return its final summary."""
        ...
