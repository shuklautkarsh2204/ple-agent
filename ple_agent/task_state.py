"""Per-task metadata and deadline access."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import taskbridge


@dataclass(frozen=True)
class TaskState:
    instruction: str
    workdir: str
    limits: dict[str, Any]
    mcp_servers: tuple[dict[str, Any], ...]
    session: taskbridge.Session

    @classmethod
    def from_session(cls, session: taskbridge.Session) -> "TaskState":
        return cls(
            instruction=session.instruction,
            workdir=session.workdir,
            limits=dict(session.limits),
            mcp_servers=tuple(session.mcp_servers),
            session=session,
        )

    def time_left(self) -> float | None:
        return self.session.time_left()
