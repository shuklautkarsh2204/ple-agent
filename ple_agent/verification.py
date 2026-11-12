"""Small, explicit checks for files produced in the task container."""

from __future__ import annotations

from dataclasses import dataclass

import taskbridge


@dataclass(frozen=True)
class FileCheck:
    path: str
    exists: bool
    size_bytes: int
    error: str | None = None


async def check_file(session: taskbridge.Session, path: str) -> FileCheck:
    """Check that a regular file can be read through the evaluator protocol."""
    try:
        data = await session.read_file(path)
    except (taskbridge.TaskError, taskbridge.Cancelled) as exc:
        return FileCheck(path, False, 0, str(exc))
    return FileCheck(path, True, len(data))
