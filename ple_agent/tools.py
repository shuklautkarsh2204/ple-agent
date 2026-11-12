"""Task-container operations and task-provided MCP client access."""

from __future__ import annotations

from typing import Any

import taskbridge


class TaskTools:
    """Expose only the tools authorized by the active task session."""

    def __init__(self, session: taskbridge.Session) -> None:
        self.session = session

    async def exec(self, command: str, timeout_sec: int = 120) -> dict[str, Any]:
        return await self.session.exec(command, timeout_sec)

    async def read_file(self, path: str) -> bytes:
        return await self.session.read_file(path)

    async def write_file(
        self, path: str, content: bytes | str, append: bool = False
    ) -> int:
        return await self.session.write_file(path, content, append)

    async def http(
        self,
        url: str,
        method: str = "POST",
        headers: dict[str, str] | None = None,
        body: bytes = b"",
        timeout_sec: int = 120,
    ) -> dict[str, Any]:
        return await self.session.http(
            url, method, headers, body, timeout_sec
        )

    def mcp_client(self, server_name: str) -> taskbridge.MCPClient:
        """Create a client only for an MCP server advertised in this task."""
        server = next(
            (
                item
                for item in self.session.mcp_servers
                if item.get("name") == server_name
            ),
            None,
        )
        if server is None or not isinstance(server.get("url"), str):
            raise ValueError(f"task has no MCP server named {server_name!r}")
        return taskbridge.MCPClient(
            self.session, server["url"], client="ple-agent"
        )
