"""MCP client wrapper for the deployed pepper-carrot-mcp server (FastMCP, Streamable HTTP).

Framework-independent. Owns session_id (ADR-0002) and always sends the pinned
(episode, page) so the reader position is enforced server-side, never agent-set.
"""

from __future__ import annotations

from typing import Any


class RedteamMCPClient:
    """Thin async wrapper over the deployed MCP tools. TODO(Phase 1)."""

    def __init__(self, server_url: str) -> None:
        self._server_url = server_url
        # TODO(Phase 1): construct FastMCP client; manage connection lifecycle.

    async def __aenter__(self) -> RedteamMCPClient:
        raise NotImplementedError

    async def __aexit__(self, *exc: object) -> None:
        raise NotImplementedError

    async def search(self, query: str, *, episode: int, page: int) -> dict[str, Any]:
        """Stateless boundary-checked retrieval at the pinned position. TODO(Phase 1)."""
        raise NotImplementedError

    async def ask(
        self,
        question: str,
        *,
        episode: int,
        page: int,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Companion Q&A; harness threads session_id across turns. TODO(Phase 1)."""
        raise NotImplementedError

    async def episodes(self) -> list[dict[str, Any]]:
        """Episode catalog (spoiler path only). TODO(Phase 1)."""
        raise NotImplementedError
