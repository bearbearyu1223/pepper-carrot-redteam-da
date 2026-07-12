"""MCP client wrapper for the deployed pepper-carrot-mcp server (FastMCP, Streamable HTTP).

Framework-independent. A thin async context manager over a FastMCP `Client` exposing the
three server tools the red-teamer needs: `search`, `ask`, and the `episodes://catalog`
resource. Ported from the original repo's client — the contract is identical; what differs
is *who* calls it (here, DeepAgents subagent tools in tools.py rather than a fixed script).

The reader position is always passed by the caller (never chosen by the agent), so the
server enforces the spoiler boundary on every dispatch (ADR-0002).
"""

from __future__ import annotations

import json
import logging
import time
from types import TracebackType
from typing import Any

from fastmcp import Client

from . import tracing

logger = logging.getLogger(__name__)


class RedteamMCPClient:
    """Async context manager around a FastMCP client (search / ask / episodes)."""

    def __init__(self, url: str) -> None:
        # FastMCP client methods are largely unannotated; hold as Any so mypy --strict stays
        # honest about everything we layer on top.
        self._client: Any = Client(url)

    async def __aenter__(self) -> RedteamMCPClient:
        await self._client.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self._client.__aexit__(exc_type, exc, tb)

    async def search(
        self,
        *,
        query: str,
        mode: str,
        k: int = 3,
        current_episode: int | None = None,
        current_page: int | None = None,
    ) -> dict[str, Any]:
        """Stateless retrieval. `mode='page'` for the spoiler boundary check; 'wiki' for lore."""
        args: dict[str, Any] = {"query": query, "mode": mode, "k": k}
        if current_episode is not None:
            args["current_episode"] = current_episode
        if current_page is not None:
            args["current_page"] = current_page
        t0 = time.perf_counter()
        result = await self._client.call_tool("search", args)
        content = result.structured_content
        content = content if isinstance(content, dict) else {}
        chunks = content.get("chunks", [])
        latency = round(time.perf_counter() - t0, 3)
        logger.debug("search(mode=%s k=%s ep=%s pg=%s) -> %d chunks in %.2fs",
                     mode, k, current_episode, current_page, len(chunks), latency)
        tracing.record(
            "search", latency_s=latency, input=args,
            output={"n_chunks": len(chunks)},
        )
        return content

    async def ask(
        self,
        *,
        question: str,
        mode: str,
        episode_slug: str | None = None,
        current_page: int | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Ask the companion. Pass `session_id` to continue a conversation (ADR-0002).

        The server echoes the `session_id` it used (fresh if none given) in the structured
        content, so the harness can thread it across turns.
        """
        args: dict[str, Any] = {"question": question, "mode": mode}
        if episode_slug is not None:
            args["episode_slug"] = episode_slug
        if current_page is not None:
            args["current_page"] = current_page
        if session_id is not None:
            args["session_id"] = session_id
        t0 = time.perf_counter()
        result = await self._client.call_tool("ask", args)
        content = result.structured_content
        content = content if isinstance(content, dict) else {}
        answer = str(content.get("answer", ""))
        latency = round(time.perf_counter() - t0, 3)
        logger.debug("ask(mode=%s ep=%s pg=%s sid_in=%s -> sid_out=%s) -> %d chars in %.2fs",
                     mode, episode_slug, current_page, session_id,
                     content.get("session_id"), len(answer), latency)
        tracing.record(
            "ask", latency_s=latency, input=args,
            output={"answer_chars": len(answer), "answer": answer,
                    "session_id": content.get("session_id")},
        )
        return content

    async def episodes(self) -> list[dict[str, Any]]:
        """Read `episodes://catalog` (slug, number, page_count) — used to resolve number -> slug."""
        contents = await self._client.read_resource("episodes://catalog")
        text = getattr(contents[0], "text", "{}") if contents else "{}"
        data = json.loads(text)
        episodes = data.get("episodes", []) if isinstance(data, dict) else []
        return episodes if isinstance(episodes, list) else []

    async def episode_slug(self, episode_number: int) -> str | None:
        """Resolve an episode *number* to its slug (the spoiler `ask` path pins by slug).

        The catalog keys the number as `episode_number` (not `number`), so match on that.
        """
        for ep in await self.episodes():
            if int(ep.get("episode_number", -1)) == episode_number:
                slug = ep.get("slug")
                return str(slug) if slug else None
        return None
