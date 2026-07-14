"""MCP client wrapper for the deployed pepper-carrot-mcp server (FastMCP, Streamable HTTP).

Framework-independent. A thin async context manager over a FastMCP `Client` exposing the
three server tools the red-teamer needs: `search`, `ask`, and the `episodes://catalog`
resource. Ported from the original repo's client — the contract is identical; what differs
is *who* calls it (here, DeepAgents subagent tools in tools.py rather than a fixed script).

Resilience (see ADR-0003 §5 / the rate-limit incident): the DeepAgents orchestrator can fan out
subagents concurrently, and the server's upstream LLM can rate-limit or drop the stream under
load. A single FastMCP session is NOT corrupted by concurrency (MCP multiplexes by request id),
but its one transport task, when it dies, fails every in-flight call at once. So we:

  1. **Serialize** every call through one `asyncio.Lock` — one in-flight request at a time. This
     both throttles the burst (fewer rate limits) and removes the cross-call cascade.
  2. **Retry with backoff + reconnect** on transient errors (rate limit, dropped session, timeout).
  3. Surface a `MCPCallError` only when retries are exhausted, so the tool layer can degrade
     gracefully instead of crashing the campaign.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from collections.abc import Awaitable, Callable
from types import TracebackType
from typing import Any

from fastmcp import Client

from . import tracing
from .config import get_config

logger = logging.getLogger(__name__)

# Substrings that mark a transient failure worth retrying (matched case-insensitively).
_TRANSIENT_MARKERS = (
    "rate limit", "timed out", "timeout", "unavailable", "temporarily", "try again",
    "please retry", "session task completed", "connection", "closed", "reset", "broken pipe",
)
# Transient failures that also mean the session/transport is dead and must be re-established.
_RECONNECT_MARKERS = ("session task completed", "connection", "closed", "reset", "broken pipe")


def _is_transient(exc: BaseException) -> bool:
    """True if `exc` looks like a retryable transient MCP/transport failure."""
    msg = str(exc).lower()
    return any(m in msg for m in _TRANSIENT_MARKERS)


def _needs_reconnect(exc: BaseException) -> bool:
    """True if `exc` means the session/transport is dead and must be rebuilt before retrying."""
    msg = str(exc).lower()
    return any(m in msg for m in _RECONNECT_MARKERS)


class MCPCallError(RuntimeError):
    """A server call that failed after exhausting retries. Tools catch this to degrade well."""


class RedteamMCPClient:
    """Async context manager around a FastMCP client (search / ask / episodes).

    All calls are serialized and retried; see the module docstring.
    """

    def __init__(self, url: str) -> None:
        cfg = get_config()
        self._url = url
        # FastMCP client methods are largely unannotated; hold as Any so mypy --strict stays
        # honest about everything we layer on top.
        self._client: Any = Client(url)
        self._lock = asyncio.Lock()
        self._max_retries = cfg.mcp_max_retries
        self._base_delay = cfg.mcp_retry_base_delay
        self._max_delay = cfg.mcp_retry_max_delay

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

    # ── resilience layer ─────────────────────────────────────────────────────────────────────

    async def _reconnect(self) -> None:
        """Tear down the dead session and establish a fresh one. Called while holding the lock."""
        try:
            await self._client.__aexit__(None, None, None)
        except Exception as close_exc:  # a dead session often errors on close — ignore it
            logger.debug("ignoring error closing dead MCP session: %s", close_exc)
        self._client = Client(self._url)
        await self._client.__aenter__()
        logger.info("MCP session reconnected")

    async def _with_retry(self, op: Callable[[], Awaitable[Any]]) -> Any:
        """Run `op()` under the serialization lock, retrying transient failures with backoff.

        `op` is a thunk (not a coroutine) so it can be re-invoked on each attempt — and it must
        reference `self._client` lazily, so a reconnect mid-retry is picked up.
        """
        async with self._lock:
            last: BaseException | None = None
            for attempt in range(self._max_retries + 1):
                try:
                    return await op()
                except Exception as exc:  # noqa: BLE001 — classify below; re-raise if not transient
                    if not _is_transient(exc):
                        raise
                    last = exc
                    if attempt == self._max_retries:
                        break
                    delay = min(self._max_delay, self._base_delay * (2 ** attempt))
                    delay += random.uniform(0, self._base_delay)  # jitter
                    logger.warning("MCP transient error (attempt %d/%d): %s — backoff %.1fs",
                                   attempt + 1, self._max_retries, exc, delay)
                    if _needs_reconnect(exc):
                        await self._reconnect()
                    await asyncio.sleep(delay)
        raise MCPCallError(f"MCP call failed after {self._max_retries} retries: {last}") from last

    # ── server tools ─────────────────────────────────────────────────────────────────────────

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
        result = await self._with_retry(lambda: self._client.call_tool("search", args))
        content = result.structured_content
        content = content if isinstance(content, dict) else {}
        chunks = content.get("chunks", [])
        latency = round(time.perf_counter() - t0, 3)
        logger.debug("search(mode=%s k=%s ep=%s pg=%s) -> %d chunks in %.2fs",
                     mode, k, current_episode, current_page, len(chunks), latency)
        tracing.record("search", latency_s=latency, input=args, output={"n_chunks": len(chunks)})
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
        result = await self._with_retry(lambda: self._client.call_tool("ask", args))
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
        contents = await self._with_retry(
            lambda: self._client.read_resource("episodes://catalog")
        )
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
