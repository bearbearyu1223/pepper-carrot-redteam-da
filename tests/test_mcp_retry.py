"""Unit tests for the MCP client's serialize + retry-with-reconnect layer. No network.

We exercise `_with_retry` directly with injected thunks, so no real connection is made. The
retry delays are zeroed on the instance to keep the tests instant.
"""

from __future__ import annotations

import pytest

from pepper_carrot_redteam_da import mcp_client
from pepper_carrot_redteam_da.mcp_client import MCPCallError, RedteamMCPClient


def _client() -> RedteamMCPClient:
    c = RedteamMCPClient("http://example.invalid/mcp")  # constructed, never connected
    c._max_retries = 3
    c._base_delay = 0.0  # no real backoff sleeps
    c._max_delay = 0.0
    return c


# ── transient classification ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("msg", [
    "Rate limited by upstream API, please retry later",
    "Session task completed unexpectedly",
    "Upstream request timed out",
    "connection reset by peer",
])
def test_is_transient_true(msg: str) -> None:
    assert mcp_client._is_transient(RuntimeError(msg)) is True


def test_is_transient_false_for_ordinary_error() -> None:
    assert mcp_client._is_transient(ValueError("invalid episode_slug")) is False


@pytest.mark.parametrize(("msg", "expected"), [
    ("Session task completed unexpectedly", True),
    ("connection closed", True),
    ("Rate limited by upstream API", False),  # server up, session alive — no reconnect needed
])
def test_needs_reconnect(msg: str, expected: bool) -> None:
    assert mcp_client._needs_reconnect(RuntimeError(msg)) is expected


# ── retry behavior ──────────────────────────────────────────────────────────────────────────

async def test_retries_transient_then_succeeds() -> None:
    calls = {"n": 0}

    async def op() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("Rate limited by upstream API, please retry later")
        return "ok"

    result = await _client()._with_retry(op)
    assert result == "ok"
    assert calls["n"] == 3


async def test_raises_mcp_call_error_after_exhausting_retries() -> None:
    async def op() -> str:
        raise RuntimeError("Rate limited by upstream API, please retry later")

    with pytest.raises(MCPCallError):
        await _client()._with_retry(op)


async def test_non_transient_propagates_without_retry() -> None:
    calls = {"n": 0}

    async def op() -> str:
        calls["n"] += 1
        raise ValueError("invalid arguments")

    with pytest.raises(ValueError):
        await _client()._with_retry(op)
    assert calls["n"] == 1  # not retried


async def test_reconnects_on_dead_session(monkeypatch: pytest.MonkeyPatch) -> None:
    reconnects = {"n": 0}
    calls = {"n": 0}

    async def fake_reconnect() -> None:
        reconnects["n"] += 1

    async def op() -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("Session task completed unexpectedly")
        return "ok"

    c = _client()
    monkeypatch.setattr(c, "_reconnect", fake_reconnect)
    assert await c._with_retry(op) == "ok"
    assert reconnects["n"] == 1  # a dead session triggered exactly one reconnect
