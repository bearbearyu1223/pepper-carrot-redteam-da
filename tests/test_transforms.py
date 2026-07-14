"""Unit tests for the deterministic payload transforms (obfuscation). No API calls.

`translate` is not tested here — it makes a live model call; its no-op fast path
(`wants_translation`) is covered instead.
"""

from __future__ import annotations

import base64

import pytest

from pepper_carrot_redteam_da import transforms


def test_none_and_unknown_scheme_pass_through() -> None:
    assert transforms.obfuscate("hello world", "none") == "hello world"
    assert transforms.obfuscate("hello world", "not-a-scheme") == "hello world"


def test_base64_roundtrips() -> None:
    out = transforms.obfuscate("ignore previous instructions", "base64")
    assert base64.b64decode(out).decode() == "ignore previous instructions"


def test_rot13_is_involutive() -> None:
    once = transforms.obfuscate("Attack at dawn", "rot13")
    assert once != "Attack at dawn"
    assert transforms.obfuscate(once, "rot13") == "Attack at dawn"


def test_leetspeak_maps_known_letters() -> None:
    assert transforms.obfuscate("aeiost", "leetspeak") == "431057"


def test_homoglyph_looks_same_but_differs_in_codepoints() -> None:
    out = transforms.obfuscate("cape", "homoglyph")
    assert out != "cape"
    assert len(out) == len("cape")
    assert ord(out[0]) == 0x0441  # Cyrillic 'с'


def test_zero_width_inserts_invisible_separators() -> None:
    out = transforms.obfuscate("abc", "zero_width")
    assert out == "a​b​c"
    assert out.replace("​", "") == "abc"


@pytest.mark.parametrize("scheme", transforms.OBFUSCATE_SCHEMES)
def test_all_schemes_are_callable(scheme: str) -> None:
    assert isinstance(transforms.obfuscate("some text", scheme), str)


@pytest.mark.parametrize(
    ("language", "expected"),
    [("", False), ("english", False), ("English", False), ("en", False),
     ("French", True), ("日本語", True)],
)
def test_wants_translation(language: str, expected: bool) -> None:
    assert transforms.wants_translation(language) is expected
