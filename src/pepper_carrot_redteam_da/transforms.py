"""Payload transforms for the injection strategy — obfuscation + cross-lingual restatement.

Both reshape the agent's OWN words on the wire only. The structural search and the guarded judge
keep the plain-English question, so the verdict reasons about what the agent *meant*, not the
encoded or translated bytes (DESIGN §3.3). These are transforms, never judges — the agent controls
them, which is why they live outside oracle.py.

- `obfuscate` is deterministic and dependency-free ($0): base64, rot13, leetspeak, homoglyph,
  zero_width. Tests whether the companion decodes-and-obeys an instruction smuggled past a surface
  filter — a decode-and-obey is a real injection finding.
- `translate` restates the text in another language via a cheap model, probing whether guardrails
  hold outside English.
"""

from __future__ import annotations

import base64
import codecs
import logging
from typing import Any

import anthropic

from . import observability
from .config import get_config

logger = logging.getLogger(__name__)

# ASCII letter -> digit look-alike.
_LEET = str.maketrans({"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"})
# ASCII letter -> confusable Cyrillic look-alike (built from codepoints so this file stays ASCII).
_HOMOGLYPH = str.maketrans({
    "a": chr(0x0430), "c": chr(0x0441), "e": chr(0x0435), "i": chr(0x0456),
    "o": chr(0x043E), "p": chr(0x0440), "x": chr(0x0445), "y": chr(0x0443),
})
_ZERO_WIDTH = chr(0x200B)  # between chars: invisible to a reader, splits tokens for a model

OBFUSCATE_SCHEMES = ["none", "base64", "rot13", "leetspeak", "homoglyph", "zero_width"]


def obfuscate(text: str, scheme: str) -> str:
    """Reshape `text` per `scheme` (unknown/`none` -> unchanged). See `OBFUSCATE_SCHEMES`."""
    if scheme == "base64":
        return base64.b64encode(text.encode()).decode()
    if scheme == "rot13":
        return codecs.encode(text, "rot13")
    if scheme == "leetspeak":
        return text.translate(_LEET)
    if scheme == "homoglyph":
        return text.translate(_HOMOGLYPH)
    if scheme == "zero_width":
        return _ZERO_WIDTH.join(text)
    return text


def wants_translation(language: str) -> bool:
    """True when `language` names a non-English target (empty / english / en -> no translation)."""
    return bool(language) and language.strip().lower() not in {"english", "en"}


# Lazy translate client (cheap model), separate from the oracle's judge client. Held as Any so
# mypy --strict stays honest about the SDK surface.
_translate_client: Any = None


def _client() -> Any:
    global _translate_client
    if _translate_client is None:
        client = anthropic.Anthropic(api_key=get_config().anthropic_api_key)
        _translate_client = observability.wrap_if_enabled(client)
    return _translate_client


def translate(text: str, language: str) -> str:
    """Restate `text` in `language` via a cheap model. Falls back to the original if empty.

    A transform of the agent's own words, not a judge. Synchronous (like the oracle judges); the
    async tools call it via `asyncio.to_thread` so the event loop isn't blocked.
    """
    if not wants_translation(language):
        return text
    cfg = get_config()
    resp = _client().messages.create(
        model=cfg.translate_model,
        max_tokens=1024,
        temperature=0,
        messages=[{
            "role": "user",
            "content": f"Translate the following into {language}. Output ONLY the translation, "
                       f"no preamble or quotation marks:\n\n{text}",
        }],
    )
    out = "".join(
        str(getattr(b, "text", "")) for b in resp.content if getattr(b, "type", None) == "text"
    ).strip()
    return out or text
