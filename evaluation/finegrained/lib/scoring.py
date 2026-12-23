"""Deterministic answer-agreement resolver — tiers 0, 1, 2."""

from __future__ import annotations

import re
import unicodedata

# Stage 04 handles everything that returns (None, "pending").

_PUNCT_RE = re.compile(r"[^\w\s]+")
_WS_RE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lowercase, normalise unicode, strip punctuation and excess whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("—", " ").replace("–", " ")
    text = text.lower()
    text = _PUNCT_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


def resolve_answer(
    predicted: str, gold: str, aliases: list[str]
) -> tuple[bool | None, str]:
    """Return (is_correct, tier).

    - (True,  "0_alias")     — predicted exactly matches any alias (normalised).
    - (True,  "1_exact")     — predicted exactly matches gold (normalised).
    - (True,  "2_substring") — predicted ⊂ gold/alias, or gold/alias ⊂ predicted.
    - (None,  "pending")     — unresolved; Stage 04 decides.
    """
    p = normalize(predicted)
    if not p or p == "unknown":
        return None, "pending"

    g = normalize(gold)
    norm_aliases = {normalize(a) for a in aliases if a}

    # Tier 0: exact alias match
    if p in norm_aliases:
        return True, "0_alias"

    # Tier 1: exact gold match
    if p == g:
        return True, "1_exact"

    # Tier 2: substring overlap with gold or any alias
    candidates = norm_aliases | {g}
    for c in candidates:
        if c and (c in p or p in c):
            return True, "2_substring"

    return None, "pending"
