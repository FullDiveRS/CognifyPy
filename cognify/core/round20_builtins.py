"""Round 20 — python mirror of the C# Core/Round20Helpers.cs (see
FEATURES2.md): spelling confidence (61), sentence-shape variety (62),
third-party facts (64) and the verbatim-echo audit (67)."""

from __future__ import annotations

import re
from typing import List, Optional, Set, Tuple

_ACKNOWLEDGMENTS = ["noted.", "acknowledged.", "got it.", "understood.", "makes sense."]

_PROMISES = [
    " I also picked up {0} new fact(s) from this.",
    " That's {0} new fact(s) stored for later.",
    " I've added {0} new fact(s) to what I know.",
    " {0} new fact(s) from this are on the shelf now.",
]

_SPLIT = re.compile(r"[ ,.!?;:\"'\-—]+")


def acknowledgment_rotation(counter: int) -> str:
    """FEATURE 62 — deterministic rotation; consecutive teaching turns
    never reuse the same sentence template."""
    return _ACKNOWLEDGMENTS[abs(counter) % len(_ACKNOWLEDGMENTS)]


def promise_for(counter: int, facts: int) -> str:
    """Rotated learning promise; every variant keeps the "new fact"
    marker the double-promise guard relies on."""
    return _PROMISES[abs(counter) % len(_PROMISES)].format(facts)


def explain_fold(original: str, folded: str) -> Optional[str]:
    """FEATURE 61 — name the correction instead of silently fixing it."""
    if (original or "").strip() == (folded or "").strip():
        return None
    a = [w for w in _SPLIT.sub(" ", original.lower()).split() if w]
    b = [w for w in _SPLIT.sub(" ", folded.lower()).split() if w]
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            return f' (I read "{a[i]}" as "{b[i]}")'
    return None


_REMEMBER_THAT = re.compile(r"^remember that\s+(.+)$", re.I)


def parse_remember_that(text: str) -> Optional[str]:
    """FEATURE 64 — "remember that bob is a chef" → teachable sentence."""
    m = _REMEMBER_THAT.match((text or "").strip())
    if not m:
        return None
    clean = m.group(1).strip().rstrip(".!?")
    return clean if len(clean) > 2 else None


_FRAMED_MARKERS = ("you said", "i heard", "i registered", "quoting", "echoing", "i read")


def check_echo(input_text: str, reply: str) -> Optional[Tuple[bool, str]]:
    """FEATURE 67 — an unframed echo of the speaker's own words gets
    honest framing instead of passing as an answer. Returns
    (True, framed_reply) when the reply is an unframed echo, else None."""
    words = [w for w in _SPLIT.sub(" ", reply.lower()).split() if w]
    if len(words) < 6:
        return None
    flat = reply.lower()
    if any(marker in flat for marker in _FRAMED_MARKERS):
        return None
    input_words = set(w for w in _SPLIT.sub(" ", input_text.lower()).split() if w)
    echo_words = sum(1 for w in words if w in input_words)
    if echo_words < len(words) * 0.8:
        return None
    return (True, "I heard you: " + reply)


def store_persons(facts) -> Set[str]:
    """FEATURE 64 helper — the subjects a batch of facts is about."""
    return {f.subject for f in facts}
