"""Round 10, FEATURES 21+22 — input repair (python mirror).

fold_typos: unknown input tokens (>= 4 chars) fold to a known vocabulary
neighbor at Damerau-Levenshtein distance <= 1, so "helo" still finds the
greeting arc; nonsense at distance >= 2 stays untouched (never invents).

try_explain_morphology: decompose an unknown word into known morphemes
(un + happy, happy + ness, un + happy + ness) and answer from the parts
when the whole is unknown. Returns None when nothing decomposes.
"""

from __future__ import annotations

from typing import Callable, Optional, Set

_PREFIXES = (("un", "not"), ("dis", "not"), ("non", "not"),
             ("re", "again"), ("mis", "wrongly"))
_SUFFIXES = (("ness", "the state of being"), ("less", "without"),
             ("ful", "full of"), ("ly", "in a ... way"),
             ("er", "one who"), ("ing", "the act of"))


def damerau_levenshtein(a: str, b: str) -> int:
    n, m = len(a), len(b)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[n][m]


def _preserve_case(raw: str, folded: str) -> str:
    if raw and raw[0].isupper():
        return folded[0].upper() + folded[1:]
    return folded


def fold_typos(text: str, known: Set[str]) -> str:
    """Folds unknown tokens (>= 4 chars) to a known neighbor at distance 1."""
    if not text or not text.strip() or not known:
        return text
    tokens = text.split(" ")
    for i, token in enumerate(tokens):
        raw = token.strip(",.!?:;\"'")
        if len(raw) < 4 or raw.lower() in known:
            continue
        best: Optional[str] = None
        for word in known:
            if abs(len(word) - len(raw)) > 1:
                continue
            if damerau_levenshtein(raw.lower(), word) <= 1 and (best is None or len(word) < len(best)):
                best = word
        if best is not None:
            tokens[i] = token.replace(raw, _preserve_case(raw, best))
    return " ".join(tokens)


def try_explain_morphology(word: str,
                           meaning_of: Callable[[str], Optional[str]]) -> Optional[str]:
    """Answers an unknown word from known morphemes, or None."""
    if len(word) < 5:
        return None
    lower = word.lower()

    for prefix, gloss in _PREFIXES:            # single morpheme: prefix
        if lower.startswith(prefix) and len(lower) - len(prefix) >= 3:
            stem_meaning = meaning_of(lower[len(prefix):])
            if stem_meaning is not None:
                return f"{lower} means {gloss} {stem_meaning}"
    for suffix, gloss in _SUFFIXES:            # single morpheme: suffix
        if lower.endswith(suffix) and len(lower) - len(suffix) >= 3:
            stem_meaning = meaning_of(lower[:-len(suffix)])
            if stem_meaning is not None:
                return f"{lower} means {gloss} ({stem_meaning})"
    for prefix, p_gloss in _PREFIXES:          # BOTH: un + happy + ness
        if not lower.startswith(prefix):
            continue
        head = lower[len(prefix):]
        for suffix, s_gloss in _SUFFIXES:
            if head.endswith(suffix) and len(head) - len(suffix) >= 3:
                core_meaning = meaning_of(head[:-len(suffix)])
                if core_meaning is not None:
                    return f"{lower} means {p_gloss} {s_gloss} ({core_meaning})"
    return None
