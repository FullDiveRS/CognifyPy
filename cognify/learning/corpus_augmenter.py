"""Small-corpus data augmentation — the missing training methods, as
deterministic string transforms over one sentence. Mirrors the C#
``Cognify.Learning.CorpusAugmenter``:

* **Synonym replacement** — words swap with their synonym from the
  supplied table (fed from the corpus's ``#synonym a = b`` directives),
  applied in both directions, at ANY word length (taught pairs are
  deliberate — greetings are exactly the short words a corpus teaches).
* **Noise injection** — a character swap, a dropped character, a duplicated
  character or a dropped word.
* **Span masking** — one word becomes ``<unk>``, a denoising target.

Every transform returns None when the sentence is too short to survive it.
The transform chosen for copy i of a sentence is DETERMINISTIC (seeded by
the sentence + copy index), so a re-run reproduces the same augmented
stream. Back-translation is deliberately not implemented: without a
second-language pivot model it would be paraphrase guessing, not
back-translation — see the FinoNext roadmap.
"""
from __future__ import annotations

import random
import re
from typing import Dict, List, Optional, Tuple

_WHITESPACE = re.compile(r"\s+")
_MIN_WORD_LENGTH = 3

_METHODS: Tuple[str, str, str, str, str] = (
    "synonym", "noise", "mask", "crop", "punct")


def variant(sentence: str, copy: int,
            synonyms: Optional[Dict[str, str]] = None,
            seed: int = 0) -> Optional[str]:
    """One augmented variant of ``sentence`` for copy index ``copy`` (the
    method cycles synonym → noise → mask), or None when the sentence cannot
    carry it."""
    if not sentence or not sentence.strip():
        return None
    words: List[str] = _WHITESPACE.sub(" ", sentence.strip()).split(" ")
    if len(words) < 2:
        return None

    rng = random.Random(_hash(sentence) * 31 + copy * 7919 + seed)
    method = _METHODS[copy % len(_METHODS)]
    if method == "synonym":
        return _synonym_swap(words, synonyms, rng)
    if method == "noise":
        return _noise_inject(words, rng)
    if method == "mask":
        return _mask_span(words, rng)
    if method == "crop":
        return _crop_edge(words, rng)
    return _punct_variation(words, rng)


def _synonym_swap(words: List[str], synonyms: Optional[Dict[str, str]],
                  rng: random.Random) -> Optional[str]:
    if not synonyms:
        return None
    any_swap = False
    for i, word in enumerate(words):
        probe = word.strip(",.!?:;").lower()
        alt = synonyms.get(probe)
        if not probe or alt is None or rng.random() > 0.6:
            continue
        words[i] = alt if probe == word.lower() else word.replace(probe, alt)
        any_swap = True
    return " ".join(words) if any_swap else None


def _noise_inject(words: List[str], rng: random.Random) -> Optional[str]:
    candidates = [i for i, w in enumerate(words) if len(w) >= _MIN_WORD_LENGTH]
    can_drop_word = len(words) >= 3
    if not candidates and not can_drop_word:
        return None
    op = rng.randrange(4)
    if op == 0 and candidates:            # adjacent-char swap
        i = rng.choice(candidates)
        c = list(words[i])
        j = rng.randrange(len(c) - 1)
        c[j], c[j + 1] = c[j + 1], c[j]
        words[i] = "".join(c)
    elif op == 1 and candidates:          # dropped char
        i = rng.choice(candidates)
        j = rng.randrange(len(words[i]))
        words[i] = words[i][:j] + words[i][j + 1:]
    elif op == 2 and candidates:          # duplicated char
        i = rng.choice(candidates)
        j = rng.randrange(len(words[i]))
        words[i] = words[i][:j] + words[i][j] + words[i][j:]
    elif can_drop_word:                   # dropped word
        w = rng.randrange(len(words))
        words = words[:w] + words[w + 1:]
    else:
        return None
    return " ".join(words)


def _mask_span(words: List[str], rng: random.Random) -> Optional[str]:
    candidates = [i for i, w in enumerate(words) if len(w) >= _MIN_WORD_LENGTH]
    if not candidates:
        return None
    words[rng.choice(candidates)] = "<unk>"
    return " ".join(words)


def _crop_edge(words: List[str], rng: random.Random) -> Optional[str]:
    """Drop the first or last word (≥ 2 words required) — trains completion
    from a partial cue, the situation every chat prompt is in."""
    if len(words) < 2:
        return None
    w = 0 if rng.randrange(2) == 0 else len(words) - 1
    return " ".join(words[:w] + words[w + 1:])


def _punct_variation(words: List[str], rng: random.Random) -> Optional[str]:
    """Strip a trailing period or add one — meaning decoupled from the exact
    surface ending. Returns None when nothing changes (already bare)."""
    last = words[-1]
    if len(last) > 1 and last[-1] in "!?.,;:":
        stripped = last.rstrip(".,!?;:")
        if not stripped:
            return None
        words[-1] = stripped
        return " ".join(words)
    words[-1] = last + "."
    return " ".join(words)


def _hash(s: str) -> int:
    h = 17
    for c in s:
        h = (h * 31 + ord(c)) & 0xFFFFFFFF
    return h if h < 0x80000000 else h - 0x100000000
