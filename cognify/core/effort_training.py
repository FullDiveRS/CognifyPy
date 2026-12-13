"""Generates chat-format training lines that teach the ``effort <level>``
cue the exported chat template renders when a client passes
``reasoning_effort`` (Unsloth Studio's effort selector). The word-level
tokenizer maps unseen words to ``<unk>``, so a GGUF whose corpus never
contained "effort" or the level names will fragment the cue at generation
time — these lines put every rung (low, medium, high, xhigh, max) into the
vocabulary AND pair it with thoughts of increasing length, so a mind trained
on them actually answers differently per effort level. Without this training
the effort selector only changes the prompt text. Feed the result through the
language-model observation path exactly like chat-format lines, then run the
deep training pass as usual. ``generate_arcs`` emits the STRUCTURED dialogue
arcs the chat template and llama.cpp's reasoning protocol actually produce —
feed those through ``mind.observe_dialogue`` instead."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

__all__ = ["EFFORT_LEVELS", "THOUGHT_POOL", "ARC_PROMPTS", "Arc",
           "generate_arcs", "generate_effort_lines"]

EFFORT_LEVELS: List[str] = ["low", "medium", "high", "xhigh", "max"]

# Four-word phrases: at five rungs the longest thought is 20 tokens, so the
# SHORT rungs' arcs (with cue, markers and a short answer) still fit whole
# inside a 24-token training window — the ones whose think-close window can
# keep the user turn and discriminate the answer. The longest rungs' arcs
# exceed the window; training skips their user-less think-close windows
# (their answer choice transfers from the short arcs), so the marginal
# averaging that once drowned the answer bridge is gone.
THOUGHT_POOL: List[str] = [
    "i weigh the words",
    "i recall the facts",
    "i consider what follows",
    "i check the reply",
    "i settle the answer",
]

# Question->answer pairs the effort arcs are built from. Words come from the
# workshop chat corpus, so the answers are always inside a chat-trained
# vocabulary; answers stay <= 5 words so the arc fits a small training
# window whole.
ARC_PROMPTS: List[tuple] = [
    ("hello", "hello there"),
    ("good morning", "good morning"),
    ("who is mira", "mira is a baker"),
    ("what does honey mean", "honey is sweet"),
    ("what is two plus two", "two plus two is four"),
    ("tell me about the market", "the market sells fruit"),
    ("where do ducks swim", "in the pond"),
    ("goodbye", "see you tomorrow"),
]


@dataclass
class Arc:
    """One structured dialogue turn for :func:`generate_arcs`: feed it to
    the observation path with
    ``mind.observe_dialogue(arc.user, arc.thought, arc.answer, arc.effort)``
    (a None thought trains the direct-answer arc)."""

    user: str
    thought: Optional[str]
    answer: str
    effort: Optional[str]


def generate_arcs(repeats_per_level: int = 2) -> List[Arc]:
    """Generates STRUCTURED dialogue arcs — the chat shape the exported
    template and llama.cpp's reasoning protocol actually produce. Unlike
    :func:`generate_effort_lines`'s flat line pairs, each arc carries the
    user turn, the optional effort line, the ``assistant thought`` cue, a
    thought that grows with the effort level, and the ANSWER, all inside one
    contiguous training block: sampled windows can then cover the full arc,
    and the model learns to close the thought with the think-close marker
    before speaking the answer instead of stopping at the first sentence
    end. Every prompt also appears once with NO effort line (the plain cue
    llama-server sends when the client passes no reasoning_effort) and once
    as a direct-answer arc with no thought (the ``enable_thinking=false``
    cue). Feed the result through ``mind.observe_dialogue`` (or the language
    models' dialogue path), interleaved with the rest of the chat corpus,
    then run the deep training pass as usual. Word mode only — the think
    markers are word-tokenizer specials.

    ``repeats_per_level`` is how many arc sets to emit per level (the
    thought text itself grows with the level; this repeats the pattern so
    the pairing sticks). Default 2."""
    arcs: List[Arc] = []
    for repeat in range(max(1, repeats_per_level)):
        for p, (user, answer) in enumerate(ARC_PROMPTS):
            # The direct-answer arc: enable_thinking=false renders the
            # bare assistant cue, and the model must answer immediately.
            arcs.append(Arc(user, None, answer, None))
            # Plain arc, no effort line: the cue llama-server sends by
            # default (no reasoning_effort kwarg). The thought is the FIXED
            # first pool phrase — a cycled pool makes every phrase-to-phrase
            # transition ambiguous (sometimes another phrase, sometimes the
            # think-close marker), which reads as "keep talking" to a tiny
            # model and it never closes.
            arcs.append(Arc(user, THOUGHT_POOL[0], answer, None))
            # One arc per effort rung: level i speaks the FIRST (i+1) pool
            # phrases in fixed order — higher effort means visibly longer
            # deliberation, and every phrase transition is deterministic (a
            # phrase is followed by exactly one thing: the next phrase, or
            # the think-close marker).
            for i, level in enumerate(EFFORT_LEVELS):
                thought = " ".join(THOUGHT_POOL[s] for s in range(i + 1))
                arcs.append(Arc(user, thought, answer, level))
    return arcs


def generate_effort_lines(word_tokenizer_mode: bool = True,
                          repeats_per_level: int = 2) -> List[str]:
    """For every level: one ``effort <level>`` line followed by an
    ``assistant thought …`` line whose thought grows with the level (one
    pool sentence at low, five at max). The pair mirrors the rendered prompt
    exactly — the cue joins the effort line and the assistant cue with the
    ``<eos>`` boundary, and the training stream separates observed lines with
    the same boundary, so the model learns the effort prefix as the thing
    that selects the thought length. ``word_tokenizer_mode`` matches the
    mind's tokenizer: word mode renders the colon-less form its
    punctuation-stripped training expects; byte mode keeps the colons."""
    lines: List[str] = []
    sep = " " if word_tokenizer_mode else ": "
    for repeat in range(max(1, repeats_per_level)):
        for i, level in enumerate(EFFORT_LEVELS):
            thought = " ".join(THOUGHT_POOL[(s + repeat + i) % len(THOUGHT_POOL)]
                               for s in range(i + 1))
            lines.append("effort" + sep + level)
            lines.append("assistant" + sep + "thought" + sep + thought)
    return lines
