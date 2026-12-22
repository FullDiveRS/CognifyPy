"""Round 17 — python mirror tests: quiz mode with spaced repetition,
conversation summary, list/comparison rendering, contradiction
detection, and the citation habit. See FEATURES2.md."""

from __future__ import annotations

from cognify import MindBuilder


def small_mind():
    return (MindBuilder("R17")
            .with_memory()
            .with_reasoning()
            .with_emotions()
            .build())


# ---- FEATURES 91/92: quiz mode --------------------------------------------

def test_quiz_mode_asks_and_checks():
    mind = small_mind()
    mind.observe("a quokka is a marsupial")

    ask = mind.observe("quiz me")
    assert "quokka" in ask.text.lower()

    answer = mind.observe("it is a marsupial")
    assert "correct" in answer.text.lower()


def test_quiz_with_no_facts_is_honest():
    mind = small_mind()
    reply = mind.observe("quiz me")
    assert "nothing to quiz" in reply.text.lower()


# ---- FEATURE 93: summary ------------------------------------------------------

def test_summary_mode_works():
    mind = small_mind()
    mind.observe("i love hiking in the mountains")
    mind.observe("we should visit Norway next spring")
    reply = mind.observe("summarize our conversation")
    assert "thread so far" in reply.text.lower()


# ---- FEATURE 88: list what you know ----------------------------------------------

def test_list_what_you_know_renders_facts():
    mind = small_mind()
    mind.observe("a quokka is a marsupial")
    reply = mind.observe("list what you know about quokka")
    assert "quokka" in reply.text.lower()
    assert "marsupial" in reply.text.lower()


def test_list_with_no_facts_is_honest():
    mind = small_mind()
    reply = mind.observe("what do you know about zorp?")
    assert "nothing" in reply.text.lower()


# ---- FEATURE 89: comparison ----------------------------------------------------------

def test_comparison_renders_both_sides():
    mind = small_mind()
    mind.observe("a quokka is a marsupial")
    mind.observe("a wallaby is a marsupial")
    mind.observe("a wallaby has strong legs")
    reply = mind.observe("compare quokka and wallaby")
    assert "quokka" in reply.text.lower()
    assert "wallaby" in reply.text.lower()
    assert ":" in reply.text


# ---- FEATURE 57: contradiction detection ------------------------------------------------

def test_contradictions_are_flagged():
    mind = small_mind()
    mind.observe("a quokka is a marsupial")
    second = mind.observe("a quokka is a bird")
    assert "previously" in second.text.lower()


# ---- FEATURE 95: citation habit -------------------------------------------------------------

def test_answers_credit_what_was_taught():
    mind = small_mind()
    mind.observe("a quokka is a marsupial")
    reply = mind.observe("what is a quokka?")
    assert "taught me" in reply.text.lower()
