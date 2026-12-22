"""Round 13 — python mirror tests: knowledge boundaries, calendar awareness,
emotion-aware style, dream journal (see FEATURES.md and the C# Round13Tests
for the source of truth)."""

from __future__ import annotations

from datetime import datetime

from cognify import MindBuilder


def small_mind():
    return (MindBuilder("R13")
            .with_memory()
            .with_reasoning()
            .with_emotions()
            .build())


# ---- FEATURE 19: knowledge boundaries ---------------------------------------

def test_unknown_lookup_questions_get_an_honest_boundary():
    mind = small_mind()
    reply = mind.observe("what is a quokka?")
    assert "don't actually know" in reply.text.lower()
    assert "quokka" in reply.text.lower()


def test_taught_facts_still_win_over_the_boundary():
    mind = small_mind()
    mind.train_all(["a quokka is a small Australian marsupial"])
    reply = mind.observe("what is a quokka?")
    assert "don't actually know" not in reply.text.lower()
    assert "marsupial" in reply.text.lower()


def test_boundary_yields_to_trained_dialogues():
    mind = small_mind()
    mind.train_all(["#dialog what is cognify | a small mind, built from scratch"])
    reply = mind.observe("what is cognify")
    assert "built from scratch" in reply.text


def test_mean_questions_stay_with_morphology():
    mind = small_mind()
    mind.train_all(["#vocab happy = feeling glad and pleased"])
    reply = mind.observe("what does unhappiness mean")
    assert "happy" in reply.text.lower()


# ---- FEATURE 49: calendar awareness --------------------------------------------

def test_date_questions_are_answered_from_the_clock():
    mind = small_mind()
    mind.clock = lambda: datetime(2026, 12, 19, 10, 0, 0)
    reply = mind.observe("what day is it today?")
    assert "today is Saturday, December 19, 2026" in reply.text


# ---- FEATURE 51: dream journal -----------------------------------------------

def test_dreams_are_journaled_and_visitable():
    mind = small_mind()
    assert mind.dream_journal.count == 0
    assert "haven't dreamed yet" in mind.observe("what did you dream about?").text

    mind.train_all(["#dialog say the night sky | the night sky over the harbour"])
    mind.dream(4)
    assert mind.dream_journal.count == 1

    reply = mind.observe("what did you dream about?")
    assert "my last dream" in reply.text.lower()
    assert "night sky" in reply.text.lower()
    assert mind.recent_dreams(3)


# ---- FEATURE 44: emotion-aware style ---------------------------------------------

def test_replies_bend_toward_the_speaker_feeling():
    sad = small_mind()
    sad_reply = sad.observe("I am so sad and lonely today, I keep crying over the loss")
    assert sad_reply.text.startswith("I'm sorry")

    glad = small_mind()
    glad_reply = glad.observe("I am elated and thrilled, this is absolutely wonderful news!")
    assert glad_reply.text.startswith("That's wonderful!")

    calm = small_mind()
    calm_reply = calm.observe("tell me about the weather")
    assert not calm_reply.text.startswith("I'm sorry")
    assert not calm_reply.text.startswith("That's wonderful!")


# ---- unit sanity ------------------------------------------------------------------

def test_dream_journal_caps_and_renders():
    from cognify.core.round13_builtins import DreamJournal
    j = DreamJournal(max_sessions=2)
    j.record(1, ["a"])
    j.record(2, ["b"])
    j.record(3, ["c"])
    assert j.count == 2
    assert j.recent(2) == ["cycle 2: b", "cycle 3: c"]
    assert j.latest() == ["c"]
