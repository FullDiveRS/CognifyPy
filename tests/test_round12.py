"""Round 12 — python mirror tests: autobiographical timeline, turn-taking
policy, user modeling, idiom handling (see FEATURES.md and the C#
Round12Tests for the source of truth)."""

from __future__ import annotations

from cognify import MindBuilder
from cognify.core.round12_builtins import (Timeline, UserModel, find_idiom,
                                           idiom_meaning_question, is_trivial)
from cognify.core.stimulus import Stimulus


def small_mind():
    return (MindBuilder("R12")
            .with_memory()
            .with_reasoning()
            .with_emotions()
            .build())


# ---- FEATURE 12: autobiographical timeline ----------------------------------

def test_timeline_records_milestones_and_vivid_moments():
    mind = small_mind()
    mind.train_all(["#dialog hello | hi there"])
    mind.process(Stimulus("a shocking and heartbreaking event happened",
                          salience=0.9))
    mind.consolidate(2)

    story = mind.life_timeline.recent(10)
    assert any("learned my first dialogues" in s for s in story)
    assert any("vivid moment" in s for s in story)
    assert any("consolidated my first memories" in s for s in story)
    assert all(s.startswith("cycle ") for s in story)


# ---- FEATURE 48: turn-taking policy --------------------------------------------

def test_trivial_back_channels_get_a_brief_acknowledgment():
    assert is_trivial("ok")
    assert is_trivial("hmm")
    assert not is_trivial("where is the orca?")

    mind = small_mind()
    brief = mind.observe("ok")
    assert brief.text == "noted."

    full = mind.observe("ok fine, what is cognify")
    assert full.text != "noted."


def test_turn_policy_yields_to_trained_dialogues():
    mind = small_mind()
    mind.train_all(["#dialog hello | hi there"])
    reply = mind.observe("hello")
    assert reply.text == "hi there"


# ---- FEATURE 46: user modeling -----------------------------------------------

def test_user_model_observes_the_speaker():
    mind = small_mind()
    mind.observe("I really love coffee in the morning")
    mind.observe("coffee again please, I drink coffee daily")
    mind.observe("this coffee tastes wonderful")

    profile = mind.user.profile()
    assert profile["turns"] == "3"
    assert "coffee" in profile["favorite_topics"]
    assert profile["mood_trend"] == "positive"

    reply = mind.observe("what do you know about me")
    assert "coffee" in reply.text.lower()
    assert "3 turns" in reply.text.lower()


# ---- FEATURE 25: idiom handler ---------------------------------------------------

def test_idiom_meaning_questions_are_answered_from_the_table():
    assert find_idiom("time to break a leg") == ("break a leg", "good luck")
    assert idiom_meaning_question("what does break a leg mean") == ("break a leg", "good luck")
    assert idiom_meaning_question("I will break a leg tonight") is None

    mind = small_mind()
    reply = mind.observe("what does break a leg mean")
    assert "good luck" in reply.text.lower()
    other = mind.observe("what does piece of cake mean")
    assert "very easy" in other.text.lower()


def test_idioms_in_ordinary_text_get_a_transparency_note():
    mind = small_mind()
    reply = mind.observe("I will perform tonight, break a leg")
    assert "I know that idiom" in reply.text
    assert "good luck" in reply.text.lower()

    mind.train_all(["#dialog break a leg | luck is on your side"])
    handled = mind.observe("break a leg")
    assert handled.text == "luck is on your side"


# ---- unit sanity ----------------------------------------------------------------

def test_timeline_dedupes_and_caps():
    tl = Timeline()
    tl.record(1, "moment a")
    tl.record(1, "moment a")          # same-cycle duplicate skipped
    tl.record(2, "moment b")
    assert tl.count == 2
    assert tl.recent(1) == ["cycle 2: moment b"]


def test_user_model_stays_honest_when_empty():
    um = UserModel()
    profile = um.profile()
    assert profile["turns"] == "0"
    assert profile["mood_trend"] == "unknown"
    assert profile["favorite_topics"] == "not enough data"
