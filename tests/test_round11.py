"""Round 11 — python mirror tests: consolidation replay, coreference
tracking, debate module, dream mode, error diary (see FEATURES.md and the
C# Round11Tests for the source of truth)."""

from __future__ import annotations

from cognify import MindBuilder
from cognify.core.round11_builtins import (CoreferenceTracker, ErrorDiary,
                                           debate_weigh)


def small_mind():
    return (MindBuilder("R11")
            .with_memory()
            .with_reasoning()
            .with_emotions()
            .build())


# ---- FEATURE 13: consolidation replay ---------------------------------------

def test_consolidate_distills_episodes_once_and_stores_them():
    mind = small_mind()
    mind.memory.add("the orca swims in the cold ocean today", kind="episode", importance=0.4)
    mind.memory.add("the market closed with a bright win today", kind="episode", importance=0.4)

    summaries = mind.consolidate(2)
    assert len(summaries) == 2
    assert all(s.startswith("earlier I learned about") for s in summaries)
    assert mind.consolidator.done == 2

    raised = mind.memory.recall("orca ocean")
    assert any(r.content.startswith("earlier I learned about") for r, _ in raised)

    assert mind.consolidate(2) == []          # each episode consolidates once
    assert mind.consolidator.done == 2


# ---- FEATURE 23: coreference tracking -----------------------------------------

def test_pronoun_follow_ups_resolve_to_last_antecedent():
    tracker = CoreferenceTracker()
    tracker.update("the orca lives near iceland")
    assert tracker.resolve("where does it live") == "where does iceland live"
    assert tracker.resolve("it is huge") == "iceland is huge"
    # Explicit subjects are left alone.
    assert tracker.resolve("the whale is huge") == "the whale is huge"


def test_coreference_feeds_recall_through_the_cycle():
    mind = small_mind()
    mind.observe("the orca lives near iceland")
    reply = mind.observe("where does it live")
    assert any("orca" in r.content for r, _ in getattr(reply, "recalled", [])
               or mind.memory.recall("where does iceland live"))
    assert mind.last_trace.note and "resolved" in mind.last_trace.note


# ---- FEATURE 35: debate module ----------------------------------------------------

def test_debate_weighs_evidence_from_both_sides():
    mind = small_mind()
    mind.memory.add("morning coffee tastes wonderful and bright", kind="fact", importance=0.8)
    mind.memory.add("late coffee makes me tense and restless", kind="fact", importance=0.8)

    verdict = debate_weigh("should I drink coffee",
                           [r for r, _ in mind.memory.recall("drink coffee", k=5)])
    assert verdict.topic == "drink coffee"
    assert verdict.pro == 1
    assert verdict.con == 1
    assert verdict.side == "it depends"
    assert "case FOR" in verdict.render()
    assert "case AGAINST" in verdict.render()


def test_debate_is_answered_for_should_questions():
    mind = small_mind()
    mind.memory.add("exercise feels great and bright", kind="fact", importance=0.8)
    reply = mind.observe("should I exercise more")
    assert "both sides" in reply.text.lower()


# ---- FEATURE 50: dream mode ----------------------------------------------------------

def test_dream_rehearses_dialogues_and_consolidates():
    mind = small_mind()
    mind.train_all(["#dialog hello there | greetings, traveler",
                    "#dialog how are you | steady and curious"])
    mind.observe("today the team had a great win")

    report = mind.dream(4)
    assert any(r.startswith("rehearsed: hello there") for r in report)
    assert any(r.startswith("rehearsed: how are you") for r in report)
    assert any(r.startswith("consolidated") for r in report)


# ---- FEATURE 43: error diary ------------------------------------------------------------

def test_noted_mistakes_surface_on_matching_situations():
    diary = ErrorDiary()
    assert diary.note("what is the capital of france", "say paris")
    hit = diary.match("quick question: what is the capital of france")
    assert hit is not None and hit.correction == "say paris"
    assert diary.match("tell me about the tide") is None


def test_diary_surfaces_through_the_cycle():
    mind = small_mind()
    assert mind.note_mistake("what is the capital of france", "say paris")
    reply = mind.observe("quick question: what is the capital of france")
    assert "note to self" in reply.text.lower()
    assert "say paris" in reply.text.lower()


def test_negative_feedback_auto_captures_the_mistake():
    mind = small_mind()
    mind.train_all(["#dialog hello | hi there"])
    mind.observe("hello")
    mind.process(__import__("cognify").core.stimulus.Stimulus(
        "feedback:-1", source="feedback", meta={"reward": "-1"}))
    again = mind.observe("hello")
    assert "note to self" in again.text.lower()
    assert "be careful this time" in again.text.lower()
