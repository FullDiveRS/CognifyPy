"""Round 14 — python mirror tests: humor, politeness protocol, goal
reflection, inner monologue, plus the round-13 fix (teaching is
acknowledged regardless of reply style). See FEATURES.md."""

from __future__ import annotations

from cognify import MindBuilder


def small_mind():
    return (MindBuilder("R14")
            .with_memory()
            .with_reasoning()
            .with_emotions()
            .build())


# ---- FEATURE 17: humor -------------------------------------------------------

def test_joke_requests_get_a_joke_from_the_book():
    mind = small_mind()
    first = mind.observe("tell me a joke")
    assert "?" in first.text

    second = mind.observe("tell me another joke")
    assert first.text != second.text


# ---- FEATURE 21: politeness protocol -----------------------------------------

def test_gratitude_is_welcomed_and_please_is_honored():
    mind = small_mind()
    thanks = mind.observe("thank you for everything")
    assert "welcome" in thanks.text.lower()

    pleased = mind.observe("please tell me what you can do")
    assert pleased.text.startswith("Of course")


def test_trivial_back_channels_stay_brief():
    mind = small_mind()
    assert "noted." in mind.observe("ok").text


# ---- FEATURE 38: goal reflection ----------------------------------------------

def test_the_mind_can_reflect_on_its_goals():
    mind = small_mind()
    mind.goals.add_goal("make the user smile", 0.9)
    reply = mind.observe("what are your goals?")
    assert "make the user smile" in reply.text
    assert "priority" in reply.text


# ---- FEATURE 32: inner monologue ----------------------------------------------

def test_the_mind_can_replay_its_thought_stream():
    # python minds always run the 7-stage thought stream, so the replay
    # carries actual stream content (the C# quiet path is mirrored as a
    # safety net in round14_builtins' caller for empty streams).
    mind = small_mind()
    mind.observe("hello there")
    replay = mind.observe("what are you thinking about?")
    assert "inner monologue" in replay.text.lower()
    assert "quiet" not in replay.text.lower()

    fresh = small_mind()
    fresh_replay = fresh.observe("what is on your mind?")
    assert "inner monologue" in fresh_replay.text.lower()


# ---- round-13 fix mirrored -----------------------------------------------------

def test_teaching_is_acknowledged_regardless_of_style():
    mind = small_mind()
    reply = mind.observe("2 + 2 is 4")
    assert ("new thing" in reply.text.lower() or
            "new fact" in reply.text.lower() or
            "new piece" in reply.text.lower())


def test_boundary_never_hijacks_your_questions():
    mind = small_mind()
    mind.train_all(["a quokka is a small Australian marsupial"])
    reply = mind.observe("what is your favorite animal?")
    assert "don't actually know about 'favorite'" not in reply.text.lower()
