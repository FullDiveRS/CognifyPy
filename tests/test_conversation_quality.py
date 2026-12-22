"""Conversation-quality features in the Python mirror — teaching one word
its meaning (mind.train_word), the corpus directive language
(#vocab / #dialog / #think / #say / #fact), the dialogue book that retrieves
trained replies at reply time, and the greeting conversation arcs. Mirrors
the C# ConversationQualityTests."""
from __future__ import annotations

import pytest

from cognify import MindBuilder
from cognify.core.effort_training import ARC_PROMPTS, generate_arcs
from cognify.learning.dialogue_book import DialogueBook


def small_mind():
    return (MindBuilder("Conv")
            .with_memory()
            .with_reasoning()
            .with_emotions()
            .build())


def test_train_word_meaning_grows_vocabulary_knowledge_and_dialogue():
    mind = small_mind()
    report = mind.train_word("glorbo", "a shiny stone")

    assert report.words_taught == 1
    assert mind.meanings["glorbo"] == "a shiny stone"
    assert "glorbo" in mind.neural_language_model.export_vocab()
    assert len(mind.dialogues) > 0
    hit = mind.dialogues.best_match("what does glorbo mean")
    assert hit is not None
    assert "glorbo is a shiny stone" in hit[0]


def test_train_word_meaning_is_idempotent_on_repeats():
    mind = small_mind()
    mind.train_word("sun", "a bright star")
    before = mind.neural_language_model.n_params
    mind.train_word("sun", "a bright star")
    assert mind.neural_language_model.n_params == before
    assert mind.meanings["sun"] == "a bright star"


def test_corpus_directives_teach_vocab_dialogue_sayings_and_facts():
    mind = small_mind()
    corpus = """# the workshop corpus — comments stay comments
#vocab honey = sweet
#dialog hello | hello there
#think what is mira | i recall mira | mira is a baker
#say the sky is wide today
#fact ducks swim in the pond
plain corpus line about bread
"""
    report = mind.train_all(corpus.split("\n"))

    assert report.words_taught == 1
    assert report.dialogues_taught == 2
    assert report.sayings_added == 3   # #say + "honey is sweet" + the plain line
    assert mind.meanings["honey"] == "sweet"
    assert "honey" in mind.neural_language_model.export_vocab()
    assert len(mind.dialogues) == 3    # #dialog + #think + the taught Q/A arc
    users = {e[0]: e[1] for e in mind.dialogues.all()}
    assert users["hello"] == "hello there"
    assert users["what is mira"] == "mira is a baker"


def test_train_file_directives_never_sit_in_the_validation_split(tmp_path):
    mind = small_mind()
    path = tmp_path / "corpus.txt"
    path.write_text(
        "#vocab alpha = first letter\n"
        "#dialog hi | hi there\n"
        "the cat sat on the mat\n"
        "the dog sat on the rug\n"
        "the cat ran to the mat\n"
        "the dog ran to the rug\n",
        encoding="utf-8")
    report = mind.train_file(str(path), validation_split=0.34)

    assert report.words_taught == 1
    assert report.dialogues_taught == 1
    assert report.validation_lines == 1   # only the plain-line pool splits
    assert mind.meanings["alpha"] == "first letter"


def test_unknown_hash_lines_stay_comments():
    mind = small_mind()
    report = mind.train_all(["#todo write more lines", "#section intro"])
    assert report.lines == 0
    assert report.words_taught == 0
    assert report.dialogues_taught == 0


def test_dialogue_book_matches_fuzzy_openers_but_not_unrelated_text():
    book = DialogueBook()
    book.add("hey how's it going", "pretty great, ready for the day")
    book.add("hello", "hello there")

    assert book.best_match("Hey! How's it going?")[0] == "pretty great, ready for the day"
    assert book.best_match("hello")[0] == "hello there"
    assert book.best_match("explain quantum tunneling") is None
    assert book.best_match("going forward we should reconsider") is None


def test_observe_dialogue_lands_in_the_book_and_wins_the_reply():
    mind = small_mind()
    mind.observe_dialogue("hey how's it going", None, "pretty great, ready for the day")
    mind.observe_dialogue("hello", None, "hello there")

    reply = mind.process("hello").text
    assert "hello there" in reply.lower()


def test_greeting_arcs_teach_real_conversational_openings():
    prompts = {user for user, _answer in ARC_PROMPTS}
    assert "hey how's it going" in prompts
    assert "how are you" in prompts
    assert "what is up" in prompts

    arcs = generate_arcs(repeats_per_level=1)
    assert any(a.user == "hey how's it going" and a.thought is None
               and a.answer == "pretty great, ready for the day" for a in arcs)
    assert any(a.user == "how are you" and a.thought is not None for a in arcs)
