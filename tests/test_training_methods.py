"""Training-method additions in the Python mirror: the corpus augmenter
(synonym replacement, noise injection, span masking), the #synonym
directive, and the augmentation + label-smoothing knobs on the deep
training run. Mirrors the C# TrainingMethodsTests (smoke scale)."""
from __future__ import annotations

from cognify import MindBuilder
from cognify.learning.corpus_augmenter import variant
from cognify.learning.transformer import TransformerTrainOptions


def small_mind():
    return (MindBuilder("Syn")
            .with_memory()
            .with_reasoning()
            .with_emotions()
            .build())


def test_synonym_replacement_swaps_taught_pairs_both_directions():
    synonyms = {"hi": "hello", "hello": "hi"}
    # Deterministic per (sentence, copy, seed) — and across seeds at least
    # one seed must produce a swap (the p=0.6 skip is seed-dependent; the
    # PRNG sequence differs between the C# and python ports by design).
    hits = [variant("hi there my friend", 0, synonyms, seed=s) for s in range(12)]
    assert any(v is not None and "hello" in v.lower() for v in hits)
    a = variant("hi there my friend", 0, synonyms, seed=7)
    b = variant("hi there my friend", 0, synonyms, seed=7)
    assert a == b


def test_noise_injection_produces_a_typoed_copy():
    clean = "the market sells fresh fruit daily"
    v = variant(clean, 1, None, seed=3)
    assert v is not None and v != clean
    assert len(v.split()) >= len(clean.split()) - 1


def test_span_masking_replaces_one_word_with_unk():
    clean = "ducks swim in the shallow pond"
    v = variant(clean, 2, None, seed=5)
    assert v is not None
    assert "<unk>" in v
    assert len(v.split()) == len(clean.split())


def test_too_short_sentences_are_not_augmented():
    # Single-word sentences can never carry a variant (need ≥ 2 words).
    for copy in range(3):
        assert variant("hi", copy, None, seed=1) is None
        assert variant("", copy, None, seed=1) is None


def test_synonym_directive_trains_both_directions_and_feeds_training():
    mind = small_mind()
    report = mind.train_all(["#synonym hi = hello", "the cat sat on the mat"])

    assert mind.synonyms["hi"] == "hello"
    assert mind.synonyms["hello"] == "hi"    # reverse direction too
    assert "hi" in mind.synonyms

    # The deep-training knobs exist and a run with everything on completes.
    mind.observe("the market sells fruit")
    mind.observe("ducks swim in the pond")
    opts = TransformerTrainOptions(epochs=1, augmentation_copies=2,
                                   synonyms=mind.synonyms,
                                   label_smoothing=0.05)
    report = mind.neural_language_model.train(opts)
    assert report.epochs >= 1
    assert report.final_loss == report.final_loss  # finite (not NaN)


# ---- round 8: fast word learning -------------------------------------------

def test_seed_word_embedding_moves_new_word_next_to_synonym():
    mind = small_mind()
    mind.observe("hello there my friend")
    nlm = mind.neural_language_model
    nlm.ensure_word("hi")
    nlm.ensure_word("zzquux")
    nlm.seed_word_embedding("hi", ["hello"])
    d = nlm.embedding_distance
    assert d("hi", "hello") < d("zzquux", "hello"), (
        "seeded word must sit closer to its synonym than a random word")


def test_teaching_a_word_seeds_it_from_its_meaning_words():
    mind = small_mind()
    mind.train_all(["sweet things taste nice", "#vocab honey = sweet"])
    d = mind.neural_language_model.embedding_distance
    assert d("honey", "sweet") < d("honey", "nice"), (
        "hot-start must place honey near its meaning word with zero training")


def test_focus_copies_option_runs_and_grows_windows():
    mind = small_mind()
    mind.train_all(["the market sells fruit", "ducks swim in the pond"])
    mind.train_all(["#vocab zibble = a small wibble"])
    report = mind.neural_language_model.train(TransformerTrainOptions(
        epochs=1, focus_new_word_copies=4))
    assert report.epochs >= 1
    assert report.final_loss == report.final_loss  # finite


def test_crop_and_punct_methods():
    v = variant("the market sells fresh fruit daily", 3, None, seed=2)
    assert v is not None and len(v.split()) == 5
    stripped = variant("the market sells fruit.", 4, None, seed=1)
    assert stripped is not None and not stripped.split()[-1].endswith(".")
    added = variant("the market sells fruit", 4, None, seed=1)
    assert added is not None and added.split()[-1].endswith(".")


def test_dialogue_matches_across_taught_synonyms():
    from cognify.learning.dialogue_book import DialogueBook
    book = DialogueBook()
    book.add("hello there", "hello there my friend", "corpus")
    assert book.best_match("hi there", min_score=0.51) is None
    book.set_synonyms({"hi": "hello", "hello": "hi"})
    hit = book.best_match("hi there", min_score=0.51)
    assert hit is not None and hit[0] == "hello there my friend"
