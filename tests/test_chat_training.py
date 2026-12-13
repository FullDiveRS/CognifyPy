"""The chat/training fixes, mirrored from the C# ChatTrainingTests:
validation-driven early stopping with restore-best, the honest evaluation
split (unk targets vs. known-token loss, one scored pair per adjacent token
pair), and the dialogue arcs that teach the exported think-marker protocol."""
import math

import pytest

from cognify.core.effort_training import (ARC_PROMPTS, EFFORT_LEVELS, Arc,
                                          generate_arcs)
from cognify.learning.transformer import (TransformerConfig, TransformerLM,
                                          TransformerTrainOptions)

# Deterministic tiny model; ctx 20 so a dialogue arc fits whole.
def tiny_config(seed: int = 11) -> TransformerConfig:
    return TransformerConfig(dim=32, heads=4, layers=2, context_len=20,
                             ffn_mult=2, dropout=0.0, learning_rate=0.02,
                             seed=seed, batch_size=8, max_windows_per_epoch=256)


TRAIN_LINES = [
    "the cat sat on the mat",
    "the dog sat on the rug",
    "the cat ran to the mat",
]

VAL_LINES = [
    "the cat sat on the rug",
    "the dog ran to the mat",
]


# The two dialogue-arc tests train the SAME corpus with the SAME config, so
# the trained model is shared (the C# tests construct one each — here one
# training serves both assertions). ARC_EPOCHS mirrors the C# test's 150 up
# to the pure-Python compute budget: one epoch of this config costs ~4-5
# minutes (≈134 ms per window × ~2000 windows), so 150 epochs would run
# ~11 hours per test; the probe run shows the arc assertions converge well
# before that with the boundary windows hammering the cue transitions.
ARC_EPOCHS = 12


def _train_arc_model() -> TransformerLM:
    lm = TransformerLM(tiny_config())
    for arc in generate_arcs(repeats_per_level=3):
        lm.observe_dialogue(arc.user, arc.thought, arc.answer, arc.effort)
    lm.train(TransformerTrainOptions(epochs=ARC_EPOCHS, learning_rate=0.02,
                                     decay=0.995, restore_best=False,
                                     boundary_window_copies=3))
    return lm


def _word_ids(lm: TransformerLM) -> dict:
    return {t: i for i, t in enumerate(lm.export_vocab())}


def test_early_stopping_watches_held_out_loss_and_restores_best_weights():
    lm = TransformerLM(tiny_config())
    for line in TRAIN_LINES:
        lm.observe(line)
    # Small validation lines + a huge patience budget the TRAINING loss
    # would happily keep improving through; the run must stop on the
    # held-out loss instead and roll back to its best epoch.
    report = lm.train(TransformerTrainOptions(
        epochs=200, patience=4, min_delta=1e-4, validation_lines=VAL_LINES))
    assert report.stopped_early or \
        report.validation_losses[-1] <= report.best_validation_loss + 1e-9, \
        "must stop on the held-out loss, not run every epoch"
    assert report.epochs == len(report.validation_losses)
    assert report.restored_best, \
        "restore-best must put the weights back to the best epoch"
    # The exact restore guarantee: scoring the validation lines at the
    # returned weights reproduces the best held-out loss recorded during
    # the run (the same forward-only scoring, deterministic).
    loss, _ = lm.evaluate(VAL_LINES)
    assert abs(loss - report.best_validation_loss) < 1e-6, \
        f"restored weights must score {report.best_validation_loss:.6f}, got {loss:.6f}"


def test_validation_fraction_splits_the_buffer_tail_by_default():
    lm = TransformerLM(tiny_config())
    for i in range(20):
        lm.observe(TRAIN_LINES[i % len(TRAIN_LINES)])
    report = lm.train(TransformerTrainOptions(epochs=3))
    # Default validation_fraction 0.15 of 20 items = 3 held-out items →
    # validation was measured even without explicit lines.
    assert report.validation_losses is not None
    assert len(report.validation_losses) == 3
    assert (report.best_validation_loss is not None
            and not math.isnan(report.best_validation_loss))


def test_evaluate_scores_each_adjacent_pair_exactly_once():
    lm = TransformerLM(tiny_config())
    for line in TRAIN_LINES:
        lm.observe(line)
    lm.train(5)
    # Framing: words + closing <eos> (no <bos>) → len = words + 1 → one
    # scored pair per adjacent token pair = words per line.
    _, tokens = lm.evaluate(VAL_LINES)
    expected = sum(len(line.split()) for line in VAL_LINES)
    assert tokens == expected


def test_evaluate_separates_unk_targets_from_the_known_token_loss():
    lm = TransformerLM(tiny_config())
    for line in TRAIN_LINES:
        lm.observe(line)
    lm.train(20)
    # "xylophone" was never observed: its target is <unk>, clamped at
    # 27.63 nats — the detailed report must isolate that from the real
    # learning signal.
    result = lm.evaluate_detailed(["the cat saw a xylophone"])
    assert result.unk_tokens > 0, "unseen word must surface as an unk target"
    assert result.known_token_loss < result.loss, \
        f"known-only loss {result.known_token_loss:.3f} must beat the " \
        f"unk-clamped {result.loss:.3f}"
    assert result.uniform_loss == pytest.approx(math.log(lm.vocabulary_size),
                                                abs=1e-6)


@pytest.fixture(scope="module")
def arc_model() -> TransformerLM:
    return _train_arc_model()


def test_dialogue_arcs_teach_the_think_markers_and_the_answer_bridge(arc_model):
    lm = arc_model
    # The think markers exist as tokens and are predicted content: after
    # the cue the model opens a thought (a content word, not <eos>), and
    # after the thought closes with </think> it speaks the trained answer.
    word = _word_ids(lm)
    cue = [word["user"], word["hello"], TransformerLM.EOS_TOKEN_ID,
           word["assistant"], word["thought"], TransformerLM.THINK_TOKEN_ID]
    after_cue = lm.predict_next_ids(cue, 3)
    assert after_cue
    assert after_cue[0].token_id >= 6, \
        "after <think> the model must produce a content word"

    thought = [word[w] for w in "i weigh the words".split()]
    closed = cue + thought + [TransformerLM.THINK_END_TOKEN_ID]
    after_close = lm.predict_next_ids(closed, 5)
    assert after_close
    # "hello" prompt's arc answer is "hello there".
    assert after_close[0].token == "hello", \
        "expected 'hello' after </think>, got: " + " ".join(
            f"{a.token}:{a.probability:.3f}" for a in after_close)


def test_think_close_marker_is_predicted_from_the_thought_end(arc_model):
    lm = arc_model
    # The close DECISION, unlike the bridge test above: cue + the trained
    # thought with NO </think> in the prefix — the model must emit the
    # marker itself. The old boundary set trained </think> only as CONTEXT
    # (it never appeared as a target), so greedy decoding chained pool
    # phrases forever and never closed a thought.
    word = _word_ids(lm)
    prefix = [word["user"], word["hello"], TransformerLM.EOS_TOKEN_ID,
              word["assistant"], word["thought"], TransformerLM.THINK_TOKEN_ID]
    prefix += [word[w] for w in "i weigh the words".split()]
    top = lm.predict_next_ids(prefix, 3)
    assert top
    assert top[0].token_id == TransformerLM.THINK_END_TOKEN_ID, \
        "the model must predict </think> after the thought ends, got: " + \
        " ".join(f"{a.token}:{a.probability:.3f}" for a in top)


def test_direct_answer_arc_answers_the_bare_assistant_cue(arc_model):
    lm = arc_model
    # enable_thinking=false renders "user hello<eos>assistant" — the
    # direct-answer arc trains exactly that: the answer follows at once.
    word = _word_ids(lm)
    ids = [word["user"], word["goodbye"], TransformerLM.EOS_TOKEN_ID,
           word["assistant"]]
    top = lm.predict_next_ids(ids, 3)
    assert top
    assert top[0].token == "see", (   # "goodbye" → "see you tomorrow"
        "expected 'see' after the bare assistant cue, got: " + " ".join(
            f"{a.token}:{a.probability:.3f}" for a in top))


def test_generate_arcs_covers_every_cue_rendering():
    arcs = generate_arcs(repeats_per_level=2)
    # 8 prompts × (1 direct + 1 plain + 5 effort levels) × 2 repeats.
    assert len(arcs) == len(ARC_PROMPTS) * 7 * 2
    assert all(isinstance(arc, Arc) for arc in arcs)
    for user, answer in ARC_PROMPTS:
        mine = [a for a in arcs if a.user == user]
        assert any(a.thought is None and a.effort is None for a in mine)    # direct
        assert any(a.thought is not None and a.effort is None for a in mine)  # plain
        for level in EFFORT_LEVELS:
            assert any(a.effort == level and a.thought is not None
                       for a in mine)
        assert all(a.answer == answer for a in mine)


def test_dialogue_arcs_survive_snapshot_roundtrip():
    lm = TransformerLM(tiny_config())
    for arc in generate_arcs(repeats_per_level=1):
        lm.observe_dialogue(arc.user, arc.thought, arc.answer, arc.effort)
    lm.train(5)
    snapshot = lm.to_dict()
    restored = TransformerLM(tiny_config())
    assert restored.load_dict(snapshot)
    assert lm.buffered_dialogues == restored.buffered_dialogues
    # Same next-token distribution after the think-close marker.
    word = _word_ids(lm)
    ids = [word["user"], word["hello"], TransformerLM.EOS_TOKEN_ID,
           word["assistant"], word["thought"], TransformerLM.THINK_TOKEN_ID,
           word["i"], word["weigh"], word["the"], word["words"],
           word["the"], word["user"], TransformerLM.THINK_END_TOKEN_ID]
    a = lm.predict_next_ids(ids, 1)
    b = restored.predict_next_ids(ids, 1)
    assert a[0].token == b[0].token
    assert a[0].probability == pytest.approx(b[0].probability, abs=1e-6)
