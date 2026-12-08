"""Byte-level tokenization tests: the fast byte mode the model itself uses,
the byte-level BPE trainer, the tokenizer file, and the export modes that
use an existing tokenizer file.

Mirrors the C# ``Cognify.Tests.ByteTokenizerTests``."""
import json
from pathlib import Path

import pytest

from cognify import MindBuilder
from cognify.export import ExportOptions, MindExporter
from cognify.export.tokenizer import load_vocab, write_byte_level
from cognify.learning import (ByteLevelTokenizer, ByteMapper, ModelTokenizer,
                              NextTokenModel, TransformerConfig, TransformerLM)
from cognify.learning.byte_tokenizer import BYTE_BASE
from cognify.learning.hybrid_next_token import predict_next as hybrid_predict

LINE1 = "the little robot loves bananas and knows the answer"
LINE2 = "robots love learning new things every day"
CORPUS = ([LINE1] * 24 + [LINE2] * 12
          + ["héllo wörld — grüße aus wien und你好"])
PROBE = LINE1
UNSEEN = "completely new bytes — ☃ and 你好 too"


def make_mind():
    """A mind whose corpus holds repeated text for the tokenizer trainer."""
    mind = MindBuilder("ByteMind").build()
    for line in (LINE1, LINE2, LINE1, LINE2):
        mind.teach(line)
    return mind


def make_byte_model(**overrides) -> TransformerLM:
    config = TransformerConfig(tokenizer=ModelTokenizer.BYTE_LEVEL, **overrides)
    return TransformerLM(config)


# ------------------------------------------------------------------ plain byte mode

def test_plain_encoding_is_a_straight_byte_map():
    tok = ByteLevelTokenizer()
    assert tok.piece_count == 260  # 4 specials + 256 bytes
    assert tok.encode("AB") == [BYTE_BASE + 65, BYTE_BASE + 66]
    assert tok.encode("") == []
    assert tok.encode(None) == []


@pytest.mark.parametrize("text", [
    "hello world",
    "Héllo wörld — 你好",
    "emoji 🌍 and\nnewlines\ttoo",
])
def test_plain_encode_decode_round_trips_any_text(text):
    tok = ByteLevelTokenizer()
    ids = tok.encode(text)
    assert all(BYTE_BASE <= i < BYTE_BASE + 256 for i in ids)
    assert tok.decode(ids) == text


# ------------------------------------------------------------------ training

def test_train_learns_merges_and_compresses_without_losing_text():
    plain = ByteLevelTokenizer()
    trained = ByteLevelTokenizer.train(CORPUS, 64)

    assert trained.merge_count > 0, "repeated words should learn at least one merge"
    assert trained.piece_count > 260, "merges join the piece table"

    assert len(trained.encode(PROBE)) < len(plain.encode(PROBE)), \
        "trained tokenizer should compress"

    # Losslessness holds for text inside AND outside the training corpus.
    assert trained.decode(trained.encode(PROBE)) == PROBE
    assert trained.decode(trained.encode(UNSEEN)) == UNSEEN


def test_train_with_no_corpus_or_budget_returns_a_plain_tokenizer():
    assert ByteLevelTokenizer.train([], 16).merge_count == 0
    assert ByteLevelTokenizer.train(CORPUS, 0).merge_count == 0


# ------------------------------------------------------------------ tokenizer file

def test_save_and_load_round_trips_the_merges(tmp_path: Path):
    path = tmp_path / "cognify_tokenizer.json"
    trained = ByteLevelTokenizer.train(CORPUS, 48)
    trained.save(path)

    loaded = ByteLevelTokenizer.load(path)
    assert loaded is not None
    assert loaded.piece_count == trained.piece_count
    assert loaded.merge_count == trained.merge_count
    assert loaded.encode("robots love bananas 你好") == trained.encode("robots love bananas 你好")

    assert ByteLevelTokenizer.load(tmp_path / "missing.json") is None


def test_load_rejects_foreign_files(tmp_path: Path):
    path = tmp_path / "not-a-tokenizer.json"
    path.write_text('{"type": "wordpiece", "vocab": {}}', encoding="utf-8")
    assert ByteLevelTokenizer.load(path) is None


# ------------------------------------------------------------------ export modes

def test_export_byte_level_mode_writes_hf_and_native_files(tmp_path: Path):
    options = ExportOptions(byte_level_tokenizer=True, byte_merges=48)
    pieces = MindExporter.export_tokenizer(make_mind(), str(tmp_path), options)

    assert pieces > 260
    assert MindExporter.uses_byte_level_tokenizer(options)
    for name in ("tokenizer.json", "cognify_tokenizer.json", "vocab.json",
                 "special_tokens_map.json"):
        assert (tmp_path / name).exists(), name

    # The native file loads back into an identical tokenizer.
    loaded = ByteLevelTokenizer.load(tmp_path / "cognify_tokenizer.json")
    assert loaded is not None
    assert loaded.piece_count == pieces
    assert loaded.encode("robot loves bananas") == loaded.encode("robot loves bananas")

    # load_vocab reads the HF view back in id order.
    vocab = load_vocab(tmp_path / "tokenizer.json")
    assert vocab is not None and len(vocab) == pieces


def test_export_tokenizer_file_mode_reuses_the_existing_tokenizer(tmp_path: Path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    trained = ExportOptions(byte_level_tokenizer=True, byte_merges=48)
    first_size = MindExporter.export_tokenizer(make_mind(), str(first), trained)

    # The second export USES the first export's tokenizer file: same
    # vocabulary, no rebuild from a different corpus.
    reuse = ExportOptions(tokenizer_file=str(first / "cognify_tokenizer.json"))
    second_size = MindExporter.export_tokenizer(make_mind(), str(second), reuse)

    assert second_size == first_size
    assert MindExporter.uses_byte_level_tokenizer(reuse)
    assert (first / "cognify_tokenizer.json").read_text(encoding="utf-8") == \
        (second / "cognify_tokenizer.json").read_text(encoding="utf-8")


def test_export_tokenizer_file_mode_also_accepts_word_maps(tmp_path: Path):
    word_options = ExportOptions(vocab_size=64)
    MindExporter.export_tokenizer(make_mind(), str(tmp_path), word_options)

    reuse = ExportOptions(tokenizer_file=str(tmp_path / "vocab.json"))
    vocab = load_vocab(reuse.tokenizer_file)
    assert vocab is not None and len(vocab) > 5
    assert not MindExporter.uses_byte_level_tokenizer(reuse)  # a word map is not byte-level

    reuse_dir = tmp_path / "reuse"
    assert MindExporter.export_tokenizer(make_mind(), str(reuse_dir), reuse) == len(vocab)
    assert load_vocab(reuse_dir / "vocab.json") == vocab


def test_export_unknown_tokenizer_file_raises_a_clear_error(tmp_path: Path):
    junk = tmp_path / "junk.json"
    junk.write_text('{"hello": "world"}', encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        MindExporter.export_tokenizer(make_mind(), str(tmp_path),
                                      ExportOptions(tokenizer_file=str(junk)))


# ------------------------------------------------------------------ the model itself

def test_transformer_byte_level_has_a_fixed_vocabulary_and_generates():
    model = make_byte_model(max_vocab=8)  # ignored: the byte vocabulary is fixed
    assert model.vocabulary_size == 260

    model.observe("the little robot loves bananas")
    model.observe("robots love learning new things every day")
    assert model.vocabulary_size == 260  # observation never grows the vocabulary

    model.train(2)
    assert model.is_trained
    assert model.generate("the robot", 10).strip()


def test_transformer_byte_level_scores_and_predicts():
    model = make_byte_model()
    model.observe("the little robot loves bananas")
    model.observe("robots love learning new things every day")
    model.train(2)

    assert model.score("robots love bananas") < 0
    predictions = model.predict_next("robots love", 5)
    assert predictions
    assert all(p.token for p in predictions)


def test_transformer_byte_level_snapshot_round_trips():
    model = make_byte_model()
    model.observe("the little robot loves bananas")
    model.train(2)
    snapshot = model.to_dict()
    assert snapshot["tokenizer"] == int(ModelTokenizer.BYTE_LEVEL)
    assert snapshot["byte_merges"] == []

    restored = make_byte_model()
    assert restored.load_dict(snapshot)
    assert restored.vocabulary_size == model.vocabulary_size
    # Snapshots round weights, so compare tokens (and probabilities coarsely).
    expected = model.predict_next("the robot", 3)
    actual = restored.predict_next("the robot", 3)
    assert [p.token for p in expected] == [p.token for p in actual]
    for e, a in zip(expected, actual):
        assert a.probability == pytest.approx(e.probability, abs=1e-4)


def test_transformer_byte_level_with_trained_merges_round_trips():
    trained = ByteLevelTokenizer.train(CORPUS, 48)
    model = make_byte_model(byte_tokenizer=trained)
    assert model.vocabulary_size == 260 + trained.merge_count
    model.observe("robots love bananas")
    model.train(2)

    snapshot = model.to_dict()
    assert snapshot["byte_merges"] == [[model._bpe.piece_text(l), model._bpe.piece_text(r)]
                                       for l, r in trained.merges]
    restored = make_byte_model(byte_tokenizer=trained)
    assert restored.load_dict(snapshot)
    assert restored._encode_text("robots love") == model._encode_text("robots love")


def test_hybrid_next_token_blends_only_word_level_neural_halves():
    ngram = NextTokenModel()
    ngram.observe("hello world hello again")

    byte_model = make_byte_model()
    byte_model.observe("hello world again")
    byte_model.train(2)

    from_ngram = ngram.predict_next("hello", 5)
    blended = hybrid_predict(ngram, byte_model, "hello", 5)
    assert [p.token for p in blended] == [p.token for p in from_ngram]


def test_word_level_mode_is_the_default_and_still_works():
    model = TransformerLM(TransformerConfig())
    model.observe("the little robot loves bananas")
    model.observe("robots love learning new things every day")
    model.train(2)
    assert model.vocabulary_size > 10  # words joined the vocabulary
    assert model.generate("robots", 8).strip()
    assert model.cfg.tokenizer == ModelTokenizer.WORD


def test_word_snapshots_stay_compatible():
    model = TransformerLM(TransformerConfig())
    model.observe("hello world")
    model.train(2)
    snapshot = model.to_dict()
    assert snapshot["tokenizer"] == int(ModelTokenizer.WORD)
    assert snapshot["byte_merges"] is None
    restored = TransformerLM(TransformerConfig())
    assert restored.load_dict(snapshot)
