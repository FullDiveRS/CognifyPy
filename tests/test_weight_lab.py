"""ModelLab + weight I/O tests — the Python twin of Cognify's WeightIOTests."""
from __future__ import annotations

import json
import math
import struct

import pytest

from cognify.learning.model_lab import ModelLab
from cognify.learning.transformer import TransformerConfig, TransformerLM
from cognify.learning.weight_io import (ByteWeightTable, ExternalWeightTranslator,
                                        GgufWeights, InvalidWeightFormatException,
                                        NumpyIo, SafetensorsReader, WeightBridge,
                                        WeightStore, WeightTensor, _double_to_half,
                                        _half_to_double)


def _tiny_lab() -> ModelLab:
    lab = ModelLab(TransformerLM(TransformerConfig(dim=16, heads=2, layers=1,
                                                   context_len=8)))
    corpus = (["the cat sat on the mat", "the dog ran in the park",
               "birds fly south in winter", "hello world today",
               "the sun rises in the east"] * 6)
    lab.train(corpus)
    return lab


# ---------------------------------------------------------------- safetensors
def _safetensors_file() -> bytes:
    header, body, offset = {}, b"", 0
    entries = {"w": ("F32", [2, 2], [1.0, 2.0, 3.0, 4.0]),
               "h": ("F16", [2], [1.0, -2.0]),
               "i": ("I32", [3], [-7, 0, 11])}
    for name, (dt, shape, vals) in entries.items():
        if dt == "F32":
            raw = struct.pack("<" + "f" * len(vals), *vals)
        elif dt == "F16":
            raw = struct.pack("<" + "H" * len(vals),
                              *[_double_to_half(v) for v in vals])
        else:
            raw = struct.pack("<" + "i" * len(vals), *vals)
        header[name] = {"dtype": dt, "shape": shape,
                        "data_offsets": [offset, offset + len(raw)]}
        body += raw
        offset += len(raw)
    hb = json.dumps(header).encode()
    return struct.pack("<Q", len(hb)) + hb + body


def test_safetensors_reads_f32_f16_i32():
    tensors = SafetensorsReader.load(_safetensors_file())
    assert tensors["w"].data == [1.0, 2.0, 3.0, 4.0]
    assert tensors["w"].shape == [2, 2]
    assert abs(tensors["h"].data[1] - (-2.0)) < 1e-3
    assert tensors["i"].data == [-7.0, 0.0, 11.0]


def test_safetensors_rejects_truncation():
    with pytest.raises(InvalidWeightFormatException):
        SafetensorsReader.load(b"\x00" * 4)


def test_half_round_trip():
    for value in (0.0, 1.0, -2.5, 65504.0):
        bits = _double_to_half(value)
        back = _half_to_double(bits)
        assert back == pytest.approx(value, rel=1e-3, abs=1e-6)


# ---------------------------------------------------------------------- numpy
def test_npy_round_trip():
    tensor = WeightTensor("arr", [2, 3], [1.0, 2.5, -3.0, 4.0, 5.5, 6.0])
    back = NumpyIo.load_npy(NumpyIo.save_npy(tensor))
    assert back.data == tensor.data
    assert back.shape == tensor.shape


def test_npz_round_trip():
    tensors = [WeightTensor("a", [2], [1.0, 2.0]),
               WeightTensor("b", [2, 1], [3.0, 4.0])]
    loaded = NumpyIo.load_npz(NumpyIo.save_npz(tensors))
    assert set(loaded) == {"a", "b"}
    assert loaded["b"].data == [3.0, 4.0]


def test_npy_rejects_bad_magic():
    with pytest.raises(InvalidWeightFormatException):
        NumpyIo.load_npy(b"NOPE")


# ------------------------------------------------------------------- cogw
def test_cogw_round_trip_and_byte_edit():
    store = WeightStore().add("m", [2, 2], [1.0, -2.0, 3.5, 0.25])
    store.set_byte("m", 0, 0x7F)
    again = WeightStore.from_bytes(store.to_bytes())
    assert again.get_byte("m", 0) == 0x7F
    assert abs(again.get("m", 3) - 0.25) < 1e-6
    assert "1 tensors" in again.summary()


def test_cogw_rejects_bad_magic():
    with pytest.raises(InvalidWeightFormatException):
        WeightStore.from_bytes(b"NOPE")


def test_byte_weight_table_round_trip():
    table = ByteWeightTable().assign(65, 0.5).add(66, -0.25)
    back = ByteWeightTable.from_json(table.to_json())
    assert back.get(65) == 0.5
    assert back.get(66) == pytest.approx(-0.25)
    with pytest.raises(ValueError):
        table.get(256)


# --------------------------------------------------------------- translation
def test_translator_transposes_and_splits_fused_qkv():
    lab = _tiny_lab()
    dim = lab.model.cfg.dim
    # A GPT-2-style fused QKV [d, 3d] (Conv1D orientation) + wte.
    qkv = [[0.01 * ((r * 7 + c * 3) % 11 - 5) for c in range(3 * dim)]
           for r in range(dim)]
    tensors = {
        "transformer.wte.weight": WeightTensor(
            "transformer.wte.weight", [lab.model.vocabulary_size, dim],
            [0.02 * (i % 7 - 3) for i in range(lab.model.vocabulary_size * dim)]),
        "h.0.attn.c_attn.weight": WeightTensor(
            "h.0.attn.c_attn.weight", [dim, 3 * dim],
            [v for row in qkv for v in row]),
    }
    report = ExternalWeightTranslator.translate(lab.model, tensors, "gpt2-test")
    assert "transformer.wte.weight" in report.matched
    assert "h.0.attn.c_attn.weight" in report.matched
    assert report.summary().startswith("gpt2-test: 2 tensors translated")


def test_bridge_round_trip_preserves_weights():
    lab = _tiny_lab()
    store = lab.weights()
    before = store.data("cognify.transformer.wte")[0]
    store.set("cognify.transformer.wte", 0, before + 0.5)
    applied = lab.apply_weights(store)
    assert applied > 0
    after = lab.weights().data("cognify.transformer.wte")[0]
    assert after == pytest.approx(before + 0.5, rel=1e-6)


# ------------------------------------------------------------------- workshop
def test_lab_trains_and_predicts_features():
    lab = _tiny_lab()
    assert lab.model.is_trained
    lab.attach_feature("sentiment",
                       ["good happy joy", "bad sad gloom",
                        "wonderful delight", "terrible misery"],
                       ["positive", "negative", "positive", "negative"])
    label, probs = lab.predict_feature("sentiment", "joyful happy day")
    assert label in ("positive", "negative")
    assert abs(sum(probs.values()) - 1.0) < 0.01


def test_lab_feature_head_needs_trained_model():
    lab = ModelLab(TransformerLM(TransformerConfig(dim=16, heads=2, layers=1,
                                                   context_len=8)))
    with pytest.raises(RuntimeError):
        lab.attach_feature("mood", ["a b", "c d"], ["x", "y"])


def test_lab_checkpoint_restores_own_architecture():
    lab = _tiny_lab()
    lab.checkpoint("/tmp/pytest-lab.coglab.json")
    fresh = ModelLab(TransformerLM(TransformerConfig()))  # mismatched dims
    assert fresh.restore("/tmp/pytest-lab.coglab.json")
    assert fresh.model.cfg.dim == 16
    assert fresh.model.vocabulary_size == lab.model.vocabulary_size


def test_lab_restore_rejects_foreign_file(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"format": "something-else"}))
    with pytest.raises(ValueError):
        ModelLab().restore(str(bad))
    missing = tmp_path / "nope.json"
    assert ModelLab().restore(str(missing)) is False


def test_lab_byte_weights_bias_generation():
    lab = ModelLab(TransformerLM(TransformerConfig(
        dim=16, heads=2, layers=1, context_len=8,
        tokenizer=1)))  # BYTE_LEVEL
    lab.train(["abc abc abc", "bcd bcd bcd", "cde cde cde"] * 8)
    bias = [0.0] * lab.model.vocabulary_size
    lab.model.set_byte_weights(bias)
    assert lab.model.byte_weights is not None
    lab.model.set_byte_weights(None)
    assert lab.model.byte_weights is None
    with pytest.raises(ValueError):
        # Word-level models reject byte weights (C# parity).
        TransformerLM().set_byte_weights([0.0, 0.0])
