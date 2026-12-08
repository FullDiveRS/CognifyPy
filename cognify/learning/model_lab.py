"""The model workshop: train, fine-tune, extend and checkpoint a transformer
outside the Mind.

A faithful port of the C# ``Cognify.Learning.ModelLab``:

- full training passes (:meth:`ModelLab.train`) and gentle fine-tuning
  (:meth:`ModelLab.fine_tune`, reduced learning rate + early stop);
- feature heads grafted onto frozen embeddings (:class:`FeatureHead`) — new
  skills without touching the base weights;
- per-byte inference biases (:meth:`ModelLab.set_byte_weights`);
- one-file checkpoints (``.coglab.json``) that restore their own
  architecture;
- a weight bridge into the byte-addressable
  :class:`~cognify.learning.weight_io.WeightStore`.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .transformer import (ModelTokenizer, TransformerConfig, TransformerLM,
                          TransformerTrainOptions)
from .weight_io import ByteWeightTable, WeightBridge, WeightStore, WeightTensor

__all__ = ["FeatureHead", "FineTuneReport", "ModelLab"]


class FeatureHead:
    """A small task head grafted onto a trained model. Input: the mean of the
    model's token embeddings for a text (the model's own representation).
    Output: a softmax over the head's labels. The head trains by plain
    gradient descent on cross-entropy — an adapter, not a base-weight change,
    so the underlying language model keeps everything it already learned."""

    def __init__(self, name: str, labels: Sequence[str], dim: int) -> None:
        self.name = name
        self.labels = list(labels)
        self.dim = dim
        self.weights = [[0.0] * dim for _ in self.labels]
        self.bias = [0.0] * len(self.labels)
        self.trained_on = 0
        self.final_loss = 0.0

    def probabilities(self, embed: Sequence[float]) -> List[float]:
        """Softmax probabilities over the labels for an embedding."""
        logits = []
        for c in range(len(self.labels)):
            total = self.bias[c]
            for i in range(min(self.dim, len(embed))):
                total += self.weights[c][i] * embed[i]
            logits.append(total)
        top = max(logits) if logits else 0.0
        exps = [math.exp(v - top) for v in logits]
        total = sum(exps)
        return [e / total for e in exps] if total > 0 else [0.0] * len(exps)

    def classify(self, embed: Sequence[float]) -> Tuple[str, Dict[str, float]]:
        """Classifies an embedding: (best label, per-label probabilities)."""
        probs = self.probabilities(embed)
        best = 0
        for i in range(1, len(probs)):
            if probs[i] > probs[best]:
                best = i
        table = {self.labels[i]: round(probs[i], 4)
                 for i in range(len(self.labels))}
        return (self.labels[best] if self.labels else ""), table

    def to_dto(self) -> Dict[str, Any]:
        """Serializes the head (used by checkpoints)."""
        return {"name": self.name, "labels": self.labels, "dim": self.dim,
                "weights": self.weights, "bias": self.bias,
                "trainedOn": self.trained_on, "finalLoss": self.final_loss}

    @classmethod
    def from_dto(cls, dto: Dict[str, Any]) -> "FeatureHead":
        """Rebuilds a head from its DTO."""
        head = cls(dto.get("name", "head"), list(dto.get("labels", [])),
                   int(dto.get("dim", 0)))
        head.weights = [list(row) for row in dto.get("weights", [])]
        head.bias = list(dto.get("bias", []))
        head.trained_on = int(dto.get("trainedOn", 0))
        head.final_loss = float(dto.get("finalLoss", 0.0))
        return head


@dataclass
class FineTuneReport:
    """Summary of one fine-tuning pass."""

    epochs: int
    initial_loss: float
    final_loss: float
    learning_rate: float
    samples: int
    improved: bool

    def __str__(self) -> str:
        verdict = "improved" if self.improved else "no gain"
        return (f"fine-tune: {self.epochs} epoch(s) at lr {self.learning_rate:0.2e}, "
                f"loss {self.initial_loss:0.3f} -> {self.final_loss:0.3f} {verdict}")


class ModelLab:
    """The model workshop: trains existing models, fine-tunes them, attaches
    new feature heads, snapshots weights into a byte-addressable
    :class:`WeightStore`, and checkpoints everything (architecture + weights
    + feature heads + byte weights) into one JSON file that restores its own
    model."""

    def __init__(self, model: Optional[TransformerLM] = None,
                 config: Optional[TransformerConfig] = None) -> None:
        self._model = model or TransformerLM(config or TransformerConfig())
        self._features: Dict[str, FeatureHead] = {}

    @property
    def model(self) -> TransformerLM:
        """The model under work."""
        return self._model

    @property
    def features(self) -> List[str]:
        """Attached feature-head names."""
        return list(self._features)

    def stats(self) -> Dict[str, Any]:
        """Quick stats about the model and its heads."""
        return {
            "vocabulary": self._model.vocabulary_size,
            "epochsTrained": self._model.epochs_trained,
            "lastLoss": self._model.last_loss,
            "featureHeads": {k: list(v.labels) for k, v in self._features.items()},
        }

    # ------------------------------------------------------------------ train
    def train(self, texts: Iterable[str],
              options: Optional[TransformerTrainOptions] = None):
        """Feeds the texts to the model's buffer and runs a training pass."""
        for text in texts:
            self._model.observe(text)
        return self._model.train(options or TransformerTrainOptions())

    def fine_tune(self, texts: Iterable[str], epochs: int = 2,
                  lr_scale: float = 0.3, decay: float = 0.95) -> FineTuneReport:
        """Continues training a TRAINED model at a reduced learning rate: the
        optimizer resets (the embedding table may have grown), the learning
        rate is ``cfg.learning_rate × lr_scale``, and early stopping kicks in
        after 2 stagnant epochs so a few new sentences cannot drag the base
        weights far away."""
        texts = list(texts)
        was_trained = self._model.is_trained
        initial = self._model.last_loss
        for text in texts:
            self._model.observe(text)
        lr = self._model.cfg.learning_rate * max(0.01, lr_scale)
        options = TransformerTrainOptions(
            epochs=max(1, epochs), learning_rate=lr, decay=decay,
            min_delta=1e-4, patience=2)
        report = self._model.train(options)
        baseline = initial if was_trained else report.initial_loss
        return FineTuneReport(report.epochs, baseline, report.final_loss,
                              lr, len(texts), report.final_loss < baseline)

    def evaluate(self, lines: Iterable[str]) -> Tuple[float, int]:
        """Validation loss on held-out lines (train/val discipline)."""
        return self._model.evaluate(list(lines))

    # --------------------------------------------------------------- features
    def attach_feature(self, name: str, samples: Sequence[str],
                       labels: Sequence[str], epochs: int = 300,
                       learning_rate: float = 0.5, l2: float = 1e-4) -> FeatureHead:
        """Trains a new feature head on the model's embeddings and attaches
        it. Calling it again with the same name REPLACES the old head
        (fine-tuning a feature is just re-attaching with more samples)."""
        if len(samples) != len(labels):
            raise ValueError("attach_feature: samples and labels must pair up")
        unique = sorted(set(labels))
        if len(unique) < 2:
            raise ValueError("attach_feature: needs at least two distinct labels")
        if not self._model.is_trained:
            raise RuntimeError("attach_feature: train the model first "
                               "(its embeddings are the head's input)")

        dim = self._model.cfg.dim
        label_index = {label: i for i, label in enumerate(unique)}
        head = FeatureHead(name, unique, dim)
        embeds = [self.embed_text(sample) for sample in samples]
        n = len(embeds)
        prev_loss = math.inf
        for _epoch in range(max(1, epochs)):
            grad_w = [[0.0] * dim for _ in unique]
            grad_b = [0.0] * len(unique)
            loss = 0.0
            for s, embed in enumerate(embeds):
                probs = head.probabilities(embed)
                y = label_index[labels[s]]
                loss -= math.log(max(probs[y], 1e-12))
                for c in range(len(unique)):
                    d = probs[c] - (1.0 if c == y else 0.0)
                    grad_b[c] += d
                    for i in range(dim):
                        grad_w[c][i] += d * embed[i]
            for c in range(len(unique)):
                head.bias[c] -= learning_rate * grad_b[c] / n
                for i in range(dim):
                    head.weights[c][i] -= learning_rate * \
                        (grad_w[c][i] / n + l2 * head.weights[c][i])
            loss /= n
            head.final_loss = loss
            if loss > prev_loss - 1e-6:
                break
            prev_loss = loss
        head.trained_on = n
        self._features[name] = head
        return head

    def predict_feature(self, name: str, text: str) -> Tuple[str, Dict[str, float]]:
        """Predicts with an attached head: (label, per-label probabilities)."""
        head = self._features.get(name)
        if head is None:
            attached = ", ".join(self._features) or "(none)"
            raise KeyError(f"no feature head named '{name}' (attached: {attached})")
        return head.classify(self.embed_text(text))

    def embed_text(self, text: str) -> List[float]:
        """Mean of the model's token embeddings — the input every head reads."""
        dim = self._model.cfg.dim
        ids = self._model._encode_text(text or "")
        if not ids:
            return [0.0] * dim
        mean = [0.0] * dim
        used = 0
        wte = self._model._wte
        for token_id in ids:
            if 0 <= token_id < len(wte):
                row = wte[token_id]
                for i in range(min(dim, len(row))):
                    mean[i] += row[i]
                used += 1
        if used:
            mean = [v / used for v in mean]
        return mean

    # --------------------------------------------------------------- weights
    def weights(self) -> WeightStore:
        """Snapshots the model's weights into a byte-addressable WeightStore:
        Set/Add per weight, SetByte/GetByte per byte; write back with
        apply_weights."""
        return WeightBridge.model_to_weight_store(self._model)

    def apply_weights(self, store: WeightStore) -> int:
        """Writes an edited WeightStore back into the model."""
        return WeightBridge.apply_weight_store(self._model, store)

    def set_byte_weights(self, table: Optional[ByteWeightTable]) -> None:
        """Installs (or clears) a per-byte weight table on the model: specials
        stay at 0, the 256 byte weights follow, trained merges (if any)
        inherit 0."""
        self._model.set_byte_weights(
            None if table is None else self._expand_table(table))

    def byte_weight_table(self) -> Optional[ByteWeightTable]:
        """The model's current byte-weight table (None when unset)."""
        bias = self._model.byte_weights
        if bias is None or len(bias) < 4 + 256:
            return None
        table = ByteWeightTable()
        for b in range(256):
            table.assign(b, bias[4 + b])
        return table

    @staticmethod
    def _expand_table(table: ByteWeightTable) -> List[float]:
        weights = table.to_array()
        return [0.0, 0.0, 0.0, 0.0] + list(weights)

    # ------------------------------------------------------------ checkpoint
    def checkpoint(self, path: str) -> None:
        """Saves model + feature heads + byte weights to one JSON file."""
        payload = {
            "format": "cognify-model-lab",
            "version": 1,
            "model": self._model.to_dict(),
            "features": {k: v.to_dto() for k, v in self._features.items()},
            "byteWeights": self._model.byte_weights,
        }
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)

    def restore(self, path: str) -> bool:
        """Restores a checkpoint; if the lab's current model doesn't match the
        checkpoint's architecture, a fresh model is built FROM the
        checkpoint's config. Returns True on success."""
        try:
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return False
        if payload.get("format") != "cognify-model-lab":
            raise ValueError(f"{path}: not a cognify-model-lab checkpoint")
        model_json = payload.get("model")
        if not model_json:
            raise ValueError(f"{path}: checkpoint has no model payload")
        if not self._model.load_dict(model_json):
            # Rebuild from the checkpoint's own architecture.
            cfg = TransformerConfig(
                dim=int(model_json.get("dim", 16)),
                heads=int(model_json.get("heads", 2)),
                layers=int(model_json.get("layers", 1)),
                loop=int(model_json.get("loop", 1)),
                context_len=int(model_json.get("context_len", 12)),
                ffn_mult=int(model_json.get("ffn_mult", 2)),
                tokenizer=ModelTokenizer(int(model_json.get("tokenizer", 0))),
            )
            fresh = TransformerLM(cfg)
            if not fresh.load_dict(model_json):
                return False
            self._model = fresh
        self._features.clear()
        for name, dto in (payload.get("features") or {}).items():
            self._features[name] = FeatureHead.from_dto(dto)
        byte_weights = payload.get("byteWeights")
        if byte_weights and len(byte_weights) == self._model.vocabulary_size:
            self._model.set_byte_weights(list(byte_weights))
        return True

    def export_feature_tensors(self, name: str) -> List[WeightTensor]:
        """A feature head as named tensors (head.W [classes x dim], head.b
        [classes]) — ready for the safetensors exporter."""
        head = self._features.get(name)
        if head is None:
            raise KeyError(f"no feature head named '{name}'")
        flat = [v for row in head.weights for v in row]
        return [
            WeightTensor("head.W", [len(head.labels), head.dim], flat),
            WeightTensor("head.b", [len(head.labels)], list(head.bias)),
        ]
