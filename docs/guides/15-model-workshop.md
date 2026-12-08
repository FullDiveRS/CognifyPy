# 15 — Model workshop (ModelLab) — C#

> **C#:** `src/Cognify/Learning/ModelLab.cs` · **Python:** `cognify/learning/model_lab.py` · **Tests:** `WeightIOTests` (C#) · `test_weight_lab.py` (Python)

## What it is

The workbench for training, extending and checkpointing a transformer **outside the Mind**: full training passes, gentle fine-tuning, feature heads grafted onto frozen embeddings, per-byte inference biases, and one-file checkpoints that restore their own architecture. Available in **both twins** since the parity round (Python: `cognify/learning/model_lab.py`).

## Training and fine-tuning

- `Train(texts, options = null)` — full passes with the same `TransformerTrainOptions` as the Mind's model.
- `FineTune(texts, epochs = 2, lrScale = 0.3, decay = 0.95)` — continues a trained model at a reduced learning rate (config LR × lrScale, early stop after 2 stagnant epochs, `MinDelta = 1e-4`) so new material blends in instead of overwriting; returns `FineTuneReport(Epochs, InitialLoss, FinalLoss, LearningRate, Samples, Improved)`.
- `Evaluate(lines)` — held-out cross-entropy (nats/token, positions).

## Feature heads — new skills without touching the base

`AttachFeature(name, samples, labels, epochs = 300, learningRate = 0.5, l2 = 1e-4)` trains a `FeatureHead` (softmax regression over the model's **own mean token embedding** — the base weights stay frozen) and grafts it on; re-attaching a name replaces it. `PredictFeature(name, text)` returns `(label, probabilities)`; `EmbedText(text)` exposes the embedding; `ExportFeatureTensors(name)` yields the head as tensors (`{name}.W` `[classes×dim]`, `{name}.b`) for safetensors export. Heads persist inside checkpoints.

## Byte weights

`SetByteWeights(ByteWeightTable)` / `ByteWeightTable()` install a per-byte inference bias — the 256 double weights flatten onto the vocabulary at prediction/generation time (specials stay 0) without touching trained weights; persisted in snapshots (`LmDto.ByteWeights`) and checkpoints. See [16 — Weight I/O](16-weight-io.md) for the table type itself.

## Checkpoints

`Checkpoint(path)` writes **one JSON file** tagged `format = "cognify-model-lab"`, `version = 1`: the full serialized model (architecture config, vocabulary or byte merges, weights, training stats), all feature heads and the byte-weight table. `Restore(path)` returns false on anything invalid — and restores the checkpoint's **own architecture**: when the lab's current model doesn't match, a fresh one is built from the snapshot's config. Public read access for feature heads and snapshot-driven construction comes from `TransformerLM.EncodeTextPublic` / `EmbeddingRow` / `FromSnapshot`.

## Weight bridge

`lab.Weights()` snapshots the model into a `WeightStore`; `lab.ApplyWeights(store)` writes edits back — the same `WeightBridge` path documented in [16](16-weight-io.md). `Stats()` reports parameters, vocabulary and training history.

```csharp
var lab = new ModelLab(new TransformerConfig { Dim = 48, Layers = 3, ContextLen = 24 });
lab.Train(corpus, new TransformerTrainOptions { Epochs = 40 });
var ft = lab.FineTune(newCorpus, epochs: 2, lrScale: 0.3);
lab.AttachFeature("sentiment", samples, new[] { "positive", "negative" });
var (label, probs) = lab.PredictFeature("sentiment", "I loved every minute");
lab.Checkpoint("sentiment-lab.coglab.json");
// later: lab.Restore("sentiment-lab.coglab.json")  — architecture comes back with it
```

## Python twin

Fully ported: `cognify.learning.model_lab` mirrors `ModelLab`/`FeatureHead`/`FineTuneReport` end to end (tests: `tests/test_weight_lab.py`). The Py transformer gained `set_byte_weights`/`byte_weights` and `apply_tensors` in the same round — the two halves the workshop needs. Checkpoints restore their own architecture on the Python side too (a mismatched lab rebuilds the model from the checkpoint's config).

## Gotchas

- Feature heads need a **trained** model — untrained embeddings carry no signal.
- `Restore` is all-or-nothing: an invalid file returns false and changes nothing.
- Byte weights are inference-only; they never change training gradients.
