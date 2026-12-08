# 13 — TransformerLM

> **C#:** `src/Cognify/Learning/Deep/TransformerLM.cs` · **Python:** `cognify/learning/transformer.py` · **Tests:** `TransformerTests`, `LoopTransformerTests`, `TrainingTests` (+ `test_transformer.py`)

## What it is

A real decoder-only transformer with attention, GPT-style initialization and weight-tied output head — small enough to train inside a cognitive cycle on CPU, complete enough to export to llama.cpp ([31 — Export](31-export.md)). The mind holds one as `mind.NeuralLanguageModel` (Python `mind.neural_language_model`); it observes everything the mind reads and says and **trains lazily**.

## Configuration (defaults, both twins in lockstep)

| Property | Default | Meaning |
|---|---|---|
| `Dim` / `Heads` / `Layers` | 16 / 2 / 1 | the stack |
| `Loop` | 1 | weight-tied recurrent depth 1–8 ([below](#the-loop-mode)) |
| `ContextLen` | 12 | tokens of context per window |
| `FfnMult` | 2 | FFN width = Dim × FfnMult |
| `Dropout` | 0.1 | attention + FFN, inverted |
| `LearningRate` | 3e-3 | Adam rate |
| `Seed` | 42 | determinism |
| `MaxVocab` | 2048 | overflow → `<unk>` |
| `Tokenizer` | Word | or ByteLevel ([14](14-byte-tokenizer.md)) |
| `BatchSize` / `MaxWindowsPerEpoch` | 16 / 96 | per-epoch window budget |
| `GradClip` | 1.0 | global L2 norm clip |

Specials occupy ids 0–3 (`<pad> <unk> <bos> <eos>`); init is N(0, 0.02) on learned matrices, ones/zeros on LayerNorm; the output head is weight-tied to the embedding. Vocab grows on `Observe` (word mode) — growth resets Adam; in byte mode the vocab is fixed at build time.

## The training loop

`Train(options)` / `Train(epochs = 12)` / `AutoTrain()`: every buffered sentence (buffer cap 1000) is wrapped `<bos>…<eos>` and cut into **all contiguous windows** of exactly `ContextLen` (left-padded with BOS; targets = context shifted left). Windows shuffle per epoch (seeded Fisher-Yates) capped at `MaxWindowsPerEpoch`; batches of 16. Loss = cross-entropy in **nats/token** over the full vocab at every position; Adam with global-norm clipping. `TransformerTrainOptions`: `Epochs = 12`, `LearningRate = null` (keep config's), `Decay = 1.0` (per-epoch LR multiplier), `MinDelta = 0.0`, `Patience = 0` (early stop after N stagnant epochs), `Progress` callback. Fewer than 3 tokens → zero-epoch no-op.

**Lazy auto-train**: after every cycle both the stimulus and reply are observed; when ≥ 800 new tokens accumulate, `AutoTrain()` runs 3 epochs. `lm.ShouldAutoTrain` exposes the flag. A too-small model + huge corpus will *not* hang — window budgets bound every epoch (this was a real bug once; the defaults now match the Python twin exactly and the 1,186-line `words-and-meanings` corpus trains in ~26 s).

## The Loop mode

`Loop = 2` with `Layers = 1` runs **one block's weights twice** per forward pass — Universal-Transformer/ALBERT-style weight tying: same parameter count, twice the effective depth; gradients sum over applications so it trains exactly like a tied deeper stack. Snapshots are loop-aware (a one-pass model refuses a looped snapshot and vice versa); the llama.cpp export **unrolls** it into `Layers × Loop` physical blocks (same function, since llama.cpp can't tie weights across blocks).

## Using it

```csharp
var report = mind.TrainDeepModel(TransformerTrainOptions { Epochs = 40, Decay = 0.95, Patience = 5, MinDelta = 1e-4 });
Console.WriteLine(report);   // e.g. "40 epoch(s) on 96 window(s): loss 4.1 -> 1.9 (2,592 parameters, 96 words, 812 ms)"
foreach (var t in mind.PredictNext("good", 3)) Console.WriteLine(t);
Console.WriteLine(mind.NeuralLanguageModel!.Generate("once upon a time", maxTokens: 12, temperature: 0.8));
```

`Generate(prompt, maxTokens = 12, temperature = 0.8)` samples with temperature (floor 0.05), keeps EOS inside the distribution so sentences self-end, and suppresses any token that would land 3× in a row. `Evaluate(lines)` scores held-out lines in nats/token (NaN when untrained) — the metric behind `TrainFile` validation and the workshop's `Evaluate`. The report carries `Epochs`, `Windows`, `InitialLoss`, `FinalLoss`, `Parameters`, `Vocabulary`, `Duration`, `PerEpochLosses`, `LearningRates`, `StoppedEarly`.

## Python twin

Identical architecture, loop semantics, windowing, nats/token loss, auto-train (800/3) and generation guards. Defaults match exactly (the C# mirror was deliberately re-tuned to Python's numbers). One real difference: `TransformerTrainOptions.epochs` defaults to **8 in Python, 12 in C#**.

## Gotchas

- Window budgets (96/epoch) bound cost — raise `MaxWindowsPerEpoch` *and* epochs together for real training runs.
- Word-mode vocab growth resets Adam; byte mode ([14](14-byte-tokenizer.md)) avoids that entirely.
- `temperature → 0` degenerates to greedy; the floor is 0.05.
- Exporting an untrained transformer to llama.cpp throws — train first.
