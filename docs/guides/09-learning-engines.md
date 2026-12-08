# 09 — Learning engines

> **C#:** `src/Cognify/Learning/` (MicroNet.cs, Deep/DeepNet.cs, Deep/AdamOptimizer.cs, SelfLearningModule.cs, NeuralStyleEngine.cs, Experience.cs) · **Python:** `cognify/learning/` (`micro_net.py`, `deep_net.py`, `adam.py`, `learner.py`, `qlearn.py`, `encoder.py`) · **Tests:** `LearningTests`, `DeepLearningTests`, `HybridEngineTests` (+ `test_learning.py`, `test_deep_learning.py`, `test_hybrid.py`)

## What it is

The reinforcement heart of the mind. Every reply the mind gives is an **action** (a response style); every reward — explicit (`Reinforce`) or inferred — trains three cooperating learners: a symbolic **Q-table**, a neural **reward predictor**, and a neural **style net**, blended into one hybrid score that thinking's deliberation consumes.

## The three learners

**MicroNet** — a tiny feed-forward net (input→tanh hidden→sigmoid output) with real backprop. Live sizes: 32 hashed features → 20 hidden → 3 outputs `[reward, valence, novelty]` (from `LearningOptions`: `FeatureDim = 32`, `HiddenUnits = 20`, `LearningRate = 0.08`, `Seed = 42`). `Predict(input)`, `Train(input, target, learningRate)` (one gradient step on MSE, returns pre-update error), `Serialize/Deserialize`.

**DeepNet** — the general workhorse (arbitrary hidden stack, He init, GELU/ReLU/Tanh, dropout, L2, Adam, softmax/sigmoid/linear heads, mini-batch `Train(X, Y, epochs, learningRate, batchSize = 32)`, class-index overload for softmax heads). Used standalone (tests, intents) rather than inside the cycle. Serialization keeps weights but **not** Adam moments.

**AdamOptimizer** — paper defaults (β₁ 0.9, β₂ 0.999, ε 1e-8), named-parameter `Step`/`StepVec`, `Reset()` when a tensor resizes. Shared by DeepNet and TransformerLM. No built-in weight decay (DeepNet adds L2 to gradients itself).

## The hybrid decision engine

`SelfLearningModule` (Order 60; Python `learner.LearningModule`):

- **Actions = response styles**: 9 slots (the composer's styles + spares). Python names five actions explicitly (`direct, emotional, curious, share_thought, trained`) with priors 0.55/0.50/0.60/0.45/0.50 and a **Python-only** `QLearningAgent` (`qlearn.py`: ε-greedy 0.25→0.05, α 0.5, γ 0.9, state = `Q-or-S / valence / novelty`) — in C# the Q-table lives inside `SelfLearningModule` as `Dictionary<int,(double Q,int Count)>` with the update `q += α(r−q)`, α = `1/(1+0.5·count)`.
- **NeuralStyleEngine**: a MicroNet over `[features(32) | style one-hot | valence | arousal]` predicting reward 0..1.
- **The blend**: `symbolic = 0.4·Q + 0.3·prior + 0.3·rewardNet`, final = `(1−NeuralWeight)·symbolic + NeuralWeight·neural`. `NeuralWeight` starts **0.45** and adapts by an EMA(0.1) of prediction error toward 0.75 (err < 0.15) or 0.30 (err > 0.30), stepping 0.05, clamped 0.25–0.80.
- **Feature encoding**: hashed text features ([20 — Embeddings](20-embeddings.md) sibling) via `HashingEncoder` (Python; dims 128) / the C# feature hash (32 dims).

## Rewards

- **Explicit**: `mind.Reinforce(reward)` (−1..1) or a `Stimulus.Feedback(reward)` stimulus — the module auto-reinforces on Feedback in its cycle. `Reinforce` also makes the mind feel Joy/Sadness ∝ |reward|·0.6.
- **Implied** (the next turn grades the last reply): that's [10 — Self-improvement](10-self-improvement.md), which calls `ObserveAction` + `Reinforce` to close the loop.
- **Experience replay**: every experience `(features, action, reward)` is stored (capacity 200 C# / 256 Python); `Replay(epochs = 3)` retrainss the reward net on the buffer.

## API

`mind.Learning` (Python: `mind.learner`): `Reinforce(reward)`, `QTable`, `Stats` (`TotalExperiences`, `TrainingSteps`, `AverageReward`, `LastLoss`, `ExplorationRate`, `NeuralWeight`), `Replay(epochs)`, plus `ObserveAction(features, styleId, valence, arousal)` used by thinking.

```csharp
var learner = mind.Learning!;
learner.Reinforce(0.8);                       // the last reply was good
var stats = learner.Stats;
Console.WriteLine($"avg reward {stats.AverageReward:0.00}, neural weight {stats.NeuralWeight:0.00}");
learner.Replay(5);
```

```python
mind.feedback(0.8)
print(mind.learner.stats())
```

## Options & defaults

`LearningOptions`: `FeatureDim = 32`, `HiddenUnits = 20`, `LearningRate = 0.08` (fluent `.Rate(v)`), `BaseExploration = 0.15` (the ε handed to thinking, modulated by Openness), `ExperienceCapacity = 200`, `Seed = 42`.

## Python twin

Same hybrid formula, priors and adaptive neural weight. Python splits Q-learning into a standalone `QLearningAgent` class (C# embeds it) and defaults replay to 256 experiences. `TransformerTrainOptions.epochs` defaults to 8 in Python vs 12 in C# ([13 — TransformerLM](13-transformer.md)).

## Gotchas

- Rewards without `WithSelfLearning` throw in strict mode — lenient mode ignores them.
- `DeepNet` serialization drops Adam moments: resume training with a warmup or lower LR.
- The neural weight is *earned*: an unpredictable environment keeps it near 0.25–0.45 (symbolic dominance).
