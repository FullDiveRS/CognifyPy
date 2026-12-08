# 11 — Next-token prediction (n-gram + hybrid)

> **C#:** `src/Cognify/Learning/NextTokenModel.cs`, `Learning/Deep/HybridNextToken.cs` · **Python:** `cognify/learning/next_token.py`, `hybrid_next_token.py` · **Tests:** `NextTokenTests`, `HybridEngineTests` (+ `test_next_token.py`, `test_hybrid.py`, `test_transformer.py`)

## What it is

The always-on language model: a compact **trigram with stupid backoff** that observes everything the mind reads and says, plus a **hybrid blender** that mixes it with the transformer when one is trained. It powers `mind.PredictNext(...)` and `mind.ScoreFluency(...)`.

## The n-gram

`NextTokenModel` counts 1/2/3-grams per sentence (`Observe(text)`; capped at 120,000 bigram/trigram keys). Prediction follows stupid backoff (Brants 2007): trigram ratio → bigram ×0.4 → Laplace-smoothed unigram ×0.16; candidates come from trigram → bigram → top-40 unigrams and are renormalized over the returned set. `Score(text)` is mean per-token log-prob (0 when untrained). Persistence caps serialization at 60,000 entries keeping count ≥ 2; `Merge(other)` combines two models (used on restore so post-save observations survive — see [32 — Persistence](32-persistence.md)).

## The hybrid

`HybridNextToken.PredictNext(ngram, neural, context, count = 5, neuralWeight = 0.6)` blends over the union of both candidate sets: `p = w·p_neural + (1−w)·p_ngram`, renormalized over top-k. If the transformer is untrained (or the tokenizer is byte-level) it degrades to pure n-gram. `HybridNextToken.Fluency(...)` weights the two fluency scores (neural weight 0.5).

## API

```csharp
foreach (var p in mind.PredictNext("good", 3))
    Console.WriteLine($"{p.Token}: {p.Probability:0.000}");
Console.WriteLine(mind.ScoreFluency("birds are animals"));   // 0..1-ish mean log-prob
```

```python
for p in mind.predict_next("good", 3):
    print(p.token, round(p.probability, 3))
```

The transformer side of this story is [13 — TransformerLM](13-transformer.md); the vocabulary the n-gram learns is distinct from the Lexicon ([12](12-lexicon.md)).

## Python twin

Same backoff constants (0.4 / 0.16), caps, merge-on-restore semantics and hybrid weights (`test_next_token.py`, `test_hybrid.py`, `test_transformer.py` round-trip it).

## Gotchas

- The n-gram is *statistical memory*, not knowledge: it shapes style and fluency, never facts.
- Caps mean extremely long-lived minds forget their oldest rare n-grams (by design).
- `ScoreFluency` returns 0 for an untrained model — check `LanguageModel.IsTrained`.
