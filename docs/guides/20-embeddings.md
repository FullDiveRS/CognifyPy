# 20 — Embeddings

> **C#:** `src/Cognify/Embeddings/` (EmbeddingModel.cs, EmbeddingModule.cs) · **Python:** `cognify/capabilities/embeddings.py` (+ `learning/encoder.py` feature encoder) · **Tests:** `EmbeddingTests` (+ `test_learning.py`)

## What it is

A sense of meaning without a neural network: a **hashed n-gram embedder** that turns text into deterministic unit vectors, plus a bounded semantic store with nearest-neighbor search — and a duplicate detector that lets the mind notice "I've heard this before".

## The embedder

`HashedNGramEmbedder(dimensions = 64)` (throws below 16). Features: word unigrams (weight 1.0), word bigrams (0.7), and character 3-grams over `#`-joined words (0.35). Each feature is hashed into the dimension space with **two FNV-1a hashes** (seeds 2166136261 and 16777619 — one-permutation-hashing style): bucket 1 gets ±weight (sign from the hash's high bit), bucket 2 gets weight × 0.5; the vector is then L2-normalized. Pure hashing, no RNG — **deterministic by construction** and identical across processes and languages. `Similarity(a, b, dimensions = 64)` and `CosineSimilarity(a, b)` (clamped 0..1, 0 on length mismatch) are static helpers.

## The store

`EmbeddingStore(capacity = 500)`: FIFO eviction, thread-safe; `Add(text, vector, tag = "")`, `Search(vector, topK = 3, minSimilarity = 0.05)`, `Search(text, model, ...)`, `All()`, `Clear()`. Entries are `SemanticEntry(Text, Vector, Tag, CreatedAt)`.

## In the cycle

`EmbeddingModule` (Order 14) embeds `context.EffectiveContent`, searches **before** inserting (the query never matches itself), publishes `Bag["embedding.vector" | "semantic.neighbors" | "semantic.duplicate"]`, notes top neighbors in the thought stream (similarity ≥ 0.25), stores every input tagged with the stimulus kind, and flags `LastInputWasDuplicate` when the top hit ≥ `DuplicateThreshold = 0.92`. The store is where the mind's semantic memory lives — persisted in the `semantic` SQLite table (text, vector, tag, created_at) and restored with the mind.

```csharp
var emb = mind.SemanticMemory!;
emb.Remember("sparrows fly south in winter", "fact-ish");
foreach (var hit in emb.FindSimilar("birds migrating", 3))
    Console.WriteLine($"{hit.Text} -> {hit.Similarity:0.00}");
Console.WriteLine(mind.SemanticSimilarity("a dog runs", "the dog is running"));
```

```python
mind.embeddings.remember("sparrows fly south in winter", tag="fact-ish")
print(mind.semantic_similarity("a dog runs", "the dog is running"))
```

## Options & defaults

`EmbeddingOptions`: `Dimensions = 64`, `Neighbors = 3`, `Capacity = 500`, `DuplicateThreshold = 0.92`, fluent `.Dim(v)`. `SemanticSimilarity` throws without the module (strict mode) and returns 0 in lenient mode.

## Python twin

Same hashing scheme and weights (`HashingEncoder` at dims 128 for features, capability-level embedding service for similarity/nearest-k), same duplicate detection (mirrored by `test_learning.py`, `test_capabilities.py`).

## Gotchas

- Hashed embeddings capture *lexical* similarity — paraphrases with disjoint wording score low; combine with memory recall and reasoning for real semantics.
- Dimensions is a capacity/quality dial: 16 minimum, 64 default; larger dims dilute small stores.
- Vectors persist at full precision; a dim change after restore refuses to mix.
