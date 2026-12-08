# 32 — Persistence

> **C#:** `src/Cognify/Persistence/` (MindSnapshot.cs, SqliteMindStore.cs) · **Python:** `cognify/persistence/` (`store.py` `SqliteMindStore`) + `mind.to_dict()/from_dict` · **Tests:** `PersistenceTests`, `TrainingTests`, `VocabularyTests`, `HybridEngineTests`, `SelfImprovementTests` (+ `test_persistence_integration.py`)

## What it is

One SQLite file holds the whole mind: identity, configuration, every memory, fact, rule, goal, drive, emotion, learned weight, lexicon entry, saying and both language models. Save is a full-replace snapshot; restore rebuilds the mind around it.

## The snapshot

`MindSnapshot.Capture(mind)` collects (and `ApplyTo(mind)` restores):

- **Identity/config**: name, description, cycle count, saved-at, the entire `MindConfig` as JSON (personality and gender restore from it, with pronoun sets sanitized to presets);
- **Affect**: emotions by name (intensities), mood valence/arousal;
- **Memory**: all `MemoryDto`s (kind, content, importance, strength, created/recalled timestamps, recall count, emotion tag, source) deduped by id across the three stores, plus association edges `[a, b, weight]`;
- **Knowledge**: facts `[s, p, o, confidence, source]` and rule payloads;
- **Motivation**: goals (with status + deadline) and drives `[name, level, growth]`;
- **Learning**: MicroNet weights, style network, Q-table `[action, q, count]`, learning stats, the self-improvement ledger;
- **Language**: lexicon entries + spoken marks, the n-gram model, the transformer (`NeuralLanguageModelJson` — restored with the **snapshot's own architecture** when dims differ), the sayings pool, and the semantic embedding store (text/vector/tag/created_at).

Restore is tolerant by design: unknown emotion names skip via `TryParse`, a missing neural payload yields a fresh untrained model, the n-gram model **merges** (post-save observations survive), and `NeuralWeight = 0` in old snapshots keeps the default blend.

## The SQLite store

`SqliteMindStore(path)` — **19 tables**: `profile(key,value)` (name, description, cycles, saved_at, config JSON), `emotions`, `mood`, `memories`, `facts`, `rules`, `goals`, `drives`, `learning`, `stylenet`, `lexicon`, `lexicon_spoken`, `qtable`, `associations`, `semantic`, `sayings`, `langmodel`, `deeplangmodel`, `selfimprovement`. Save deletes and re-inserts all dynamic tables in **one transaction**; `Exists()` checks the `profile` table; compatibility with older files is handled by `CREATE TABLE IF NOT EXISTS` and per-table `TableExists` guards (there is no schema version number — tolerance, not versioning).

## API & wiring

```csharp
var mind = MindBuilder.Create("Aria")
    .WithMemory().WithEmotions()
    .WithPersistence("aria.db", autoSaveEveryCycles: 25)   // 0 = manual only
    .Build();
await mind.SaveAsync();                       // uses the configured store
var mind2 = MindBuilder.Restore("aria.db");   // rebuilds with all modules, then applies the snapshot
await mind2.LoadFromAsync("other.db");        // re-skin an existing mind
```

`SaveAsync(path = null)` uses the configured store or creates one; without any store and no path it throws `PersistenceException`. Python: `SqliteMindStore(path).save(mind, name=None)` / `.load(mind)` plus the dict snapshot (`mind.to_dict()` / `Mind.from_dict(data)`); the demo minds live in `demo_minds.db`.

## Python twin

Same snapshot breadth (memories/facts/goals/learning/lexicon/sayings/language models) and full-replace semantics (`test_persistence_integration.py` round-trips it); Python additionally exposes the `to_dict`/`from_dict` JSON snapshot for hosts that want their own storage.

## Gotchas

- Save is **full-replace** — concurrent writers to the same file will clobber; one mind per file.
- Auto-save is cycle-based (`autoSaveEveryCycles`); long-running hosts should also save on shutdown.
- The transformer restores with the snapshot's architecture; a differently-configured current model is rebuilt to match, not merged.
