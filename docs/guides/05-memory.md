# 05 — Memory

> **C#:** `src/Cognify/Memory/` (MemoryModule.cs, MemoryRecord.cs, AssociativeNetwork.cs) · **Python:** `cognify/memory/` · **Tests:** `MemoryTests`, `RepetitionTests`, `ConversationalWebTests` (+ `test_memory_goals.py`, `test_conversation.py`)

## What it is

Three stores with different jobs: **short-term** (a FIFO working set of 12), **long-term** (decaying, strength-ranked knowledge of what mattered), and **episodic** (event memories tagged with the emotion of the moment). A weighted **associative network** links co-occurring concepts so recall can spread beyond exact keywords.

## Records and their life

A `MemoryRecord` carries `Content`, `Kind`, `Importance` (0..1), `Strength` (0..1), timestamps, `RecallCount`, an optional emotion tag (`EmotionType` + intensity), `Source`, and `IsFlashbulb`. Initial strength = 1.0 for flashbulbs (emotion intensity ≥ 0.75) else `clamp(0.55 + 0.3·importance, 0.3, 0.9)`.

- **Decay** (per `Tick()`): long-term decays at `DecayRate = 0.01`, episodes at half rate; entries forget at strength ≤ 0.06 (flashbulbs exempt). Decay rate scales with unimportance: `strength −= rate·(1−importance)`.
- **Rehearsal** beats decay: recall reinforces (+`RecallBoost = 0.05`, `RecallCount++`), and a near-duplicate write (token Jaccard ≥ 0.9) strengthens the existing record instead of adding a copy.
- **Consolidation** (STM→LTM) happens three ways: write-time (importance ≥ `LongTermThreshold = 0.60`), recall-driven (`RecallCount ≥ 2`), or strength-driven (`Strength ≥ 0.9`).
- **Emotion boosts** writes: emotion intensity ≥ 0.45 raises importance +0.2 (capped 0.7 target).

## What gets written, with what source

| Path | Store | Importance | Source |
|---|---|---|---|
| every cycle's stimulus (Event → Episodic, else STM) | per kind | `0.3 + 0.4·intensity` | stimulus kind |
| `Mind.Teach` | LTM | 0.55 | `"taught"` |
| `Mind.Train*` sayings | LTM | 0.5 | `"trained"` |
| web search/explore pages | LTM | 0.6–0.7 | `"web"` |
| conversation topic shifts / periodic summaries | LTM | 0.5 / 0.45 | `"conversation"` |
| video scenes, voice clones | Episodic / LTM | 0.4 / 0.6 | `"vision"` / `"voice"` |

## Recall

`Recall(query, max = 3, selfText = null)`:

1. keyword score = content-word overlap / query tokens;
2. relevance gate — a record must share a non-stopword content word (flashbulbs bypass);
3. score = `keywordScore·1.6 + salience`, where `salience = strength·(0.5 + importance)·(0.6 + 0.4·recency)` with `recency = 1/(1 + ageHours/24)`;
4. associative spread: the query tokens activate the network (depth 2, top 6) and records containing activated concepts gain `+ activation·0.4`;
5. a **self-echo guard** drops records ≥ 0.85 Jaccard against the mind's own last reply (so it doesn't recall itself at itself);
6. keep scores > 0.12, reinforce the survivors.

## The associative network

Undirected weighted graph; every stored memory links its content tokens (>3 chars, ≤8 per memory, weight 0.15; edges cap at 1.0). `Activate(seeds, depth = 2, max = 8, decay = 0.5)` is textbook spreading activation (seeds 1.0, gain = activation·weight·decay, <0.02 pruned).

## API

`Mind.Memory` (Python: `mind.memory`) exposes: `Recall(query, max, selfText)`, `RecentShortTerm()`, `LongTermMemories(minStrength = 0)` (strength-desc), `Episodes()` (newest first), `StrengthOf(content)`, `Counts` (per store), `Associations` (with `Activate` and `AllEdges`/`RestoreEdge` for persistence).

```csharp
var memory = mind.Memory!;
memory.Recall("sparrow wings", max: 5);
foreach (var m in memory.Episodes().Take(3)) Console.WriteLine($"[{m.Source}] {m.Content} ({m.Strength:0.00})");
memory.Associations.Activate(new[]{"sparrow", "wings"}, depth: 2, max: 6);
```

```python
neighbors = mind.memory.recall("sparrow wings", max_n=5)
```

## Options & defaults

`MemoryOptions`: `ShortTermCapacity = 12`, `LongTermThreshold = 0.60`, `DecayRate = 0.01`, `RecallBoost = 0.05`, `UseAssociations = true`. Persistence stores every field (`memories` table) plus association edges (`associations` table) — see [32 — Persistence](32-persistence.md).

## Python twin

Same stores, thresholds, decay/consolidation rules and associative recall (mirrored by `test_memory_goals.py`); Python recalls via `mind.memory.recall(...)`.

## Gotchas

- `Recall` requires content-word overlap — synonyms won't match; that's what embeddings ([20](20-embeddings.md)) are for.
- Strength is a *persistent* field: after restore, old memories continue decaying from their saved strength.
- The self-echo guard needs the last reply text (`selfText`); in direct API calls pass it yourself if you want the behavior.
