# Cognify — Per-Feature Guides

One guide per feature. Each explains what the feature does, how it works internally, its full public API with exact signatures and defaults, how to wire it in, and where its tests live. Everything here was written from source, not memory.

**Start here → [DOCUMENTATION.md](../DOCUMENTATION.md)** is the complete reference with the big picture (quick start, training guide, serving). These guides go one level deeper, feature by feature. Both are language-twin documents: every feature exists in **Cognify (C#)** and **CognifyPy (Python)** unless a guide says otherwise, and each guide ends with an explicit twin-status note.

## The guides

### The mind itself

| Guide | Feature |
|---|---|
| [01 — Mind & the cognitive cycle](01-mind-and-cycle.md) | the `Mind` kernel, the per-stimulus cycle, events, stimulus/response objects |
| [02 — MindBuilder & configuration](02-builder-and-config.md) | every `With*` method, `MindConfig`, effort ladders and ceilings, lenient mode |

### Cognition

| Guide | Feature |
|---|---|
| [03 — Reasoning & arithmetic](03-reasoning.md) | facts, rules, forward chaining, induction, taught arithmetic, word problems |
| [04 — Thinking](04-thinking.md) | chain of thought, response styles, deliberation scoring, the impulse gate |
| [05 — Memory](05-memory.md) | short-term / long-term / episodic stores, decay, consolidation, associations |
| [06 — Emotions](06-emotions.md) | 37 emotions, OCC-style appraisal, mood, impulses |
| [07 — Goals](07-goals.md) | drives, goal lifecycle, urgency, the tag→action planner |
| [08 — Personality & gender](08-personality.md) | Big Five traits, emotion modulation, pronoun sets |

### Learning & language models

| Guide | Feature |
|---|---|
| [09 — Learning engines](09-learning-engines.md) | MicroNet, DeepNet, Adam, the hybrid Q+neural style learner, experience replay |
| [10 — Self-improvement](10-self-improvement.md) | implied feedback, wording scores, sayings pruning |
| [11 — Next-token prediction](11-language-prediction.md) | trigram n-gram with stupid backoff, hybrid blending, fluency scoring |
| [12 — Vocabulary growth (Lexicon)](12-lexicon.md) | word discovery, fresh-word weaving |
| [13 — TransformerLM](13-transformer.md) | the transformer: config, training loop, Loop depth, generation |
| [14 — Byte-level tokenizer](14-byte-tokenizer.md) | byte BPE, the byte↔printable map, tokenizer files |
| [15 — Model workshop (ModelLab)](15-model-workshop.md) | train/fine-tune, feature heads, checkpoints, byte weights *(C#-only)* |
| [16 — Weight I/O & translation](16-weight-io.md) | `.cogw`, safetensors/NumPy/GGUF readers, GPT-2/Llama translation *(C#-only)* |

### Perception

| Guide | Feature |
|---|---|
| [17 — Vision](17-vision.md) | the vision module, scene analysis, pluggable backends |
| [18 — Imaging codecs](18-imaging.md) | PNG (adaptive filters, Adam7), JPEG read+export, BMP, GIF, PNM |
| [19 — Audio](19-audio.md) | hearing, WAV analysis, the DSP suite (filters, stems, voice cloning) |
| [20 — Embeddings](20-embeddings.md) | hashed n-gram embedder, semantic store, duplicate detection |
| [21 — Multilingual](21-multilingual.md) | language detection (scripts + stopwords), phrasebook |
| [22 — Translation pack](22-translation-pack.md) | EN↔ES/FR/DE/ZH phrasebook translator, stream translator, speech commands |

### Action

| Guide | Feature |
|---|---|
| [23 — Tools](23-tools.md) | the tool contract, registry, built-ins, auto-invocation rules |
| [24 — Web search & exploration](24-web.md) | search-into-results, `ExploreSite`, the fetch stack, honest bot UA |
| [25 — Code](25-code.md) | scaffolds in 5 languages, string-aware analyzer, SQL dialects, fence parsing |
| [26 — Coding agent](26-coding-agent.md) | PLAN→DRAFT→AUDIT→REVISE→VERIFY *(C#-only)* |
| [27 — Data analytics](27-data-analytics.md) | CSV/TSV in, stats/correlation/regression/outliers out *(C#-only)* |
| [28 — Music](28-music.md) | mood → composition → WAV + Standard MIDI File |
| [29 — Security](29-security.md) | 11 defensive audit rules, password strength, log screening *(C#-only)* |
| [30 — Media generation](30-media-generation.md) | images/GIF/AVI/WAV from prompts, speech synthesis, media store |

### Infrastructure

| Guide | Feature |
|---|---|
| [31 — Export](31-export.md) | GGUF (archive + llama.cpp), safetensors (+shards), tokenizer files, chat templates, diagnostics |
| [32 — Persistence](32-persistence.md) | the snapshot, the SQLite store (19 tables), restore semantics |
| [33 — CLI & demos](33-cli-and-demos.md) | the two demos, slash commands, shipped corpora and examples |
