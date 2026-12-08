# 14 — Byte-level tokenizer

> **C#:** `src/Cognify/Learning/Deep/ByteLevelTokenizer.cs`, `Export/TokenizerExporter.cs` (byte mode) · **Python:** `cognify/learning/byte_tokenizer.py`, `export/tokenizer.py` · **Tests:** `ByteTokenizerTests` (+ `test_byte_tokenizer.py`)

## What it is

The fix for out-of-vocabulary, permanently: in byte-level mode **every UTF-8 byte is a token**, so nothing the mind reads can ever become `<unk>`, and an optional trained BPE merges frequent byte sequences back into compact pieces.

## The token space (fixed at build time)

| ids | contents |
|---|---|
| 0–3 | specials `<pad> <unk> <bos> <eos>` (`SpecialCount = 4`) |
| 4–259 | the 256 raw bytes (id = byte + 4; `ByteBase = 4`) |
| 260+ | learned merge pieces (`MergeBase = 260`) |

In this mode `Observe` **never grows the vocabulary** — what exists at init is what the model keeps forever, which is what makes snapshots, checkpoints and exports stable.

## Training the tokenizer

`ByteLevelTokenizer.Train(corpus, mergeCount: 256)` is a real byte-level BPE trainer: repeatedly count adjacent piece pairs across the corpus, merge the most frequent (deterministic tie-break by pair id) until the budget is spent; with zero merges it is losslessly raw bytes. `Encode(text)` runs greedy lowest-rank-first BPE; `Decode(ids)` skips specials. `PieceBytes(id)` / `PieceText(id)` expose each piece; `PieceCount` / `MergeCount` / `Merges` report the inventory.

**The byte↔printable map** (`ByteMapper`, GPT-2-style): a bijective `CharForByte`/`ByteForChar` mapping so any byte round-trips through JSON text — that's how tokenizer files and snapshots carry merges as readable strings, and why `MergesFromTexts` **refuses unknown pieces instead of guessing**.

## Files

- `Save(path)` / `Load(path)` — the native JSON (format tag `cognify.byte-bpe`, version 1, specials + merge list as byte↔unicode text pairs). Python: `save`/`load`.
- The export side writes HF-compatible files — see [31 — Export](31-export.md) (`WriteByteLevel`: `tokenizer.json` with ByteLevel pre-tokenizer + BPE, `vocab.json`, `special_tokens_map.json`, plus the native `cognify_tokenizer.json`).

## Wiring

```csharp
using var mind = MindBuilder.Create("Bitty")
    .WithMemory()
    .WithTransformer(c => c with
    {
        Tokenizer = ModelTokenizer.ByteLevel,
        ByteTokenizer = ByteLevelTokenizer.Train(corpusLines, 256),  // optional trained merges; null = plain bytes
    })
    .Build();
```

The enabling option names are `TransformerConfig.Tokenizer` + `TransformerConfig.ByteTokenizer` — there is no dedicated builder helper by design.

```python
from cognify.learning.byte_tokenizer import ByteLevelTokenizer, ModelTokenizer
tok = ByteLevelTokenizer.train(corpus_lines, merge_count=256)
tok.save("bitty-bpe.json")
tok2 = ByteLevelTokenizer.load("bitty-bpe.json")
```

Python selects the mode with `ModelTokenizer.BYTE_LEVEL` (`IntEnum`: `WORD = 0`, `BYTE_LEVEL = 1`).

## Python twin

Full parity: same constants (4 / 256 / 260), trainer, greedy encode, byte-map and file format (mirrored by `test_byte_tokenizer.py`, which also covers the HF-file export).

## Gotchas

- Byte mode costs sequence length — text expands into pieces; the word model stays the right default for tiny fixed vocabularies.
- Snapshots carry the merges (`LmDto.Tokenizer` + `ByteMerges`); a merge mismatch refuses to load rather than mis-decoding.
- Specials always bias to 0 in byte-weight tables ([15 — Model workshop](15-model-workshop.md)).
