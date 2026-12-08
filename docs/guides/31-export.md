# 31 — Export

> **C#:** `src/Cognify/Export/` (MindExporter.cs, GgufWriter.cs, LlamaCppGgufExporter.cs, SafetensorsWriter.cs, SafetensorsSharding.cs, TokenizerExporter.cs, LlamaCppConfigWriter.cs, GgufReader.cs, GgufDiagnostics.cs) + `Core/ChatJinja.cs`, `Core/ChatTemplateGenerator.cs` · **Python:** `cognify/export/` (exporter.py, gguf.py, safetensors.py, tokenizer.py, llamacpp.py, diagnostics.py, options.py) · **Tests:** `ExportTests`, `ChatJinjaTests` (+ `test_export.py`, `test_sharding.py`, `test_jinja.py`)

## What it is

Take a trained mind to the wider world: GGUF for llama.cpp, safetensors for HF tooling, tokenizer files, llama.cpp fine-tune/quantize scripts, and the mind's own chat template — with a diagnostics reader that tells the truth about any GGUF.

## MindExporter — the entry points

| Method | Writes |
|---|---|
| `ExportGguf(mind, path, options?)` | the **archive GGUF v3** (custom `cognify` architecture; self-checked by re-reading + `GgufDiagnostics.Inspect`) |
| `ExportGgufForLlamaCpp(mind, path, options?)` → `LlamaCppGgufResult` | a **runnable gpt2 GGUF** (`<name>-llamacpp.gguf`); throws if the transformer is untrained |
| `ExportSafetensors(mind, path, options?)` (+ sharded overload) | F32 safetensors; N shards `{base}-00001-of-{N}.safetensors` + index json (size-balanced whole tensors) |
| `ExportTokenizer(mind, directory, options?)` | word-mode HF WordPiece files, or byte-mode files (below); returns vocab/piece count |
| `ExportBundle(mind, directory, options?)` | everything: both GGUFs, safetensors (+index), tokenizer dir, `train_config.json`, `finetune.sh`, `quantize.sh`, `training_data.txt`/`val_data.txt` (~90/10), HF-style `config.json`, `README.md` |

**What the GGUF cannot carry** — a GGUF is frozen transformer weights and llama.cpp is a bare inference runtime: the modules behind `WithAudio()`, `WithCode()`, `WithTools()`, web search, the thinking loop, memory and the sayings pool execute only in the Cognify runtime. The `cognify.*` metadata documents what the mind carries; facts can be baked into weights by training (`TrainFile`); everything else needs the runtime or an agent harness around any llama.cpp server.

## GGUF metadata (llama.cpp export)

`general.architecture = "gpt2"`, quantization version, `gpt2.context_length | embedding_length | block_count | feed_forward_length | attention.head_count | attention.layer_norm_epsilon (1e-5)`; the full tokenizer set; **`tokenizer.chat_template`** generated from the mind itself (self-verified by rendering); a capability/identity block (`cognify.thinking.*`, `cognify.reasoning.*`, `cognify.sampling.*`, `cognify.cycles`, `cognify.transformer.layers|loop`). Tensors: `token_embd.weight`, `position_embd.weight` (RoPE-less interpolation when `LlamaCppContextLength` is set), per physical layer `blk.{l}.attn_norm|attn_qkv|attn_output|ffn_norm|ffn_up|ffn_down` (+biases), `output_norm` — fused QKV, weights ×1; post-write gpt2-conformance self-check. The archive GGUF instead writes `general.architecture = "cognify"` with the mind's module/personality/learning keys. Only **F32** tensors are written by both writers.

## Tokenizer files

Word mode: `tokenizer.json` (HF WordPiece, lowercase normalizer, whitespace pre-tokenizer) + `vocab.json` + `special_tokens_map.json` (`[PAD][UNK][BOS][EOS][MASK]`). Byte mode (`ExportOptions.ByteLevelTokenizer = true`, `ByteMerges = 256`): `TokenizerExporter.WriteByteLevel` writes the native `cognify_tokenizer.json` **plus** HF ByteLevel-BPE `tokenizer.json`/`vocab.json`/`special_tokens_map.json`. `TokenizerFile` reuses an existing file so workshop models and exports stay byte-identical. Python: `cognify.export.tokenizer.write_byte_level` + `build_bpe_merges`.

## Chat templates — ChatJinja

The built-in Jinja engine (zero dependencies) renders **any** llama.cpp `--jinja` template: `mind.ApplyChatTemplate(messages, template?, tools?, addGenerationPrompt?, extraVariables?)`; `mind.GenerateChatTemplate(manifest?)` synthesizes the mind's own template (provenance comment, only-needed branches, `ChatTemplateMeta.Generator = "cognify-builtin-jinja/1"`). Supported: if/elif/else, for + `loop` + for-else, `set` (incl. `namespace()` accumulation), `{% generation %}`, whitespace control, filters (`tojson` sorted-keys like llama.cpp's nlohmann dump, `trim`, `join`, `items`, `reject`/`select`, …), tests (`is defined`, `is string`, `is mapping`, …), `raise_exception`/`strftime_now`, slices with negative steps, string/dict methods. Parity with the Python engine is pinned by real HF templates (ChatML, Qwen3 with `enable_thinking`, Llama-3.1, Zephyr) rendered to committed golden bytes both suites must reproduce.

## Diagnostics

`GgufDiagnostics.Inspect(path)` parses GGUF v2/v3 — including files from other tools — and reports tensor types against llama.cpp's ggml type table, spec validity, and whether a **stock llama.cpp** can load it (`GgufDiagnosticsReport` with `Issues`, `Advice`, `Verdict`, `Render()`; Python: `diagnose_gguf` + `python -m cognify.export.diagnostics <file>`). "Tensor layout does not match this build's quantization types" means the file carries newer quants (dynamic publisher-fork quants, MXFP4) — pick another quant, use the named build, or re-quantize an F32 source with `llama-quantize`.

```csharp
var options = new ExportOptions { QuantizationType = "Q4_K_M", ContextLength = 512 };
var result = MindExporter.ExportGgufForLlamaCpp(mind, "aria-llamacpp.gguf", options);
Console.WriteLine($"{result.TensorCount} tensors, {result.VocabSize} vocab");
MindExporter.ExportBundle(mind, "export/aria", options);
```

```python
MindExporter.export_bundle(mind, "export/aria")
```

## Options & defaults

`ExportOptions`: `ModelName = null` (→ mind name), `Description`, `LlamaCppContextLength = null`, `VocabSize = 4096`, `TokenizerFile = null`, `ByteLevelTokenizer = false`, `ByteMerges = 256`, `QuantizationType = "Q4_K_M"`, `ContextLength = 512`, `BatchSize = 8`, `LearningRate = 1e-4`, `Epochs = 3`, `Threads = max(1, cores)` (**Python defaults 4**), `SaveEvery = 20`, `SafetensorsSplit = 1`. Serving itself is [DOCUMENTATION.md §9](../DOCUMENTATION.md).

## Gotchas

- The llama.cpp export needs a **trained** transformer — untrained models throw rather than export noise.
- Archive GGUFs are for *record-keeping* (metadata + weights); the `-llamacpp` file is the runnable one.
- Sharding splits whole tensors size-balanced — never mid-tensor.
