"""Tests for cognify.export: GGUF v3, safetensors, tokenizer.json, bundle."""
import json
import struct
from pathlib import Path

import pytest

from cognify import MindBuilder
from cognify.export import ExportOptions, MindExporter
from cognify.export.diagnostics import diagnose_gguf
from cognify.export.exporter import (byte_encode, learn_bpe_merges,
                                     export_gguf_llama_cpp,
                                     extract_transformer_tensors)
from cognify.export.gguf import InvalidGgufError, read_gguf


def make_trained_mind():
    mind = (MindBuilder("Yume")
            .with_big_five(0.9, 0.6, 0.75, 0.85, 0.3)
            .with_seed(7)
            .build())
    mind.process("My name is Alex.")
    mind.process("Birds are animals. Animals are living things.")
    mind.process("The sky is blue.")
    mind.feedback(0.8)
    mind.process("Thanks, that helped a lot!")   # consumes the reward -> Q update
    mind.feedback(-0.2)
    mind.process("Hmm, not quite what I meant.") # consumes the negative reward
    return mind


def read_gguf_header(path):
    buf = Path(path).read_bytes()
    magic, version, tensor_count, kv_count = struct.unpack_from("<IIQQ", buf, 0)
    return buf, magic, version, tensor_count, kv_count


def gguf_read_string(buf, off):
    (n,) = struct.unpack_from("<Q", buf, off)
    off += 8
    return buf[off:off + n].decode("utf-8"), off + n


class TestGguf:
    def test_magic_and_version(self, tmp_path):
        mind = make_trained_mind()
        path = tmp_path / "yume.gguf"
        MindExporter.export_gguf(mind, str(path))

        buf, magic, version, tensor_count, kv_count = read_gguf_header(path)
        assert magic == 0x46554747                    # "GGUF"
        assert buf[:4] == b"GGUF"
        assert version == 3
        assert tensor_count == 5                      # w1, b1, w2, b2, q_table
        assert kv_count >= 10

    def test_full_walk_kvs_and_tensor_offsets_aligned(self, tmp_path):
        mind = make_trained_mind()
        path = tmp_path / "yume.gguf"
        MindExporter.export_gguf(mind, str(path))

        gguf = read_gguf(str(path))
        assert gguf.metadata["general.architecture"] == "cognify"
        assert gguf.metadata["general.name"] == "yume"
        assert gguf.metadata["general.alignment"] == 32
        assert gguf.metadata["cognify.personality.openness"] == pytest.approx(0.9, abs=1e-6)

        # tensor infos: aligned, RELATIVE to the data section (spec), F32,
        # non-overlapping and fully inside the file
        seen, next_offset = [], 0
        for info in gguf.tensors:
            assert info.ggml_type == 0                        # GGML F32
            assert info.offset % 32 == 0                      # aligned
            assert info.offset >= next_offset                 # non-overlapping
            assert info.shape == tuple(info.shape)            # logical, outer first
            next_offset = info.offset + info.byte_length
            seen.append(info.name)
        assert seen == ["cognify.net.w1", "cognify.net.b1",
                        "cognify.net.w2", "cognify.net.b2", "cognify.rl.q_table"]
        assert gguf.data_start + next_offset <= path.stat().st_size

    def test_tensor_payload_matches_live_network(self, tmp_path):
        mind = make_trained_mind()
        net = mind.learner.net
        path = tmp_path / "yume.gguf"
        MindExporter.export_gguf(mind, str(path))

        gguf = read_gguf(str(path))
        info = gguf.tensor("cognify.net.w1")
        assert info.shape == (net.n_hidden, net.n_in)         # logical shape
        flat = gguf.read_tensor("cognify.net.w1")
        expected = [v for row in net.w1 for v in row]
        for got, want in zip(flat[:16], expected[:16]):
            assert got == pytest.approx(want, abs=1e-6)

    def test_works_without_learning(self, tmp_path):
        mind = MindBuilder("NoLearn").only("thinking", "memory").build()
        mind.process("hello")
        path = tmp_path / "nolearn.gguf"
        MindExporter.export_gguf(mind, str(path))
        gguf = read_gguf(str(path))
        assert len(gguf.tensors) == 0

    def test_directory_target_writes_default_file_inside(self, tmp_path):
        mind = make_trained_mind()
        target = tmp_path / "export-folder"
        target.mkdir()
        MindExporter.export_gguf(mind, str(target))   # a DIRECTORY, not a .gguf path

        expected = target / "yume.gguf"
        assert expected.exists()
        gguf = read_gguf(str(expected))
        assert gguf.metadata["general.name"] == "yume"

    def test_creates_missing_parent_folders(self, tmp_path):
        mind = make_trained_mind()
        path = tmp_path / "does" / "not" / "exist" / "yet.gguf"
        MindExporter.export_gguf(mind, str(path))
        assert path.exists()


class TestSafetensors:
    def test_header_and_contiguity(self, tmp_path):
        mind = make_trained_mind()
        path = tmp_path / "yume.safetensors"
        MindExporter.export_safetensors(mind, str(path))

        buf = path.read_bytes()
        (header_len,) = struct.unpack_from("<Q", buf, 0)
        assert header_len % 8 == 0
        header = json.loads(buf[8:8 + header_len])
        assert "__metadata__" in header
        # "pt" is the Hugging Face convention transformers/Unsloth expect.
        assert header["__metadata__"]["format"] == "pt"

        tensors = {k: v for k, v in header.items() if k != "__metadata__"}
        assert len(tensors) == 5
        spans = sorted((v["data_offsets"][0], v["data_offsets"][1])
                       for v in tensors.values())
        assert spans[0][0] == 0
        for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
            assert e1 == s2
        assert len(buf) == 8 + header_len + spans[-1][1]

        w1 = header["cognify.net.w1"]
        assert w1["dtype"] == "F32"
        assert w1["shape"] == [mind.learner.net.n_hidden, mind.learner.net.n_in]

    def test_payload_round_trip(self, tmp_path):
        mind = make_trained_mind()
        net = mind.learner.net
        path = tmp_path / "yume.safetensors"
        MindExporter.export_safetensors(mind, str(path))

        buf = path.read_bytes()
        (header_len,) = struct.unpack_from("<Q", buf, 0)
        header = json.loads(buf[8:8 + header_len])
        s, e = header["cognify.net.b2"]["data_offsets"]
        data_start = 8 + header_len
        vals = struct.unpack_from(f"<{(e - s) // 4}f", buf, data_start + s)
        assert len(vals) == net.n_out
        for got, want in zip(vals, net.b2):
            assert got == pytest.approx(want, abs=1e-6)

    def test_directory_target_writes_default_file_inside(self, tmp_path):
        mind = make_trained_mind()
        target = tmp_path / "st-folder"
        target.mkdir()
        MindExporter.export_safetensors(mind, str(target))
        assert (target / "yume.safetensors").exists()


class TestTokenizer:
    def test_hf_schema_and_corpus_words(self, tmp_path):
        mind = make_trained_mind()
        tok_dir = tmp_path / "tokenizer"
        size = MindExporter.export_tokenizer(mind, str(tok_dir))

        assert size > 5
        tok = json.loads((tok_dir / "tokenizer.json").read_text(encoding="utf-8"))
        assert tok["version"] == "1.0"
        assert tok["normalizer"]["type"] == "Lowercase"
        assert tok["pre_tokenizer"]["type"] == "Whitespace"
        model = tok["model"]
        assert model["type"] == "WordPiece"
        assert model["unk_token"] == "[UNK]"

        vocab = model["vocab"]
        assert vocab["[PAD]"] == 0
        assert vocab["[UNK]"] == 1
        for word in ("birds", "animals", "living"):
            assert word in vocab, f"corpus word {word!r} missing"

        ids = sorted(vocab.values())
        assert ids == list(range(len(ids)))               # dense ids

        # companion files
        plain = json.loads((tok_dir / "vocab.json").read_text(encoding="utf-8"))
        assert plain == vocab
        specials = json.loads((tok_dir / "special_tokens_map.json").read_text(encoding="utf-8"))
        assert len(specials) == 5


class TestBundle:
    def test_complete_bundle_with_llamacpp_configs(self, tmp_path):
        mind = make_trained_mind()
        out = tmp_path / "bundle"
        files = MindExporter.export_bundle(
            mind, str(out), ExportOptions(model_name="Yume", epochs=2))

        for expected in ("yume.gguf", "yume.safetensors", "config.json", "README.md",
                         "train_config.json", "finetune.sh", "quantize.sh",
                         "training_data.txt", "val_data.txt",
                         "tokenizer/tokenizer.json", "tokenizer/vocab.json",
                         "tokenizer/special_tokens_map.json"):
            assert (out / expected).exists(), f"missing {expected}"
        assert "yume.gguf" in files

        finetune = (out / "finetune.sh").read_text(encoding="utf-8")
        assert "llama-finetune" in finetune
        assert "yume-llamacpp.gguf" in finetune   # the runnable export, not the archive
        assert "--lora-out" in finetune
        # Regression: doubled backslashes are an escaped backslash for bash —
        # NOT a line continuation — so the trainer call must use singles.
        assert not any(line.endswith("\\\\") for line in finetune.splitlines())
        assert "\\\n" in finetune
        assert "llama-cli --model $MODEL --lora $LORA_OUT" in finetune
        import subprocess
        for script in ("finetune.sh", "quantize.sh"):
            result = subprocess.run(["bash", "-n", str(out / script)],
                                    capture_output=True, text=True)
            assert result.returncode == 0, result.stderr

        quantize = (out / "quantize.sh").read_text(encoding="utf-8")
        assert "llama-quantize" in quantize
        assert "yume-llamacpp.gguf" in quantize          # runnable source, not the archive
        assert "yume.Q4_K_M.gguf" in quantize
        assert "Q8_0" in quantize

        cfg = json.loads((out / "train_config.json").read_text(encoding="utf-8"))
        assert cfg["model"] == "yume-llamacpp.gguf"
        assert cfg["train_data"] == "training_data.txt"
        assert cfg["epochs"] == 2
        assert cfg["quantization"]["target"] == "yume.Q4_K_M.gguf"

        training = (out / "training_data.txt").read_text(encoding="utf-8").lower()
        assert "birds" in training
        assert "animals" in training

        arch = json.loads((out / "config.json").read_text(encoding="utf-8"))
        assert arch["model_type"] == "cognify-mind"
        assert arch["tensor_count"] == 5

    def test_bundle_without_learning_module(self, tmp_path):
        mind = MindBuilder("Bare").only("thinking", "memory").build()
        mind.process("just words here")
        out = tmp_path / "bundle"
        files = MindExporter.export_bundle(mind, str(out))
        assert (out / "bare.gguf").exists()
        assert (out / "bare.safetensors").exists()
        assert len(files) >= 10


class TestSanitize:
    def test_sanitize(self):
        assert MindExporter.sanitize("Yume!") == "yume"
        assert MindExporter.sanitize("My AI  V2") == "my-ai-v2"
        assert MindExporter.sanitize("   ") == "cognify-model"


class TestLlamaCppGguf:
    """The llama.cpp-runnable gpt2 export (tensor names, KVs, tokenizer)."""

    @staticmethod
    def make_mind_with_trained_transformer():
        mind = make_trained_mind()
        report = mind.train_deep_model(epochs=1)
        assert report.epochs >= 1
        return mind

    def test_requires_trained_model(self, tmp_path):
        mind = MindBuilder("Fresh").only("thinking", "memory").build()
        mind.process("hello there")
        with pytest.raises(RuntimeError) as exc:
            export_gguf_llama_cpp(mind, str(tmp_path / "x.gguf"))
        assert "train_deep_model" in str(exc.value)   # the fix it actually needs

    def test_small_corpus_needs_explicit_train_deep_model(self, tmp_path):
        mind = MindBuilder("Tiny").only("thinking", "memory").build()
        corpus = tmp_path / "tiny.txt"
        corpus.write_text("Fino is friendly.\nFino likes code.\nThe sky is blue.\n",
                          encoding="utf-8")

        mind.train_file(str(corpus))   # feeds facts + the training buffer…
        assert not mind.neural_language_model.is_trained   # far below the auto-train threshold

        mind.train_deep_model(1)       # …the explicit deep pass is what trains the transformer
        assert mind.neural_language_model.is_trained

    def test_llamacpp_writes_capability_metadata_and_chat_template(self, tmp_path):
        mind = MindBuilder("Teko").only("thinking", "memory").with_tools().build()
        corpus = tmp_path / "teko.txt"
        corpus.write_text("Teko is friendly.\nTeko likes code.\nThe sky is blue.\n",
                          encoding="utf-8")
        mind.train_file(str(corpus))       # feed the buffer — the deep pass needs tokens
        report = mind.train_deep_model(epochs=1)
        assert report.epochs >= 1
        path = tmp_path / "caps.gguf"
        export_gguf_llama_cpp(mind, str(path))

        gguf = read_gguf(str(path))

        # The registered capability list IS the capability set.
        cap_names = [c.name for c in mind.capabilities]
        assert gguf.metadata["cognify.modules"] == cap_names
        assert gguf.metadata["cognify.tools.enabled"]              # with_tools() above
        # reasoning now reports the CYCLE truth (the flag): this mind was
        # built .only("thinking", "memory"), so reasoning is off.
        assert not gguf.metadata["cognify.reasoning.enabled"]
        assert gguf.metadata["cognify.memory.enabled"]
        assert not gguf.metadata["cognify.audio.enabled"]          # never attached
        assert gguf.metadata["cognify.web_search.enabled"] == bool(mind.allow_web_search)

        names = mind.tools.names()
        assert gguf.metadata["cognify.tools.count"] == len(names)
        assert gguf.metadata["cognify.tools.names"] == sorted(names)
        assert "calculator" in gguf.metadata["cognify.tools.names"]     # builtin set

        # llama.cpp's minja renders the template; verify with jinja2 (+ the
        # tojson filter minja provides but jinja2 core does not).
        template = gguf.metadata["tokenizer.chat_template"]
        assert "assistant thought<think>" in template   # thinking cue (word mode: colon-less)
        jinja2 = pytest.importorskip("jinja2")
        env = jinja2.Environment()
        env.filters["tojson"] = lambda v: json.dumps(v)
        rendered = env.from_string(template).render(
            messages=[{"role": "user", "content": "hello"}])
        assert rendered.strip().endswith("assistant thought<think>")   # thinking cue by default
        plain = env.from_string(template).render(
            messages=[{"role": "user", "content": "hi"}], enable_thinking=False)
        assert plain.strip().endswith("assistant")               # Qwen3-style kwarg drops it
        with_tools = env.from_string(template).render(
            tools=[{"function": {"name": "search_web"}}],
            messages=[{"role": "system", "content": "be nice"},
                      {"role": "user", "content": "hi"}])
        assert "tools " in with_tools and "search_web" in with_tools
        assert "system be nice<eos>" in with_tools

        # The manifest rides inside the template and agrees with the KV keys.
        manifest = json.loads(
            template.split("cognify_manifest = '")[1].split("' %}")[0].replace("\\u0027", "'"))
        assert manifest["capabilities"]["audio"] is False
        assert manifest["capabilities"]["tools"] is True
        assert manifest["tools"]["names"] == sorted(names)
        assert manifest["thinking"]["level"] == gguf.metadata["cognify.thinking.level"]

    def test_exported_template_carries_both_studio_triggers(self, tmp_path):
        mind = MindBuilder("Teko").with_thinking() \
            .with_reasoning(ceiling="only5").build()
        corpus = tmp_path / "trig.txt"
        corpus.write_text("Teko is friendly.\nTeko likes code.\nThe sky is blue.\n",
                          encoding="utf-8")
        mind.train_file(str(corpus))
        mind.train_deep_model(epochs=1)
        path = tmp_path / "trig.gguf"
        export_gguf_llama_cpp(mind, str(path))
        gguf = read_gguf(str(path))
        template = gguf.metadata["tokenizer.chat_template"]
        assert "enable_thinking" in template
        assert "reasoning_effort" in template

    def test_studio_scan_returns_exactly_the_thinking_ladder(self, tmp_path):
        # Port of Studio's level scan: every quoted rung of the canonical
        # scale, "none" removed. The exported manifest clamps the reasoning
        # ladder into the thinking ladder, so the scan (which unions every
        # quoted ladder) returns exactly the thinking ladder — a reasoning
        # ceiling above the thinking ceiling must not leak rungs.
        scale = ["none", "minimal", "low", "medium", "high", "xhigh", "max"]

        def scan(template):
            return [level for level in scale if level != "none" and (
                f"'{level}'" in template or f'"{level}"' in template)]

        mind = MindBuilder("Lad").with_thinking(ceiling="only2") \
            .with_reasoning(ceiling="only5").build()
        corpus = tmp_path / "lad.txt"
        corpus.write_text("Lad is friendly.\nLad likes code.\nThe sky is blue.\n",
                          encoding="utf-8")
        mind.train_file(str(corpus))
        mind.train_deep_model(epochs=1)
        path = tmp_path / "lad.gguf"
        export_gguf_llama_cpp(mind, str(path))
        gguf = read_gguf(str(path))
        template = gguf.metadata["tokenizer.chat_template"]
        manifest = json.loads(
            template.split("cognify_manifest = '")[1].split("' %}")[0]
            .replace("\\u0027", "'"))
        thinking_levels = manifest["thinking"]["levels"]
        assert manifest["reasoning"]["levels"] == thinking_levels
        assert scan(template) == thinking_levels

    def test_effort_training_lines_pair_levels_with_growing_thoughts(self):
        from cognify.core.effort_training import (EFFORT_LEVELS,
                                                  generate_effort_lines)
        lines = generate_effort_lines(word_tokenizer_mode=True, repeats_per_level=1)
        assert len(lines) == 10          # 5 levels x (effort line + thought line)
        for i, level in enumerate(EFFORT_LEVELS):
            assert lines[2 * i] == f"effort {level}"
            assert lines[2 * i + 1].startswith("assistant thought ")
        assert len(lines[9]) > len(lines[1]) * 2   # thoughts grow with the rung
        byte_lines = generate_effort_lines(word_tokenizer_mode=False, repeats_per_level=1)
        assert byte_lines[0] == "effort: low"
        assert byte_lines[1].startswith("assistant: thought:")

    def test_llamacpp_chat_template_reflects_thinking_switch(self, tmp_path):
        mind = MindBuilder("Mute").only("memory").with_thinking(False).build()
        corpus = tmp_path / "mute.txt"
        corpus.write_text("Mute is quiet.\nMute likes code.\nThe sky is blue.\n",
                          encoding="utf-8")
        mind.train_file(str(corpus))
        mind.train_deep_model(epochs=1)
        path = tmp_path / "mute.gguf"
        export_gguf_llama_cpp(mind, str(path))

        gguf = read_gguf(str(path))
        assert not gguf.metadata["cognify.thinking.enabled"]
        template = gguf.metadata["tokenizer.chat_template"]
        assert "thought" not in template                  # no cue — this mind cannot think
        assert template.endswith("assistant")             # word mode: colon-less cue
        assert "cognify_manifest" in template

    def test_llamacpp_context_extension_by_position_interpolation(self, tmp_path):
        mind = self.make_mind_with_trained_transformer()
        neural = mind.neural_language_model
        trained_ctx = neural.cfg.context_len
        dim = neural.cfg.dim
        path = tmp_path / "extended.gguf"

        result = export_gguf_llama_cpp(
            mind, str(path), ExportOptions(llamacpp_context_length=64))

        assert result.context_length == 64
        gguf = read_gguf(str(path))
        assert gguf.metadata["gpt2.context_length"] == 64
        assert gguf.tensor("position_embd.weight").shape == (64, dim)
        wpe = gguf.read_tensor("position_embd.weight")
        assert len(wpe) == 64 * dim

        # pi interpolation: new position i reads trained position
        # i*(C-1)/63 — the first row is untouched and the last new row
        # equals the last trained row.
        trained_wpe = next(t for t in extract_transformer_tensors(mind)
                           if t.name == "cognify.transformer.wpe")
        for d in range(dim):
            assert wpe[d] == trained_wpe.data[d]
            assert wpe[63 * dim + d] == trained_wpe.data[(trained_ctx - 1) * dim + d]

    def test_llamacpp_rejects_context_below_the_trained_window(self, tmp_path):
        mind = self.make_mind_with_trained_transformer()
        trained_ctx = mind.neural_language_model.cfg.context_len
        with pytest.raises(ValueError, match="trained context"):
            export_gguf_llama_cpp(
                mind, str(tmp_path / "shrink.gguf"),
                ExportOptions(llamacpp_context_length=trained_ctx - 1))

    def test_directory_target_writes_default_file_inside(self, tmp_path):
        mind = self.make_mind_with_trained_transformer()
        target = tmp_path / "llamacpp-folder"
        target.mkdir()

        result = export_gguf_llama_cpp(mind, str(target))

        expected = target / "yume-llamacpp.gguf"
        assert expected.exists()
        assert result.path == str(expected)

    def test_gpt2_architecture_kvs_and_tensor_set(self, tmp_path):
        mind = self.make_mind_with_trained_transformer()
        neural = mind.neural_language_model
        cfg = neural.cfg
        path = tmp_path / "yume-llamacpp.gguf"
        result = export_gguf_llama_cpp(mind, str(path))

        assert result.tensor_count == 3 + cfg.layers * 12 + 2   # + untied output head
        gguf = read_gguf(str(path))
        assert gguf.metadata["general.architecture"] == "gpt2"
        assert gguf.metadata["gpt2.context_length"] == cfg.context_len
        assert gguf.metadata["gpt2.embedding_length"] == cfg.dim
        assert gguf.metadata["gpt2.block_count"] == cfg.layers
        assert gguf.metadata["gpt2.attention.head_count"] == cfg.heads
        assert gguf.metadata["gpt2.attention.layer_norm_epsilon"] == pytest.approx(1e-5, abs=1e-8)
        assert gguf.metadata["tokenizer.ggml.model"] == "gpt2"

        # exactly the llama.cpp gpt2 tensor set (output head tied -> absent)
        expected = ["token_embd.weight", "output.weight", "position_embd.weight"]
        for l in range(cfg.layers):
            expected += [f"blk.{l}.attn_norm.weight", f"blk.{l}.attn_norm.bias",
                         f"blk.{l}.attn_qkv.weight", f"blk.{l}.attn_qkv.bias",
                         f"blk.{l}.attn_output.weight", f"blk.{l}.attn_output.bias",
                         f"blk.{l}.ffn_norm.weight", f"blk.{l}.ffn_norm.bias",
                         f"blk.{l}.ffn_up.weight", f"blk.{l}.ffn_up.bias",
                         f"blk.{l}.ffn_down.weight", f"blk.{l}.ffn_down.bias"]
        expected += ["output_norm.weight", "output_norm.bias"]
        assert [t.name for t in gguf.tensors] == expected

        # shapes: logical, outer first — [V, D] embeddings, [3D, D] fused qkv.
        # Word-tokenizer minds export BOTH spellings of every word (Ġ-prefixed
        # mid-line + bare line-initial) over the same embedding rows, plus the
        # GPT-2 BPE scaffolding (byte alphabet + intermediate merge products,
        # zero rows) that lets llama.cpp assemble whole words from bytes.
        vocab_size = neural.vocabulary_size
        tokens = gguf.metadata["tokenizer.ggml.tokens"]
        export_vocab = len(tokens)
        assert export_vocab >= 4 + 2 * (vocab_size - 4) + 256
        assert gguf.tensor("token_embd.weight").shape == (export_vocab, cfg.dim)
        assert gguf.tensor("position_embd.weight").shape == (cfg.context_len, cfg.dim)
        assert gguf.tensor("blk.0.attn_qkv.weight").shape == (cfg.dim * 3, cfg.dim)
        assert gguf.tensor("blk.0.attn_qkv.bias").shape == (cfg.dim * 3,)
        assert gguf.tensor("output.weight").shape == (export_vocab, cfg.dim)   # untied head

        # tokenizer: tokens count == embedding rows, specials kept verbatim,
        # word pieces byte-unicode with a leading Ġ, followed by their bare
        # line-initial spelling (same embedding row, llama.cpp BPE needs both)
        assert len(tokens) == export_vocab
        assert tokens[:4] == ["<pad>", "<unk>", "<bos>", "<eos>"]
        assert tokens[4].startswith("Ġ")
        assert tokens[5] == tokens[4][1:]
        assert gguf.metadata["tokenizer.ggml.bos_token_id"] == 2
        assert gguf.metadata["tokenizer.ggml.eos_token_id"] == 3
        assert gguf.metadata["tokenizer.ggml.unknown_token_id"] == 1
        assert gguf.metadata["tokenizer.ggml.padding_token_id"] == 0

        # merges rebuild each vocabulary piece from single characters
        merges = gguf.metadata["tokenizer.ggml.merges"]
        assert merges, "merges must not be empty (llama.cpp requires them)"
        first_piece = tokens[4]
        chars = list(first_piece)
        while len(chars) > 1:
            assert chars[0] + " " + chars[1] in merges
            chars[0] += chars[1]
            del chars[1]
        assert "".join(chars) == first_piece

        # GPT-2 BPE composability: every byte of the alphabet is a piece, and
        # every merge RESULT is a vocab piece — llama.cpp drops characters it
        # cannot symbolize, so a missing piece silently eats prompt text.
        piece_set = set(tokens)
        assert len([p for p in piece_set if len(p) == 1]) >= 256, \
            "the byte alphabet must be exported as single-char pieces"
        for merge in merges:
            left, right = merge.split(" ", 1)
            assert left in piece_set and right in piece_set \
                and (left + right) in piece_set, \
                f"merge {merge!r} references symbols outside the exported vocab"

        # data intact: embeddings readable and finite
        emb = gguf.read_tensor("token_embd.weight")
        assert len(emb) == export_vocab * cfg.dim
        assert all(v == v for v in emb[:64])   # no NaNs

    def test_word_mode_export_dedupes_embedding_rows(self, tmp_path):
        """The bare + Ġ duplicate spellings must point at the SAME trained
        embedding row — llama.cpp tokenizes line-initial words to the bare
        piece, mid-line to the Ġ piece; only shared rows keep both forms
        generating the same continuation."""
        mind = self.make_mind_with_trained_transformer()
        path = tmp_path / "dedupe.gguf"
        export_gguf_llama_cpp(mind, str(path))
        gguf = read_gguf(str(path))
        neural = mind.neural_language_model
        vocab = neural.export_vocab()
        dim = neural.cfg.dim
        trained = gguf.read_tensor("token_embd.weight")
        for tid in range(4, len(vocab)):
            g_row = trained[(4 + 2 * (tid - 4)) * dim:(4 + 2 * (tid - 4) + 1) * dim]
            b_row = trained[(4 + 2 * (tid - 4) + 1) * dim:(4 + 2 * (tid - 4) + 2) * dim]
            assert g_row == b_row, f"word {vocab[tid]!r}: bare and Ġ rows differ"

    def test_fused_qkv_matches_separate_weights(self, tmp_path):
        mind = self.make_mind_with_trained_transformer()
        path = tmp_path / "yume-llamacpp.gguf"
        export_gguf_llama_cpp(mind, str(path))
        gguf = read_gguf(str(path))
        fused = gguf.read_tensor("blk.0.attn_qkv.weight")
        cfg = mind.neural_language_model.cfg
        by_name = {name: (matrix, vector)
                   for name, matrix, vector in mind.neural_language_model.export_tensors()}
        wq, _ = by_name["cognify.transformer.l0.attn.wq"]
        wk, _ = by_name["cognify.transformer.l0.attn.wk"]
        wv, _ = by_name["cognify.transformer.l0.attn.wv"]
        flat_q = [v for row in wq for v in row]
        flat_k = [v for row in wk for v in row]
        flat_v = [v for row in wv for v in row]
        assert len(flat_q) == cfg.dim * cfg.dim
        assert fused[:len(flat_q)] == pytest.approx(flat_q, abs=1e-6)
        assert fused[len(flat_q):len(flat_q) + len(flat_k)] == pytest.approx(flat_k, abs=1e-6)
        assert fused[len(flat_q) + len(flat_k):] == pytest.approx(flat_v, abs=1e-6)

    def test_byte_encode_and_merges_units(self):
        assert byte_encode("world", True) == "Ġworld"
        assert byte_encode(" world", True) == "Ġworld"   # no double Ġ
        assert byte_encode("a", False) == "a"
        assert byte_encode("naïve", True) == "ĠnaÃ¯ve"   # UTF-8 bytes mapped
        merges, products = learn_bpe_merges(["Ġhello", "Ġhi"])
        assert merges == ["Ġ h", "Ġh e", "Ġhe l", "Ġhel l", "Ġhell o", "Ġh i"]
        assert products == ["Ġh", "Ġhe", "Ġhel", "Ġhell", "Ġhello", "Ġhi"]

    def test_bundle_includes_llamacpp_gguf(self, tmp_path):
        mind = self.make_mind_with_trained_transformer()
        out = tmp_path / "bundle"
        files = MindExporter.export_bundle(mind, str(out))
        assert "yume-llamacpp.gguf" in files
        gguf = read_gguf(str(out / "yume-llamacpp.gguf"))
        assert gguf.metadata["general.architecture"] == "gpt2"


class TestGgufDiagnostics:
    """The anti-"Failed to load model" tooling: which quant types a GGUF
    contains, whether a stock llama.cpp build can load it, and what to do
    when it cannot."""

    @staticmethod
    def write_foreign_quant_gguf(path, type_id):
        """Minimal structurally-valid GGUF v3 (arch=gpt2) with ONE tensor of
        the given ggml type id — payload filler, never decoded."""
        import struct as _s
        buf = _s.pack("<IIQQ", 0x46554747, 3, 1, 1)          # magic/version/tensors/kvs
        key = "general.architecture".encode()
        buf += _s.pack("<Q", len(key)) + key + _s.pack("<I", 8)
        val = b"gpt2"
        buf += _s.pack("<Q", len(val)) + val
        name = b"blk.0.attn_qkv.weight"
        buf += _s.pack("<Q", len(name)) + name
        buf += _s.pack("<I", 1) + _s.pack("<Q", 32)          # n_dims, ne=[32]
        buf += _s.pack("<I", type_id) + _s.pack("<Q", 0)     # ggml type, offset
        pad = (-len(buf)) % 32
        buf += b"\x00" * pad + b"\xab" * 104                 # aligned payload filler
        Path(path).write_bytes(buf)

    def test_vouches_for_the_runnable_gpt2_export(self, tmp_path):
        mind = TestLlamaCppGguf.make_mind_with_trained_transformer()
        path = tmp_path / "ok.gguf"
        export_gguf_llama_cpp(mind, str(path))               # self-check must pass
        report = diagnose_gguf(str(path))
        assert report.spec_valid
        assert report.loadable_by_stock_llama_cpp
        assert report.architecture == "gpt2"
        assert report.issues == []
        assert report.advice == []
        assert all(name == "F32" for _, name, _ in report.tensor_types)

    def test_explains_the_cognify_archive(self, tmp_path):
        mind = TestLlamaCppGguf.make_mind_with_trained_transformer()
        path = tmp_path / "archive.gguf"
        MindExporter.export_gguf(mind, str(path))
        report = diagnose_gguf(str(path))
        assert report.spec_valid
        assert report.architecture == "cognify"
        assert not report.loadable_by_stock_llama_cpp        # by design
        assert "archive" in report.verdict
        assert any("llamacpp.gguf" in hint for hint in report.advice)

    def test_flags_foreign_quant_types_with_honest_advice(self, tmp_path):
        # MXFP4 (type 39): the quant class publisher forks ship and older
        # llama.cpp builds cannot decode — the user's exact load failure.
        path = tmp_path / "mxfp4.gguf"
        self.write_foreign_quant_gguf(path, 39)
        report = diagnose_gguf(str(path))
        assert report.spec_valid
        assert not report.loadable_by_stock_llama_cpp
        assert any(tid == 39 and name == "MXFP4" for tid, name, _ in report.tensor_types)
        assert any("MXFP4" in issue for issue in report.issues)
        assert any("newer llama.cpp" in a and "Pick another quant" in a
                   for a in report.advice)

    def test_names_unknown_quant_ids_as_unknown(self, tmp_path):
        path = tmp_path / "future.gguf"
        self.write_foreign_quant_gguf(path, 200)
        report = diagnose_gguf(str(path))
        assert any(tid == 200 and "unknown" in name for tid, name, _ in report.tensor_types)
        assert not report.loadable_by_stock_llama_cpp

    def test_rejects_structurally_broken_files(self, tmp_path):
        mind = TestLlamaCppGguf.make_mind_with_trained_transformer()
        path = tmp_path / "truncated.gguf"
        export_gguf_llama_cpp(mind, str(path))
        size = path.stat().st_size
        with open(path, "r+b") as fh:
            fh.truncate(size // 2)
        report = diagnose_gguf(str(path))
        assert not report.spec_valid
        assert not report.loadable_by_stock_llama_cpp
        assert any("past the end" in issue for issue in report.issues)


class TestLlamaCppLoopTransformer:
    """The Loop Transformer export: the GGUF unrolls layers × loop physical
    blocks (an unrolled model computes exactly the same function, and
    llama.cpp has no weight tying across blocks)."""

    def test_llamacpp_unrolls_the_loop(self, tmp_path):
        from dataclasses import replace
        mind = MindBuilder("Looped").with_transformer(
            lambda c: replace(c, layers=1, loop=2)).build()
        corpus = tmp_path / "corpus.txt"
        corpus.write_text("\n".join(
            ["the cat sat on the mat", "the dog sat on the rug"] * 3) + "\n",
            encoding="utf-8")
        mind.train_file(str(corpus))
        mind.train_deep_model(epochs=1)
        path = tmp_path / "looped.gguf"
        result = export_gguf_llama_cpp(mind, str(path))
        assert result.layers == 2   # physical blocks: 1 logical × 2 loop

        gguf = read_gguf(str(path))
        assert gguf.metadata["gpt2.block_count"] == 2
        assert gguf.metadata["cognify.transformer.layers"] == 1
        assert gguf.metadata["cognify.transformer.loop"] == 2
        # Unrolled weights: physical layer 1 carries logical block 0's tensors.
        assert (gguf.read_tensor("blk.0.attn_norm.weight")
                == gguf.read_tensor("blk.1.attn_norm.weight"))
