"""MindExporter — export a trained CognifyPy mind to standard ML formats.

One call, :func:`MindExporter.export_bundle`, writes:

* ``{name}.gguf``  — spec-compliant **GGUF v3**: llama.cpp-style metadata
  (``general.*``, personality traits, net dims, training stats) + F32 tensors
  (MicroNet ``w1/b1/w2/b2``, the Q-table and — once the neural language model
  is trained — the transformer weights) aligned to 32 bytes
* ``{name}-llamacpp.gguf`` — the trained transformer as a **runnable**
  ``gpt2``-architecture GGUF: llama.cpp, llama-cpp-python and Unsloth can load
  it, tokenize with the bundled word-level tokenizer and generate
* ``{name}.safetensors`` — the same tensors in the Hugging Face format
* ``tokenizer/tokenizer.json`` (+ ``vocab.json``, ``special_tokens_map.json``)
  — a HF WordPiece tokenizer built from the mind's own corpus
* ``train_config.json`` / ``finetune.sh`` / ``quantize.sh`` /
  ``training_data.txt`` / ``val_data.txt`` — the usual llama.cpp
  training / fine-tuning / quantization set
* ``config.json`` + ``README.md``

Scope note: a CognifyPy mind is a cognitive architecture (micro-net +
Q-learning + knowledge graph) plus a small internal GPT-style transformer.
The archive ``{name}.gguf`` uses the custom ``cognify`` architecture — real
and spec-compliant, but llama.cpp has no graph for it. The runnable
``{name}-llamacpp.gguf`` maps the transformer onto the stock ``gpt2``
architecture, so llama.cpp CAN run that file.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, TYPE_CHECKING

from .gguf import GgufValueType, GgufWriter, TensorSpec, read_gguf
from .diagnostics import diagnose_gguf
from .safetensors import (SafetensorsExportResult, SafetensorsWriter, distribute,
                          index_filename, shard_filename)
from . import tokenizer as tokenizer_export
from ..learning.byte_tokenizer import ByteLevelTokenizer, ModelTokenizer
from . import llamacpp
from .options import ExportOptions
from ..core.jinja import (TEMPLATE_GENERATOR, cognify_chat_template,
                          generate_chat_template, render)
from ..core.options import (ReasoningCeiling, ThinkingCeiling, ThinkingLevel,
                            effort_name)

if TYPE_CHECKING:  # pragma: no cover
    from ..core.mind import Mind

NET_TENSOR_NAMES = ("cognify.net.w1", "cognify.net.b1",
                    "cognify.net.w2", "cognify.net.b2")


__all__ = ["ExportOptions", "MindExporter", "extract_tensors", "sanitize",
           "SafetensorsExportResult", "NET_TENSOR_NAMES",
           "extract_transformer_tensors", "LlamaCppGgufResult", "diagnose_gguf"]


def sanitize(name: str) -> str:
    """Filesystem/GGUF-safe lowercase model name (``My AI!`` -> ``my-ai``)."""
    cleaned = re.sub(r"[^a-z0-9_-]+", "-", (name or "").strip().lower())
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-")
    return cleaned or "cognify-model"


def _flatten(matrix: List[List[float]]) -> List[float]:
    return [float(v) for row in matrix for v in row]


def extract_tensors(mind: "Mind") -> List[TensorSpec]:
    """Extracts the mind's tensors (empty list when learning is disabled).
    Once the neural language model is trained, its transformer tensors are
    included too — mirroring the C# exporter."""
    tensors: List[TensorSpec] = []
    learner = mind.learner
    if learner is not None:
        net = learner.net
        tensors.append(TensorSpec(NET_TENSOR_NAMES[0], _flatten(net.w1),
                                  net.n_hidden, net.n_in))
        tensors.append(TensorSpec(NET_TENSOR_NAMES[1], [float(v) for v in net.b1],
                                  net.n_hidden))
        tensors.append(TensorSpec(NET_TENSOR_NAMES[2], _flatten(net.w2),
                                  net.n_out, net.n_hidden))
        tensors.append(TensorSpec(NET_TENSOR_NAMES[3], [float(v) for v in net.b2],
                                  net.n_out))

        # Q-table: one row per state, one column per action.
        agent = learner.agent
        states = sorted({state for state, _action in agent._q})
        if states:
            from ..learning.qlearn import ACTIONS
            rows = [[float(agent.q_value(state, action)) for action in ACTIONS]
                    for state in states]
            tensors.append(TensorSpec("cognify.rl.q_table", _flatten(rows),
                                      len(states), len(ACTIONS)))

    tensors.extend(extract_transformer_tensors(mind))
    return tensors


def extract_transformer_tensors(mind: "Mind") -> List[TensorSpec]:
    """The neural language model's tensors (empty until it is trained):
    token/positional embeddings, per-block projections and LayerNorms, and the
    final LayerNorm — row-major ``[out][in]``, names ``cognify.transformer.*``."""
    neural = getattr(mind, "neural_language_model", None)
    if neural is None or not neural.is_trained:
        return []
    tensors: List[TensorSpec] = []
    for name, matrix, vector in neural.export_tensors():
        if matrix:
            tensors.append(TensorSpec(name, _flatten(matrix),
                                      len(matrix), len(matrix[0]) if matrix else 0))
        elif vector:
            tensors.append(TensorSpec(name, [float(v) for v in vector], len(vector)))
    return tensors


@dataclass
class LlamaCppGgufResult:
    """Result of a llama.cpp-runnable GGUF export."""
    path: str
    tensor_count: int
    vocab_size: int
    dim: int
    heads: int
    layers: int
    context_length: int
    feed_forward_length: int
    file_length: int


_GPT2_PREFIX = "cognify.transformer."
_TOKEN_NORMAL, _TOKEN_UNKNOWN, _TOKEN_CONTROL = 1, 2, 3

def _effort_levels(ceiling: Any) -> List[str]:
    """The effort levels this mind implements, lowest→highest, cut at the
    ceiling — the same shape as llama.cpp's
    ``chat_template_caps.reasoning_effort_levels`` in GET /props. Works for
    the thinking AND the reasoning ceiling; order by the ladder, not the
    string values (``"high" < `` ``"low"`` as strings)."""
    top = ceiling.max_level()
    order = list(type(top))
    return [effort_name(m) for m in order[:order.index(top) + 1]]


def _budget_ladder(options: Any) -> Dict[str, int]:
    """The token budget each implemented level buys — the ladder a client
    needs to reproduce the mind's effort levels with llama.cpp's
    ``--reasoning-budget`` semantics (N>0 = token cap per cycle). Works for
    ThinkingOptions and ReasoningOptions alike."""
    top = options.ceiling.max_level()
    order = list(type(top))
    return {effort_name(m): options.tokens_for(m)
            for m in order[:order.index(top) + 1]}


def _build_clamped_reasoning(mind: "Mind") -> Dict[str, Any]:
    """The reasoning block of the exported manifest, with its effort ladder
    clamped into the THINKING ladder.

    Unsloth Studio scans the TEMPLATE TEXT for quoted level names and unions
    every ladder it finds; a reasoning ceiling ABOVE the thinking ceiling
    would advertise rungs the exported model cannot honor (the GGUF holds
    frozen weights — the runtime reasoning loop does not ship). Lower
    reasoning ceilings stay honest (a subset union-adds nothing), and the
    current level is clamped the same way so it never quotes a rung outside
    the thinking ladder."""
    thinking_levels = _effort_levels(mind.thinking_options.ceiling)
    reasoning_levels = [level for level in _effort_levels(mind.reasoning_options.ceiling)
                        if level in thinking_levels]
    current = effort_name(mind.reasoning_options.level)
    if current not in thinking_levels:
        current = thinking_levels[-1]
    return {
        "enabled": bool(mind.flags.get("reasoning", True)
                        and mind.reasoning_options.enabled),
        "level": current,
        "ceiling": ReasoningCeiling.parse(mind.reasoning_options.ceiling).value,
        "levels": reasoning_levels,
        "budget": mind.reasoning_options.tokens_for(mind.reasoning_options.level),
        "budgets": {level: budget
                    for level, budget in _budget_ladder(mind.reasoning_options).items()
                    if level in thinking_levels},
    }


class SamplingProfile(NamedTuple):
    """A serving-stack sampling profile shipped as GGUF metadata
    (``cognify.sampling.*``)."""
    temperature: float
    top_p: float
    top_k: int
    repeat_penalty: float
    max_tokens: int


def sampling_for(vocab_size: int) -> SamplingProfile:
    """The sampling settings this model needs to produce clean output —
    sized to the vocabulary, because a word-level model trained on a small
    corpus degenerates into "what you is what you" loops at hot
    temperatures with no repetition penalty, and has no learned sense of
    when to stop:

    * < 1k vocab pieces (greeting / toy scale): temp 0.7, repeat penalty
      1.20, 128 max tokens.
    * < 32k pieces (small chat model): temp 0.7, repeat penalty 1.15,
      256 max tokens.
    * anything bigger: temp 0.8, repeat penalty 1.10, 512 max tokens.

    Top-k 40 / top-p 0.9 everywhere — wide enough for variety, narrow
    enough to keep the sampling out of the long tail. A serving stack can
    adopt the exported profile instead of guessing (Unsloth: set the same
    values in its sampling panel)."""
    if vocab_size < 1_000:
        return SamplingProfile(0.7, 0.9, 40, 1.20, 128)
    if vocab_size < 32_768:
        return SamplingProfile(0.7, 0.9, 40, 1.15, 256)
    return SamplingProfile(0.8, 0.9, 40, 1.10, 512)


def _verify_generated_template(template: str, thinking_enabled: bool,
                               word_tokenizer_mode: bool = True) -> None:
    """Export self-verification: the GENERATED chat template must render the
    mind's own format through the built-in engine byte-exactly before it is
    written into a GGUF — a manifest `set` or provenance comment that leaks
    into the render, or a broken tools/thinking branch, aborts the export.
    Thinking-enabled templates are additionally rendered with every
    ``reasoning_effort`` level (the cue must emit the effort line before
    itself, then the cue with the think-open marker llama.cpp needs to keep
    generating until the answer) and with ``enable_thinking=false`` (the
    plain cue, no effort line, no think marker) — the same triggers Unsloth
    Studio's template scan keys on. ``word_tokenizer_mode`` mirrors what the
    model trained on: word-tokenizer minds strip punctuation, so the
    expected render is colon-less and joined with the literal <eos> token
    text (the training stream's boundary). Word-mode minds end the cue with
    ``<think>`` — the marker observe_dialogue trains as a vocabulary token;
    byte-mode minds keep the colon-less plain cue."""
    think_mark = "<think>" if word_tokenizer_mode else ""
    if word_tokenizer_mode:
        expected = ("user hello<eos>assistant thought" + think_mark
                    if thinking_enabled else "user hello<eos>assistant")
    else:
        expected = ("user: hello<eos>assistant: thought:" if thinking_enabled
                    else "user: hello<eos>assistant:")
    rendered = render(template, {"messages": [{"role": "user",
                                               "content": "hello"}]})
    if rendered != expected:
        raise RuntimeError(
            "generated chat template failed export self-verification: "
            f"expected {expected!r}, got {rendered!r}")

    if not thinking_enabled:
        return
    # The effort selector: every rung the cue can name renders the effort
    # line ahead of the cue (both Studio trigger strings fire), and the
    # Qwen3-style off switch yields the plain cue with no effort line.
    sep = " " if word_tokenizer_mode else ": "
    cue = ("assistant thought" + think_mark) if word_tokenizer_mode \
        else "assistant: thought:"
    for level in ("low", "medium", "high", "xhigh", "max"):
        effort_render = render(template, {"messages": [
            {"role": "user", "content": "hello"}], "reasoning_effort": level})
        expected_effort = (f"user{sep}hello<eos>effort{sep}{level}<eos>{cue}"
                           if not word_tokenizer_mode else
                           f"user hello<eos>effort {level}<eos>assistant thought{think_mark}")
        if effort_render != expected_effort:
            raise RuntimeError(
                "generated chat template failed effort self-verification: "
                f"expected {expected_effort!r}, got {effort_render!r}")
    off_render = render(template, {"messages": [
        {"role": "user", "content": "hello"}],
        "enable_thinking": False, "reasoning_effort": "max"})
    expected_off = ("user hello<eos>assistant" if word_tokenizer_mode
                    else "user: hello<eos>assistant:")
    if off_render != expected_off or "effort" in off_render:
        raise RuntimeError(
            "generated chat template failed enable_thinking=false "
            f"self-verification: expected {expected_off!r}, got {off_render!r}")


def _chat_template(manifest_json: str, thinking_enabled: bool,
                   word_tokenizer_mode: bool = True) -> str:
    """The mind's llama.cpp chat template, straight from the shared emitter
    in :mod:`cognify.core.jinja` (the built-in engine renders it too — same
    module, so exported file and runtime format cannot drift). The capability
    manifest rides as a Jinja `set` (no render output, extractable from
    /props); thinking minds honor Qwen3's ``enable_thinking`` kwarg; word
    mode renders the colon-less format punctuation-stripped training saw."""
    return cognify_chat_template(manifest_json, thinking_enabled,
                                 word_tokenizer_mode=word_tokenizer_mode)

_SPECIAL_TOKENS = ("<pad>", "<unk>", "<bos>", "<eos>")


def _byte_map() -> List[str]:
    """GPT-2 byte-unicode table: bytes 33-126/161-172/174-255 map to
    themselves, the rest to U+0100+n (space 32 -> Ġ U+0120). Indexed by byte."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    char_for_byte = {b: chr(c) for b, c in zip(bs, cs)}
    return [char_for_byte[b] for b in range(256)]


def byte_encode(text: str, leading_space: bool = False) -> str:
    """GPT-2 byte-unicode encoding: UTF-8 bytes → printable characters
    (spaces become Ġ) — the convention llama.cpp and transformers both
    decode. ``leading_space`` prepends one synthetic Ġ for vocabulary words
    stored without spaces (skipped when the text already starts with one)."""
    table = _byte_map()
    if leading_space and not text.startswith(" "):
        text = " " + text
    raw = text.encode("utf-8")
    return "".join(table[b] for b in raw)


def learn_bpe_merges(docs: List[str]) -> "tuple[List[str], List[str]]":
    """Learns the BPE merge order the way real tokenizers train: every
    exported word piece (both spellings, as independent documents) starts as
    its single characters; each round the globally most frequent adjacent
    pair merges everywhere it occurs (ties broken deterministically by first
    appearance), and the merged symbol becomes an intermediate piece. The
    learned order is EXACTLY what greedy rank-based BPE in llama.cpp replays —
    the training merge sequence for a word is its greedy rank order restricted
    to that word — so every word composes back to its trained id by
    construction, including words with repeated substrings ("woodwork"
    composes through "wood"+"work", not a prefix chain). A prefix-chain
    emission cannot guarantee this: a competing pair from another word (the
    "wo" of "work" inside "woodwork") fires first under greedy ranking and
    leaves the word fragmented. Returns the ordered merge keys ("left right")
    and every multi-character product the merges create (the export appends
    them to the vocabulary with zero embedding rows). A final greedy
    simulation over every document guards the guarantee: any piece that fails
    to re-assemble aborts the export."""
    symbolizations = [list(doc) for doc in docs]
    merges: List[str] = []
    products: List[str] = []
    while True:
        counts: Dict[str, int] = {}
        order_seen: Dict[str, int] = {}
        first_seen = 0
        for syms in symbolizations:
            for i in range(len(syms) - 1):
                key = syms[i] + " " + syms[i + 1]
                counts[key] = counts.get(key, 0) + 1
                if key not in order_seen:
                    order_seen[key] = first_seen
                first_seen += 1
        if not counts:
            break   # every document is a single symbol
        best = min(counts, key=lambda key: (-counts[key], order_seen[key]))
        left, right = best.split(" ", 1)
        merged = left + right
        merges.append(best)
        products.append(merged)
        for syms in symbolizations:
            i = 0
            while i < len(syms) - 1:
                if syms[i] == left and syms[i + 1] == right:
                    syms[i] = merged
                    del syms[i + 1]
                i += 1

    # Gate: greedy replay must re-assemble every document exactly.
    rank = {key: idx for idx, key in enumerate(merges)}
    for doc in docs:
        syms = list(doc)
        while len(syms) > 1:
            best_r, best_i = None, -1
            for i in range(len(syms) - 1):
                r = rank.get(syms[i] + " " + syms[i + 1])
                if r is not None and (best_r is None or r < best_r):
                    best_r, best_i = r, i
            if best_i < 0:
                break
            syms[best_i] += syms[best_i + 1]
            del syms[best_i + 1]
        if len(syms) != 1 or syms[0] != doc:
            raise RuntimeError(
                f"learned BPE merge order cannot compose the vocabulary piece "
                f"{doc!r} under greedy llama.cpp BPE — the exported tokenizer "
                "would fragment prompts into untrained ids")
    return merges, products


def _resolve_output_file(path: str, default_name: str, extension: str) -> Path:
    """Resolves an export target path. Export APIs write FILES (GGUF /
    safetensors) — when ``path`` is an existing directory the file is written
    inside it as ``<default_name><extension>``, because opening a directory for
    writing would surface as IsADirectoryError / PermissionError ("access
    denied"). Missing parent folders of the resolved path are created."""
    full = Path(path).expanduser()
    if full.is_dir():
        full = full / (default_name + extension)
    parent = full.parent if str(full.parent) else Path(".")
    parent.mkdir(parents=True, exist_ok=True)
    return full


def _interpolate_positions(data, src_ctx: int, dst_ctx: int, dim: int) -> List[float]:
    """Linear position interpolation (pi-style): resamples the trained
    [src_ctx][dim] absolute position-embedding rows onto [dst_ctx][dim] —
    new position i reads trained position i*(src-1)/(dst-1), so the trained
    window stretches over the extended context and both end rows survive."""
    out: List[float] = []
    for i in range(dst_ctx):
        s = i * (src_ctx - 1) / (dst_ctx - 1)
        i0 = int(s)
        i1 = min(i0 + 1, src_ctx - 1)
        t = s - i0
        b0, b1 = i0 * dim, i1 * dim
        for d in range(dim):
            out.append((1 - t) * data[b0 + d] + t * data[b1 + d])
    return out


def export_gguf_llama_cpp(mind: "Mind", path: str,
                          options: Optional[ExportOptions] = None) -> LlamaCppGgufResult:
    """Exports the mind's TRAINED neural language model as a
    llama.cpp-runnable ``gpt2``-architecture GGUF (see the module docstring).
    Raises ``RuntimeError`` when the transformer has not been trained yet.
    ``path`` is the ``.gguf`` FILE to write; an existing directory target
    writes ``<name>-llamacpp.gguf`` inside it, and missing parent folders are
    created. ``options.llamacpp_context_length`` optionally extends
    ``gpt2.context_length`` by linearly interpolating the trained position
    embeddings (must be >= the trained window)."""
    options = options or ExportOptions()
    neural = getattr(mind, "neural_language_model", None)
    if neural is None or not neural.is_trained:
        raise RuntimeError(
            "the neural language model is not trained yet — call mind.train_deep_model(epochs) explicitly "
            "before exporting for llama.cpp (train_file only feeds the training buffer; the automatic pass "
            "fires by itself only after ~800 new tokens)")

    cfg = neural.cfg
    vocab = neural.export_vocab()
    by_name = {t.name: t for t in extract_transformer_tensors(mind)}

    dim, layers, heads = cfg.dim, cfg.layers, cfg.heads
    loop = max(1, cfg.loop)
    physical_layers = layers * loop   # Loop Transformer: unrolled for llama.cpp
    wte = by_name[f"{_GPT2_PREFIX}wte"]
    wpe = by_name[f"{_GPT2_PREFIX}wpe"]
    ffn = by_name[f"{_GPT2_PREFIX}l0.ffn.w1"].shape[0]

    # Word-tokenizer minds: llama.cpp's GPT-2 BPE distinguishes the
    # line-initial spelling ("user" — bare) from the mid-line one
    # (" user" → "Ġuser"), but Cognify's word tokenizer is position-blind
    # and only ever trained the bare word. Export BOTH spellings as
    # separate vocab entries pointing at the SAME trained embedding row,
    # so a rendered prompt tokenizes to exactly the trained ids no matter
    # where a word stands in the line. Byte-level exports keep the plain
    # single-form vocabulary (their training text carried the raw bytes).
    word_mode = cfg.tokenizer == ModelTokenizer.WORD
    emb_dim = wte.shape[1]
    # Output-row kinds for the untied output head (see below): GForm pieces
    # carry the full trained logit, Bare twins are squashed, Specials are
    # squashed except <eos>, Untrained bytes/intermediates get zero rows.
    if word_mode:
        export_pieces: List[str] = []
        wte_data: List[float] = []
        piece_kinds: List[str] = []
        for tid, word in enumerate(vocab):
            # Word-mode specials INCLUDE the think markers (vocab ids 4/5):
            # as single pieces they are matched by exact string before the
            # GPT-2 pre-tokenizer runs — as normal pieces the regex shreds
            # "<think>" into untrained byte fragments.
            special = tid < 6   # <pad> <unk> <bos> <eos> <think> </think>
            export_pieces.append(word if special
                                 else byte_encode(word, leading_space=True))
            row = wte.data[tid * emb_dim:(tid + 1) * emb_dim]
            wte_data.extend(row)
            piece_kinds.append("special" if special else "gform")
            if not special:
                # bare, line-initial spelling — same trained embedding row
                export_pieces.append(word)
                wte_data.extend(row)
                piece_kinds.append("bare")
    else:
        export_pieces = [w if w in _SPECIAL_TOKENS
                         else byte_encode(w, leading_space=True) for w in vocab]
        wte_data = list(wte.data)
        piece_kinds = ["special" if w in _SPECIAL_TOKENS else "gform"
                       for w in vocab]

    # GPT-2 BPE composability: llama.cpp assembles every prompt word from
    # single bytes via the merge ranks, and every merge RESULT must be a
    # vocab piece — a vocab of only whole words cannot even start ("user"
    # needs the intermediates 'us'/'use' in the vocab, and any character
    # without a piece is silently DROPPED from the prompt). Learn the merge
    # order over the word pieces themselves (greedy rank replay then composes
    # every word by construction, repeated substrings included), then append
    # the full byte alphabet plus every learned intermediate product with
    # zero embedding rows. Trained ids stay stable (appended at the end).
    word_docs = [p for p, kind in zip(export_pieces, piece_kinds)
                 if kind != "special"]
    learned_merges, learned_products = learn_bpe_merges(word_docs)
    known = set(export_pieces)
    for ch in _byte_map():
        if ch not in known:
            known.add(ch)
            export_pieces.append(ch)
            wte_data.extend([0.0] * emb_dim)
            piece_kinds.append("untrained")
    for product in learned_products:
        if product not in known:
            known.add(product)
            export_pieces.append(product)
            wte_data.extend([0.0] * emb_dim)
            piece_kinds.append("untrained")
    wte_shape = (len(export_pieces), emb_dim)
    vocab_size = wte_shape[0]

    # Untied output head: llama.cpp concatenates pieces byte-exactly, so
    # generation must emit the Ġ-prefixed (mid-line) spelling — a bare piece
    # loses its leading space ("knownto", "ianswer"). The trained head rows
    # live on the BARE words (the runtime tokenizer is position-blind:
    # encode_context only ever produces bare ids), so the export MIRRORS each
    # trained row onto the Ġ twin and squashes the bare twin to a small
    # positive scale: the sampling distribution keeps the trained logits on
    # the Ġ ids (same ranking, no sign flips), bare twins sit far below, and
    # the zero-row byte/intermediate ids stay behind trained words. <eos>
    # keeps its full trained row — the model must be able to end its replies;
    # pad, unk and bos are squashed like bare words.
    _SQUASH_SCALE = 0.05
    trained_rows = wte.data   # trained rows, vocab order
    output_data: List[float] = []
    for i, kind in enumerate(piece_kinds):
        if kind == "untrained":
            output_data.extend([0.0] * emb_dim)
            continue
        # trained row of this piece: specials and byte-mode words keep their
        # id; word-mode pairs share the trained row of vocab id 6 + (i-6)/2
        # (ids 0..5 are the six word-mode specials, single pieces).
        trained_index = 6 + (i - 6) // 2 if word_mode and i >= 6 else i
        # The model must END replies (eos) and CLOSE thoughts (</think>):
        # both keep their full trained row. </think> must ALSO stay a NORMAL
        # token type (see below) — the server's sampler refuses CONTROL
        # tokens, and the top-1 token at the thought-close decision (~0.77)
        # would silently never be generated.
        scale = 1.0 if (kind == "gform"
                        or (kind == "special" and export_pieces[i] in ("<eos>", "<think>", "</think>"))) \
            else _SQUASH_SCALE
        row = trained_rows[trained_index * emb_dim:(trained_index + 1) * emb_dim]
        output_data.extend(scale * v for v in row)

    # Context extension (opt-in): stretch the trained absolute position
    # embeddings onto the requested window via linear interpolation (pi).
    context = wpe.shape[0]
    wpe_data, wpe_shape = wpe.data, wpe.shape
    if options.llamacpp_context_length is not None \
            and options.llamacpp_context_length != context:
        wanted = options.llamacpp_context_length
        if wanted < context:
            raise ValueError(
                f"llamacpp_context_length ({wanted}) cannot be below the "
                f"trained context ({context})")
        wpe_data = _interpolate_positions(wpe.data, context, wanted, dim)
        wpe_shape = (wanted, dim)
        context = wanted

    writer = GgufWriter()
    name = sanitize(options.model_name or mind.name)
    writer.add_string("general.architecture", "gpt2")
    writer.add_string("general.name", name)
    writer.add_string("general.description", options.description or
                      f"CognifyPy mind '{mind.name}' neural language model, "
                      "exported for llama.cpp")
    writer.add_uint32("general.file_type", 0)            # ALL_F32
    writer.add_uint32("general.alignment", 32)
    writer.add_uint32("general.quantization_version", 2)
    writer.add_string("general.license", "mit")

    writer.add_uint32("gpt2.context_length", context)
    writer.add_uint32("gpt2.embedding_length", dim)
    writer.add_uint32("gpt2.block_count", physical_layers)
    writer.add_uint32("gpt2.feed_forward_length", ffn)
    writer.add_uint32("gpt2.attention.head_count", heads)
    writer.add_float32("gpt2.attention.layer_norm_epsilon", 1e-5)

    # tokenizer.ggml set: byte-unicode pieces, per-token types, specials and
    # merges that re-assemble every vocabulary word from its characters.
    # Pieces arrive FINAL: the bare + Ġ duplicate spellings are already
    # applied for word-tokenizer minds (see above).
    pieces = export_pieces
    types: List[int] = []
    for piece in pieces:
        # <think> is CONTROL (exact-string match before the pre-tokenizer
        # keeps the rendered cue's tag intact); </think> stays NORMAL — the
        # sampler refuses to emit CONTROL tokens, so a control-typed close
        # marker can never be generated. Prompts never contain </think> in
        # the think protocol, and the reasoning parser splits the generated
        # TEXT on the literal string, so detokenization is what matters.
        special = piece in ("<pad>", "<unk>", "<bos>", "<eos>", "<think>")
        types.append(_TOKEN_NORMAL if not special else
                     (_TOKEN_UNKNOWN if piece == "<unk>" else _TOKEN_CONTROL))
    writer.add_string("tokenizer.ggml.model", "gpt2")
    writer.add_string("tokenizer.ggml.pre", "default")
    writer.add_value("tokenizer.ggml.tokens", GgufValueType.ARRAY, pieces)
    # llama.cpp requires token_type as an i32 array (GGUF_TYPE_INT32).
    writer.add_value("tokenizer.ggml.token_type", GgufValueType.ARRAY,
                     [(GgufValueType.INT32, t) for t in types])
    writer.add_value("tokenizer.ggml.merges", GgufValueType.ARRAY,
                     learned_merges)
    writer.add_uint32("tokenizer.ggml.bos_token_id", 2)
    writer.add_uint32("tokenizer.ggml.eos_token_id", 3)
    writer.add_uint32("tokenizer.ggml.unknown_token_id", 1)
    writer.add_uint32("tokenizer.ggml.padding_token_id", 0)
    writer.add_bool("tokenizer.ggml.add_bos_token", False)
    writer.add_bool("tokenizer.ggml.add_eos_token", False)

    # Capability metadata — what the mind carries, tagged on the weights. The
    # registered capability list IS the capability set (with_tools /
    # with_capability / … attach them at build time); llama.cpp ignores
    # unknown keys, but any harness reading the file can see what the mind
    # carries. tokenizer.chat_template (in the block below) is the one key
    # llama.cpp actually honors at request time.
    cap_names = [c.name for c in mind.capabilities]
    caps = set(cap_names)
    capabilities = {
        "code": "code" in caps,
        "audio": "audio" in caps,
        "vision": "vision" in caps,
        "embeddings": "embeddings" in caps,
        "multilingual": "multilingual" in caps,
        "media_generation": "media_generation" in caps,
        "tools": "tool_use" in caps,
        # Reasoning / memory / emotions are built into the CognifyPy core
        # (not pluggable capabilities) — but reasoning RUNS only when its
        # flag is on, and that is what serving stacks must see (same truth
        # as the cognify.reasoning.* KV keys and the cycle itself).
        "reasoning": bool(mind.flags.get("reasoning", True)),
        "memory": mind.kb is not None,
        "emotions": mind.emotions is not None,
        "web_search": bool(mind.allow_web_search),
        "web_fetch": bool(mind.auto_fetch_web),
    }
    tool_names = mind.tools.names() if mind.tools else []
    manifest = {
        "version": 1,
        "description": getattr(mind, "description", "") or "",
        "thinking": {
            "enabled": bool(mind.thinking_options.enabled),
            "level": effort_name(mind.thinking_options.level),
            "ceiling": ThinkingCeiling.parse(mind.thinking_options.ceiling).value,
            # The effort ladder this mind implements (lowest→highest, the
            # level names llama.cpp's --reasoning-effort expects) and the
            # token budget each level buys — clients can implement the
            # levels directly from /props.
            "levels": _effort_levels(mind.thinking_options.ceiling),
            "budget": mind.thinking_options.tokens_for(mind.thinking_options.level),
            "budgets": _budget_ladder(mind.thinking_options),
        },
        "capabilities": capabilities,
        "tools": {"enabled": capabilities["tools"],
                  "count": len(tool_names), "names": tool_names},
    }
    manifest["reasoning"] = _build_clamped_reasoning(mind)
    writer.add_string_array("cognify.modules", cap_names)
    for cap, on in capabilities.items():
        writer.add_bool(f"cognify.{cap}.enabled", on)
    if tool_names:
        writer.add_uint32("cognify.tools.count", len(tool_names))
        writer.add_string_array("cognify.tools.names", tool_names)
    # The manifest also rides inside the chat template as a Jinja `set`
    # (renders no output): llama-server exposes the template via GET /props,
    # so any client — cognify-chat.html, an agent harness, Unsloth-style UIs —
    # can read what this mind carries and gray out what is missing. Single
    # source of truth with the KV keys above. The template itself is
    # GENERATED from the mind's live state (see Mind.generate_chat_template)
    # and self-verified against the built-in engine before it ships: a
    # template that cannot render the mind's own format never reaches a GGUF.
    template = mind.generate_chat_template(
        json.dumps(manifest).replace("'", "\\u0027"))
    _verify_generated_template(template, bool(mind.thinking_options.enabled),
                               word_tokenizer_mode=word_mode)
    writer.add_string("cognify.chat_template.generator", TEMPLATE_GENERATOR)
    writer.add_string("tokenizer.chat_template", template)

    # Identity metadata — travels with the runnable weights. Level names
    # follow llama.cpp's --reasoning-effort ladder (low, medium, high,
    # xhigh, max) so serving stacks can map them 1:1.
    writer.add_bool("cognify.thinking.enabled", bool(mind.thinking_options.enabled))
    writer.add_string("cognify.thinking.level", effort_name(mind.thinking_options.level))
    writer.add_string("cognify.thinking.ceiling", ThinkingCeiling.parse(mind.thinking_options.ceiling).value)
    writer.add_uint32("cognify.thinking.budget",
                      mind.thinking_options.tokens_for(mind.thinking_options.level))
    writer.add_bool("cognify.reasoning.enabled", bool(mind.flags.get("reasoning", True)
                                                     and mind.reasoning_options.enabled))
    writer.add_string("cognify.reasoning.level", effort_name(mind.reasoning_options.level))
    writer.add_string("cognify.reasoning.ceiling",
                      ReasoningCeiling.parse(mind.reasoning_options.ceiling).value)
    writer.add_uint32("cognify.reasoning.budget",
                      mind.reasoning_options.tokens_for(mind.reasoning_options.level))

    # Recommended sampling profile — sized to the vocabulary. Tiny word-level
    # models degenerate into "what you is what you" loops at hot temperatures
    # with no repetition penalty, and have no learned sense of when to stop,
    # so the profile caps the reply and tames the sampling. Serving stacks
    # can read these keys instead of guessing (Unsloth: set the same values
    # in its sampling panel).
    profile = sampling_for(int(vocab_size))
    writer.add_float32("cognify.sampling.temperature", profile.temperature)
    writer.add_float32("cognify.sampling.top_p", profile.top_p)
    writer.add_uint32("cognify.sampling.top_k", profile.top_k)
    writer.add_float32("cognify.sampling.repeat_penalty", profile.repeat_penalty)
    writer.add_uint32("cognify.sampling.max_tokens", profile.max_tokens)
    writer.add_uint32("cognify.cycles", mind.cycle_count)
    # Loop Transformer provenance: the runtime runs ONE stack `loop` times
    # (weight-tied); the GGUF materializes layers × loop physical blocks (an
    # unrolled model computes exactly the same function, and llama.cpp has no
    # weight tying across blocks). `layers` records the logical stack.
    writer.add_uint32("cognify.transformer.layers", layers)
    writer.add_uint32("cognify.transformer.loop", loop)

    writer.add_tensor(TensorSpec("token_embd.weight", wte_data, *wte_shape))
    writer.add_tensor(TensorSpec("output.weight", output_data, *wte_shape))   # untied head: trained logits on the Ġ forms (see above)
    writer.add_tensor(TensorSpec("position_embd.weight", wpe_data, *wpe_shape))
    for l in range(physical_layers):
        # Unroll: physical layer l carries the weights of logical block
        # (l % layers) — every application of the looped stack becomes its
        # own block in the GGUF.
        p = f"{_GPT2_PREFIX}l{l % layers}."
        writer.add_tensor(TensorSpec(f"blk.{l}.attn_norm.weight", by_name[f"{p}ln1.g"].data, dim))
        writer.add_tensor(TensorSpec(f"blk.{l}.attn_norm.bias", by_name[f"{p}ln1.b"].data, dim))
        wq, wk, wv = (by_name[f"{p}attn.w{k}"] for k in "qkv")
        fused = list(wq.data) + list(wk.data) + list(wv.data)
        writer.add_tensor(TensorSpec(f"blk.{l}.attn_qkv.weight", fused, dim * 3, dim))
        bq, bk, bv = (by_name[f"{p}attn.b{k}"] for k in "qkv")
        writer.add_tensor(TensorSpec(f"blk.{l}.attn_qkv.bias",
                                     list(bq.data) + list(bk.data) + list(bv.data), dim * 3))
        wo = by_name[f"{p}attn.wo"]
        writer.add_tensor(TensorSpec(f"blk.{l}.attn_output.weight", wo.data, *wo.shape))
        bo = by_name[f"{p}attn.bo"]
        writer.add_tensor(TensorSpec(f"blk.{l}.attn_output.bias", bo.data, *bo.shape))
        writer.add_tensor(TensorSpec(f"blk.{l}.ffn_norm.weight", by_name[f"{p}ln2.g"].data, dim))
        writer.add_tensor(TensorSpec(f"blk.{l}.ffn_norm.bias", by_name[f"{p}ln2.b"].data, dim))
        f1 = by_name[f"{p}ffn.w1"]
        writer.add_tensor(TensorSpec(f"blk.{l}.ffn_up.weight", f1.data, *f1.shape))
        writer.add_tensor(TensorSpec(f"blk.{l}.ffn_up.bias", by_name[f"{p}ffn.b1"].data, ffn))
        f2 = by_name[f"{p}ffn.w2"]
        writer.add_tensor(TensorSpec(f"blk.{l}.ffn_down.weight", f2.data, *f2.shape))
        writer.add_tensor(TensorSpec(f"blk.{l}.ffn_down.bias", by_name[f"{p}ffn.b2"].data, dim))
    writer.add_tensor(TensorSpec("output_norm.weight", by_name[f"{_GPT2_PREFIX}lnf.g"].data, dim))
    writer.add_tensor(TensorSpec("output_norm.bias", by_name[f"{_GPT2_PREFIX}lnf.b"].data, dim))

    full = _resolve_output_file(path, sanitize(options.model_name or mind.name) + "-llamacpp", ".gguf")
    writer.write(str(full))

    # ---- post-write self-verification ---------------------------------------
    # 1. Full GGUF round-trip: re-read the file and compare every tensor value
    #    against what we just wrote. A corrupt or misplaced payload fails HERE,
    #    not inside llama.cpp.
    written = writer.tensors
    gguf_check = read_gguf(str(full))
    for spec in written:
        back = gguf_check.read_tensor(spec.name)
        if back != spec.data:
            raise RuntimeError(
                f"export self-check failed: tensor {spec.name!r} does not read "
                "back identically — the written file is corrupt")

    # 2. llama.cpp conformance: hyperparameters, tensor names and shapes,
    #    tokenizer metadata — the exact checks the stock gpt2 loader does.
    report = diagnose_gguf(str(full))
    if not report.loadable_by_stock_llama_cpp or report.issues:
        raise RuntimeError(
            "export self-check failed: the produced GGUF would not load in "
            "stock llama.cpp — " + report.render())

    return LlamaCppGgufResult(
        path=str(full), tensor_count=writer.tensor_count, vocab_size=vocab_size,
        dim=dim, heads=heads, layers=physical_layers, context_length=context,
        feed_forward_length=ffn, file_length=full.stat().st_size)


def build_gguf(mind: "Mind", options: ExportOptions,
               tensors: Optional[List[TensorSpec]] = None) -> GgufWriter:
    """Builds a GGUF writer preloaded with the mind's metadata and tensors."""
    tensors = extract_tensors(mind) if tensors is None else tensors
    writer = GgufWriter()

    name = sanitize(options.model_name or mind.name)
    writer.add_string("general.architecture", "cognify")
    writer.add_string("general.name", name)
    writer.add_string("general.description", options.description)
    writer.add_uint32("general.file_type", 0)          # 0 = ALL_F32
    writer.add_uint32("general.alignment", 32)
    writer.add_string("general.license", "mit")

    writer.add_uint32("cognify.cycles", mind.cycle_count)
    writer.add_bool("cognify.has_reasoning", bool(mind.flags.get("reasoning", True)))
    writer.add_bool("cognify.has_thinking", bool(mind.flags.get("thinking", True)))
    writer.add_bool("cognify.has_memory", bool(mind.flags.get("memory", True)))
    writer.add_bool("cognify.has_emotions", bool(mind.flags.get("emotions", True)))
    writer.add_bool("cognify.has_learning", mind.learner is not None)
    writer.add_uint32("cognify.capability_count", len(mind.capabilities))

    # Thinking + reasoning budget metadata — travels with the weights so
    # serving stacks (llama.cpp / Unsloth) know this model's switches, its
    # operating levels (llama.cpp effort names) and the hard caps it was
    # built with.
    _t = mind.thinking_options
    writer.add_bool("cognify.thinking.enabled", bool(_t.enabled))
    writer.add_string("cognify.thinking.level", effort_name(_t.level))
    writer.add_string("cognify.thinking.ceiling", ThinkingCeiling.parse(_t.ceiling).value)
    writer.add_uint32("cognify.thinking.budget", _t.tokens_for(_t.level))
    _r = mind.reasoning_options
    writer.add_bool("cognify.reasoning.enabled", bool(mind.flags.get("reasoning", True)
                                                      and _r.enabled))
    writer.add_string("cognify.reasoning.level", effort_name(_r.level))
    writer.add_string("cognify.reasoning.ceiling", ReasoningCeiling.parse(_r.ceiling).value)
    writer.add_uint32("cognify.reasoning.budget", _r.tokens_for(_r.level))

    p = mind.personality
    writer.add_float32("cognify.personality.openness", p.openness)
    writer.add_float32("cognify.personality.conscientiousness", p.conscientiousness)
    writer.add_float32("cognify.personality.extraversion", p.extraversion)
    writer.add_float32("cognify.personality.agreeableness", p.agreeableness)
    writer.add_float32("cognify.personality.neuroticism", p.neuroticism)

    learner = mind.learner
    if learner is not None:
        writer.add_uint32("cognify.net.input_dim", learner.net.n_in)
        writer.add_uint32("cognify.net.hidden_dim", learner.net.n_hidden)
        writer.add_uint32("cognify.net.output_dim", learner.net.n_out)
        writer.add_uint32("cognify.training.samples_seen", learner.net.samples_seen)
        writer.add_uint32("cognify.training.epochs_trained", learner.net.epochs_trained)
        writer.add_uint32("cognify.rl.updates", learner.agent.updates)

    for tensor in tensors:
        writer.add_tensor(tensor)
    return writer


class MindExporter:
    """Exports minds to GGUF, safetensors, tokenizer.json and llama.cpp sets."""

    sanitize = staticmethod(sanitize)   # exposed for C#-style parity

    @staticmethod
    def export_gguf(mind: "Mind", path: str,
                    options: Optional[ExportOptions] = None) -> None:
        """Exports the mind as a GGUF v3 file. The written file is re-read and
        verified (spec structure, alignment, data in range) before this method
        returns — a corrupt export fails here, not inside gguf tooling later.
        ``path`` is the ``.gguf`` FILE to write; an existing directory target
        writes ``<name>.gguf`` inside it, and missing parent folders are
        created."""
        options = options or ExportOptions()
        full = _resolve_output_file(path, sanitize(options.model_name or mind.name), ".gguf")
        build_gguf(mind, options).write(str(full))
        report = diagnose_gguf(str(full))
        if not report.spec_valid:
            raise RuntimeError(
                "export self-check failed: the produced GGUF is not spec-valid — "
                + report.render())

    @staticmethod
    def export_gguf_llama_cpp(mind: "Mind", path: str,
                              options: Optional[ExportOptions] = None) -> LlamaCppGgufResult:
        """Exports the trained transformer as a llama.cpp-runnable
        ``gpt2``-architecture GGUF — the file to hand to llama.cpp, Unsloth or
        llama-cpp-python. Raises ``RuntimeError`` when untrained. An existing
        directory target writes ``<name>-llamacpp.gguf`` inside it, and missing
        parent folders are created."""
        return export_gguf_llama_cpp(mind, path, options)

    @staticmethod
    def export_safetensors(mind: "Mind", path: str,
                           split_amount: Optional[int] = None,
                           options: Optional[ExportOptions] = None) -> SafetensorsExportResult:
        """Exports the mind's tensors as Hugging Face safetensors.

        ``split_amount`` selects the checkpoint sharding layout:

        * ``1`` (default) — one plain file at exactly ``path``, no index.
        * ``N >= 2`` — HF-style sharded checkpoint: shards named
          ``{base}-00001-of-{N}.safetensors`` … plus a HF weight-map index at
          ``{base}.safetensors.index.json`` (``metadata.total_size`` +
          ``weight_map``), the layout ``transformers`` / ``safetensors`` expect.
          Shards hold whole tensors and are balanced by payload size, so a
          split larger than the tensor count is clamped (a trained mind
          exports 5 tensors, so ``split_amount=62`` writes 5 shards —
          ``requested_shards``/``written_shards`` on the result report both).

        For backwards compatibility, an ``ExportOptions`` may still be passed
        positionally in the third slot.

        ``path`` is the ``.safetensors`` FILE (or, when sharded, the shard base
        name); an existing directory target writes ``<name>.safetensors``
        inside it (shards follow the same base name), and missing parent
        folders are created.
        """
        if isinstance(split_amount, ExportOptions):        # legacy positional
            split_amount, options = 1, split_amount
        options = options or ExportOptions()
        split = 1 if split_amount is None else int(split_amount)
        if split <= 0:
            raise ValueError(
                f"split_amount must be >= 1 (got {split}); use 1 for a single unsplit file")

        tensors = extract_tensors(mind)
        if split > 1 and not tensors:
            raise RuntimeError(
                "cannot split a mind with no tensors into shards — build the mind "
                "with with_learning() so it has trained weights to export")

        full = _resolve_output_file(path, sanitize(options.model_name or mind.name), ".safetensors")
        directory = full.parent if str(full.parent) else Path(".")

        base = full.name
        if base.lower().endswith(".safetensors"):
            base = base[: -len(".safetensors")]

        total_bytes = sum(t.byte_length for t in tensors)
        weight_map: Dict[str, str] = {}
        shard_files: List[str] = []
        index_path: Optional[str] = None

        if split <= 1:
            # Unsplit: write exactly the file that was asked for, no index.
            # "pt" is the Hugging Face convention transformers/Unsloth expect;
            # nonstandard values trigger warnings in strict loaders.
            writer = SafetensorsWriter()
            writer.add_metadata("format", "pt")
            writer.add_metadata("name", mind.name)
            for tensor in tensors:
                writer.add_tensor(tensor)
            writer.write(str(full))
            for tensor in tensors:
                weight_map[tensor.name] = full.name
            shard_files.append(str(full))
            written = 1
        else:
            written = min(split, len(tensors))
            for s, shard_tensors in enumerate(distribute(tensors, written)):
                shard_name = shard_filename(base, s, written)
                writer = SafetensorsWriter()
                writer.add_metadata("format", "pt")   # HF convention (see unsplit branch)
                writer.add_metadata("name", mind.name)
                for tensor in shard_tensors:
                    writer.add_tensor(tensor)
                shard_path = directory / shard_name
                writer.write(str(shard_path))
                shard_files.append(str(shard_path))
                for tensor in shard_tensors:
                    weight_map[tensor.name] = shard_name

            # HF-style index: {"metadata": {"total_size": N}, "weight_map": {...}}.
            index = {
                "metadata": {"total_size": total_bytes},
                "weight_map": weight_map,
            }
            index_path = str(directory / index_filename(base))
            with open(index_path, "w", encoding="utf-8") as fh:
                json.dump(index, fh, indent=2, sort_keys=True)

        return SafetensorsExportResult(
            directory=str(directory),
            shard_files=tuple(shard_files),
            index_path=index_path,
            tensor_count=len(tensors),
            requested_shards=split,
            written_shards=written,
            total_tensor_bytes=total_bytes,
            weight_map=dict(weight_map),
        )

    @staticmethod
    def export_tokenizer(mind: "Mind", directory: str,
                         options: Optional[ExportOptions] = None) -> int:
        """Exports the tokenizer set and returns the vocabulary size. Three
        modes:

        * ``options.tokenizer_file`` — the export USES that tokenizer file
          (byte-BPE file, HF tokenizer.json or vocab.json) instead of
          rebuilding a vocabulary from the corpus;
        * ``options.byte_level_tokenizer`` — train a byte-level BPE tokenizer
          on the corpus (the fast byte mode) and export it;
        * default — the word-level WordPiece vocabulary from the corpus.

        Every mode writes tokenizer.json + vocab.json + special_tokens_map.json;
        the byte modes additionally write cognify_tokenizer.json (the native
        file the model itself loads merges back from).
        """
        options = options or ExportOptions()
        corpus = tokenizer_export.collect_corpus(mind)

        if options.tokenizer_file:
            from_file = ByteLevelTokenizer.load(options.tokenizer_file)
            if from_file is not None:
                return tokenizer_export.write_byte_level(directory, from_file, mind.name)
            loaded = tokenizer_export.load_vocab(options.tokenizer_file)
            if loaded is None:
                raise FileNotFoundError(
                    f"'{options.tokenizer_file}' holds no usable tokenizer "
                    "(expected a byte-BPE file, tokenizer.json or vocab.json)")
            return tokenizer_export.write(directory, loaded, mind.name)

        if options.byte_level_tokenizer:
            trained = ByteLevelTokenizer.train(corpus, max(0, int(options.byte_merges)))
            return tokenizer_export.write_byte_level(directory, trained, mind.name)

        vocab = tokenizer_export.build_vocab(corpus, options.vocab_size)
        return tokenizer_export.write(directory, vocab, mind.name)

    @staticmethod
    def uses_byte_level_tokenizer(options: ExportOptions) -> bool:
        """True when the options export a byte-level tokenizer (file or freshly trained)."""
        return bool(options.byte_level_tokenizer) or (
            bool(options.tokenizer_file)
            and ByteLevelTokenizer.load(options.tokenizer_file) is not None)

    @staticmethod
    def export_bundle(mind: "Mind", directory: str,
                      options: Optional[ExportOptions] = None) -> List[str]:
        """Writes the full export bundle; returns produced files (relative)."""
        options = options or ExportOptions()
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)

        name = sanitize(options.model_name or mind.name)
        produced: List[str] = []

        # 1. GGUF archive (custom cognify architecture — inspection/requantize).
        MindExporter.export_gguf(mind, str(out / f"{name}.gguf"), options)
        produced.append(f"{name}.gguf")

        # 1b. llama.cpp-runnable gpt2 GGUF (loads in llama.cpp / Unsloth).
        try:
            export_gguf_llama_cpp(mind, str(out / f"{name}-llamacpp.gguf"), options)
            produced.append(f"{name}-llamacpp.gguf")
        except RuntimeError:
            # Transformer not trained yet — the bundle ships without the
            # runnable file rather than failing the whole export.
            pass

        # 2. safetensors weights (optionally split HF-style across shards).
        st = MindExporter.export_safetensors(
            mind, str(out / f"{name}.safetensors"),
            max(1, int(options.safetensors_split)), options)
        produced += [Path(f).name for f in st.files]

        # 3. Tokenizer set.
        vocab_size = MindExporter.export_tokenizer(mind, str(out / "tokenizer"), options)
        produced += ["tokenizer/tokenizer.json", "tokenizer/vocab.json",
                     "tokenizer/special_tokens_map.json"]
        if MindExporter.uses_byte_level_tokenizer(options):
            produced.append("tokenizer/cognify_tokenizer.json")

        # 4. llama.cpp training / fine-tuning / quantization set.
        corpus = tokenizer_export.collect_corpus(mind)
        for path in llamacpp.write(str(out), corpus, name, options):
            produced.append(Path(path).name)

        # 5. config.json (HF-style architecture summary).
        tensors = extract_tensors(mind)
        arch = {
            "model_type": "cognify-mind",
            "architecture": "cognify",
            "name": mind.name,
            "flags": dict(mind.flags),
            "capabilities": [c.name for c in mind.capabilities],
            "vocab_size": vocab_size,
            "tensor_count": len(tensors),
            "cycles_trained": mind.cycle_count,
            "export_options": {
                "tokenizer": ("byte-bpe"
                              if MindExporter.uses_byte_level_tokenizer(options)
                              else "wordpiece"),
                "quantization": options.quantization_type,
                "context_length": options.context_length,
                "batch_size": options.batch_size,
                "epochs": options.epochs,
                "learning_rate": options.learning_rate,
                "safetensors_shards": st.written_shards,
            },
        }
        (out / "config.json").write_text(json.dumps(arch, indent=2), encoding="utf-8")
        produced.append("config.json")

        # 6. README explaining the bundle.
        tokenizer_kind = ("byte-level BPE"
                          if MindExporter.uses_byte_level_tokenizer(options) else "WordPiece")
        if st.is_sharded:
            st_row = (f"| `{name}-00001-of-{st.written_shards:05d}.safetensors` "
                      f"(+ `{name}.safetensors.index.json`) | Hugging Face SHARDED "
                      f"safetensors ({st.written_shards} shards, whole tensors, "
                      f"size-balanced). Load via the index weight_map with `transformers` |")
        else:
            st_row = (f"| `{name}.safetensors` | Hugging Face safetensors with the same "
                      f"tensors. Load: `safetensors.numpy.load_file(\"{name}.safetensors\")` |")

        readme = f"""# {mind.name} — exported model bundle

Produced by ``cognify.export.MindExporter`` from a live cognitive mind.

| File | Purpose |
|------|---------|
| `{name}.gguf` | GGUF v3 archive: mind metadata + MicroNet weights + Q-table + transformer weights (F32, 32-byte aligned). Inspect: `gguf-dump {name}.gguf` |
| `{name}-llamacpp.gguf` | llama.cpp-RUNNABLE gpt2 GGUF of the trained neural language model — load in llama.cpp, Unsloth, llama-cpp-python |
{st_row}
| `tokenizer/tokenizer.json` | HF tokenizer ({tokenizer_kind} model, {vocab_size} entries) |
| `tokenizer/cognify_tokenizer.json` | Native byte-BPE tokenizer file (merge list; what the model itself loads) |
| `train_config.json` | llama.cpp finetune-style hyperparameter config |
| `finetune.sh` | Ready-to-run `llama-finetune` (LoRA) command |
| `quantize.sh` | `llama-quantize` pipeline -> Q4_K_M / Q5_K_M / Q8_0 |
| `training_data.txt` / `val_data.txt` | Corpus harvested from the mind (~90/10 split) |
| `config.json` | Architecture summary |

## Usage notes

- `{name}-llamacpp.gguf` is a standard gpt2-architecture GGUF: llama.cpp (any
  recent build), llama-cpp-python and Unsloth can load it, tokenize with the
  bundled word-level tokenizer and generate. The FFN uses the tanh GELU
  approximation while llama.cpp evaluates exact GELU (a sub-0.003 delta per
  activation); out-of-vocabulary words fall back to `<unk>`.
- `{name}.gguf` is the archive file (custom `cognify` architecture). It is
  spec-compliant and readable by the gguf tooling ecosystem (gguf-py,
  llama-quantize), but llama.cpp has no graph for the `cognify` architecture —
  treat it as a training/initialization/archive artifact (e.g. LoRA seeds via
  `finetune.sh`).
- Quantization: run `bash quantize.sh` after building llama.cpp.
  Q4_K_M is the usual quality/size trade-off; Q8_0 is near-lossless. These
  stock quant types load in any llama.cpp build that supports K-quants (2023+).
- Every GGUF this bundle shipped was re-read and verified after writing (spec
  structure, alignment, payload round-trip, and for `{name}-llamacpp.gguf` the
  full gpt2 loader conformance: hyperparameters, tensor names and shapes,
  tokenizer metadata).
- If a GGUF ever fails to load with "tensor layout does not match this build's
  quantization types", the file contains quant types newer than the installed
  build (e.g. dynamic quants from a publisher fork such as Unsloth, or MXFP4):
  pick another quant, or use the llama.cpp build the model card names.
  Re-quantizing an F32 source with `llama-quantize` always yields universally
  loadable weights. Inspect any file first with
  `python -m cognify.export.diagnostics <file.gguf>`
  (CognifyPy) or `GgufDiagnostics.Inspect(path)` (Cognify).
"""
        (out / "README.md").write_text(readme, encoding="utf-8")
        produced.append("README.md")

        return produced
