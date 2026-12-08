"""Hugging Face tokenizer.json exporter (WordPiece), built from the mind's
own corpus — knowledge-base facts, memories, name — plus the companion
``vocab.json`` and ``special_tokens_map.json``.

The result loads with the ``tokenizers`` library:
``tok = tokenizers.Tokenizer.from_file("tokenizer.json")``.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, TYPE_CHECKING

from ..learning.byte_tokenizer import (BYTE_BASE, SPECIAL_COUNT, ByteLevelTokenizer,
                                       ByteMapper)

if TYPE_CHECKING:  # pragma: no cover
    from ..core.mind import Mind

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]", "[MASK]"]


def _tokenize(text: str) -> List[str]:
    """Lowercased alphanumeric word tokens."""
    tokens, current = [], []
    for ch in (text or "").lower():
        if ch.isalnum():
            current.append(ch)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    return tokens


def collect_corpus(mind: "Mind") -> List[str]:
    """The mind's text corpus: name, facts, and memory contents."""
    corpus: List[str] = [mind.name]
    for fact in mind.kb.facts():
        corpus.append(f"{fact.subject} {fact.predicate} {fact.object}")
    for record in mind.memory.all():
        corpus.append(record.content)
    return [line for line in corpus if line and line.strip()]


def build_vocab(corpus: Iterable[str], max_size: int) -> List[str]:
    """Frequency-ranked word list, special tokens first (ids 0..4)."""
    counts: Counter = Counter()
    for line in corpus:
        counts.update(_tokenize(line))
    vocab = list(SPECIAL_TOKENS)
    for word, _count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if len(vocab) >= max_size:
            break
        if word not in vocab:
            vocab.append(word)
    return vocab


def write(directory: str, vocab: List[str], mind_name: str) -> int:
    """Writes tokenizer.json + vocab.json + special_tokens_map.json.

    Returns the vocabulary size.
    """
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)

    added = [{
        "id": i, "content": tok, "single_word": False, "lstrip": False,
        "rstrip": False, "normalized": False, "special": True,
    } for i, tok in enumerate(SPECIAL_TOKENS)]

    tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": {"type": "Lowercase"},
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 100,
            "vocab": {token: i for i, token in enumerate(vocab)},
        },
    }
    (out / "tokenizer.json").write_text(
        json.dumps(tokenizer, ensure_ascii=False, indent=2), encoding="utf-8")

    (out / "vocab.json").write_text(
        json.dumps(tokenizer["model"]["vocab"], ensure_ascii=False, indent=2),
        encoding="utf-8")

    (out / "special_tokens_map.json").write_text(json.dumps({
        "pad_token": "[PAD]", "unk_token": "[UNK]", "bos_token": "[BOS]",
        "eos_token": "[EOS]", "mask_token": "[MASK]",
    }, indent=2), encoding="utf-8")
    return len(vocab)


def load_vocab(path: "str | Path") -> Optional[List[str]]:
    """Loads a vocabulary from an existing tokenizer file so an export can USE
    it instead of rebuilding from the corpus. Accepts a Hugging Face
    ``tokenizer.json`` (``model.vocab``) or a plain ``vocab.json`` token->id
    map. Returns the tokens in id order, or None when the file holds neither.
    """
    try:
        p = Path(path)
        if not p.exists():
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None

    token_map = None
    model = data.get("model")
    if isinstance(model, dict) and _is_token_map(model.get("vocab")):
        token_map = model["vocab"]
    elif _is_token_map(data):
        token_map = data
    if token_map is None:
        return None

    entries = sorted((int(v), k) for k, v in token_map.items())
    if not entries or entries[0][0] != 0:
        return None
    vocab: List[str] = []
    for expected, (piece_id, token) in enumerate(entries):
        if piece_id != expected:
            return None  # ids must be contiguous 0..n
        vocab.append(token)
    return vocab


def _is_token_map(obj: object) -> bool:
    """True when obj is a dict of token -> int id (at least one entry)."""
    if not isinstance(obj, dict) or not obj:
        return False
    return all(isinstance(v, int) and not isinstance(v, bool) for v in obj.values())


def write_byte_level(directory: "str | Path",
                     tokenizer: ByteLevelTokenizer,
                     mind_name: str) -> int:
    """Writes a byte-level tokenizer set: ``tokenizer.json`` (HF BPE with the
    ByteLevel pre-tokenizer, loadable with the HF ``tokenizers`` library),
    ``vocab.json``, ``special_tokens_map.json`` and the native
    ``cognify_tokenizer.json`` the model itself loads its merges back from.
    Returns the number of pieces (specials + bytes + merges)."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)

    # Native tokenizer file — the authoritative one (byte merges, byte ids).
    tokenizer.save(out / "cognify_tokenizer.json")

    # HF-compatible view: token strings in the byte<->unicode map, ids in
    # piece order (0..3 specials, 4..259 bytes, 260+ merges).
    pieces = tokenizer.piece_count
    vocab = {tokenizer.piece_text(i): i for i in range(pieces)}

    added = [{
        "id": i, "content": tok, "single_word": False, "lstrip": False,
        "rstrip": False, "normalized": False, "special": True,
    } for i, tok in enumerate(SPECIAL_TOKENS)]

    tokenizer_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False,
                          "trim_offsets": True, "use_regex": False},
        "post_processor": None,
        "decoder": {"type": "ByteLevel"},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<unk>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": [[tokenizer.piece_text(left), tokenizer.piece_text(right)]
                       for left, right in tokenizer.merges],
        },
    }
    (out / "tokenizer.json").write_text(
        json.dumps(tokenizer_json, ensure_ascii=False, indent=2), encoding="utf-8")

    (out / "vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "special_tokens_map.json").write_text(json.dumps({
        "pad_token": "<pad>", "unk_token": "<unk>",
        "bos_token": "<bos>", "eos_token": "<eos>",
    }, indent=2), encoding="utf-8")
    return pieces
