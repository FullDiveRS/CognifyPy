"""Byte-level tokenization — the fast mode where the model tokenizes raw
UTF-8 bytes directly, plus the trainable BPE tokenizer and its tokenizer file.

Mirrors the C# ``Cognify.Learning.ByteLevelTokenizer`` exactly: piece ids
0..3 are the specials (the same ids the word-level vocabulary uses),
4..259 the 256 possible bytes (id = byte + 4), 260 and up the learned
merges. Without merges, encoding is a single UTF-8 pass and a byte-to-id
map — no lowercasing, no regex, no dictionary lookups, and no text can
ever be out of vocabulary. The tokenizer file (``cognify_tokenizer.json``)
stores merges in the GPT-2-style byte<->unicode map so any byte value
round-trips through JSON.
"""
from __future__ import annotations

import json
from enum import IntEnum
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3
SPECIAL_COUNT = 4
#: id of byte 0; byte b has id BYTE_BASE + b
BYTE_BASE = SPECIAL_COUNT
#: id of the first learned merge piece
MERGE_BASE = BYTE_BASE + 256


class ModelTokenizer(IntEnum):
    """How a model turns text into token ids (mirrors C# ModelTokenizer)."""

    #: Words: normalized, dictionary lookups per token (the classic mode).
    WORD = 0
    #: Raw UTF-8 bytes (+ optional learned merges): the fast, lossless mode.
    BYTE_LEVEL = 1


def _pack(left: int, right: int) -> int:
    """(left, right) piece ids -> one comparable key (C# Pack parity)."""
    return (left << 32) | right


class ByteMapper:
    """Bijective byte <-> printable-character map (the same mapping GPT-2
    uses): printable ASCII and most Latin-1 bytes map to themselves, the
    rest to U+0100 and up. Lets any byte value live inside a JSON string
    and come back."""

    _table: List[str] = []

    @classmethod
    def _map(cls) -> List[str]:
        if not cls._table:
            table = [""] * 256
            n = 0
            for b in range(256):
                if 33 <= b <= 126 or 161 <= b <= 172 or 174 <= b <= 255:
                    table[b] = chr(b)
            for b in range(256):
                if table[b] == "":
                    table[b] = chr(256 + n)
                    n += 1
            cls._table = table
        return cls._table

    @staticmethod
    def char_for_byte(b: int) -> str:
        """The printable character standing for a byte."""
        return ByteMapper._map()[b]

    @staticmethod
    def byte_for_char(c: str) -> int:
        """The byte a printable character stands for (0 when unmapped)."""
        for b, ch in enumerate(ByteMapper._map()):
            if ch == c:
                return b
        return 0

    @staticmethod
    def bytes_to_text(data: bytes) -> str:
        """Bytes -> mapped printable text."""
        table = ByteMapper._map()
        return "".join(table[b] for b in data)

    @staticmethod
    def text_to_bytes(text: str) -> Optional[bytes]:
        """Mapped printable text -> bytes (None when a character is unmapped)."""
        inverse = {ch: b for b, ch in enumerate(ByteMapper._map())}
        out = bytearray()
        for ch in text:
            if ch not in inverse:
                return None
            out.append(inverse[ch])
        return bytes(out)


class ByteLevelTokenizer:
    """Byte-level tokenizer with optional trained BPE merges.

    Token space (same special ids as the word-level vocabulary):
    0..3 specials, 4..259 the 256 bytes, 260+ learned merges. Train with
    :meth:`train` (byte-level BPE), persist with :meth:`save` /
    :meth:`load`, and plug a trained tokenizer into a transformer via
    ``TransformerConfig(tokenizer=ModelTokenizer.BYTE_LEVEL,
    byte_tokenizer=trained)``.
    """

    def __init__(self) -> None:
        # Piece storage: id -> bytes. 0..3 specials (empty — never decoded
        # as text), 4..259 single bytes, 260+ merges.
        self._pieces: List[bytes] = [b"", b"", b"", b""]
        self._merges: List[Tuple[int, int]] = []
        self._pair_rank: Dict[int, int] = {}
        for b in range(256):
            self._pieces.append(bytes([b]))

    # ------------------------------------------------------------------ shape
    @property
    def piece_count(self) -> int:
        """Specials + single bytes + merges."""
        return len(self._pieces)

    @property
    def merge_count(self) -> int:
        return len(self._merges)

    @property
    def merges(self) -> List[Tuple[int, int]]:
        """The merge pairs in rank order (piece ids)."""
        return list(self._merges)

    @classmethod
    def from_merges(cls, merges: Sequence[Tuple[int, int]]) -> "ByteLevelTokenizer":
        """Builds a tokenizer from merge pairs in piece-id form — e.g.
        restored from a model snapshot."""
        tok = cls()
        for left, right in merges:
            tok._add_merge(left, right)
        return tok

    def _add_merge(self, left: int, right: int) -> None:
        key = _pack(left, right)
        if key in self._pair_rank:
            return  # duplicate merge: keep the first rank
        self._pair_rank[key] = len(self._merges)
        self._merges.append((left, right))
        self._pieces.append(self._pieces[left] + self._pieces[right])

    def piece_bytes(self, piece_id: int) -> bytes:
        """The byte sequence a token id stands for (empty for specials)."""
        if 0 <= piece_id < len(self._pieces):
            return self._pieces[piece_id]
        return b""

    def piece_text(self, piece_id: int) -> str:
        """Printable form: special ids show their token, the rest use the
        byte<->unicode map."""
        if 0 <= piece_id < SPECIAL_COUNT:
            return SPECIAL_TOKENS[piece_id]
        return ByteMapper.bytes_to_text(self.piece_bytes(piece_id))

    # ------------------------------------------------------------------ hot path
    def encode(self, text: Optional[str]) -> List[int]:
        """Text -> token ids. With no merges this is a single UTF-8 pass and
        an array map; with merges, adjacent pairs are collapsed greedily,
        lowest merge rank first (the standard BPE encode)."""
        if not text:
            return []
        ids = [BYTE_BASE + b for b in text.encode("utf-8")]
        if not self._pair_rank:
            return ids
        # Classic BPE loop: repeatedly merge the best-ranked adjacent pair.
        while len(ids) >= 2:
            best_rank: Optional[int] = None
            best_at = -1
            for i in range(len(ids) - 1):
                rank = self._pair_rank.get(_pack(ids[i], ids[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_at = rank, i
            if best_at < 0:
                break
            ids[best_at] = MERGE_BASE + best_rank
            del ids[best_at + 1]
        return ids

    def decode(self, ids: Optional[Iterable[int]]) -> str:
        """Token ids -> text. Specials are skipped; unknown ids decode as
        nothing (invalid byte sequences surface as the usual replacement
        characters, like the C# UTF-8 decode)."""
        if ids is None:
            return ""
        out = bytearray()
        for piece_id in ids:
            if BYTE_BASE <= piece_id < len(self._pieces):
                out += self._pieces[piece_id]
        return out.decode("utf-8", errors="replace")

    # ------------------------------------------------------------------ training
    @staticmethod
    def train(corpus: Sequence[str], merge_count: int = 256) -> "ByteLevelTokenizer":
        """Trains merges with byte-level BPE: repeatedly count every adjacent
        byte-piece pair and merge the most frequent one (ties broken
        deterministically by the packed pair key) until ``merge_count``
        merges exist or no pair repeats. The result stays lossless: any text
        still encodes, unseen sequences fall back to single bytes."""
        tok = ByteLevelTokenizer()
        if not corpus or merge_count <= 0:
            return tok
        # Each document is a sequence of piece ids (proper UTF-8 bytes, so
        # multi-byte characters merge well); pairs are recounted fresh each
        # round — small corpora keep this simple and deterministic.
        sequences = [[BYTE_BASE + b for b in line.encode("utf-8")]
                     for line in corpus if line]
        for _ in range(int(merge_count)):
            counts: Dict[int, int] = {}
            for seq in sequences:
                for i in range(len(seq) - 1):
                    key = _pack(seq[i], seq[i + 1])
                    counts[key] = counts.get(key, 0) + 1
            best_key, best_count = -1, 1
            for key, count in counts.items():
                if count > best_count or (count == best_count
                                          and best_key >= 0 and key < best_key):
                    best_key, best_count = key, count
            if best_key < 0:
                break  # nothing repeats any more
            left = best_key >> 32
            right = best_key & 0xFFFFFFFF
            new_id = MERGE_BASE + len(tok._merges)
            tok._add_merge(left, right)
            for seq in sequences:
                i = 0
                while i < len(seq) - 1:
                    if seq[i] == left and seq[i + 1] == right:
                        seq[i] = new_id
                        del seq[i + 1]
                        # Do not step past the merge: the new piece can pair again.
                    else:
                        i += 1
        return tok

    # ------------------------------------------------------------------ file
    def save(self, path: "str | Path") -> None:
        """Writes the tokenizer file (JSON). Merges are stored as
        byte<->unicode mapped texts so every byte value round-trips."""
        payload = {
            "type": "cognify.byte-bpe",
            "version": 1,
            "specials": list(SPECIAL_TOKENS),
            "merges": [[self.piece_text(left), self.piece_text(right)]
                       for left, right in self._merges],
        }
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                              encoding="utf-8")

    @staticmethod
    def load(path: "str | Path") -> Optional["ByteLevelTokenizer"]:
        """Loads a tokenizer file written by :meth:`save`. Returns None when
        it is not one (or a merge references an unknown piece — guessing ids
        would silently corrupt the vocabulary)."""
        try:
            p = Path(path)
            if not p.exists():
                return None
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict) or data.get("type") != "cognify.byte-bpe":
            return None
        if data.get("specials") != SPECIAL_TOKENS:
            return None
        tok = ByteLevelTokenizer()
        index: Dict[str, int] = {t: i for i, t in enumerate(SPECIAL_TOKENS)}
        for b in range(256):
            index[ByteMapper.char_for_byte(b)] = BYTE_BASE + b
        for pair in data.get("merges") or []:
            if (not isinstance(pair, list) or len(pair) != 2
                    or pair[0] not in index or pair[1] not in index):
                return None
            new_id = MERGE_BASE + len(tok._merges)
            tok._add_merge(index[pair[0]], index[pair[1]])
            index[ByteMapper.bytes_to_text(tok._pieces[new_id])] = new_id
        return tok

    @staticmethod
    def merges_from_texts(merges: Optional[Iterable[Iterable[str]]]
                          ) -> Optional[List[Tuple[int, int]]]:
        """Rebuilds merge pairs from serialized [leftText, rightText] texts in
        the byte<->unicode mapped form (as written by :meth:`save` and model
        snapshots). Returns None when a pair references an unknown piece."""
        if merges is None:
            return None
        piece_ids: Dict[str, int] = {}
        piece_bytes: List[bytes] = []
        for b in range(256):
            piece_ids[ByteMapper.char_for_byte(b)] = BYTE_BASE + b
            piece_bytes.append(bytes([b]))
        result: List[Tuple[int, int]] = []
        for pair in merges:
            texts = list(pair)
            if (len(texts) != 2 or texts[0] not in piece_ids
                    or texts[1] not in piece_ids
                    or piece_ids[texts[0]] < BYTE_BASE
                    or piece_ids[texts[1]] < BYTE_BASE):
                return None
            left, right = piece_ids[texts[0]], piece_ids[texts[1]]
            new_id = MERGE_BASE + len(result)
            joined = piece_bytes[left - BYTE_BASE] + piece_bytes[right - BYTE_BASE]
            result.append((left, right))
            piece_bytes.append(joined)
            piece_ids[ByteMapper.bytes_to_text(joined)] = new_id
        return result
