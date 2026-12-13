"""TransformerLM: a decoder-only transformer language model — the neural
half of the mind's next-token prediction.

The same architecture family as GPT (token + learned positional embeddings,
pre-LayerNorm blocks of multi-head causal self-attention and GELU
feed-forwards, residual stream, weight-tied output head), implemented from
scratch in PURE PYTHON with full backpropagation and Adam — zero
dependencies, mirroring the C# ``Cognify.Learning.TransformerLM``.

Word-level vocabulary (same tokenizer as the n-gram model) and the same
observation buffer: the mind feeds it everything she reads and says, and
training is lazy — automatic once enough new language accumulates, or
explicit via ``Mind.train_deep_model()``.
"""
from __future__ import annotations

import math
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..util import tokenize as _util_tokenize
from .adam import AdamOptimizer
from .byte_tokenizer import (MERGE_BASE, SPECIAL_TOKENS, ByteLevelTokenizer,
                             ByteMapper, ModelTokenizer)
from .deep_net import gelu, gelu_grad
from .next_token import TokenPrediction

_PAD, _UNK, _BOS, _EOS = "<pad>", "<unk>", "<bos>", "<eos>"
_THINK, _THINK_END = "<think>", "</think>"
_PAD_ID, _UNK_ID, _BOS_ID, _EOS_ID = 0, 1, 2, 3
# The two think markers exist as vocabulary ids in WORD mode only (ids 4..5)
# — they carry the llama.cpp reasoning protocol (<think> opens a thought the
# chat template emits after the assistant cue, </think> closes it and the
# answer follows), which observe_dialogue() trains and the exported template
# renders. Byte mode keeps the historical 4-token specials (its pieces are
# raw text); see :meth:`TransformerLM._special_count`.
THINK_TOKEN_ID = 4
THINK_END_TOKEN_ID = 5
_BOS_TOKEN_ID = 2
_EOS_TOKEN_ID = 3

_SENTENCE_SPLIT = re.compile(r"[.!?\;\n\r]+")

AUTO_TRAIN_TOKENS = 800
AUTO_TRAIN_EPOCHS = 3
MAX_BUFFERED_SENTENCES = 1000


@dataclass
class TransformerConfig:
    """Architecture + training knobs.

    The defaults are sized for a PURE-PYTHON CPU budget (the C# mirror
    defaults to dim 32 / 4 heads / 2 layers): still a real causal
    transformer with attention, but small enough that a lazy training pass
    inside a cognitive cycle stays in the seconds range. Pass a bigger
    config when you have the patience — the architecture is identical.
    """

    dim: int = 16
    heads: int = 2
    layers: int = 1
    loop: int = 1
    context_len: int = 12
    ffn_mult: int = 2
    dropout: float = 0.1
    learning_rate: float = 3e-3
    seed: int = 42
    max_vocab: int = 2048
    batch_size: int = 16
    max_windows_per_epoch: int = 512
    grad_clip: float = 1.0
    # How text becomes tokens: WORD (default) normalizes and looks every word
    # up in the dictionary; BYTE_LEVEL tokenizes raw UTF-8 bytes — a straight
    # byte-to-id map, faster to tokenize, and no text is ever out of
    # vocabulary.
    tokenizer: ModelTokenizer = ModelTokenizer.WORD
    # Byte-level tokenizer (optionally with trained merges) used when
    # tokenizer is BYTE_LEVEL; None means plain bytes.
    byte_tokenizer: Optional[ByteLevelTokenizer] = None

    def validate(self) -> None:
        if self.dim <= 0 or self.heads <= 0 or self.layers <= 0 or self.context_len <= 2:
            raise ValueError("transformer dimensions must be positive (context_len > 2)")
        if self.dim % self.heads != 0:
            raise ValueError(f"dim ({self.dim}) must be divisible by heads ({self.heads})")
        if self.loop < 1 or self.loop > 8:
            raise ValueError(f"loop ({self.loop}) must be between 1 and 8 (1 = classic architecture)")


@dataclass
class TransformerTrainingReport:
    """Everything one training pass produced (mirrors the C# record)."""

    epochs: int
    windows: int
    initial_loss: float
    final_loss: float
    parameters: int
    vocabulary: int
    duration: float  # seconds
    # --- training-loop extras (defaults keep positional callers working) ---
    learning_rates: List[float] = field(default_factory=list)
    per_epoch_losses: List[float] = field(default_factory=list)
    stopped_early: bool = False
    # Held-out loss after each epoch, in order — the metric early stopping
    # watches (None when nothing was held out for this run).
    validation_losses: Optional[List[float]] = None
    # The best held-out loss seen during the run (None when nothing was held
    # out). With restore_best on, the returned model's weights are exactly
    # the ones that produced this number.
    best_validation_loss: Optional[float] = None
    # True when the weights were rolled back to the best monitored epoch
    # (restore-best early stopping) instead of ending on the last one.
    restored_best: bool = False


@dataclass
class EvaluationResult:
    """The honest validation report for a word-level model: the plain loss
    (all targets), the known-token loss (targets the model could name), the
    ``<unk>`` target count and the uniform baseline over the same pairs. A
    tiny corpus's held-out lines inevitably contain unseen words — the
    ``<unk>`` targets are clamped at 27.6 nats each, which is how a loss can
    look terrible while being mostly a coverage number, not a learning
    number. Perplexity (``e^loss``) and coverage (``1 - unk share``) are
    derived. Mirrors the C# ``EvaluationResult`` record."""

    loss: float
    known_token_loss: float
    tokens: int
    unk_tokens: int
    uniform_loss: float
    vocabulary: int

    @property
    def perplexity(self) -> float:
        """Per-token perplexity of the headline loss (NaN when empty)."""
        if math.isnan(self.loss) or self.loss > 500:
            return math.nan
        return math.exp(self.loss)

    @property
    def coverage(self) -> float:
        """Share of scored targets the model could actually name (1 = none unseen)."""
        return 1.0 - self.unk_tokens / self.tokens if self.tokens > 0 else math.nan

    def __str__(self) -> str:
        s = f"{self.loss:.3f} nats/token over {self.tokens} pairs"
        if self.unk_tokens > 0:
            s += (f" (unk {self.unk_tokens}/{self.tokens} = {self.coverage:.0%},"
                  f" known-only {self.known_token_loss:.3f})")
        if not math.isnan(self.uniform_loss):
            s += f", uniform {self.uniform_loss:.3f}"
        return s


@dataclass
class TransformerTrainOptions:
    """How one deep-training run should go — the knobs of the training loop:
    how many epochs, the learning rate (with per-epoch decay), when to stop
    early (on held-out loss when a validation split exists, otherwise on the
    training loss), whether to roll the weights back to the best epoch, and
    how training windows are shaped.

    ``model.train(TransformerTrainOptions(epochs=40, decay=0.95, patience=4,
    min_delta=1e-4, progress=lambda e, total, loss: print(e, loss)))``
    """

    epochs: int = 8
    learning_rate: Optional[float] = None   # None keeps the config's rate
    decay: float = 1.0                      # lr *= decay after each epoch
    min_delta: float = 0.0                  # progress = loss improves by this (nats/token)
    patience: int = 0                       # stagnant epochs before early stop (0 = off)
    # Lines scored (never trained on) after every epoch; early stopping
    # watches this held-out loss. Pass the lines you deliberately kept out
    # of training. When None, the run holds out its own tail split (see
    # validation_fraction) — so every run validates by default.
    validation_lines: Optional[List[str]] = None
    # Without explicit validation_lines, the share of the observation
    # buffer's most RECENT items held out of training and used as validation
    # every epoch (0 disables; a split only forms when the buffer holds at
    # least 8 items; capped at half the buffer). The held-out tail is what
    # the model must handle next, which is what validation should measure.
    validation_fraction: float = 0.15
    # Share of training windows forced to the FULL available context length
    # (the rest sample a uniform length as before). Uniform sampling left
    # most windows shorter than the context on a real corpus, which is why a
    # trained model could not bridge a chat cue to its answer — the 10-13
    # token user -> thought -> answer arc was almost never inside a training
    # window. Dialogue arcs need full-length windows to be learned.
    window_length_bias: float = 0.5
    # Roll the weights back to the best monitored epoch before returning
    # (default on) — the caller asked for a MODEL, not a training-loss
    # number. Off keeps the last epoch's weights.
    restore_best: bool = True
    # How many copies of each dialogue-arc boundary window (the
    # assistant -> answer, </think> -> answer and answer -> <eos>
    # transitions, in both the first-message and mid-conversation layouts)
    # join the epoch's window set. These transitions are the whole point of
    # chat training and a uniform window sample ends on one only rarely.
    # Plain corpora have no dialogues, so this adds nothing for them.
    boundary_window_copies: int = 2
    progress: Optional[Callable[[int, int, float], None]] = None  # (epoch, planned, loss)

    def __str__(self) -> str:  # pragma: no cover
        return (f"{self.epochs} epoch(s) on {self.windows} window(s): "
                f"loss {self.initial_loss:.3f} -> {self.final_loss:.3f} "
                f"({self.parameters} parameters, {self.vocabulary} words, "
                f"{self.duration * 1000:.0f} ms)")


class _BlockParams:
    """One transformer block's parameters (mirrors the C# class)."""

    __slots__ = ("ln1g", "ln1b", "wq", "bq", "wk", "bk", "wv", "bv", "wo", "bo",
                 "ln2g", "ln2b", "f1", "bf1", "f2", "bf2")

    def __init__(self, d: int, f: int) -> None:
        self.ln1g = [1.0] * d
        self.ln1b = [0.0] * d
        self.wq = [[0.0] * d for _ in range(d)]
        self.bq = [0.0] * d
        self.wk = [[0.0] * d for _ in range(d)]
        self.bk = [0.0] * d
        self.wv = [[0.0] * d for _ in range(d)]
        self.bv = [0.0] * d
        self.wo = [[0.0] * d for _ in range(d)]
        self.bo = [0.0] * d
        self.ln2g = [1.0] * d
        self.ln2b = [0.0] * d
        self.f1 = [[0.0] * d for _ in range(f)]
        self.bf1 = [0.0] * f
        self.f2 = [[0.0] * f for _ in range(d)]
        self.bf2 = [0.0] * d


class TransformerLM:
    """Decoder-only transformer LM: tiny enough for a cognitive cycle,
    real enough to generalize beyond the n-gram's exact tables."""

    # Public vocabulary ids (mirrors the C# consts): the sequence-opening
    # and turn-boundary specials exist in both tokenizer modes; the think
    # markers exist in word mode only.
    BOS_TOKEN_ID = _BOS_TOKEN_ID
    EOS_TOKEN_ID = _EOS_TOKEN_ID
    THINK_TOKEN_ID = THINK_TOKEN_ID
    THINK_END_TOKEN_ID = THINK_END_TOKEN_ID

    def __init__(self, config: Optional[TransformerConfig] = None) -> None:
        self.cfg = config or TransformerConfig()
        self.cfg.validate()
        self._rng = random.Random(self.cfg.seed)
        self._adam = AdamOptimizer()

        self._vocab: List[str] = [_PAD, _UNK, _BOS, _EOS]
        self._index: Dict[str, int] = {t: i for i, t in enumerate(self._vocab)}
        self._bpe = ByteLevelTokenizer()
        if self.cfg.tokenizer == ModelTokenizer.BYTE_LEVEL:
            self._init_byte_vocab()
        else:
            # Ids 4, 5 (word mode): the think markers the reasoning
            # protocol's dialogue arcs and the exported template need.
            self._vocab.append(_THINK)
            self._vocab.append(_THINK_END)
            self._index[_THINK] = THINK_TOKEN_ID
            self._index[_THINK_END] = THINK_END_TOKEN_ID
        # Rolling training corpus. Items are either plain sentences (encoded
        # at stream-build time like always) or dialogue blocks — pre-encoded
        # token fragments from observe_dialogue that carry the llama.cpp
        # reasoning protocol's think markers, which no text encoding can
        # produce. Each item is a ``(sentence_or_None, fragment_or_None)``
        # tuple.
        self._buffer: List[Tuple[Optional[str], Optional[List[int]]]] = []
        self._tokens_observed = 0
        self._tokens_since_train = 0
        self._epochs_trained = 0
        self._last_loss = 0.0

        d, t, f = self.cfg.dim, self.cfg.context_len, self.cfg.dim * self.cfg.ffn_mult
        self._wte: List[List[float]] = []
        self._wpe = self._gauss_matrix(t, d)
        self._blocks = [_BlockParams(d, f) for _ in range(self.cfg.layers)]
        self._lnfg = [1.0] * d
        self._lnfb = [0.0] * d
        self._init_vocab_embeddings()

    # ------------------------------------------------------------------ init
    def _gauss_matrix(self, rows: int, cols: int, std: float = 0.02) -> List[List[float]]:
        rng = self._rng
        return [[rng.gauss(0.0, std) for _ in range(cols)] for _ in range(rows)]

    def _init_vocab_embeddings(self) -> None:
        # Keep already-learned rows when the vocabulary grows.
        d = self.cfg.dim
        while len(self._wte) < len(self._vocab):
            self._wte.append([self._rng.gauss(0.0, 0.02) for _ in range(d)])

    # ------------------------------------------------------------------ stats
    @property
    def is_trained(self) -> bool:
        return self._epochs_trained > 0

    @property
    def vocabulary_size(self) -> int:
        return len(self._vocab)

    def export_vocab(self) -> List[str]:
        """Vocabulary strings in id order (specials first: <pad>, <unk>, <bos>,
        <eos>) — used by the export pipeline to write tokenizer metadata."""
        return list(self._vocab)

    def export_tensors(self) -> List[Tuple[str, Optional[List[List[float]]], Optional[List[float]]]]:
        """Named weight tensors for the export pipeline (safetensors/GGUF):
        the token/positional embeddings, every block's projections and
        LayerNorm parameters, and the final LayerNorm — mirrors the C#
        ``ExportTensors``. Each entry is ``(name, matrix_or_None,
        vector_or_None)``; matrices are row-major ``[out][in]``."""
        out: List[Tuple[str, Optional[List[List[float]]], Optional[List[float]]]] = [
            ("cognify.transformer.wte", [row[:] for row in self._wte], None),
            ("cognify.transformer.wpe", [row[:] for row in self._wpe], None),
        ]
        for li, b in enumerate(self._blocks):
            p = f"cognify.transformer.l{li}."
            out += [
                (p + "attn.wq", [row[:] for row in b.wq], None),
                (p + "attn.wk", [row[:] for row in b.wk], None),
                (p + "attn.wv", [row[:] for row in b.wv], None),
                (p + "attn.wo", [row[:] for row in b.wo], None),
                (p + "attn.bq", None, list(b.bq)),
                (p + "attn.bk", None, list(b.bk)),
                (p + "attn.bv", None, list(b.bv)),
                (p + "attn.bo", None, list(b.bo)),
                (p + "ln1.g", None, list(b.ln1g)),
                (p + "ln1.b", None, list(b.ln1b)),
                (p + "ln2.g", None, list(b.ln2g)),
                (p + "ln2.b", None, list(b.ln2b)),
                (p + "ffn.w1", [row[:] for row in b.f1], None),
                (p + "ffn.w2", [row[:] for row in b.f2], None),
                (p + "ffn.b1", None, list(b.bf1)),
                (p + "ffn.b2", None, list(b.bf2)),
            ]
        out += [
            ("cognify.transformer.lnf.g", None, list(self._lnfg)),
            ("cognify.transformer.lnf.b", None, list(self._lnfb)),
        ]
        return out

    @property
    def tokens_observed(self) -> int:
        return self._tokens_observed

    @property
    def buffered_sentences(self) -> int:
        return len(self._buffer)

    @property
    def buffered_dialogues(self) -> int:
        """How many structured dialogue turns are waiting in the training
        buffer (alongside the plain sentences)."""
        return sum(1 for _, fragment in self._buffer if fragment is not None)

    @property
    def _special_count(self) -> int:
        """Ids 0..3 are specials in both tokenizer modes; the two think
        markers exist in word mode only (6 specials there, 4 in byte mode)."""
        return 6 if self.cfg.tokenizer == ModelTokenizer.WORD else 4

    @property
    def _has_think_tokens(self) -> bool:
        return self.cfg.tokenizer == ModelTokenizer.WORD

    @property
    def epochs_trained(self) -> int:
        return self._epochs_trained

    @property
    def last_loss(self) -> float:
        return self._last_loss

    @property
    def n_params(self) -> int:
        d, t = self.cfg.dim, self.cfg.context_len
        f = d * self.cfg.ffn_mult
        total = len(self._wte) * d + t * d + 2 * d
        for b in self._blocks:
            total += 4 * d * d + 4 * d          # wq/wk/wv/wo + biases
            total += 2 * d * f + f + d          # f1/f2 + biases
            total += 4 * d                      # two LayerNorms (g + b)
        return total

    @property
    def should_auto_train(self) -> bool:
        return (self._tokens_since_train >= AUTO_TRAIN_TOKENS
                and len(self._buffer) >= 8)

    # ------------------------------------------------------------------ observe
    def observe(self, text: Optional[str]) -> None:
        """Feeds text to the rolling training buffer + grows the vocabulary."""
        if not text or not text.strip():
            return
        for sentence in _SENTENCE_SPLIT.split(text):
            sentence = sentence.strip()
            if not sentence:
                continue
            self._buffer.append((sentence, None))
            if self.cfg.tokenizer == ModelTokenizer.BYTE_LEVEL:
                # Fixed byte vocabulary: count the byte tokens, nothing grows.
                count = len(self._bpe.encode(sentence))
                self._tokens_observed += count
                self._tokens_since_train += count
            else:
                words = self._tokenize(sentence)
                self._tokens_observed += len(words)
                self._tokens_since_train += len(words)
                for w in words:
                    self._ensure_word(w)
        if len(self._buffer) > MAX_BUFFERED_SENTENCES:
            del self._buffer[:len(self._buffer) - MAX_BUFFERED_SENTENCES]

    def observe_dialogue(self, user: str, thought: Optional[str], answer: str,
                         effort: Optional[str] = None) -> None:
        """Observes one structured dialogue turn — the chat shape the exported
        chat template and llama.cpp's reasoning protocol actually produce:
        ``user …`` ``<eos>`` [``effort …`` ``<eos>``] ``assistant thought``
        ``<think>`` thought ``</think>`` answer ``<eos>``. Unlike
        :meth:`observe`, the turn lands in the training buffer as ONE
        contiguous block (the think markers are inserted as tokens — no text
        encoding can produce them in word mode), so sampled windows see the
        full arc and generation learns to close the thought with
        ``</think>`` before speaking the answer. A None ``thought`` trains
        the direct-answer arc the ``enable_thinking=false`` cue needs (cue
        ``assistant``, no think markers). Word mode only — byte-mode pieces
        cannot carry the markers."""
        if not self._has_think_tokens:
            raise NotImplementedError(
                "observe_dialogue requires the word tokenizer "
                "(the think markers are word-mode specials).")
        if not user or not user.strip() or not answer or not answer.strip():
            raise ValueError("user and answer turns must be non-empty.")
        fragment: List[int] = []

        def add(text: str) -> None:
            for w in self._tokenize(text):
                self._ensure_word(w)
            fragment.extend(self._encode_text(text))

        # The role prefix is part of the trained surface: the exported chat
        # template renders "{{ role }}{{ sep }}{{ content }}" —
        # "user hello<eos>…" — so the arc must carry the same prefix, or
        # every deployed prompt starts with a token the model has never
        # seen in position.
        add("user " + user)
        fragment.append(_EOS_ID)
        if effort and effort.strip():
            add("effort " + effort)
            fragment.append(_EOS_ID)
        if not thought or not thought.strip():
            add("assistant")
        else:
            add("assistant thought")
            fragment.append(THINK_TOKEN_ID)
            add(thought)
            fragment.append(THINK_END_TOKEN_ID)
        add(answer)
        self._buffer.append((None, fragment))
        self._tokens_observed += len(fragment)
        self._tokens_since_train += len(fragment)
        if len(self._buffer) > MAX_BUFFERED_SENTENCES:
            del self._buffer[:len(self._buffer) - MAX_BUFFERED_SENTENCES]

    def _ensure_word(self, word: str) -> None:
        """Grows the vocabulary for a newly-seen word: a fresh embedding row
        and an Adam reset (the shapes changed). Beyond the vocab cap
        ``<unk>`` covers it; byte mode keeps its fixed vocabulary."""
        if self.cfg.tokenizer == ModelTokenizer.BYTE_LEVEL:
            return
        if word in self._index:
            return
        if len(self._vocab) >= self.cfg.max_vocab:
            return
        self._index[word] = len(self._vocab)
        self._vocab.append(word)
        self._init_vocab_embeddings()
        self._adam.reset()

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return _util_tokenize(text) if text else []

    def _init_byte_vocab(self) -> None:
        """Byte-level mode: the vocabulary is FIXED — specials, all 256 bytes
        and the trained merges — so observation never grows it and encoding
        never touches a dictionary. Token strings use the byte<->unicode map
        so they stay printable in exports and snapshots. Must run before the
        embedding table is sized."""
        self._bpe = self.cfg.byte_tokenizer or ByteLevelTokenizer()
        vocab = list(SPECIAL_TOKENS)
        for b in range(256):
            vocab.append(ByteMapper.char_for_byte(b))
        for i in range(self._bpe.merge_count):
            vocab.append(self._bpe.piece_text(MERGE_BASE + i))
        self._vocab = vocab
        self._index = {t: i for i, t in enumerate(vocab)}

    def _encode_word(self, word: str) -> int:
        return self._index.get(word, _UNK_ID)

    def _encode_text(self, text: str) -> List[int]:
        """Text -> token ids for the configured tokenizer: word mode walks the
        normalized words through the dictionary; byte mode maps UTF-8 bytes
        (collapsing trained merges) straight to ids."""
        if self.cfg.tokenizer == ModelTokenizer.BYTE_LEVEL:
            return self._bpe.encode(text)
        return [self._encode_word(w) for w in self._tokenize(text or "")]

    def _token_text(self, piece_id: int) -> str:
        """Printable text of a token id in either mode (byte pieces in the
        byte<->unicode map form, e.g. a leading space shows as \u0120)."""
        if self.cfg.tokenizer == ModelTokenizer.BYTE_LEVEL:
            return self._bpe.piece_text(piece_id)
        return self._vocab[piece_id]

    def _encode_context(self, context: str) -> List[int]:
        ids = self._encode_text(context or "")
        if not ids:
            ids = [_BOS_ID]
        return ids[-self.cfg.context_len:]

    def _pad(self, tokens: List[int]) -> List[int]:
        """Aligns the context LEFT (content at positions 0..n-1) and fills the
        tail with <pad> — the exact layout the training windows carry (short
        slices of the stream zero-padded to context_len). Left-aligned content
        matches how llama.cpp feeds prompts; the tail is hidden by causal
        attention, so only the positions a real prompt occupies are ever read.
        (Keeps its historical name; it no longer pads with <bos>.)"""
        t = self.cfg.context_len
        if len(tokens) >= t:
            return tokens[-t:]
        return list(tokens) + [_PAD_ID] * (t - len(tokens))

    # ------------------------------------------------------------------ training
    def auto_train(self) -> Optional[TransformerTrainingReport]:
        """Runs a lazy automatic pass when enough language accumulated."""
        if not self.should_auto_train:
            return None
        return self.train(AUTO_TRAIN_EPOCHS)

    def train(self, epochs: "int | TransformerTrainOptions | None" = None) -> TransformerTrainingReport:
        """Trains on everything in the observation buffer; returns the report.

        Pass an :class:`TransformerTrainOptions` for full loop control — a
        per-run learning rate with per-epoch decay, early stopping on the
        HELD-OUT loss when a validation split exists (else the training
        loss), restore-best weight rollback, and a progress callback fired
        after every epoch."""
        start = time.time()
        opts = (epochs if isinstance(epochs, TransformerTrainOptions)
                else TransformerTrainOptions(epochs=max(1, epochs) if epochs is not None else 8))

        # Build the token stream: buffer items separated by <eos>. No
        # <bos> — the exported GGUF sets add_bos_token=false, so llama.cpp
        # prompts begin at position 0 with the user turn, and the learned
        # positional embeddings must match that layout exactly. Plain
        # sentences are encoded here; dialogue blocks from observe_dialogue
        # append their pre-encoded fragment (which already carries the
        # user/effort/think/answer arc's own <eos> boundaries) so the arc
        # stays contiguous.
        #
        # VALIDATION SPLIT: explicit validation_lines, or — when none are
        # given — the tail of the buffer (validation_fraction, minimum 8
        # items) is held OUT of the training stream and scored every epoch.
        # Early stopping then watches the HELD-OUT loss instead of the
        # training loss: training loss keeps falling while the model
        # memorizes its windows. With restore_best the weights roll back to
        # the best monitored epoch before returning.
        val_seqs: Optional[List[List[int]]] = None
        stream: List[int] = []
        if opts.validation_lines:                       # explicit held-out lines
            train_items = list(self._buffer)
            val_seqs = []
            for line in opts.validation_lines:
                seq = self._frame_sequence(line)
                if len(seq) > 1:
                    val_seqs.append(seq)
        elif opts.validation_fraction > 0 and len(self._buffer) >= 8:
            items = list(self._buffer)
            hold_out = max(1, round(len(items) * min(0.5, opts.validation_fraction)))
            train_items = items[:-hold_out]
            framed: List[List[int]] = []
            for sentence, fragment in items[-hold_out:]:
                seq = (list(fragment) + [_EOS_ID]) if fragment is not None \
                    else self._frame_sequence(sentence or "")
                if len(seq) > 1:
                    framed.append(seq)
            val_seqs = framed or None
        else:
            train_items = list(self._buffer)

        # Boundary windows (both layouts below): the structural transitions
        # of dialogue arcs — the direct-answer cue (assistant -> answer),
        # the think-close marker (</think> -> answer) and the answer's last
        # token (-> <eos>) — are the whole point of chat training, yet a
        # uniform window sample ends on one only rarely, so the exported
        # model could open a thought but never reliably reach the answer.
        boundary_x: List[List[int]] = []
        boundary_y: List[List[int]] = []
        boundary_k: List[int] = []
        for item in train_items:
            item_start = len(stream)
            self._append_item(item, stream)
            _, fragment = item
            if fragment is None:
                continue
            for rel in self._compute_arc_boundaries(fragment):
                # A think-close boundary whose window cannot hold the user
                # turn (arc longer than the context) teaches the answer
                # MARGINALLY — an unconditioned average over every prompt —
                # and those windows outnumber the discriminating short ones,
                # drowning the answer bridge in noise. Skip them: the
                # answer-last boundary needs no user context, and the
                # think-close transition transfers from the short arcs.
                if fragment[rel] == THINK_END_TOKEN_ID and rel >= self.cfg.context_len:
                    continue
                # Deployment-exact window: THE ARC ALONE, truncated to the
                # last context_len tokens ending at the boundary — the
                # layout llama.cpp renders for a conversation's FIRST
                # message (add_bos_token=false, no history before the user
                # turn).
                s = max(0, rel - self.cfg.context_len + 1)
                k = rel - s + 1
                x = [_PAD_ID] * self.cfg.context_len
                for j in range(k):
                    x[j] = fragment[s + j]
                y = [_PAD_ID] * self.cfg.context_len
                for j in range(k - 1):
                    y[j] = x[j + 1]
                y[k - 1] = fragment[rel + 1] if rel + 1 < len(fragment) else _EOS_ID
                for _copy in range(max(1, opts.boundary_window_copies)):
                    boundary_x.append(x)
                    boundary_y.append(y)
                    boundary_k.append(k)
                # Mid-conversation window: the same boundary with the
                # stream's own history before it — the layout llama.cpp
                # renders once earlier turns exist.
                b = item_start + rel
                if b + 1 < len(stream):
                    hs = max(0, b - self.cfg.context_len + 1)
                    hk = b - hs + 1
                    hx = [_PAD_ID] * self.cfg.context_len
                    for j in range(hk):
                        hx[j] = stream[hs + j]
                    hy = [_PAD_ID] * self.cfg.context_len
                    for j in range(hk - 1):
                        hy[j] = hx[j + 1]
                    hy[hk - 1] = stream[b + 1]
                    for _copy in range(max(1, opts.boundary_window_copies)):
                        boundary_x.append(hx)
                        boundary_y.append(hy)
                        boundary_k.append(hk)
        self._tokens_since_train = 0

        if len(stream) < 3:
            # Not enough language yet — do not perturb the weights on 2 tokens.
            return TransformerTrainingReport(
                0, 0, self._last_loss, self._last_loss,
                self.n_params, len(self._vocab), time.time() - start)

        # The window set is SAMPLED ONCE — contiguous LEFT-ALIGNED slices
        # stream[i:i+k) at positions 0..k-1 (k <= context_len), targets
        # shifted left with the true next stream token at position k-1,
        # positions >= k masked out of the loss. Every window length occurs
        # at every stream position, exactly the layouts llama.cpp's
        # left-aligned prompts produce. A fixed set keeps the per-epoch
        # losses comparable (each epoch sees the same windows in a fresh
        # order). window_length_bias forces that share of windows to the
        # FULL available length (k = min(context_len, remaining)): uniform k
        # left most windows shorter than the context, so the user ->
        # thought -> answer arc of a dialogue (10-13 tokens) was almost
        # never trained and the exported model could not bridge cue to
        # answer.
        rng = random.Random(self.cfg.seed + self._epochs_trained * 7919)
        s_len = len(stream)
        epoch_window_count = min(self.cfg.max_windows_per_epoch, s_len - 1)
        t = self.cfg.context_len
        xs: List[List[int]] = []
        ys: List[List[int]] = []
        ks: List[int] = []
        for _ in range(epoch_window_count):
            i = rng.randrange(s_len - 1)
            max_k = min(t, s_len - i - 1)
            k = max_k if rng.random() < opts.window_length_bias \
                else 1 + rng.randrange(max_k)
            x = stream[i:i + k] + [_PAD_ID] * (t - k)
            y = x[1:k] + [stream[i + k]] + [_PAD_ID] * (t - k)
            xs.append(x)
            ys.append(y)
            ks.append(k)
        xs.extend(boundary_x)
        ys.extend(boundary_y)
        ks.extend(boundary_k)
        epoch_window_count = len(xs)
        order = list(range(epoch_window_count))
        initial_loss = math.nan
        final_loss = math.nan

        # The training loop: each epoch shuffles the windows, runs Adam
        # batches at the run's learning rate, reports the epoch loss to the
        # progress callback, then decays the rate. patience + min_delta stop
        # the run early when the MONITORED loss stops improving — the
        # held-out loss when a validation split exists, else the training
        # loss.
        lr = opts.learning_rate if opts.learning_rate is not None else self.cfg.learning_rate
        learning_rates: List[float] = []
        per_epoch: List[float] = []
        val_epoch: List[float] = []
        best = math.inf
        best_val = math.nan
        best_weights: Optional[Dict[str, Any]] = None
        stagnant = 0
        ran = 0
        stopped_early = False
        planned = max(1, opts.epochs)

        for _ in range(planned):
            rng.shuffle(order)
            loss_sum, loss_n = 0.0, 0
            for start_i in range(0, epoch_window_count, self.cfg.batch_size):
                idx = order[start_i:start_i + self.cfg.batch_size]
                loss = self._train_batch([xs[i] for i in idx], [ys[i] for i in idx],
                                         [ks[i] for i in idx], lr)
                if math.isnan(initial_loss):
                    initial_loss = loss
                loss_sum += loss * len(idx)
                loss_n += len(idx)
            final_loss = loss_sum / max(1, loss_n)
            self._last_loss = final_loss
            per_epoch.append(final_loss)
            learning_rates.append(lr)
            ran += 1

            # Held-out loss after this epoch's updates — the metric early
            # stopping watches (training loss only when nothing is held out).
            monitored = final_loss
            if val_seqs is not None:
                val_sum, val_n = 0.0, 0
                for seq in val_seqs:
                    seq_sum, _, seq_count, _ = self._score_sequence(seq)
                    val_sum += seq_sum
                    val_n += seq_count
                val_loss = val_sum / val_n if val_n > 0 else math.nan
                val_epoch.append(val_loss)
                if not math.isnan(val_loss):
                    monitored = val_loss
            if opts.progress is not None:
                opts.progress(ran, planned, final_loss)

            if monitored < best - opts.min_delta:
                best = monitored
                best_val = val_epoch[-1] if (val_seqs is not None and val_epoch) else math.nan
                if opts.restore_best:
                    best_weights = self._take_snapshot()
                stagnant = 0
            elif opts.patience > 0:
                stagnant += 1
                if stagnant >= opts.patience and ran < planned:
                    stopped_early = True
                    break
            lr *= opts.decay

        # Roll the weights back to the best monitored epoch (default on):
        # the caller trains for a MODEL, not a training-loss number. The
        # snapshot also restores the last_loss it was taken with.
        restored_best = False
        if opts.restore_best and best_weights is not None and ran > 0:
            self._restore_snapshot(best_weights)
            restored_best = True

        self._epochs_trained += ran
        return TransformerTrainingReport(
            ran, epoch_window_count if ran > 0 else 0,
            initial_loss if not math.isnan(initial_loss) else final_loss,
            final_loss, self.n_params, len(self._vocab), time.time() - start,
            learning_rates, per_epoch, stopped_early,
            val_epoch if val_epoch else None,
            best_val if (val_seqs is not None and not math.isnan(best_val)) else None,
            restored_best)

    # ------------------------------------------------------------------
    # Stream building + dialogue-arc boundaries + held-out framing
    # ------------------------------------------------------------------
    def _append_item(self, item: Tuple[Optional[str], Optional[List[int]]],
                     stream: List[int]) -> None:
        """Appends one buffer item to the training stream, closing it with
        <eos> (dialogue fragments keep their internal turn boundaries; the
        <eos> here closes the answer exactly like the exported chat format
        does)."""
        sentence, fragment = item
        if fragment is not None:
            stream.extend(fragment)
        else:
            stream.extend(self._encode_text(sentence or ""))
        stream.append(_EOS_ID)

    def _compute_arc_boundaries(self, fragment: List[int]) -> List[int]:
        """Structural positions inside a dialogue fragment whose NEXT token
        is a transition the model must learn exactly: the bare assistant cue
        of a direct-answer arc (-> the answer's first word), the think-close
        marker (-> the answer's first word), and the fragment's last token
        (-> the closing <eos>). Random window sampling rarely ends on one of
        these; train() guarantees each one a full-length window every
        epoch."""
        result: List[int] = []
        assistant_id = self._index.get("assistant", -1)
        thought_id = self._index.get("thought", -1)
        for j in range(len(fragment) - 1):
            if (fragment[j] == THINK_END_TOKEN_ID
                    or fragment[j] == THINK_TOKEN_ID
                    # The close DECISION: the thought's last token must
                    # PREDICT </think>. Without this boundary the emission of
                    # the close marker is trained only through randomly
                    # sampled windows (~a 10% shot per epoch), while every
                    # phrase->phrase transition is trained in full-arc windows
                    # — so a trained model chains pool phrases forever and
                    # never closes the thought. The close decision is
                    # context-free by design (the thought pool is fixed), so
                    # these windows are added at every arc length.
                    or fragment[j + 1] == THINK_END_TOKEN_ID
                    or (assistant_id >= 0 and fragment[j] == assistant_id
                        and fragment[j + 1] != thought_id)):
                result.append(j)
        result.append(len(fragment) - 1)
        return sorted(set(result))

    def _frame_sequence(self, text: str) -> List[int]:
        """Sentence/text -> token sequence + closing <eos> for held-out
        scoring — the framing a line has inside the training stream and an
        observed line has inside a llama.cpp prompt (add_bos_token=false:
        no <bos>)."""
        return self._encode_text(text or "") + [_EOS_ID]

    def _train_batch(self, xs: List[List[int]], ys: List[List[int]],
                     ks: List[int], lr: float) -> float:
        """One Adam batch of sampled windows; the loss and gradients cover the
        UNMASKED positions only (a window of content length k trains positions
        0..k-1 — the <pad> tail holds no meaningful targets)."""
        grads = self._new_grads()
        loss_sum = 0.0
        for x, y, k in zip(xs, ys, ks):
            cache = self._forward(x, training=True)
            probs = cache["probs"]
            v = len(self._vocab)
            t = self.cfg.context_len
            d_logits = [[0.0] * v for _ in range(t)]
            window_loss = 0.0
            for p in range(t):
                if p >= k:
                    continue        # masked: zero gradient rows stay in place
                row = d_logits[p]
                prow = probs[p]
                target = y[p]
                loss_row = 0.0
                for i in range(v):
                    row[i] = prow[i]
                    if i == target:
                        loss_row -= math.log(max(prow[i], 1e-12))
                        row[i] -= 1.0
                for i in range(v):
                    row[i] /= k    # mean over trained positions
                window_loss += loss_row
            self._backward(cache, y, d_logits, grads)
            # This window's per-position mean, accumulated AFTER the window
            # completes. (The old code divided the RUNNING batch total here,
            # folding every earlier window's loss into the reported number —
            # the "loss" the report and the early stopping watched was not
            # the mean cross-entropy at all.)
            loss_sum += window_loss / k
        batch = len(xs)
        self._apply_grads(grads, batch, lr)
        return loss_sum / batch

    # ------------------------------------------------------------------
    # Weight snapshots — restore-best for validation early stopping
    # ------------------------------------------------------------------
    def _take_snapshot(self) -> Dict[str, Any]:
        """Deep-copies every trainable tensor (the restore-best checkpoint)."""
        return {
            "wte": [row[:] for row in self._wte],
            "wpe": [row[:] for row in self._wpe],
            "blocks": [{
                "ln1g": list(b.ln1g), "ln1b": list(b.ln1b),
                "wq": [row[:] for row in b.wq], "bq": list(b.bq),
                "wk": [row[:] for row in b.wk], "bk": list(b.bk),
                "wv": [row[:] for row in b.wv], "bv": list(b.bv),
                "wo": [row[:] for row in b.wo], "bo": list(b.bo),
                "ln2g": list(b.ln2g), "ln2b": list(b.ln2b),
                "f1": [row[:] for row in b.f1], "bf1": list(b.bf1),
                "f2": [row[:] for row in b.f2], "bf2": list(b.bf2),
            } for b in self._blocks],
            "lnfg": list(self._lnfg), "lnfb": list(self._lnfb),
            "last_loss": self._last_loss,
        }

    def _restore_snapshot(self, snap: Dict[str, Any]) -> None:
        """Copies a snapshot's tensors back into the live model — the
        snapshot also restores the last_loss it was taken with."""
        self._copy_matrix(snap["wte"], self._wte)
        self._copy_matrix(snap["wpe"], self._wpe)
        for src, dst in zip(snap["blocks"], self._blocks):
            dst.ln1g[:] = src["ln1g"]
            dst.ln1b[:] = src["ln1b"]
            self._copy_matrix(src["wq"], dst.wq)
            dst.bq[:] = src["bq"]
            self._copy_matrix(src["wk"], dst.wk)
            dst.bk[:] = src["bk"]
            self._copy_matrix(src["wv"], dst.wv)
            dst.bv[:] = src["bv"]
            self._copy_matrix(src["wo"], dst.wo)
            dst.bo[:] = src["bo"]
            dst.ln2g[:] = src["ln2g"]
            dst.ln2b[:] = src["ln2b"]
            self._copy_matrix(src["f1"], dst.f1)
            dst.bf1[:] = src["bf1"]
            self._copy_matrix(src["f2"], dst.f2)
            dst.bf2[:] = src["bf2"]
        self._lnfg[:] = snap["lnfg"]
        self._lnfb[:] = snap["lnfb"]
        self._last_loss = snap["last_loss"]

    @staticmethod
    def _copy_matrix(src: List[List[float]], dst: List[List[float]]) -> None:
        for r in range(min(len(src), len(dst))):
            dst[r][:] = src[r][:len(dst[r])]

    # ------------------------------------------------------------------ forward
    def _layer_norm(self, x: List[List[float]], g: List[float], b: List[float]):
        t, d = len(x), len(x[0])
        out, hat, means, inv_stds = [], [], [], []
        for row in x:
            m = sum(row) / d
            var = sum((v - m) ** 2 for v in row) / d
            inv = 1.0 / math.sqrt(var + 1e-5)
            hrow = [(v - m) * inv for v in row]
            hat.append(hrow)
            out.append([hrow[c] * g[c] + b[c] for c in range(d)])
            means.append(m)
            inv_stds.append(inv)
        return out, hat, means, inv_stds

    @staticmethod
    def _matmul_add(a: List[List[float]], w: List[List[float]], bias: List[float]) -> List[List[float]]:
        out_dim, in_dim = len(w), len(a[0])
        out = []
        for row in a:
            orow = list(bias)
            for r in range(out_dim):
                wr = w[r]
                s = orow[r]
                for c in range(in_dim):
                    s += row[c] * wr[c]
                orow[r] = s
            out.append(orow)
        return out

    @staticmethod
    def _softmax(x: List[float]) -> List[float]:
        m = max(x) if x else 0.0
        exps = [math.exp(v - m) for v in x]
        total = sum(exps) or 1.0
        return [e / total for e in exps]

    def _forward(self, tokens: List[int], training: bool) -> Dict[str, Any]:
        d, t, h = self.cfg.dim, self.cfg.context_len, self.cfg.heads
        dh = d // h
        v_size = len(self._vocab)

        x0 = [[self._wte[tokens[p]][c] + self._wpe[p][c] for c in range(d)] for p in range(t)]
        layers: List[Dict[str, Any]] = []
        a = x0
        # Loop Transformer: the block stack runs cfg.loop times per pass —
        # one cached activation set per APPLICATION (the backward pass needs
        # every application), while the weights stay the shared stack's.
        for _loop in range(self.cfg.loop):
            for block in self._blocks:
                lc: Dict[str, Any] = {"xin": a}
                a = self._forward_block(block, lc, training)
                layers.append(lc)

        lnf_out, lnf_hat, lnf_mean, lnf_inv = self._layer_norm(a, self._lnfg, self._lnfb)
        logits = [[sum(lnf_out[p][c] * self._wte[i][c] for c in range(d))
                   for i in range(v_size)] for p in range(t)]
        probs = [self._softmax(row) for row in logits]
        return {"tokens": tokens, "x0": x0, "layers": layers,
                "lnf_out": lnf_out, "lnf_hat": lnf_hat, "lnf_inv": lnf_inv,
                "logits": logits, "probs": probs}

    def _forward_block(self, b: _BlockParams, lc: Dict[str, Any], training: bool) -> List[List[float]]:
        d, t, h = self.cfg.dim, self.cfg.context_len, self.cfg.heads
        dh = d // h
        f = d * self.cfg.ffn_mult
        scale = 1.0 / math.sqrt(dh)

        ln1_out, ln1_hat, ln1_mean, ln1_inv = self._layer_norm(lc["xin"], b.ln1g, b.ln1b)
        lc["ln1_out"], lc["ln1_hat"], lc["ln1_inv"] = ln1_out, ln1_hat, ln1_inv
        q = self._matmul_add(ln1_out, b.wq, b.bq)
        k = self._matmul_add(ln1_out, b.wk, b.bk)
        vv = self._matmul_add(ln1_out, b.wv, b.bv)
        lc["q"], lc["k"], lc["v"] = q, k, vv

        attn_raw, attn_used, attn_mask = [], [], None
        if training and self.cfg.dropout > 0:
            attn_mask = []
        for head in range(h):
            raw_rows, used_rows, mask_rows = [], [], []
            for i in range(t):
                scores = [(-1e9 if j > i else scale * sum(
                    q[i][head * dh + c] * k[j][head * dh + c] for c in range(dh)))
                    for j in range(t)]
                prow = self._softmax(scores)
                raw_rows.append(prow)
                if attn_mask is not None:
                    keep = 1.0 - self.cfg.dropout
                    mrow = [0.0 if self._rng.random() < self.cfg.dropout else 1.0 / keep
                            for _ in range(t)]
                    mask_rows.append(mrow)
                    used_rows.append([prow[j] * mrow[j] for j in range(t)])
                else:
                    used_rows.append(prow)
            attn_raw.append(raw_rows)
            attn_used.append(used_rows)
            if attn_mask is not None:
                attn_mask.append(mask_rows)
        lc["attn"], lc["attn_raw"], lc["attn_mask"] = attn_used, attn_raw, attn_mask

        concat = []
        for i in range(t):
            row = [0.0] * d
            for head in range(h):
                for c in range(dh):
                    row[head * dh + c] = sum(
                        attn_used[head][i][j] * vv[j][head * dh + c] for j in range(t))
            concat.append(row)
        lc["concat"] = concat

        proj = self._matmul_add(concat, b.wo, b.bo)
        lc["proj"] = proj
        x2 = [[lc["xin"][i][c] + proj[i][c] for c in range(d)] for i in range(t)]
        lc["x2"] = x2

        ln2_out, ln2_hat, ln2_mean, ln2_inv = self._layer_norm(x2, b.ln2g, b.ln2b)
        lc["ln2_out"], lc["ln2_hat"], lc["ln2_inv"] = ln2_out, ln2_hat, ln2_inv
        f_pre = self._matmul_add(ln2_out, b.f1, b.bf1)
        lc["f_pre"] = f_pre
        f_gel, f_mask = [], None
        if training and self.cfg.dropout > 0:
            f_mask = []
            keep = 1.0 - self.cfg.dropout
            for i in range(t):
                mrow = [0.0 if self._rng.random() < self.cfg.dropout else 1.0 / keep
                        for _ in range(f)]
                f_mask.append(mrow)
                f_gel.append([gelu(f_pre[i][c]) * mrow[c] for c in range(f)])
        else:
            for i in range(t):
                f_gel.append([gelu(f_pre[i][c]) for c in range(f)])
        lc["f_gel"], lc["f_mask"] = f_gel, f_mask
        f_out = self._matmul_add(f_gel, b.f2, b.bf2)
        lc["f_out"] = f_out
        return [[x2[i][c] + f_out[i][c] for c in range(d)] for i in range(t)]

    # ------------------------------------------------------------------ backward
    def _new_grads(self) -> Dict[str, Any]:
        d, t = self.cfg.dim, self.cfg.context_len
        f = d * self.cfg.ffn_mult
        blocks = []
        for _ in self._blocks:
            blocks.append({
                "ln1g": [0.0] * d, "ln1b": [0.0] * d,
                "wq": [[0.0] * d for _ in range(d)], "bq": [0.0] * d,
                "wk": [[0.0] * d for _ in range(d)], "bk": [0.0] * d,
                "wv": [[0.0] * d for _ in range(d)], "bv": [0.0] * d,
                "wo": [[0.0] * d for _ in range(d)], "bo": [0.0] * d,
                "ln2g": [0.0] * d, "ln2b": [0.0] * d,
                "f1": [[0.0] * d for _ in range(f)], "bf1": [0.0] * f,
                "f2": [[0.0] * f for _ in range(d)], "bf2": [0.0] * d,
            })
        return {"wte": [[0.0] * d for _ in range(len(self._vocab))],
                "wpe": [[0.0] * d for _ in range(t)],
                "lnfg": [0.0] * d, "lnfb": [0.0] * d,
                "blocks": blocks}

    def _backward(self, cache: Dict[str, Any], targets: List[int],
                  d_logits: List[List[float]], g: Dict[str, Any]) -> None:
        d, t, h = self.cfg.dim, self.cfg.context_len, self.cfg.heads
        dh = d // h
        f = d * self.cfg.ffn_mult
        lnf_out, lnf_hat, lnf_inv = cache["lnf_out"], cache["lnf_hat"], cache["lnf_inv"]

        # Weight-tied head.
        d_lnf = [[0.0] * d for _ in range(t)]
        for p in range(t):
            drow = d_logits[p]
            for i in range(len(self._vocab)):
                dv = drow[i]
                if dv == 0.0:
                    continue
                emb = self._wte[i]
                drow_p = d_lnf[p]
                gwte = g["wte"][i]
                for c in range(d):
                    drow_p[c] += dv * emb[c]
                    gwte[c] += dv * lnf_out[p][c]

        d_up = self._layer_norm_backward(d_lnf, lnf_hat, self._lnfg, lnf_inv,
                                         g["lnfg"], g["lnfb"])

        # One backward pass per APPLICATION (top-down): application li used
        # block (li % block count), and every application's gradients
        # accumulate into that block's shared slot — weight-tied depth.
        block_count = len(self._blocks)
        for li in range(len(cache["layers"]) - 1, -1, -1):
            d_up = self._backward_block(self._blocks[li % block_count],
                                        cache["layers"][li],
                                        d_up, g["blocks"][li % block_count], g)

        for p in range(t):
            tok = cache["tokens"][p]
            gwte = g["wte"][tok]
            gwpe = g["wpe"][p]
            for c in range(d):
                gwte[c] += d_up[p][c]
                gwpe[c] += d_up[p][c]

    def _backward_block(self, b: _BlockParams, lc: Dict[str, Any],
                        d_out: List[List[float]], gb: Dict[str, Any],
                        g: Dict[str, Any]) -> List[List[float]]:
        d, t, h = self.cfg.dim, self.cfg.context_len, self.cfg.heads
        dh = d // h
        f = d * self.cfg.ffn_mult

        # Residual 2.
        d_x2 = [list(row) for row in d_out]
        d_f_out = [list(row) for row in d_out]

        # F2 backward.
        f_gel, f_out = lc["f_gel"], lc["f_out"]
        d_f_gel = [[sum(d_f_out[i][c] * b.f2[c][r] for c in range(d)) for r in range(f)]
                   for i in range(t)]
        for i in range(t):
            for c in range(d):
                gb["bf2"][c] += d_f_out[i][c]
        for i in range(t):
            dfp = d_f_gel[i]
            for r in range(f):
                for c in range(d):
                    gb["f2"][c][r] += d_f_out[i][c] * f_gel[i][r]

        # Dropout + GELU derivative.
        f_mask = lc["f_mask"]
        for i in range(t):
            for r in range(f):
                if f_mask is not None:
                    d_f_gel[i][r] *= f_mask[i][r]
                d_f_gel[i][r] *= gelu_grad(lc["f_pre"][i][r])

        # F1 backward.
        d_ln2 = [[sum(d_f_gel[i][r] * b.f1[r][c] for r in range(f)) for c in range(d)]
                 for i in range(t)]
        for i in range(t):
            for r in range(f):
                gb["bf1"][r] += d_f_gel[i][r]
        for i in range(t):
            for r in range(f):
                for c in range(d):
                    gb["f1"][r][c] += d_f_gel[i][r] * lc["ln2_out"][i][c]

        d_x2_from_ln = self._layer_norm_backward(d_ln2, lc["ln2_hat"], b.ln2g,
                                                 lc["ln2_inv"], gb["ln2g"], gb["ln2b"])
        for i in range(t):
            for c in range(d):
                d_x2[i][c] += d_x2_from_ln[i][c]

        # Residual 1: the same gradient feeds Wo and the block input.
        d_proj = d_x2

        d_concat = [[sum(d_proj[i][r] * b.wo[r][c] for r in range(d)) for c in range(d)]
                    for i in range(t)]
        for i in range(t):
            for c in range(d):
                gb["bo"][c] += d_proj[i][c]
        for i in range(t):
            for r in range(d):
                for c in range(d):
                    gb["wo"][r][c] += d_proj[i][r] * lc["concat"][i][c]

        # Attention backward per head.
        d_q = [[0.0] * d for _ in range(t)]
        d_k = [[0.0] * d for _ in range(t)]
        d_v = [[0.0] * d for _ in range(t)]
        attn_used, attn_raw = lc["attn"], lc["attn_raw"]
        attn_mask = lc["attn_mask"]
        q, k, v = lc["q"], lc["k"], lc["v"]
        for head in range(h):
            probs_used, probs_raw = attn_used[head], attn_raw[head]
            mask = attn_mask[head] if attn_mask is not None else None
            d_ah = [[sum(d_concat[i][head * dh + c] * v[j][head * dh + c]
                         for c in range(dh)) for j in range(t)] for i in range(t)]
            d_vh = [[sum(probs_used[i][j] * d_concat[i][head * dh + c]
                         for i in range(t)) for c in range(dh)] for j in range(t)]
            if mask is not None:
                for i in range(t):
                    for j in range(t):
                        d_ah[i][j] *= mask[i][j]
            for i in range(t):
                dot = sum(d_ah[i][j] * probs_raw[i][j] for j in range(t))
                for j in range(t):
                    d_ah[i][j] = probs_raw[i][j] * (d_ah[i][j] - dot)
            for i in range(t):
                for j in range(t):
                    s = d_ah[i][j] / math.sqrt(dh)
                    if s == 0.0:
                        continue
                    for c in range(dh):
                        d_q[i][head * dh + c] += s * k[j][head * dh + c]
                        d_k[j][head * dh + c] += s * q[i][head * dh + c]
            for j in range(t):
                for c in range(dh):
                    d_v[j][head * dh + c] += d_vh[j][c]

        # QKV + Wo projections backward.
        ln1_out = lc["ln1_out"]
        d_ln1 = [[0.0] * d for _ in range(t)]
        for i in range(t):
            for r in range(d):
                dq, dk, dv = d_q[i][r], d_k[i][r], d_v[i][r]
                if dq == 0.0 and dk == 0.0 and dv == 0.0:
                    continue
                for c in range(d):
                    s = 0.0
                    if dq != 0.0:
                        s += dq * b.wq[r][c]
                        gb["wq"][r][c] += dq * ln1_out[i][c]
                    if dk != 0.0:
                        s += dk * b.wk[r][c]
                        gb["wk"][r][c] += dk * ln1_out[i][c]
                    if dv != 0.0:
                        s += dv * b.wv[r][c]
                        gb["wv"][r][c] += dv * ln1_out[i][c]
                    d_ln1[i][c] += s
        for i in range(t):
            for c in range(d):
                gb["bq"][c] += d_q[i][c]
                gb["bk"][c] += d_k[i][c]
                gb["bv"][c] += d_v[i][c]

        d_xin = self._layer_norm_backward(d_ln1, lc["ln1_hat"], b.ln1g,
                                          lc["ln1_inv"], gb["ln1g"], gb["ln1b"])
        for i in range(t):
            for c in range(d):
                d_xin[i][c] += d_x2[i][c]
        return d_xin

    @staticmethod
    def _layer_norm_backward(dy: List[List[float]], hat: List[List[float]],
                             g: List[float], inv_std: List[float],
                             dg: List[float], db: List[float]) -> List[List[float]]:
        t, d = len(dy), len(dy[0])
        dx = []
        for i in range(t):
            dxhat = [dy[i][c] * g[c] for c in range(d)]
            dg_ = [0.0] * d
            mean_dxhat = 0.0
            mean_dot = 0.0
            for c in range(d):
                dg[c] += dy[i][c] * hat[i][c]
                db[c] += dy[i][c]
                mean_dxhat += dxhat[c]
                mean_dot += dxhat[c] * hat[i][c]
            mean_dxhat /= d
            mean_dot /= d
            dx.append([inv_std[i] * (dxhat[c] - mean_dxhat - hat[i][c] * mean_dot)
                       for c in range(d)])
        return dx

    def _apply_grads(self, g: Dict[str, Any], batch: int, lr: float) -> None:
        inv = 1.0 / batch

        def scale_mat(m: List[List[float]]) -> None:
            for row in m:
                for c in range(len(row)):
                    row[c] *= inv

        def scale_vec(v: List[float]) -> None:
            for i in range(len(v)):
                v[i] *= inv

        scale_mat(g["wte"])
        scale_mat(g["wpe"])
        scale_vec(g["lnfg"])
        scale_vec(g["lnfb"])
        for gb in g["blocks"]:
            for key in ("wq", "wk", "wv", "wo", "f1", "f2"):
                scale_mat(gb[key])
            for key in ("ln1g", "ln1b", "bq", "bk", "bv", "bo", "ln2g", "ln2b", "bf1", "bf2"):
                scale_vec(gb[key])

        # Global gradient clipping.
        sq = 0.0

        def accum_mat(m: List[List[float]]) -> None:
            nonlocal sq
            for row in m:
                for x in row:
                    sq += x * x

        def accum_vec(v: List[float]) -> None:
            nonlocal sq
            for x in v:
                sq += x * x

        accum_mat(g["wte"])
        accum_mat(g["wpe"])
        accum_vec(g["lnfg"])
        accum_vec(g["lnfb"])
        for gb in g["blocks"]:
            for key in ("wq", "wk", "wv", "wo", "f1", "f2"):
                accum_mat(gb[key])
            for key in ("ln1g", "ln1b", "bq", "bk", "bv", "bo", "ln2g", "ln2b", "bf1", "bf2"):
                accum_vec(gb[key])
        norm = math.sqrt(sq)
        if norm > self.cfg.grad_clip > 0:
            s = self.cfg.grad_clip / norm

            def mul_mat(m: List[List[float]]) -> None:
                for row in m:
                    for c in range(len(row)):
                        row[c] *= s

            def mul_vec(v: List[float]) -> None:
                for i in range(len(v)):
                    v[i] *= s

            mul_mat(g["wte"])
            mul_mat(g["wpe"])
            mul_vec(g["lnfg"])
            mul_vec(g["lnfb"])
            for gb in g["blocks"]:
                for key in ("wq", "wk", "wv", "wo", "f1", "f2"):
                    mul_mat(gb[key])
                for key in ("ln1g", "ln1b", "bq", "bk", "bv", "bo", "ln2g", "ln2b", "bf1", "bf2"):
                    mul_vec(gb[key])

        self._adam.step("wte", self._wte, g["wte"], lr)
        self._adam.step("wpe", self._wpe, g["wpe"], lr)
        self._adam.step_vec("lnf.g", self._lnfg, g["lnfg"], lr)
        self._adam.step_vec("lnf.b", self._lnfb, g["lnfb"], lr)
        for li, (block, gb) in enumerate(zip(self._blocks, g["blocks"])):
            p = f"l{li}."
            self._adam.step_vec(p + "ln1.g", block.ln1g, gb["ln1g"], lr)
            self._adam.step_vec(p + "ln1.b", block.ln1b, gb["ln1b"], lr)
            self._adam.step(p + "wq", block.wq, gb["wq"], lr)
            self._adam.step_vec(p + "bq", block.bq, gb["bq"], lr)
            self._adam.step(p + "wk", block.wk, gb["wk"], lr)
            self._adam.step_vec(p + "bk", block.bk, gb["bk"], lr)
            self._adam.step(p + "wv", block.wv, gb["wv"], lr)
            self._adam.step_vec(p + "bv", block.bv, gb["bv"], lr)
            self._adam.step(p + "wo", block.wo, gb["wo"], lr)
            self._adam.step_vec(p + "bo", block.bo, gb["bo"], lr)
            self._adam.step_vec(p + "ln2.g", block.ln2g, gb["ln2g"], lr)
            self._adam.step_vec(p + "ln2.b", block.ln2b, gb["ln2b"], lr)
            self._adam.step(p + "f1", block.f1, gb["f1"], lr)
            self._adam.step_vec(p + "bf1", block.bf1, gb["bf1"], lr)
            self._adam.step(p + "f2", block.f2, gb["f2"], lr)
            self._adam.step_vec(p + "bf2", block.bf2, gb["bf2"], lr)

    # ------------------------------------------------------------------ inference
    def predict_next(self, context: str, count: int = 5) -> List[TokenPrediction]:
        """Next-token predictions after the context, best first (neural half)."""
        count = max(1, count)
        if not self.is_trained:
            return []
        content = self._encode_context(context)
        tokens = self._pad(content)
        cache = self._forward(tokens, training=False)
        # The next-token logits live at the LAST CONTENT position (the window
        # is left-aligned; positions beyond the prompt hold <pad> and are
        # hidden by causal attention) — the same position llama.cpp reads
        # after a prompt of n tokens.
        read = min(len(content), self.cfg.context_len) - 1
        probs = self._softmax(cache["logits"][read])
        scored = [(self._token_text(i), probs[i], i)
                  for i in range(self._special_count, len(self._vocab))
                  if probs[i] > 1e-9]
        scored.sort(key=lambda pair: -pair[1])
        top = scored[:count]
        total = sum(p for _, p, _ in top)
        if total <= 0:
            return []
        return [TokenPrediction(tok, p / total) for tok, p, _ in top]

    def predict_next_ids(self, ids: List[int], count: int = 5,
                         include_specials: bool = False) -> List[TokenPrediction]:
        """Token-id-level twin of :meth:`predict_next`: predictions after an
        ALREADY-ENCODED context, best first. Exists because the runtime chat
        prompt is token-structured — turn cues and dialogue markers
        (``<think>``) are vocabulary ids no text encoding can produce — so
        callers building llama.cpp-shaped prompts need the id path, and tests
        need to probe the trained arcs directly. Untrained models return an
        empty list. By default the specials (<eos>, <think>, </think>) are
        excluded from the ranking; ``include_specials=True`` exposes them —
        REQUIRED for close-decision probes (llama.cpp never filters them
        when serving)."""
        count = max(1, count)
        if not self.is_trained or not ids:
            return []
        window = self._pad(list(ids))
        cache = self._forward(window, training=False)
        last = min(len(ids), self.cfg.context_len) - 1
        probs = self._softmax(cache["logits"][last])
        first = 0 if include_specials else self._special_count
        scored = [(self._token_text(i), probs[i], i)
                  for i in range(first, len(self._vocab))
                  if probs[i] > 1e-9]
        scored.sort(key=lambda pair: -pair[1])
        top = scored[:count]
        total = sum(p for _, p, _ in top)
        if total <= 0:
            return []
        return [TokenPrediction(tok, p / total, tid) for tok, p, tid in top]

    def _contains_open_think(self, ids: List[int]) -> bool:
        """True when the token run holds a <think> whose </think> never came
        — the "thinking is open" state in which generation must not stop
        (the same rule llama-server applies when a chat template forces the
        tag open). Word mode only; other modes never contain the markers."""
        if not self._has_think_tokens:
            return False
        open_think = False
        for tid in ids:
            if tid == THINK_TOKEN_ID:
                open_think = True
            elif tid == THINK_END_TOKEN_ID:
                open_think = False
        return open_think

    def score(self, text: str) -> float:
        """Mean per-token log-probability of the text (0 = no opinion)."""
        if not self.is_trained:
            return 0.0
        encoded = self._encode_text(text or "")
        if not encoded:
            return 0.0
        # Stream framing (no <bos>: prompts run without one —
        # add_bos_token=false): the scored text plus its closing <eos>.
        ids = encoded + [_EOS_ID]
        total, n = 0.0, 0
        for pos in range(len(ids)):
            content = ids[max(0, pos - self.cfg.context_len):pos]
            window = self._pad(content)
            cache = self._forward(window, training=False)
            # left-aligned window: the prediction lives at the last content position
            probs = self._softmax(cache["logits"][len(content) - 1])
            total += math.log(max(probs[ids[pos]], 1e-12))
            n += 1
        return total / n if n else 0.0

    def generate(self, prompt: str, max_tokens: int = 12,
                 temperature: float = 0.8) -> str:
        """Free-running continuation of the prompt (temperature sampling).

        Samples the real word tokens PLUS the end token — the stop behavior
        llama.cpp has (EOS is part of the distribution the model was trained
        to predict at sentence ends), so a finished sentence can end itself
        instead of always running to ``max_tokens``. While a ``<think>`` is
        open (in the prompt tail or opened by generation, not yet closed)
        EOS stays out of the pool — the same rule llama-server applies when
        a template forces the thinking tag open, so the thought cannot
        silently truncate before ``</think>``. The think markers themselves
        stay excluded from the pool (a thought marker in free-running text
        is :meth:`observe_dialogue`'s business). A no-triple guard re-
        samples away any token that would land three times in a row — the
        one degenerate loop a tiny word-level model falls into; doubles stay
        legal ("very very")."""
        if not self.is_trained:
            return ""
        ids = self._encode_context(prompt)
        produced: List[int] = []
        for _ in range(max(1, max_tokens)):
            window = self._pad(ids)
            cache = self._forward(window, training=False)
            # left-aligned: next-token logits sit at the last content position
            read = min(len(ids), self.cfg.context_len) - 1
            logits = cache["logits"][read]
            # Temperature sampling over the real word tokens PLUS the end
            # token; pad/unk/bos and the think markers stay excluded.
            first_content = max(_EOS_ID + 1, self._special_count)
            pool = [i for i in range(_EOS_ID, len(self._vocab))
                    if i == _EOS_ID or i >= first_content]
            m = max(logits[i] for i in pool)
            weights = {i: math.exp((logits[i] - m) / max(0.05, temperature))
                       for i in pool}
            total = sum(weights.values())
            # Thinking guard: while a <think> is open (opened in the prompt
            # tail or by generation, not yet closed), EOS stays out of the
            # pool — the thought can't silently truncate before </think>.
            if self._contains_open_think(ids):
                total -= weights[_EOS_ID]
                weights[_EOS_ID] = 0.0
            # No-triple guard: zero the token the last two already are.
            if len(ids) >= 2 and ids[-1] == ids[-2]:
                total -= weights.get(ids[-1], 0.0)
                weights[ids[-1]] = 0.0
            total = total or 1.0
            r = self._rng.random() * total
            acc = 0.0
            chosen = _EOS_ID
            for i in pool:
                acc += weights[i]
                if r <= acc:
                    chosen = i
                    break
            if chosen == _EOS_ID:
                break
            produced.append(chosen)
            ids.append(chosen)
        if self.cfg.tokenizer == ModelTokenizer.BYTE_LEVEL:
            return self._bpe.decode(produced)  # pieces are bytes: join them, not with spaces
        return " ".join(self._vocab[i] if i < len(self._vocab) else _UNK
                        for i in produced)

    def evaluate(self, lines) -> "tuple[float, int]":
        """Scores lines WITHOUT touching the weights or the observation
        buffer — the validation half of a train/validation split. Each line
        is framed like a training-stream item (tokens + closing ``<eos>``,
        no ``<bos>``) and scored with sliding left-aligned windows: every
        ADJACENT next-token pair is scored exactly once, with the longest
        context the window allows (causal attention makes shorter windows'
        predictions for the same pair identical). Returns the mean
        cross-entropy in nats/token and the number of scored pairs —
        directly comparable to :meth:`evaluate_detailed`, whose
        :class:`EvaluationResult` also separates ``<unk>`` targets from the
        honest known-token loss. Returns (NaN, 0) when untrained or nothing
        was scoreable."""
        result = self.evaluate_detailed(lines)
        return result.loss, result.tokens

    def evaluate_detailed(self, lines) -> EvaluationResult:
        """The detailed form of :meth:`evaluate`: the headline loss (all
        targets, with ``<unk>`` clamped at 27.63 nats like training sees
        it), the loss over KNOWN targets only, the ``<unk>`` target count
        and the uniform baseline ``ln(vocabulary)`` over the same pairs —
        the four numbers that make a tiny word-level model's validation
        report honest. The old single number could look terrible purely
        because the held-out words had never been observed; the coverage
        split shows whether the model is actually bad or merely seeing new
        words."""
        if lines is None or not self.is_trained:
            return EvaluationResult(math.nan, math.nan, 0, 0, math.nan,
                                    len(self._vocab))
        nll_sum = 0.0
        known_sum = 0.0
        positions = 0
        unk_targets = 0
        for line in lines:
            if not line or not line.strip():
                continue
            seq_sum, seq_known, seq_count, seq_unk = self._score_sequence(
                self._frame_sequence(line))
            nll_sum += seq_sum
            known_sum += seq_known
            positions += seq_count
            unk_targets += seq_unk
        return EvaluationResult(
            nll_sum / positions if positions > 0 else math.nan,
            known_sum / (positions - unk_targets)
            if positions > unk_targets else math.nan,
            positions, unk_targets,
            math.log(len(self._vocab)) if positions > 0 else math.nan,
            len(self._vocab))

    def _score_sequence(self, seq: List[int]) -> "tuple[float, float, int, int]":
        """Sliding-window scoring of one <eos>-framed sequence: forward-only,
        every adjacent pair EXACTLY ONCE, with the pair's longest available
        left context (<= context_len) — the layout training's left-aligned
        windows produce. Returns the summed clamped cross-entropy, the same
        sum over KNOWN targets only, the pair count and the <unk> target
        count."""
        total = 0.0
        known_sum = 0.0
        count = 0
        unk = 0
        t = self.cfg.context_len
        for m in range(len(seq) - 1):
            # Pair (seq[m] -> seq[m+1]): window content seq[st..m+1) with
            # st = max(0, m-ctx+1), left-aligned at position 0; the
            # prediction lives at the window's LAST content position —
            # exactly where a full-length training window carries it.
            st = max(0, m - t + 1)
            win_len = m + 1 - st
            x = [_PAD_ID] * t
            for j in range(win_len):
                x[j] = seq[st + j]
            cache = self._forward(x, training=False)
            target = seq[m + 1]
            loss = -math.log(max(cache["probs"][win_len - 1][target], 1e-12))
            total += loss
            count += 1
            if target == _UNK_ID:
                unk += 1
            else:
                known_sum += loss
        return total, known_sum, count, unk

    # ------------------------------------------------------------------ state
    def to_dict(self) -> dict:
        cfg = self.cfg
        return {
            "dim": cfg.dim, "heads": cfg.heads, "layers": cfg.layers,
            "loop": cfg.loop,
            "context_len": cfg.context_len, "ffn_mult": cfg.ffn_mult,
            "dropout": cfg.dropout, "learning_rate": cfg.learning_rate,
            "seed": cfg.seed, "max_vocab": cfg.max_vocab,
            "tokenizer": int(cfg.tokenizer),
            "byte_merges": ([[self._bpe.piece_text(left), self._bpe.piece_text(right)]
                             for left, right in self._bpe.merges]
                            if cfg.tokenizer == ModelTokenizer.BYTE_LEVEL else None),
            "vocab": list(self._vocab),
            "wte": self._wte, "wpe": self._wpe,
            "blocks": [{
                "ln1g": b.ln1g, "ln1b": b.ln1b,
                "wq": b.wq, "bq": b.bq, "wk": b.wk, "bk": b.bk,
                "wv": b.wv, "bv": b.bv, "wo": b.wo, "bo": b.bo,
                "ln2g": b.ln2g, "ln2b": b.ln2b,
                "f1": b.f1, "bf1": b.bf1, "f2": b.f2, "bf2": b.bf2,
            } for b in self._blocks],
            "lnfg": self._lnfg, "lnfb": self._lnfb,
            # Rolling training corpus carried across saves: plain sentences,
            # plus the pre-encoded dialogue blocks from observe_dialogue.
            # Order between sentences and dialogues is not preserved
            # (dialogues re-enter after sentences) — each dialogue is
            # self-contained, so only the stream's local neighborhood
            # changes.
            "buffer": [s for s, fragment in self._buffer if fragment is None],
            "dialogues": [list(fragment) for _, fragment in self._buffer
                          if fragment is not None],
            "tokens_observed": self._tokens_observed,
            "epochs_trained": self._epochs_trained,
            "last_loss": self._last_loss,
        }

    def load_dict(self, data: dict) -> bool:
        """Restores a snapshot into this instance. Returns True on success."""
        if not data:
            return False
        try:
            cfg = self.cfg
            if (int(data.get("dim", cfg.dim)) != cfg.dim
                    or int(data.get("heads", cfg.heads)) != cfg.heads
                    or int(data.get("layers", cfg.layers)) != cfg.layers
                    or int(data.get("loop", 1)) != cfg.loop
                    or int(data.get("context_len", cfg.context_len)) != cfg.context_len
                    or int(data.get("tokenizer", int(cfg.tokenizer))) != int(cfg.tokenizer)):
                return False
            if cfg.tokenizer == ModelTokenizer.BYTE_LEVEL:
                # Rebuild the byte tokenizer from the snapshot's merges.
                pairs = ByteLevelTokenizer.merges_from_texts(data.get("byte_merges"))
                if pairs is None:
                    return False
                self._bpe = ByteLevelTokenizer.from_merges(pairs)
            self._vocab = list(data["vocab"])
            self._index = {w: i for i, w in enumerate(self._vocab)}
            self._wte = [list(r) for r in data["wte"]]
            self._wpe = [list(r) for r in data["wpe"]]
            blocks = []
            for bd in data["blocks"]:
                b = _BlockParams(cfg.dim, cfg.dim * cfg.ffn_mult)
                b.ln1g = list(bd["ln1g"]); b.ln1b = list(bd["ln1b"])
                b.wq = [list(r) for r in bd["wq"]]; b.bq = list(bd["bq"])
                b.wk = [list(r) for r in bd["wk"]]; b.bk = list(bd["bk"])
                b.wv = [list(r) for r in bd["wv"]]; b.bv = list(bd["bv"])
                b.wo = [list(r) for r in bd["wo"]]; b.bo = list(bd["bo"])
                b.ln2g = list(bd["ln2g"]); b.ln2b = list(bd["ln2b"])
                b.f1 = [list(r) for r in bd["f1"]]; b.bf1 = list(bd["bf1"])
                b.f2 = [list(r) for r in bd["f2"]]; b.bf2 = list(bd["bf2"])
                blocks.append(b)
            self._blocks = blocks
            self._lnfg = list(data.get("lnfg", [1.0] * cfg.dim))
            self._lnfb = list(data.get("lnfb", [0.0] * cfg.dim))
            self._buffer = [(s, None) for s in data.get("buffer", [])]
            # Pre-encoded dialogue blocks re-enter the buffer after the
            # sentences (word mode only — byte-mode pieces cannot carry the
            # think markers). A dialogue saved under an older vocabulary (no
            # think markers) would index out of range — skip such blocks.
            dialogues = data.get("dialogues")
            if dialogues is not None and self.cfg.tokenizer == ModelTokenizer.WORD:
                for d in dialogues:
                    fragment = [int(x) for x in d]
                    if all(0 <= x < len(self._vocab) for x in fragment):
                        self._buffer.append((None, fragment))
            self._tokens_observed = int(data.get("tokens_observed", 0))
            self._epochs_trained = int(data.get("epochs_trained", 0))
            self._last_loss = float(data.get("last_loss", 0.0))
            self._adam.reset()
            return True
        except (KeyError, TypeError, ValueError):
            return False
