"""Shared export options (kept separate to avoid import cycles)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class ExportOptions:
    """Knobs for the export bundle (mirrors the C# ExportOptions)."""
    model_name: Optional[str] = None
    description: str = ""
    # Llama.cpp GGUF export only: extend gpt2.context_length to this many
    # tokens by linearly interpolating the trained position embeddings
    # (pi-style). Must be >= the trained context (16 by default); None keeps
    # the trained window. Positions past the trained range are interpolated,
    # so expect gradually degraded coherence well beyond it.
    llamacpp_context_length: Optional[int] = None
    vocab_size: int = 4096
    # Export mode that USES an existing tokenizer file instead of rebuilding
    # the vocabulary from the corpus: the bundle ships the exact tokenizer the
    # model was trained with. Accepts a byte-BPE tokenizer file
    # (cognify_tokenizer.json), a Hugging Face tokenizer.json or a plain
    # vocab.json token->id map.
    tokenizer_file: Optional[str] = None
    # Train a byte-level BPE tokenizer on the corpus and export it (the fast
    # mode the model itself tokenizes in when TransformerConfig.tokenizer is
    # ModelTokenizer.BYTE_LEVEL). Ignored when tokenizer_file holds a byte
    # tokenizer.
    byte_level_tokenizer: bool = False
    # How many merges the byte-level tokenizer trains (when enabled).
    byte_merges: int = 256
    quantization_type: str = "Q4_K_M"
    context_length: int = 512
    batch_size: int = 8
    learning_rate: float = 1e-4
    epochs: int = 3
    threads: int = 4
    save_every: int = 20
    # Number of safetensors shards for the bundle (1 = single file). Values
    # above the tensor count are clamped — shards always hold whole tensors.
    safetensors_split: int = 1
