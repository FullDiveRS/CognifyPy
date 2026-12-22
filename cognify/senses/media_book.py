"""The mind's TRAINED media memory — the learn-and-pick layer for the senses.

Mirrors the C# MediaSenseBook: each entry binds a signal signature to a
caption taught via ``#sound file = caption`` / ``#video file = caption``.
Recognition is cosine similarity over signatures, ties preferring the
earliest trained binding; the whole book persists in the snapshot.
"""

import threading
from typing import Dict, List, Optional, Sequence, Tuple

from cognify.senses.audio_signal import cosine

DEFAULT_MIN_SCORE = 0.72


class MediaSenseBook:
    """Trained bindings: signal signature → caption (sound or video)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._entries: List[Tuple[str, str, List[float]]] = []

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._entries)

    def add(self, kind: str, caption: str, signature: Sequence[float]) -> bool:
        """Trains one binding; returns True when it was new."""
        if not caption or not caption.strip() or not signature:
            return False
        sig = [float(v) for v in signature]
        with self._lock:
            for k, cap, s in self._entries:
                if k == kind and cap == caption and abs(cosine(s, sig) - 1.0) < 1e-9:
                    return False
            self._entries.append((kind, caption.strip(), sig))
            return True

    def recognize(self, kind: str, signature: Sequence[float],
                  min_score: float = DEFAULT_MIN_SCORE) -> Optional[Tuple[str, float]]:
        """Best cosine match of the same kind, earliest-trained wins ties.
        None when nothing reaches min_score (an unfamiliar clip)."""
        if not signature:
            return None
        with self._lock:
            best_caption, best = "", 0.0
            for k, caption, sig in self._entries:
                if k != kind:
                    continue
                score = cosine(sig, signature)
                if score > best:
                    best_caption, best = caption, score
            if best >= min_score and best_caption:
                return (best_caption, best)
            return None

    def snapshot(self) -> List[str]:
        """Serializes the book: 'kind|v1,v2,…|caption' lines."""
        with self._lock:
            lines = []
            for kind, caption, sig in self._entries:
                sig_s = ",".join(f"{v:.6g}" for v in sig)
                lines.append(f"{kind}|{sig_s}|{caption.replace('|', '/')}")
            return lines

    def restore(self, lines: Sequence[str]) -> None:
        """Restores the book from a snapshot."""
        with self._lock:
            self._entries.clear()
            for line in lines:
                parts = line.split("|")
                if len(parts) != 3:
                    continue
                try:
                    sig = [float(v) for v in parts[1].split(",") if v]
                except ValueError:
                    continue
                if sig:
                    self._entries.append((parts[0], parts[2], sig))
