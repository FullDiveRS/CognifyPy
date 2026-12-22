"""Native hearing, step 2 — waveform → recognition signature (no ASR).

Mirrors the C# AudioSignalTokenizer: 25 ms frames (10 ms hop) with loudness,
zero-crossing rate and 16 mel-spaced Goertzel band energies; a SHARED
deterministic k-means codebook (fit once on synthetic reference frames that
span the feature space — silence, each band alone, broadband) turns every
frame into one sound word; the clip signature is the histogram of sound
words plus the mean spectral shape (max-normalized band powers) and three
scalars (loudness 0..1, its spread, mean zcr). Cosine similarity between
signatures is what MediaSenseBook matches.
"""

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

CODEBOOK_SIZE = 24
BANDS = 16
SIGNATURE_LENGTH = CODEBOOK_SIZE + BANDS + 3


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(m: float) -> float:
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def _mel_band_centers(rate: int) -> List[float]:
    min_f, max_f = 80.0, min(4000.0, rate / 2.0 - 100)
    if max_f <= min_f:
        max_f = min_f + 100
    m0, m1 = _hz_to_mel(min_f), _hz_to_mel(max_f)
    return [_mel_to_hz(m0 + (m1 - m0) * (b + 0.5) / BANDS) for b in range(BANDS)]


def frame_features(signal) -> List[List[float]]:
    """Per-frame features: [dB loudness, 16 band log-energies, zcr]."""
    rate = signal.sample_rate
    frame_len = max(1, rate // 40)
    hop = max(1, rate // 100)
    s = signal.samples
    centers = _mel_band_centers(rate)
    stride = max(1, frame_len // 32)

    features: List[List[float]] = []
    if len(s) < frame_len:
        return features
    for start in range(0, len(s) - frame_len + 1, hop):
        sum_sq = 0.0
        zc = 0
        for i in range(frame_len):
            v = s[start + i]
            sum_sq += v * v
            if i > 0 and (s[start + i - 1] < 0) != (v < 0):
                zc += 1
        rms = math.sqrt(sum_sq / frame_len)

        vec = [20.0 * math.log10(max(rms, 1e-6))] + [0.0] * BANDS + [0.0]
        for b, freq in enumerate(centers):
            k = 2.0 * math.cos(2.0 * math.pi * freq / rate)
            s1 = s2 = 0.0
            for j in range(0, frame_len, stride):
                s0 = s[start + j] + k * s1 - s2
                s2, s1 = s1, s0
            vec[1 + b] = math.log10(max(s1 * s1 + s2 * s2 - k * s1 * s2, 1e-12))
        vec[BANDS + 1] = zc / frame_len
        features.append(vec)
    return features


def _kmeans(points: Sequence[Sequence[float]], k: int):
    """Deterministic k-means (seeded stride init, 12 iterations). Returns
    (assignments, centroids)."""
    dim = len(points[0]) if points else 0
    centroids = [[0.0] * max(1, dim) for _ in range(k)]
    if not points or dim == 0:
        return [], centroids
    for c in range(k):
        centroids[c] = list(points[(c * 7919 + 13) % len(points)])
    assignment = [0] * len(points)
    for _ in range(12):
        for p, pt in enumerate(points):
            best, best_d = 0, float("inf")
            for c, cen in enumerate(centroids):
                d = sum((pt[i] - cen[i]) ** 2 for i in range(dim))
                if d < best_d:
                    best_d, best = d, c
            assignment[p] = best
        sums = [[0.0] * dim for _ in range(k)]
        counts = [0] * k
        for p, c in enumerate(assignment):
            counts[c] += 1
            for i in range(dim):
                sums[c][i] += points[p][i]
        for c in range(k):
            if counts[c]:
                centroids[c] = [v / counts[c] for v in sums[c]]
    return assignment, centroids


def _reference_frames() -> List[List[float]]:
    """Deterministic reference frames spanning the feature space."""
    refs: List[List[float]] = []

    def make(d_b, bands, zcr):
        return [d_b] + list(bands) + [zcr]

    silent = [-12.0] * BANDS
    refs.append(make(-60, silent, 0.0))
    refs.append(make(-45, silent, 0.0))
    for b in range(BANDS):
        bands = [-12.0] * BANDS
        bands[b] = -2.0
        if b > 0:
            bands[b - 1] = -6.0
        if b < BANDS - 1:
            bands[b + 1] = -6.0
        zcr = 0.05 + 0.9 * (b + 0.5) / BANDS
        refs.append(make(-6, bands, zcr))
        refs.append(make(-20, bands, zcr))
    broad = [-4.0] * BANDS
    refs.append(make(-6, broad, 0.5))
    refs.append(make(-18, broad, 0.5))
    return refs


_SHARED_CENTROIDS: Optional[List[List[float]]] = None


def _shared_centroids() -> List[List[float]]:
    global _SHARED_CENTROIDS
    if _SHARED_CENTROIDS is None:
        _, cents = _kmeans(_reference_frames(), CODEBOOK_SIZE)
        _SHARED_CENTROIDS = cents
    return _SHARED_CENTROIDS


def _assign(points, centroids) -> List[int]:
    out = []
    for pt in points:
        best, best_d = 0, float("inf")
        for c, cen in enumerate(centroids):
            d = sum((pt[i] - cen[i]) ** 2 for i in range(len(pt)))
            if d < best_d:
                best_d, best = d, c
        out.append(best)
    return out


class ClipSignature:
    """The tokenized clip: signature vector + frame count + duration."""

    def __init__(self, vector: List[float], frame_count: int, duration_seconds: float):
        self.vector = vector
        self.frame_count = frame_count
        self.duration_seconds = duration_seconds


def tokenize(signal) -> ClipSignature:
    """Waveform → recognition signature (see module docstring)."""
    feats = frame_features(signal)
    assignments = _assign(feats, _shared_centroids())

    hist = [0.0] * CODEBOOK_SIZE
    for a in assignments:
        hist[a] += 1.0
    norm = max(1, len(assignments))
    hist = [h / norm for h in hist]

    n = max(1, len(assignments))
    mean_loud = sum(f[0] for f in feats) / n
    mean_loud2 = sum(f[0] * f[0] for f in feats) / n
    mean_zcr = sum(f[BANDS + 1] for f in feats) / n
    loud_var = max(0.0, mean_loud2 - mean_loud * mean_loud)

    # Mean spectral shape: per-band mean POWER, max-normalized to 0..1.
    mean_power = [0.0] * BANDS
    for f in feats:
        for b in range(BANDS):
            mean_power[b] += 10.0 ** f[1 + b]
    max_power = 1e-12
    for b in range(BANDS):
        mean_power[b] /= n
        max_power = max(max_power, mean_power[b])

    vector = hist + [p / max_power for p in mean_power] + [
        max(0.0, min(1.0, (mean_loud + 60) / 60)),
        math.sqrt(loud_var),
        mean_zcr,
    ]
    return ClipSignature(vector, len(assignments), signal.duration_seconds)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = na = nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na == 0 or nb == 0:
        return 0.0
    return dot / math.sqrt(na * nb)
