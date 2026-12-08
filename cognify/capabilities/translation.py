"""Real-time translation & transcription — the offline toolkit.

A faithful port of the C# ``Cognify.Translation`` pack. Text side: a built-in
phrasebook + word dictionary (EN ↔ ES/FR/DE/ZH) with phrase-first lookup,
word-by-word fallback ([unknown] words marked), and an incremental
``StreamTranslator`` that translates sentence by sentence as chunks arrive.
Speech side: honest small-vocabulary command recognition over raw PCM —
frame features (energy, zero-crossing rate, 8 log-spaced Goertzel tone bins),
energy VAD segmentation, and band-constrained DTW against enrolled templates
(no cloud, no large-model claims — command spotting, not open dictation).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from ..core.stimulus import Stimulus
from .base import Capability, Percept

_TEXT_TRIGGERS = re.compile(
    r"\b(translate|translation|in (spanish|french|german|chinese|english)|"
    r"transcribe|transcription|speech|recognize)\b", re.I)

_TARGET_ALIASES = {
    "spanish": "es", "español": "es", "es": "es",
    "french": "fr", "français": "fr", "fr": "fr",
    "german": "de", "deutsch": "de", "de": "de",
    "chinese": "zh", "mandarin": "zh", "zh": "zh",
    "english": "en", "en": "en",
}

_LANGUAGE_NAMES = {"es": "Spanish", "fr": "French", "de": "German",
                   "zh": "Chinese", "en": "English"}

#: Whole-phrase translations (checked first, longest match wins).
PHRASES: Dict[str, Dict[str, str]] = {
    "hello": {"es": "hola", "fr": "bonjour", "de": "hallo", "zh": "你好"},
    "good morning": {"es": "buenos días", "fr": "bonjour", "de": "guten Morgen", "zh": "早上好"},
    "good evening": {"es": "buenas noches", "fr": "bonsoir", "de": "guten Abend", "zh": "晚上好"},
    "thank you": {"es": "gracias", "fr": "merci", "de": "danke", "zh": "谢谢"},
    "thank you very much": {"es": "muchas gracias", "fr": "merci beaucoup", "de": "vielen dank", "zh": "非常感谢"},
    "how are you": {"es": "¿cómo estás?", "fr": "comment ça va ?", "de": "wie geht's?", "zh": "你好吗"},
    "please": {"es": "por favor", "fr": "s'il vous plaît", "de": "bitte", "zh": "请"},
    "excuse me": {"es": "disculpe", "fr": "excusez-moi", "de": "entschuldigung", "zh": "打扰一下"},
    "goodbye": {"es": "adiós", "fr": "au revoir", "de": "auf wiedersehen", "zh": "再见"},
    "yes": {"es": "sí", "fr": "oui", "de": "ja", "zh": "是"},
    "no": {"es": "no", "fr": "non", "de": "nein", "zh": "不"},
    "i don't understand": {"es": "no entiendo", "fr": "je ne comprends pas", "de": "ich verstehe nicht", "zh": "我不明白"},
    "where is the station": {"es": "¿dónde está la estación?", "fr": "où est la gare ?", "de": "wo ist der bahnhof?", "zh": "车站在哪里"},
    "how much does it cost": {"es": "¿cuánto cuesta?", "fr": "combien ça coûte ?", "de": "wie viel kostet das?", "zh": "这个多少钱"},
    "my name is": {"es": "me llamo", "fr": "je m'appelle", "de": "ich heiße", "zh": "我叫"},
    "i need help": {"es": "necesito ayuda", "fr": "j'ai besoin d'aide", "de": "ich brauche hilfe", "zh": "我需要帮助"},
}

#: Word-level dictionary used when no phrase matches.
WORDS: Dict[str, Dict[str, str]] = {
    "hello": {"es": "hola", "fr": "bonjour", "de": "hallo", "zh": "你好"},
    "goodbye": {"es": "adiós", "fr": "au revoir", "de": "auf wiedersehen", "zh": "再见"},
    "thanks": {"es": "gracias", "fr": "merci", "de": "danke", "zh": "谢谢"},
    "water": {"es": "agua", "fr": "eau", "de": "wasser", "zh": "水"},
    "food": {"es": "comida", "fr": "nourriture", "de": "essen", "zh": "食物"},
    "friend": {"es": "amigo", "fr": "ami", "de": "freund", "zh": "朋友"},
    "cat": {"es": "gato", "fr": "chat", "de": "katze", "zh": "猫"},
    "dog": {"es": "perro", "fr": "chien", "de": "hund", "zh": "狗"},
    "house": {"es": "casa", "fr": "maison", "de": "haus", "zh": "房子"},
    "book": {"es": "libro", "fr": "livre", "de": "buch", "zh": "书"},
    "today": {"es": "hoy", "fr": "aujourd'hui", "de": "heute", "zh": "今天"},
    "tomorrow": {"es": "mañana", "fr": "demain", "de": "morgen", "zh": "明天"},
    "yes": {"es": "sí", "fr": "oui", "de": "ja", "zh": "是"},
    "no": {"es": "no", "fr": "non", "de": "nein", "zh": "不"},
    "and": {"es": "y", "fr": "et", "de": "und", "zh": "和"},
    "the": {"es": "el", "fr": "le", "de": "der", "zh": ""},
    "is": {"es": "es", "fr": "est", "de": "ist", "zh": "是"},
    "please": {"es": "por favor", "fr": "s'il vous plaît", "de": "bitte", "zh": "请"},
    "my": {"es": "mi", "fr": "mon", "de": "mein", "zh": "我的"},
    "name": {"es": "nombre", "fr": "nom", "de": "name", "zh": "名字"},
}

_WORD_RE = re.compile(r"[\w']+|[^\w\s]")
_WORDISH_RE = re.compile(r"[\w']")


@dataclass
class TranslationResult:
    """A translation with its coverage report."""

    translation: str
    coverage: float
    source_text: str


def parse_target(text: str) -> Optional[str]:
    """Detects the requested target language from the request text."""
    lowered = (text or "").lower()
    match = re.search(r"\b(?:to|into|in)\s+([a-z]+)\b", lowered)
    if match and match.group(1) in _TARGET_ALIASES:
        return _TARGET_ALIASES[match.group(1)]
    for key, code in _TARGET_ALIASES.items():
        if key not in ("en", "english") and key in lowered:
            return code
    return None


def _recase(original: str, translated: str) -> str:
    if original and original[0].isupper():
        return translated[0].upper() + translated[1:]
    return translated


def _reverse_lookup(lowered: str) -> Optional[str]:
    strip = "¿?¡.!"
    for targets in PHRASES.values():
        for translated in targets.values():
            if translated.lower().strip(strip) == lowered.strip(strip):
                return translated
    return None


def _reverse_word_translate(text: str) -> str:
    pieces: List[str] = []
    for match in _WORD_RE.finditer(text):
        piece = match.group(0)
        if not _WORDISH_RE.search(piece):
            pieces.append(piece)
            continue
        found = None
        for english, targets in WORDS.items():
            if any(v.lower() == piece.lower() for v in targets.values()):
                found = english
                break
        pieces.append(found if found else f"[{piece}]")
    return " ".join(pieces)


def translate_text(text: str, target: str) -> TranslationResult:
    """Translates a text: phrase-first, then word-by-word; unknown words pass
    through marked [word]. Coverage = matched words / words."""
    if target not in ("es", "fr", "de", "zh", "en"):
        raise ValueError(f"unsupported target language '{target}' (es/fr/de/zh/en supported)")
    source = text.strip()
    lowered = source.lower().strip(" .!?")
    if target == "en":
        reverse = _reverse_lookup(lowered)
        if reverse is not None:
            return TranslationResult(_recase(source, reverse), 1.0, source)
        return TranslationResult(_reverse_word_translate(source), 0.6, source)
    if lowered in PHRASES:
        return TranslationResult(_recase(source, PHRASES[lowered][target]), 1.0, source)

    pieces: List[str] = []
    matched = 0
    total = 0
    for match in _WORD_RE.finditer(source):
        piece = match.group(0)
        if not _WORDISH_RE.search(piece):
            pieces.append(piece)
            continue
        total += 1
        key = piece.lower()
        entry = WORDS.get(key)
        if entry is None and key.endswith("s"):
            entry = WORDS.get(key[:-1])
        translated = f"[{piece}]"
        if entry is not None and entry.get(target):
            translated = entry[target]
            matched += 1
        if piece[0].isupper() and translated and not translated.startswith("["):
            translated = translated[0].upper() + translated[1:]
        pieces.append(translated)
    coverage = round(matched / total, 2) if total else 0.0
    return TranslationResult(" ".join(pieces), coverage, source)


class StreamTranslator:
    """Incremental translation over a text stream: feed chunks, get a sentence
    translated as soon as its terminator arrives."""

    def __init__(self, target: str) -> None:
        self._target = target
        self._buffer = ""

    def feed(self, chunk: str) -> List[str]:
        """Feeds a chunk; returns translations of any completed sentences."""
        self._buffer += chunk
        output: List[str] = []
        while True:
            match = re.search(r"[.!?。！？]", self._buffer)
            if not match:
                break
            end = match.end()
            sentence = self._buffer[:end]
            self._buffer = self._buffer[end:]
            if sentence.strip():
                output.append(translate_text(sentence, self._target).translation)
        return output

    def flush(self) -> str:
        """Flushes any remaining text (no terminator required)."""
        remainder = self._buffer
        self._buffer = ""
        if remainder.strip():
            return translate_text(remainder, self._target).translation
        return ""


@dataclass
class Utterance:
    """One recognized span of audio: start/end seconds, the matched label
    ("" = unknown) and the DTW distance."""

    start: float
    end: float
    label: str
    distance: float


class SpeechRecognizer:
    """Small-vocabulary command recognizer over raw mono PCM: enroll
    templates, transcribe utterances via energy-VAD segmentation +
    nearest-template band-constrained DTW. Features per frame: [energy, ZCR,
    8 log-spaced Goertzel tone bins], peak-normalized per dimension."""

    FRAME_SIZE_MS = 25
    FRAME_HOP_MS = 10
    MAX_FRAMES = 60
    DTW_BAND = 12

    def __init__(self) -> None:
        self._templates: Dict[str, List[List[List[float]]]] = {}
        self.threshold = 0.55

    def enroll(self, label: str, samples: Sequence[float], rate: int) -> int:
        """Enrolls a clip as one or more templates for a label (the clip runs
        through the same VAD segmentation transcription uses)."""
        added = 0
        for _start, _end, chunk in self._vad_split(samples, rate):
            features = self._normalize(self._frame_features(chunk, rate))
            if features:
                self._templates.setdefault(label, []).append(features)
                added += 1
        if added == 0:
            features = self._normalize(self._frame_features(list(samples), rate))
            if not features:
                raise ValueError(f"enroll('{label}'): clip too short for features")
            self._templates.setdefault(label, []).append(features)
            added = 1
        return len(self._templates[label])

    def labels(self) -> List[str]:
        """Enrolled labels, sorted."""
        return sorted(self._templates)

    def transcribe(self, samples: Sequence[float], rate: int) -> List[Utterance]:
        """Segments the clip and labels each utterance ("" = unknown)."""
        output: List[Utterance] = []
        for start_s, end_s, chunk in self._vad_split(samples, rate):
            features = self._normalize(self._frame_features(chunk, rate))
            best_label = ""
            best_distance = math.inf
            for label, temps in self._templates.items():
                for template in temps:
                    distance = self._dtw_distance(features, template)
                    if distance < best_distance:
                        best_distance = distance
                        best_label = label
            if best_distance > self.threshold:
                best_label = ""
            output.append(Utterance(round(start_s, 2), round(end_s, 2),
                                    best_label, round(best_distance, 3)))
        return output

    def transcript(self, samples: Sequence[float], rate: int) -> str:
        """Utterances joined as a text transcript (unknown spans as [?])."""
        return " ".join(u.label or "[?]" for u in self.transcribe(samples, rate))

    # ------------------------------------------------------------------ internals
    def _vad_split(self, samples: Sequence[float], rate: int
                   ) -> Iterable[Tuple[float, float, List[float]]]:
        frame = max(1, rate * self.FRAME_SIZE_MS // 1000)
        hop = max(1, rate * self.FRAME_HOP_MS // 1000)
        if len(samples) < frame:
            return
        energies = []
        for start in range(0, len(samples) - frame + 1, hop):
            window = samples[start:start + frame]
            energies.append(math.sqrt(sum(x * x for x in window) / frame))
        floor = 0.35 * (max(energies) if energies else 0.0)
        seg_start: Optional[int] = None
        for i, energy in enumerate(energies):
            if energy >= floor and seg_start is None:
                seg_start = i
            elif energy < floor and seg_start is not None:
                start_frame = seg_start
                seg_start = None
                if (i - start_frame) * self.FRAME_HOP_MS / 1000.0 < 0.08:
                    continue
                start_i = start_frame * hop
                end_i = min(len(samples), i * hop + frame)
                yield (start_frame * self.FRAME_HOP_MS / 1000.0,
                       i * self.FRAME_HOP_MS / 1000.0,
                       list(samples[start_i:end_i]))
        if seg_start is not None:
            start_i = seg_start * hop
            yield (seg_start * self.FRAME_HOP_MS / 1000.0,
                   len(samples) / rate,
                   list(samples[start_i:]))

    def _frame_features(self, samples: Sequence[float], rate: int) -> List[List[float]]:
        frame = max(1, rate * self.FRAME_SIZE_MS // 1000)
        hop = max(1, rate * self.FRAME_HOP_MS // 1000)
        bins = [55.0 * (2200.0 / 55.0) ** (i / 7.0) for i in range(8)]
        features: List[List[float]] = []
        for start in range(0, len(samples) - frame + 1, hop):
            window = samples[start:start + frame]
            energy = 0.0
            zcr = 0
            for i, x in enumerate(window):
                energy += x * x
                if i > 0 and (window[i - 1] >= 0) != (x >= 0):
                    zcr += 1
            energy = math.sqrt(energy / frame)
            tones = [math.sqrt(max(0.0, self._goertzel(window, rate, f))) for f in bins]
            features.append([energy, zcr / frame, *tones])
        if len(features) > self.MAX_FRAMES:
            step = len(features) / self.MAX_FRAMES
            features = [features[int(i * step)] for i in range(self.MAX_FRAMES)]
        return features

    @staticmethod
    def _normalize(vector: List[List[float]]) -> List[List[float]]:
        if not vector:
            return vector
        dims = len(vector[0])
        scales = [max(1e-9, max(abs(frame[d]) for frame in vector)) for d in range(dims)]
        for frame in vector:
            for d in range(dims):
                frame[d] /= scales[d]
        return vector

    @staticmethod
    def _goertzel(samples: Sequence[float], rate: int, freq: float) -> float:
        w = 2.0 * math.pi * freq / rate
        coeff = 2.0 * math.cos(w)
        s1 = s2 = 0.0
        for x in samples:
            s0 = x + coeff * s1 - s2
            s2 = s1
            s1 = s0
        return s1 * s1 + s2 * s2 - coeff * s1 * s2

    def _dtw_distance(self, a: List[List[float]], b: List[List[float]]) -> float:
        n, m = len(a), len(b)
        if n == 0 or m == 0:
            return math.inf
        band = self.DTW_BAND
        dims = min(len(a[0]), len(b[0]))
        prev = [math.inf] * (m + 1)
        prev[0] = 0.0
        for i in range(1, n + 1):
            cur = [math.inf] * (m + 1)
            lo = max(1, i - band)
            hi = min(m, i + band)
            for j in range(lo, hi + 1):
                cost = math.sqrt(sum(
                    (a[i - 1][d] - b[j - 1][d]) ** 2 for d in range(dims)))
                cur[j] = cost + min(prev[j], prev[j - 1], cur[j - 1])
            prev = cur
        return prev[m] / (n + m)


class TranslationCapability(Capability):
    """Offline EN ↔ ES/FR/DE/ZH translation with honest coverage reporting."""

    name = "translation"
    description = "Translates EN↔ES/FR/DE/ZH via a phrasebook with coverage reporting."
    phase = "perceive"

    def __init__(self, recognizer: Optional[SpeechRecognizer] = None) -> None:
        self.recognizer = recognizer

    def can_handle(self, stimulus: Stimulus, ctx: Any = None) -> bool:
        text = stimulus.text or ""
        return bool(text) and _TEXT_TRIGGERS.search(text) is not None

    def handle(self, stimulus: Stimulus, ctx: Any = None) -> Optional[Percept]:
        text = stimulus.text or ""
        if not text or not _TEXT_TRIGGERS.search(text):
            return None
        target = parse_target(text)
        if target is None or not re.search(r"\btranslate\b", text, re.I):
            return None

        quoted = re.search("[\"“'](.+?)[\"”']", text)
        if quoted:
            payload = quoted.group(1)
        else:
            fallback = re.search(r"(?:translate)\s+(.+?)(?:\s+(?:to|into|in)\s+\w+|$)",
                                 text, re.I)
            payload = fallback.group(1) if fallback else text
        result = translate_text(payload, target)
        language = _LANGUAGE_NAMES.get(target, target)
        confidence = 0.9 if result.coverage >= 0.99 else 0.5 + result.coverage / 2
        note = "" if result.coverage >= 0.99 else \
            f" (coverage {result.coverage:.0%}; [bracketed] words are unknown)"
        if ctx is not None:
            ctx.scratch["translation.result"] = result
        return Percept(modality="translation",
                       description=f"Translation to {language}: {result.translation}{note}",
                       confidence=confidence,
                       attributes={"result": result})
