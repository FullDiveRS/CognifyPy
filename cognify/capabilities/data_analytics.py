"""Data analytics: tables and text corpora in, spoken findings out.

A faithful port of the C# ``Cognify.DataAnalytics`` pack: CSV/TSV parsing
with delimiter sniffing, per-column statistics, Pearson correlations,
least-squares regression with r², z-score outliers — plus a frequency-keyed
summarizer for research-style documents. Pure standard library.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..core.stimulus import Stimulus
from .base import Capability, Percept

_TRIGGERS = re.compile(
    r"\b(analyz\w*|statistic\w*|correlation|regression|outlier\w*|trend\w*|mean|"
    r"average|summar(y|ize|ise)\b|insight\w*|dataset|data set)\b", re.I)

_OUTLIER_Z = 2.5
_SUMMARY_SENTENCES = 3

_STOP = {"the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "for",
         "is", "are", "was", "were", "it", "this", "that", "with", "as", "at",
         "by", "be", "from", "has", "have", "had", "not", "no"}


@dataclass
class ColumnReport:
    """Descriptive statistics for one column (serializable)."""

    name: str = ""
    kind: str = "empty"          # numeric | text | empty
    count: int = 0
    missing: int = 0
    unique: int = 0
    mean: float = 0.0
    median: float = 0.0
    std: float = 0.0             # sample standard deviation
    minimum: float = 0.0
    maximum: float = 0.0
    top_values: List[Tuple[str, int]] = field(default_factory=list)

    def describe(self) -> str:
        if self.kind == "numeric":
            return (f"{self.name}: n={self.count}, mean={self.mean:0.3g}, "
                    f"median={self.median:0.3g}, std={self.std:0.3g}, "
                    f"range=[{self.minimum:0.3g}, {self.maximum:0.3g}]")
        if self.kind == "text":
            top = ", ".join(f"{v}×{c}" for v, c in self.top_values[:3])
            return f"{self.name}: n={self.count} ({top})"
        return f"{self.name}: empty"


@dataclass
class TextSummary:
    """A document summary (keywords + chosen sentences)."""

    summary: str = ""
    keywords: List[str] = field(default_factory=list)
    sentences: int = 0
    words: int = 0


def _try_number(cell: str) -> Optional[float]:
    cleaned = cell.strip().replace(",", "").replace("%", "").replace("$", "")
    if not cleaned or cleaned in ("na", "n/a", "none", "null", "-"):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _table_body(text: str) -> str:
    fence = re.search(r"```[a-zA-Z]*\n(.*?)```", text, re.S)
    return fence.group(1).strip() if fence else text.strip()


def _parse_delimited(body: str, delim: str) -> List[List[str]]:
    """RFC-4180-ish split: quoted cells may contain delimiters and newlines."""
    rows: List[List[str]] = []
    cell: List[str] = []
    row: List[str] = []
    quoted = False
    i = 0
    while i < len(body):
        ch = body[i]
        if quoted:
            if ch == '"' and i + 1 < len(body) and body[i + 1] == '"':
                cell.append('"')
                i += 1
            elif ch == '"':
                quoted = False
            else:
                cell.append(ch)
        elif ch == '"':
            quoted = True
        elif ch == delim:
            row.append("".join(cell).strip())
            cell = []
        elif ch in "\n\r":
            if ch == "\r" and i + 1 < len(body) and body[i + 1] == "\n":
                i += 1
            if row or cell:
                row.append("".join(cell).strip())
                rows.append(row)
                row = []
                cell = []
        else:
            cell.append(ch)
        i += 1
    if row or cell:
        row.append("".join(cell).strip())
        rows.append(row)
    return rows


def parse_table(text: str) -> List[List[str]]:
    """Sniffs the delimiter and parses the best-fitting dialect into a header
    row plus data rows (chatter around the table is trimmed)."""
    body = _table_body(text)
    if not body.strip():
        return []
    best: Optional[List[List[str]]] = None
    for delim in (",", "\t", ";", "|"):
        try:
            rows = _parse_delimited(body, delim)
        except Exception:
            continue
        if len(rows) < 2:
            continue
        widths = [len(r) for r in rows]
        modal = max(set(widths), key=widths.count)
        if modal < 2:
            continue
        rows = [r for r in rows if len(r) == modal]
        if len(rows) < 2:
            continue
        if best is None or len(rows[0]) > len(best[0]):
            best = rows
    return best or []


def column_stats(header: Sequence[str], rows: List[List[str]], col: int) -> ColumnReport:
    """Descriptive statistics for one column."""
    name = header[col] if col < len(header) else f"col{col}"
    values = [r[col].strip() for r in rows if col < len(r) and r[col].strip()]
    report = ColumnReport(name=name, count=len(values),
                          missing=len(rows) - len(values),
                          unique=len(set(values)))
    if not values:
        return report
    numbers = [v for v in (_try_number(x) for x in values) if v is not None]
    if len(numbers) >= max(1, len(values) // 2):
        report.kind = "numeric"
        report.mean = sum(numbers) / len(numbers)
        ordered = sorted(numbers)
        mid = len(ordered) // 2
        report.median = (ordered[mid] if len(ordered) % 2 == 1
                         else (ordered[mid - 1] + ordered[mid]) / 2)
        if len(numbers) > 1:
            variance = sum((v - report.mean) ** 2 for v in numbers) / (len(numbers) - 1)
            report.std = math.sqrt(variance)
        report.minimum = ordered[0]
        report.maximum = ordered[-1]
    else:
        report.kind = "text"
        counts: Dict[str, int] = {}
        for v in values:
            counts[v] = counts.get(v, 0) + 1
        report.top_values = sorted(counts.items(), key=lambda kv: -kv[1])[:5]
    return report


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Pearson correlation in [-1, 1] (0 when undefined)."""
    n = min(len(xs), len(ys))
    if n < 2:
        return 0.0
    mx = sum(xs[:n]) / n
    my = sum(ys[:n]) / n
    cov = sxx = syy = 0.0
    for i in range(n):
        dx, dy = xs[i] - mx, ys[i] - my
        cov += dx * dy
        sxx += dx * dx
        syy += dy * dy
    if sxx <= 1e-12 or syy <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, cov / math.sqrt(sxx * syy)))


def linear_regression(xs: Sequence[float], ys: Sequence[float]) -> Tuple[float, float, float]:
    """Least-squares fit ys = slope*x + intercept; returns (slope, intercept, r²)."""
    n = min(len(xs), len(ys))
    if n < 2:
        return 0.0, 0.0, 0.0
    mx = sum(xs[:n]) / n
    my = sum(ys[:n]) / n
    sxy = sxx = 0.0
    for i in range(n):
        sxy += (xs[i] - mx) * (ys[i] - my)
        sxx += (xs[i] - mx) * (xs[i] - mx)
    slope = sxy / sxx if sxx > 1e-12 else 0.0
    r = pearson(xs, ys)
    return slope, my - slope * mx, r * r


def find_outliers(values: Sequence[float], z: float = _OUTLIER_Z) -> List[Tuple[int, float]]:
    """Indices whose z-score exceeds the threshold (default 2.5)."""
    if len(values) < 4:
        return []
    mean = sum(values) / len(values)
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
    if std <= 1e-12:
        return []
    return [(i, v) for i, v in enumerate(values) if abs((v - mean) / std) > z]


def _numeric_column(rows: List[List[str]], col: int) -> List[float]:
    return [v for v in (_try_number(r[col]) for r in rows if col < len(r))
            if v is not None]


def analyze_table(text: str) -> Dict[str, Any]:
    """Full table analysis: stats per column, correlations, regression of the
    last numeric column on the first, outliers."""
    rows = parse_table(text)
    if len(rows) < 2:
        return {"error": "no table found (need a header plus at least one row)"}
    header = [h.strip() for h in rows[0]]
    data = rows[1:]
    stats = [column_stats(header, data, c) for c in range(len(header))]
    numeric = [(s, i) for i, s in enumerate(stats) if s.kind == "numeric"]

    correlations: List[Tuple[str, str, float]] = []
    for a in range(len(numeric)):
        for b in range(a + 1, len(numeric)):
            xs = _numeric_column(data, numeric[a][1])
            ys = _numeric_column(data, numeric[b][1])
            correlations.append((header[numeric[a][1]], header[numeric[b][1]],
                                 pearson(xs, ys)))

    regression: Dict[str, Any] = {}
    if len(numeric) >= 2 and numeric[0][1] != numeric[-1][1]:
        slope, intercept, r2 = linear_regression(
            _numeric_column(data, numeric[0][1]),
            _numeric_column(data, numeric[-1][1]))
        regression = {"target": header[numeric[-1][1]],
                      "predictor": header[numeric[0][1]],
                      "slope": slope, "intercept": intercept, "r_squared": r2}

    outliers: Dict[str, List[int]] = {}
    for s, i in numeric:
        found = find_outliers(_numeric_column(data, i))
        if found:
            outliers[s.name] = [index for index, _ in found]

    return {"rows": len(data), "columns": len(header), "stats": stats,
            "correlations": correlations, "regression": regression,
            "outliers": outliers}


def _describe_table(report: Dict[str, Any]) -> str:
    if "error" in report:
        return report["error"]
    lines = [f"Table with {report['rows']} rows × {report['columns']} columns."]
    lines += [s.describe() for s in report["stats"]]
    correlations = report["correlations"]
    if correlations:
        lines.append("Correlations: " + ", ".join(
            f"{a}↔{b}: r={r:+0.2f}" for a, b, r in correlations))
    reg = report["regression"]
    if reg:
        lines.append(f"Regression: {reg['target']} ≈ {reg['slope']:0.3g}×{reg['predictor']}"
                     f" + {reg['intercept']:0.3g} (r²={reg['r_squared']:0.2f})")
    outs = report["outliers"]
    if outs:
        lines.append(f"Outliers (|z|>{_OUTLIER_Z}): " + ", ".join(
            f"{k}: rows {','.join(str(i) for i in v[:5])}" for k, v in outs.items()))
    return "\n".join(lines)


def summarize_text(text: str) -> TextSummary:
    """Research-style summary: keywords + top sentences by word frequency."""
    clean = re.sub(r"\s+", " ", text.strip())
    if not clean:
        return TextSummary()
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", clean) if s.strip()]
    words = re.findall(r"[a-z']+", clean.lower())
    freq: Dict[str, int] = {}
    for w in words:
        if w not in _STOP and len(w) > 2:
            freq[w] = freq.get(w, 0) + 1
    keywords = [w for w, _ in sorted(freq.items(), key=lambda kv: -kv[1])[:8]]
    scored: List[Tuple[float, int, str]] = []
    for i, sentence in enumerate(sentences):
        ws = re.findall(r"[a-z']+", sentence.lower())
        hits = [w for w in ws if w in freq]
        score = sum(freq[w] for w in hits) / len(hits) if hits else 0.0
        scored.append((score, i, sentence.strip()))
    chosen = sorted(scored, key=lambda s: (-s[0], s[1]))[:_SUMMARY_SENTENCES]
    chosen.sort(key=lambda s: s[1])
    return TextSummary(summary=" ".join(s for _, _, s in chosen),
                       keywords=keywords, sentences=len(sentences), words=len(words))


class DataAnalyticsCapability(Capability):
    """Turns tables and text corpora into findings, spoken as a reply."""

    name = "data_analytics"
    description = "Analyzes pasted tables (stats, correlations, regression, outliers) and summarizes documents."
    phase = "perceive"

    def can_handle(self, stimulus: Stimulus, ctx: Any = None) -> bool:
        return bool(_TRIGGERS.search(stimulus.text or ""))

    def handle(self, stimulus: Stimulus, ctx: Any = None) -> Optional[Percept]:
        text = stimulus.text or ""
        if not text or not _TRIGGERS.search(text):
            return None

        if len(parse_table(text)) >= 2:
            report = analyze_table(text)
            if ctx is not None:
                ctx.scratch["data_analytics.report"] = report
            confidence = 0.3 if "error" in report else (0.8 if report["rows"] >= 4 else 0.6)
            return Percept(modality="data-analytics",
                           description=_describe_table(report),
                           confidence=confidence,
                           attributes={"report": report})

        summary = summarize_text(text)
        if not summary.summary:
            return None
        if ctx is not None:
            ctx.scratch["data_analytics.summary"] = summary
        return Percept(
            modality="data-analytics",
            description=(f"Document: {summary.words} words, {summary.sentences} sentences. "
                         f"Key terms: {', '.join(summary.keywords[:6])}. "
                         f"Summary: {summary.summary}"),
            confidence=0.65,
            attributes={"summary": summary},
        )
