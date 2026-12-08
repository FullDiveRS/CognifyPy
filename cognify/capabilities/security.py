"""Cyber security — DEFENSIVE audit tooling.

A faithful port of the C# ``Cognify.Security`` pack: vulnerability patterns
in code, password strength, and log anomaly screening. This capability
reviews code or logs you already have, flags risky patterns with a fix for
each, scores password strength, and summarizes suspicious activity in
auth-style logs. It does not attack, exploit, bypass or evade anything.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..core.stimulus import Stimulus
from .base import Capability, Percept

_TRIGGERS = re.compile(
    r"\b(audit|security|vulnerab\w*|secure|sanitize|password strength|passwords?|"
    r"credentials?|secrets?|log analysis|suspicious|brute ?force)\b", re.I)
_AUDIT_WORD = re.compile(r"\b(audit|security|vulnerab|secure|sanitize)\b", re.I)
_STRENGTH_WORD = re.compile(r"\bstrength\b", re.I)

# (rule id, severity, pattern, message, fix)
_CODE_RULES: Tuple[Tuple[str, str, re.Pattern, str, str], ...] = (
    ("SQLI-CONCAT", "high",
     re.compile(r"(SELECT|INSERT|UPDATE|DELETE)[^\n]*(\+\s*\w+|%s?\s*%\s*\w*|\{.*\}\.format|f\"[^\"]*\{)", re.I),
     "SQL built by string concatenation/formatting",
     "use parameterized queries (placeholders + bound arguments)"),
    ("EVAL-USE", "high",
     re.compile(r"\b(eval|exec)\s*\("),
     "eval/exec executes arbitrary input as code",
     "parse strictly (json/ast.literal_eval) or dispatch via a lookup table"),
    ("SHELL-TRUE", "high",
     re.compile(r"shell\s*=\s*True"),
     "subprocess with shell=True enables command injection",
     "pass an argument list and shell=False; validate inputs"),
    ("OS-SYSTEM", "high",
     re.compile(r"\bos\.(system|popen)\s*\("),
     "os.system/os.popen runs a shell command line",
     "prefer Process.Start with an argument list, no shell"),
    ("PICKLE", "medium",
     re.compile(r"pickle\.loads?\s*\("),
     "pickle deserializes untrusted data into executable objects",
     "prefer JSON; restrict pickle to trusted, authenticated data only"),
    ("YAML-LOAD", "medium",
     re.compile(r"yaml\.load\s*\((?![^)]*Loader)"),
     "yaml.load without an explicit Loader is unsafe",
     "use yaml.safe_load"),
    ("HARDCRED", "high",
     re.compile(r"(password|passwd|secret|api[_-]?key|token|aws[_-]?access)\s*[=:]\s*[\"'][^\"']{6,}[\"']", re.I),
     "hardcoded credential in source",
     "move secrets to environment variables or a secret manager"),
    ("WEAK-HASH", "medium",
     re.compile(r"(md5|sha1)\s*\(.*(pass|pwd|secret|token|cred)", re.I),
     "MD5/SHA1 used for a password or secret",
     "use a slow KDF (argon2, scrypt, bcrypt, or PBKDF2 with many iterations)"),
    ("TLS-DISABLE", "high",
     re.compile(r"(CERT_NONE|verify\s*=\s*False|check_hostname\s*=\s*False|InsecureSkipVerify)"),
     "TLS verification disabled",
     "keep certificate verification on; pin expected certificates instead"),
    ("XSS-DOM", "medium",
     re.compile(r"(innerHTML\s*=|document\.write\s*\(|dangerouslySetInnerHTML|v-html)"),
     "unescaped HTML insertion (XSS sink)",
     "use textContent / template escaping; sanitize with a DOM purifier"),
    ("RAND-TOKEN", "low",
     re.compile(r"(token|secret|password)[^\n]*Random\(", re.I),
     "security token generated with a non-cryptographic RNG",
     "use RandomNumberGenerator / cryptographic randomness"),
)

_WEAK_FRAGMENTS = ("password", "123456", "qwerty", "letmein", "admin", "welcome",
                   "iloveyou", "monkey", "dragon", "summer", "winter")

_SEVERITY_RANK = {"high": 0, "medium": 1, "low": 2}
_SEVERITY_PENALTY = {"high": 18, "medium": 9, "low": 4}


@dataclass
class Vulnerability:
    """One flagged pattern with severity, location and a concrete fix."""

    rule_id: str
    severity: str
    line: int
    message: str
    fix: str


@dataclass
class PasswordReport:
    """Password strength verdict."""

    score: int
    entropy_bits: float
    length: int
    character_classes: int
    weak_fragment: Optional[str]
    verdict: str
    suggestions: List[str] = field(default_factory=list)


@dataclass
class LogReport:
    """Log screening result."""

    events: int
    failed_by_source: Dict[str, int]
    errors_by_path: Dict[str, int]
    findings: List[str]


def audit_code(code: str) -> List[Vulnerability]:
    """Scans code for the defensive rule set, severity-ranked, de-duplicated."""
    findings: List[Vulnerability] = []
    for i, line in enumerate(code.split("\n")):
        for rule_id, severity, pattern, message, fix in _CODE_RULES:
            if pattern.search(line):
                findings.append(Vulnerability(rule_id, severity, i + 1, message, fix))
    dedup: Dict[Tuple[str, int], Vulnerability] = {}
    for v in findings:
        dedup.setdefault((v.rule_id, v.line), v)
    return sorted(dedup.values(),
                  key=lambda v: (_SEVERITY_RANK.get(v.severity, 2), v.line))


def security_score(findings: List[Vulnerability]) -> int:
    """0-100 score: starts at 100, deducts per finding by severity."""
    penalty = sum(_SEVERITY_PENALTY.get(f.severity, 4) for f in findings)
    return max(0, 100 - penalty)


def password_strength(password: str) -> PasswordReport:
    """Scores a password: length, character classes, entropy bits, verdict —
    leetspeak spellings of weak fragments are caught too."""
    has_lower = re.search(r"[a-z]", password) is not None
    has_upper = re.search(r"[A-Z]", password) is not None
    has_digit = re.search(r"[0-9]", password) is not None
    has_symbol = re.search(r"[^a-zA-Z0-9]", password) is not None
    pool = (26 if has_lower else 0) + (26 if has_upper else 0) \
        + (10 if has_digit else 0) + (33 if has_symbol else 0)
    entropy = len(password) * math.log2(pool) if pool > 0 and password else 0.0
    normalized = (password.lower()
                  .replace("0", "o").replace("1", "i").replace("3", "e")
                  .replace("4", "a").replace("5", "s").replace("7", "t")
                  .replace("@", "a").replace("$", "s").replace("!", "i"))
    fragment = next((f for f in _WEAK_FRAGMENTS if f in normalized), None)
    classes = sum(1 for flag in (has_lower, has_upper, has_digit, has_symbol) if flag)
    score = 0
    if len(password) >= 8:
        score += 1
    if len(password) >= 12:
        score += 1
    if classes >= 3:
        score += 1
    if entropy >= 60:
        score += 1
    if fragment is not None:
        score = min(score, 1)
    verdicts = ("very weak", "weak", "fair", "strong", "very strong")
    suggestions: List[str] = []
    if len(password) < 12:
        suggestions.append("make it at least 12 characters")
    if classes < 3:
        suggestions.append("mix letters, digits and symbols")
    if fragment is not None:
        suggestions.append(f"avoid the guessable fragment '{fragment}'")
    if len(password) <= 8:
        suggestions.append("passphrases beat short passwords")
    return PasswordReport(score, entropy, len(password), classes, fragment,
                          verdicts[score], suggestions)


def _ip(line: str) -> Optional[str]:
    match = re.search(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b", line)
    return match.group(1) if match else None


def _path(line: str) -> Optional[str]:
    match = re.search(r"(?:GET|POST|PUT|DELETE)\s+(/\S*)", line)
    return match.group(1) if match else None


def audit_log(text: str) -> LogReport:
    """Screens an auth-style log: failed-login bursts per source (brute
    force), repeated 4xx/5xx per path."""
    events = 0
    failed_by_source: Dict[str, int] = {}
    errors_by_path: Dict[str, int] = {}
    findings: List[str] = []
    for line in text.split("\n"):
        if not line.strip():
            continue
        events += 1
        source = _ip(line)
        if source and re.search(r"(failed|invalid|denied|unauthorized|401|403)", line, re.I):
            failed_by_source[source] = failed_by_source.get(source, 0) + 1
        path = _path(line)
        if path and re.search(r"\b(4\d\d|5\d\d)\b", line):
            errors_by_path[path] = errors_by_path.get(path, 0) + 1
    for source, count in failed_by_source.items():
        if count >= 5:
            findings.append(f"brute-force pattern from {source}: {count} failed attempts")
    for path, count in errors_by_path.items():
        if count >= 5:
            findings.append(f"{count} repeated error responses on {path}")
    return LogReport(events, failed_by_source, errors_by_path, findings)


def _extract_code(text: str) -> Optional[str]:
    fence = re.search(r"```[a-zA-Z]*\n(.*?)```", text, re.S)
    if fence:
        return fence.group(1)
    codeish = re.compile(
        r"(def |class |import |from |const |var |let |function |os\.|eval\(|"
        r"exec\(|SELECT |INSERT |UPDATE |shell\s*=\s*True|pickle\.|yaml\.load|"
        r"innerHTML|Random\()", re.I | re.M)
    return text if len(codeish.findall(text)) >= 3 else None


def _extract_password(text: str) -> Optional[str]:
    if "password" not in text.lower():
        return None
    labeled = re.search(r"password(?:\s+is)?\s*[:=]?\s*(\S+)", text, re.I)
    if labeled:
        return labeled.group(1)
    quoted = re.search("[\"']([^\"']{4,})[\"']", text)
    return quoted.group(1) if quoted else None


def _extract_log(text: str) -> Optional[str]:
    fence = re.search(r"```[a-zA-Z]*\n(.*?)```", text, re.S)
    body = fence.group(1) if fence else text
    hits = sum(1 for line in body.split("\n")
               if re.search(r"(failed|invalid|denied|GET|POST|401|403|500)", line, re.I))
    return body if hits >= 2 else None


class SecurityCapability(Capability):
    """Defensive security audits: code rules, password strength, log screening."""

    name = "security"
    description = "Audits code and logs for risky patterns and scores password strength (defensive only)."
    phase = "perceive"

    def can_handle(self, stimulus: Stimulus, ctx: Any = None) -> bool:
        text = stimulus.text or ""
        return bool(text) and _TRIGGERS.search(text) is not None

    def handle(self, stimulus: Stimulus, ctx: Any = None) -> Optional[Percept]:
        text = stimulus.text or ""
        if not text or not _TRIGGERS.search(text):
            return None

        code = _extract_code(text)
        if code is not None and _AUDIT_WORD.search(text):
            findings = audit_code(code)
            score = security_score(findings)
            if ctx is not None:
                ctx.scratch["security.findings"] = findings
                ctx.scratch["security.score"] = score
            if findings:
                top = "; ".join(f"{v.rule_id} (line {v.line}, {v.severity})"
                                for v in findings[:6])
                description = (f"Security audit: score {score}/100, "
                               f"{len(findings)} finding(s). Top issues: {top}.")
            else:
                description = f"Security audit: score {score}/100 — no known risky patterns found."
            return Percept(modality="security", description=description,
                           confidence=0.85,
                           attributes={"findings": findings, "score": score})

        if len(text.split("\n")) <= 2 or _STRENGTH_WORD.search(text):
            pw = _extract_password(text)
            if pw:
                report = password_strength(pw)
                if ctx is not None:
                    ctx.scratch["security.password"] = report
                suggestion = (f". Suggestion: {report.suggestions[0]}."
                              if report.suggestions else ".")
                return Percept(
                    modality="security",
                    description=(f"Password: {report.verdict} ({report.score}/4, "
                                 f"~{report.entropy_bits:.1f} bits of entropy, "
                                 f"{report.length} chars)" + suggestion),
                    confidence=0.8,
                    attributes={"password": report})

        log = _extract_log(text)
        if log is not None:
            report = audit_log(log)
            if ctx is not None:
                ctx.scratch["security.log"] = report
            tail = (f"{len(report.findings)} finding(s): "
                    + "; ".join(report.findings[:4]) + "."
                    if report.findings else "No anomalies detected.")
            return Percept(modality="security",
                           description=f"Log screening: {report.events} events. {tail}",
                           confidence=0.75,
                           attributes={"log": report})
        return None
