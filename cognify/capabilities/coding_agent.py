"""Agentic coding: the PLAN → DRAFT → AUDIT → REVISE → VERIFY loop.

A faithful port of the C# ``Cognify.CodingAgent`` pack — with one upgrade the
C# side explicitly defers to this twin: the VERIFY stage really compiles the
Python it drafted (``compile()``), so a scaffold that cannot parse is caught
before it reaches the user.

The audit runs static checks (string-aware bracket balance, shadowed
builtins, leftover debug prints, TODO markers, tab indentation, trailing
whitespace, long lines, missing docstrings), the revision applies the safe
mechanical fixes, and the whole trace rides along so the mind shows its work.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..core.stimulus import Stimulus
from .base import Capability, Percept

_TRIGGERS = re.compile(
    r"\b(write|create|build|implement|refactor|fix|generate)\b[^.]{0,60}"
    r"\b(function|method|class|script|program|module|api|helper|utility|"
    r"snippet|tool|algorithm|code)\b|\bcoding task\b|\bcode (review|audit)\b",
    re.I)

_DEBUG_PRINT = re.compile(r"^\s*(print\(|console\.log\()", )
_TODO_MARKER = re.compile(r"\b(TODO|FIXME|XXX|HACK)\b")
_HARD_TABS = re.compile(r"^\t+")
_TRAILING_WS = re.compile(r"[ \t]+$")
_BUILTIN_SHADOW = re.compile(r"\b(def|as)\s+(list|dict|str|int|float|set|type|id|input|sum|min|max)\b")
_LONG_LINE = 100

_SEVERITY_RANK = {"high": 0, "medium": 1, "low": 2}


@dataclass
class AuditFinding:
    """One audit finding with severity, location and an optional fix hint."""

    severity: str
    line: int
    message: str
    fix_hint: str = ""

    def as_line(self) -> str:
        base = f"{self.severity}: line {self.line} {self.message}"
        return f"{base} ({self.fix_hint})" if self.fix_hint else base


def detect_language(text: str) -> str:
    """Detects the requested language (python by default)."""
    if re.search(r"\b(python|py\b|def |import numpy|print\()", text, re.I):
        return "python"
    if re.search(r"\b(typescript|: string|: number|interface )", text, re.I):
        return "typescript"
    if re.search(r"\b(javascript|js\b|const |=>)", text, re.I):
        return "javascript"
    if re.search(r"\b(c#|csharp|using System|public class)", text, re.I):
        return "csharp"
    return "python"


def detect_task(text: str) -> str:
    """Detects the artifact kind: class, function or script."""
    if re.search(r"\bclass\b", text, re.I):
        return "class"
    if re.search(r"\b(function|method)\b", text, re.I):
        return "function"
    if re.search(r"\b(script|program|cli|tool)\b", text, re.I):
        return "script"
    return "function"


def draft_code(request: str, language: str, task: str) -> str:
    """Produces the scaffold the audit loop will polish."""
    words = re.findall(r"[a-z]+", request.lower())[:3]
    name = "_".join(words) if words else "task"
    title = name[0].upper() + name[1:].replace("_", "")
    if task == "class":
        if language == "python":
            return (f"class {title}:\n    \"\"\"TODO: describe the class.\"\"\"\n\n"
                    "    def __init__(self) -> None:\n        # TODO: initialize state\n        pass\n")
        return f"class {title} {{\n  // TODO: describe the class\n}}\n"
    if task == "script":
        trimmed = request.strip()
        if language == "python":
            doc = trimmed[0].upper() + trimmed[1:].rstrip(".") if trimmed else "A script."
            return (f'"""{doc}."""\n\n\ndef main() -> None:\n    # TODO: implement\n'
                    '    pass\n\n\nif __name__ == "__main__":\n    main()\n')
        return f"// {request.strip()}\nfunction main() {{\n  // TODO: implement\n}}\n"
    if language == "python":
        return (f"def {name}(value):\n    \"\"\"TODO: describe the {task}.\"\"\"\n"
                "    # TODO: implement\n    return value\n")
    return f"function {name}(value) {{\n  // TODO: implement\n  return value;\n}}\n"


def audit_code(code: str, language: str = "python") -> List[AuditFinding]:
    """Static audit: correctness-adjacent checks, severity-ranked."""
    findings: List[AuditFinding] = []
    lines = code.split("\n")

    # String/comment-aware bracket balance (same scanner as the C# module:
    # strings and comments are stripped BEFORE counting brackets).
    openers = {"(": ")", "[": "]", "{": "}"}
    closers = {")", "]", "}"}
    stack: List[Tuple[str, int]] = []
    for i, line in enumerate(lines):
        stripped = re.sub(r"#.*", "", line)
        stripped = re.sub(r'"(?:\\.|[^"\\])*"', "", stripped)
        stripped = re.sub(r"'(?:\\.|[^'\\])*'", "", stripped)
        for ch in stripped:
            if ch in openers:
                stack.append((ch, i + 1))
            elif ch in closers:
                if not stack or openers[stack[-1][0]] != ch:
                    findings.append(AuditFinding("high", i + 1, f"unbalanced '{ch}'"))
                    stack.clear()
                    break
                stack.pop()
    for opener, line in stack:
        findings.append(AuditFinding("high", line, f"unclosed '{opener}'"))

    for i, line in enumerate(lines):
        if (language == "python" and _DEBUG_PRINT.match(line)
                and "main()" not in line):
            findings.append(AuditFinding("low", i + 1, "debug print left in code",
                                         "remove or route through a logger"))
        todo = _TODO_MARKER.search(line)
        if todo:
            findings.append(AuditFinding("medium", i + 1,
                                         f"unresolved {todo.group(1)} marker",
                                         "implement or remove the marker"))
        if _HARD_TABS.match(line):
            findings.append(AuditFinding("low", i + 1,
                                         "tab indentation (project style: spaces)",
                                         "convert to 4-space indentation"))
        if _TRAILING_WS.search(line):
            findings.append(AuditFinding("low", i + 1, "trailing whitespace", "strip it"))
        if len(line) > _LONG_LINE:
            findings.append(AuditFinding("low", i + 1,
                                         f"line longer than {_LONG_LINE} chars",
                                         "wrap the line"))

    shadow = _BUILTIN_SHADOW.search(code)
    if shadow:
        line = code[: shadow.start()].count("\n") + 1
        findings.append(AuditFinding("medium", line,
                                     f"shadows builtin '{shadow.group(2)}'",
                                     "rename the binding"))
    if (language == "python" and re.search(r"^def |^class ", code, re.M)
            and '"""' not in code):
        findings.append(AuditFinding("medium", 1, "missing docstring",
                                     "add a one-line docstring"))

    dedup: Dict[Tuple[int, str], AuditFinding] = {}
    for f in findings:
        dedup.setdefault((f.line, f.message), f)
    return sorted(dedup.values(),
                  key=lambda f: (_SEVERITY_RANK.get(f.severity, 2), f.line))


def revise_code(code: str, findings: List[AuditFinding]) -> Tuple[str, List[str]]:
    """One automatic repair pass: trailing whitespace, tabs, docstring stub."""
    applied: List[str] = []
    revised = _TRAILING_WS.sub("", code)
    if revised != code:
        applied.append("stripped trailing whitespace")
    if _HARD_TABS.search(revised):
        revised = _HARD_TABS.sub("    ", revised)
        applied.append("converted tabs to spaces")
    if (any(f.message == "missing docstring" for f in findings)
            and revised.lstrip().startswith("def ")):
        revised = re.sub(r"^(def [^\n]+:\n)", r'\1    """..."""\n', revised, count=1, flags=re.M)
        applied.append("added a docstring stub")
    return revised, applied


def verify_python(code: str) -> Optional[str]:
    """Compiles Python code; None when it compiles, error text otherwise.

    This is the twin half of the C# pack's VERIFY stage: Cognify (C#)
    explicitly defers this gate to CognifyPy.
    """
    try:
        compile(code, "<cognify-draft>", "exec")
        return None
    except SyntaxError as exc:
        return f"line {exc.lineno}: {exc.msg}"


class CodingAgentCapability(Capability):
    """Plans, drafts, audits, revises and verifies code before handing it over."""

    name = "coding_agent"
    description = "Plans, writes, audits and repairs code (PLAN→DRAFT→AUDIT→REVISE→VERIFY)."
    phase = "perceive"

    def can_handle(self, stimulus: Stimulus, ctx: Any = None) -> bool:
        return bool(_TRIGGERS.search(stimulus.text or ""))

    def handle(self, stimulus: Stimulus, ctx: Any = None) -> Optional[Percept]:
        text = stimulus.text or ""
        if not text or not _TRIGGERS.search(text):
            return None

        language = detect_language(text)
        task = detect_task(text)
        trimmed = text.strip()[:80]
        trace: List[str] = [f"plan: {task} in {language} — {trimmed}"]

        code = draft_code(text, language, task)
        trace.append(f"draft: {len(code.splitlines())} lines scaffolded")

        findings = audit_code(code, language)
        trace.append(f"audit: {len(findings)} finding(s)")

        revised, applied = revise_code(code, findings)
        if applied:
            trace.append("revise: " + "; ".join(applied))
        findings = audit_code(revised, language)

        verify_error: Optional[str] = None
        if language == "python":
            verify_error = verify_python(revised)
            trace.append("verify: compile() OK" if verify_error is None
                         else f"verify: syntax error — {verify_error}")

        task_title = task[0].upper() + task[1:]
        summary = (f"{task_title} scaffold for {language}: audited, "
                   f"{len(applied)} fix(es) applied ({len(code.splitlines())} lines). "
                   + ("The compile() gate passed."
                      if verify_error is None and language == "python" else "")
                   ).rstrip() + (f" Syntax error remains: {verify_error}"
                                 if verify_error else "")
        if ctx is not None:
            ctx.scratch["coding_agent.trace"] = trace
            ctx.scratch["coding_agent.code"] = revised
            ctx.scratch["coding_agent.findings"] = [f.as_line() for f in findings]

        return Percept(
            modality="coding-agent",
            description=summary + " Here is the draft:\n" + revised,
            confidence=0.85 if verify_error is None else 0.5,
            attributes={"trace": trace, "code": revised,
                        "findings": [f.as_line() for f in findings]},
        )
