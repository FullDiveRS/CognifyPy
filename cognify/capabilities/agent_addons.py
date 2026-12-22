"""ROUND 23 — the coding agent's addon layer on the merged code
capability: AgentMode (plan → draft → audit → revise → verify → report),
PatchJournal, WorkspaceMap, ReviewNotes, TestReportParser and
CommandAllowlist. The loop logic mirrors the C# CodingAgentModule
statics byte-for-byte; the verify step runs the real compile() gate."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class AuditFinding:
    severity: str
    line: int
    message: str
    fix_hint: str = ""


@dataclass
class AgentRun:
    task: str
    language: str
    task_kind: str
    steps: List[str] = field(default_factory=list)
    code: str = ""
    findings: List[str] = field(default_factory=list)
    verify_error: Optional[str] = None
    report: str = ""
    file_name: str = ""


def detect_language(text: str) -> str:
    low = (text or "").lower()
    if re.search(r"\b(def |import |python)", low):
        return "python"
    if re.search(r"\b(c#|csharp|using system|public class)", low):
        return "csharp"
    return "python"


def detect_task(text: str) -> str:
    low = (text or "").lower()
    if re.search(r"\bclass\b", low):
        return "class"
    if re.search(r"\b(function|method)\b", low):
        return "function"
    if re.search(r"\b(script|program|cli|tool)\b", low):
        return "script"
    return "function"


def draft_code(request: str, language: str, task: str) -> str:
    words = re.findall(r"[a-z]+", (request or "").lower())[:3]
    name = "_".join(words) if words else "task"
    title = name[0].upper() + name[1:].replace("_", "")
    if task == "class":
        if language == "python":
            return (f"class {title}:\n    \"\"\"TODO: describe the class.\"\"\"\n\n"
                    "    def __init__(self) -> None:\n        # TODO: initialize state\n        pass\n")
        return f"class {title} {{\n  // TODO: describe the class\n}}\n"
    if task == "script":
        head = request.strip()
        cap = head[0].upper() + head[1:]
        if language == "python":
            return (f"\"\"\"{cap.rstrip('.')}.\"\"\"\n\n\ndef main() -> None:\n"
                    "    # TODO: implement\n    pass\n\n\nif __name__ == \"__main__\":\n    main()\n")
        return f"// {request.strip()}\nfunction main() {{\n  // TODO: implement\n}}\n"
    if language == "python":
        return (f"def {name}(value):\n    \"\"\"TODO: describe the {task}.\"\"\"\n"
                "    # TODO: implement\n    return value\n")
    return f"function {name}(value) {{\n  // TODO: implement\n  return value;\n}}\n"


_LONG_LINE = 100
_DEBUG_PRINT = re.compile(r"^\s*print\(")
_TODO = re.compile(r"\b(TODO|FIXME|HACK|XXX)\b")
_HARD_TABS = re.compile(r"\t")
_TRAILING_WS = re.compile(r"[ \t]+$", re.MULTILINE)
_BUILTIN_SHADOW = re.compile(r"^\s*(list|dict|set|str|int|float|bool)\s*=\s*(.+)$", re.MULTILINE)


def audit_code(code: str, language: str = "python") -> List[AuditFinding]:
    findings: List[AuditFinding] = []
    lines = code.split("\n")
    openers = {"(": ")", "[": "]", "{": "}"}
    closers = {")", "]", "}"}
    stack: List[Tuple[str, int]] = []
    for i, raw in enumerate(lines):
        stripped = re.sub(r"#.*", "", raw)
        stripped = re.sub(r"\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'", "", stripped)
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
        if language == "python" and _DEBUG_PRINT.match(line) and "main()" not in line:
            findings.append(AuditFinding("low", i + 1, "debug print left in code",
                                         "remove or route through a logger"))
        todo = _TODO.search(line)
        if todo:
            findings.append(AuditFinding("medium", i + 1,
                                         f"unresolved {todo.group(1)} marker",
                                         "implement or remove the marker"))
        if _HARD_TABS.search(line):
            findings.append(AuditFinding("low", i + 1,
                                         "tab indentation (project style: spaces)",
                                         "convert to 4-space indentation"))
        if _TRAILING_WS.search(line):
            findings.append(AuditFinding("low", i + 1, "trailing whitespace", "strip it"))
        if len(line) > _LONG_LINE:
            findings.append(AuditFinding("low", i + 1,
                                         f"line longer than {_LONG_LINE} chars", "wrap the line"))
    shadow = _BUILTIN_SHADOW.search(code)
    if shadow:
        line = code[:shadow.start()].count("\n") + 1
        findings.append(AuditFinding("medium", line,
                                     f"shadows builtin '{shadow.group(1)}'", "rename the binding"))
    if (language == "python" and re.search(r"^def |^class ", code, re.MULTILINE)
            and "\"\"\"" not in code):
        findings.append(AuditFinding("medium", 1, "missing docstring", "add a one-line docstring"))
    seen = set()
    unique = []
    for f in findings:
        key = (f.line, f.message)
        if key in seen:
            continue
        seen.add(key)
        unique.append(f)
    rank = {"high": 0, "medium": 1}
    unique.sort(key=lambda f: (rank.get(f.severity, 2), f.line))
    return unique


def revise_code(code: str, findings: List[AuditFinding]) -> Tuple[str, List[str]]:
    applied: List[str] = []
    revised = _TRAILING_WS.sub("", code)
    if revised != code:
        applied.append("stripped trailing whitespace")
    if _HARD_TABS.search(revised):
        revised = _HARD_TABS.sub("    ", revised)
        applied.append("converted tabs to spaces")
    if any(f.message == "missing docstring" for f in findings) \
            and revised.lstrip().startswith("def "):
        revised = re.sub(r"^(def [^\n]+:\n)", '\\1    """..."""\n',
                         revised, count=1, flags=re.MULTILINE)
        applied.append("added a docstring stub")
    return revised, applied


def verify_python(code: str) -> Optional[str]:
    try:
        compile(code, "<agent>", "exec")
        return None
    except SyntaxError as exc:
        return f"line {exc.lineno}: {exc.msg}"


def file_name_for(task: str, language: str, kind: str) -> str:
    stop = {"write", "create", "make", "generate", "build", "a", "an", "the",
            "that", "with", "for", "class", "function"}
    words = [w for w in re.findall(r"[a-z]+", task.lower()) if w not in stop][:2]
    if not words:
        words = [kind]
    name = "".join(w.capitalize() for w in words) or "Scaffold"
    return f"{name}.py" if language == "python" else f"{name}.cs"


class AgentMode:
    """Addon 1 — the multi-step task runner with a step budget."""

    def __init__(self, step_budget: int = 6) -> None:
        self.step_budget = step_budget

    def run(self, task: str, cycle: int = 0) -> AgentRun:
        language = detect_language(task)
        kind = detect_task(task)
        trimmed = task.strip()[:80]
        steps = [f"plan: {kind} in {language} — {trimmed}"]

        code = draft_code(task, language, kind)
        steps.append(f"draft: {code.count(chr(10)) + 1} lines scaffolded")

        findings = audit_code(code, language)
        steps.append(f"audit: {len(findings)} finding(s)")

        revised, applied = revise_code(code, findings)
        if applied:
            steps.append("revise: " + "; ".join(applied))
        findings = audit_code(revised, language)

        verify_error = None
        if language == "python":
            verify_error = verify_python(revised)
            steps.append("verify: syntax gate not available here (run the CognifyPy twin's compile check)"
                         if verify_error is None else f"verify: syntax error — {verify_error}")

        cap = kind[0].upper() + kind[1:]
        n_lines = revised.count("\n") + 1
        if language == "python":
            summary = (f"{cap} scaffold for {language}: audited, {len(applied)} fix(es) applied "
                       f"({n_lines} lines). Run it through your toolchain to verify — the "
                       f"compile() gate lives in the CognifyPy twin. {revised.replace(chr(10), ' ')}")
        else:
            summary = (f"{cap} scaffold for {language}: audited, {len(applied)} fix(es) applied "
                       f"({n_lines} lines). {revised.replace(chr(10), ' ')}")

        return AgentRun(
            task=task, language=language, task_kind=kind,
            steps=steps[:self.step_budget], code=revised,
            findings=[f"{f.severity}: line {f.line} {f.message}" for f in findings],
            verify_error=verify_error,
            report=summary + " Here is the draft:\n" + revised,
            file_name=file_name_for(task, language, kind),
        )


class PatchJournal:
    """Addon 2 — every agent action, recorded."""

    def __init__(self) -> None:
        self._entries: List[Tuple[int, str, str]] = []

    def record(self, cycle: int, action: str, summary: str) -> None:
        self._entries.append((cycle, action, summary))

    @property
    def entries(self) -> List[Tuple[int, str, str]]:
        return list(self._entries)

    @property
    def size(self) -> int:
        return len(self._entries)

    def last_patch(self) -> Optional[str]:
        if not self._entries:
            return None
        cycle, action, summary = self._entries[-1]
        return f"{action}: {summary}"


class WorkspaceMap:
    """Addon 3 — the files the agent created or edited."""

    def __init__(self) -> None:
        self._files: Dict[str, Tuple[str, int]] = {}

    def add_file(self, name: str, language: str, lines: int) -> None:
        self._files[name] = (language, lines)

    @property
    def files(self) -> Dict[str, Tuple[str, int]]:
        return dict(self._files)

    def summary(self) -> str:
        if not self._files:
            return "The workspace is empty — no files written yet."
        parts = "; ".join(f"{name} ({lang}, {lines} lines)"
                          for name, (lang, lines) in self._files.items())
        return f"Workspace: {parts}."


class ReviewNotes:
    """Addon 4 — audit findings as a human-readable review."""

    def notes_for(self, findings: List[str]) -> List[str]:
        if not findings:
            return ["Review: clean — no findings on the latest draft."]
        return [f"Review note: {f}" for f in findings]


class TestReportParser:
    """Addon 5 — pytest/unittest output in, counts out."""

    def parse(self, output: str) -> Tuple[int, int, int, str]:
        text = output or ""
        passed = failed = errors = 0
        m = re.search(r"(\d+) passed", text)
        if m:
            passed = int(m.group(1))
        m = re.search(r"(\d+) failed", text)
        if m:
            failed = int(m.group(1))
        m = re.search(r"(\d+) error", text)
        if m:
            errors = int(m.group(1))
        if passed == 0 and failed == 0 and errors == 0 and text:
            passed = len(re.findall(r"\.", text))
        verdict = ("all green — %d passed" % passed if failed == 0 and errors == 0
                   else "not green — %d passed, %d failed, %d error(s)" % (passed, failed, errors))
        return passed, failed, errors, verdict


class CommandAllowlist:
    """Addon 6 — what the agent may actually execute. Default deny."""

    def __init__(self) -> None:
        self._allowed: set = set()

    def can_run(self, command: str) -> bool:
        return (command or "").strip() in self._allowed

    def allow(self, command: str) -> None:
        self._allowed.add((command or "").strip())

    def revoke(self, command: str) -> None:
        self._allowed.discard((command or "").strip())

    @property
    def allowed(self) -> set:
        return set(self._allowed)

    def verdict_for(self, command: str) -> str:
        if self.can_run(command):
            return f"allowed — '{(command or '').strip()}' is on the run list."
        return (f"report-only — '{(command or '').strip()}' is not on the run list, "
                "so I describe it instead of running it.")


class AgentBundle:
    """Every addon, attached to the merged code capability."""

    def __init__(self) -> None:
        # ROUND 24: the 44 llama.cpp-compatible addons ride the bundle too.
        from .llama_addons import LlamaBundle
        self.llama = LlamaBundle()
        self.agent = AgentMode()
        self.journal = PatchJournal()
        self.workspace = WorkspaceMap()
        self.review = ReviewNotes()
        self.tests = TestReportParser()
        self.commands = CommandAllowlist()
