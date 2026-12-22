"""Code capability: real AST analysis, linting, and template generation."""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..core.stimulus import Stimulus
from .base import Capability, CodePercept

LANG_HINTS: List[Tuple[str, List[str]]] = [
    ("python", ["def ", "import ", "from ", "print(", "elif", "__name__", "self.", ":"]),
    ("javascript", ["function ", "const ", "let ", "=>", "console.log", "var "]),
    ("c#", ["using ", "namespace ", "public class", "Console.WriteLine", "static void"]),
    ("java", ["public class", "System.out.println", "static void main"]),
    ("sql", ["select ", "from ", "where ", "insert into", "create table"]),
    ("json", ["{", "}", ":"]),
]

_GENERATORS: List[Tuple[List[str], str, str]] = [
    (["add", "sum", "plus"], "add_numbers",
     'def add_numbers(a, b):\n    """Return the sum of a and b."""\n    return a + b'),
    (["reverse", "backwards"], "reverse_string",
     'def reverse_string(s):\n    """Return s reversed."""\n    return s[::-1]'),
    (["palindrome"], "is_palindrome",
     'def is_palindrome(s):\n    """Return True if s reads the same both ways."""\n'
     '    s = s.lower().replace(" ", "")\n    return s == s[::-1]'),
    (["fibonacci", "fib"], "fibonacci",
     'def fibonacci(n):\n    """Return the n-th Fibonacci number (0-indexed)."""\n'
     '    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a'),
    (["prime"], "is_prime",
     'def is_prime(n):\n    """Return True if n is a prime number."""\n'
     '    if n < 2:\n        return False\n'
     '    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n'
     '    return True'),
    (["count", "words"], "count_words",
     'def count_words(text):\n    """Count whitespace-separated words in text."""\n'
     '    return len(text.split())'),
    (["factorial"], "factorial",
     'def factorial(n):\n    """Return n! for non-negative integers."""\n'
     '    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result'),
    (["maximum", "max", "largest", "biggest"], "find_max",
     'def find_max(values):\n    """Return the largest value in a non-empty list."""\n'
     '    best = values[0]\n    for v in values[1:]:\n        if v > best:\n            best = v\n    return best'),
    (["average", "mean"], "average",
     'def average(values):\n    """Return the arithmetic mean of a list."""\n'
     '    return sum(values) / len(values) if values else 0'),
    (["greet", "hello", "welcome"], "greet",
     'def greet(name):\n    """Return a friendly greeting."""\n    return f"Hello, {name}!"'),
    (["sort", "order"], "sort_values",
     'def sort_values(values):\n    """Return a new sorted list (ascending)."""\n'
     '    return sorted(values)'),
    (["capitalize", "title"], "capitalize_words",
     'def capitalize_words(text):\n    """Capitalize each word in text."""\n'
     '    return " ".join(w.capitalize() for w in text.split())'),
]


@dataclass
class CodeAnalysis:
    language: str = "unknown"
    lines: int = 0
    functions: List[Dict[str, Any]] = field(default_factory=list)
    classes: List[str] = field(default_factory=list)
    imports: List[str] = field(default_factory=list)
    issues: List[str] = field(default_factory=list)
    quality: int = 100

    def summary(self) -> str:
        if self.language == "python" and self.functions:
            fn_names = ", ".join(f["name"] for f in self.functions[:3])
            return (f"Python code with {len(self.functions)} function(s) "
                    f"({fn_names}), quality {self.quality}/100.")
        return (f"{self.language} code, {self.lines} lines, "
                f"quality {self.quality}/100.")


def detect_language(code: str) -> str:
    for lang, hints in LANG_HINTS:
        hits = sum(1 for h in hints if h in code)
        if hits >= 2:
            return lang
    return "unknown"


def analyze_python(code: str) -> CodeAnalysis:
    """Genuine AST-based analysis + lightweight lint for Python code."""
    result = CodeAnalysis(language="python", lines=len(code.splitlines()))
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        result.issues.append(f"syntax error: {exc.msg} (line {exc.lineno})")
        result.quality = max(0, 60 - 10 * len(result.issues))
        return result

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = [a.arg for a in node.args.args]
            has_doc = ast.get_docstring(node) is not None
            result.functions.append({"name": node.name, "args": args,
                                     "docstring": has_doc,
                                     "lines": (node.end_lineno or node.lineno) - node.lineno + 1})
            if not has_doc:
                result.issues.append(f"function '{node.name}' has no docstring")
        elif isinstance(node, ast.ClassDef):
            result.classes.append(node.name)
        elif isinstance(node, ast.Import):
            result.imports += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            result.imports.append(node.module or ".")
        elif isinstance(node, ast.ExceptHandler) and node.type is None:
            result.issues.append("bare 'except:' — catch specific exceptions")
        elif isinstance(node, ast.arguments):
            for default in node.defaults:
                if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                    result.issues.append("mutable default argument")

    for i, line in enumerate(code.splitlines(), 1):
        if len(line) > 100:
            result.issues.append(f"line {i} exceeds 100 characters")
        if line.rstrip() != line:
            result.issues.append(f"line {i} has trailing whitespace")

    result.quality = max(0, 100 - 12 * len(result.issues))
    return result


class CodeCapability(Capability):
    """Detects, analyzes, explains, and generates small pieces of code."""

    name = "code"
    description = "Understands and writes small programs (real AST analysis)."
    phase = "perceive"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # ROUND 23: the merged coding-agent addon bundle.
        from .agent_addons import AgentBundle
        self.addons = AgentBundle()

    # ROUND 23 — agent mode: run a full task (plan, draft, audit, revise,
    # verify, report). Every run is recorded in the journal and its file in
    # the workspace map.
    def run_task(self, task: str, cycle: int = 0):
        run = self.addons.agent.run(task, cycle)
        self.addons.journal.record(cycle, "agent-run",
                                   f"{run.task_kind} in {run.language} — {len(run.steps)} step(s)")
        self.addons.workspace.add_file(run.file_name, run.language,
                                       run.code.count("\n") + 1)
        return run

    def can_handle(self, stimulus: Stimulus, ctx=None) -> bool:
        text = stimulus.text or ""
        if stimulus.modality.value == "code":
            return True
        wants_generation = re.search(
            r"\b(write|create|generate|make)\b.*\b(function|program|code|script)\b", text, re.I)
        wants_analysis = "```" in text or self._looks_like_code(text)
        return bool(wants_generation or wants_analysis)

    def handle(self, stimulus: Stimulus, ctx=None) -> Optional[CodePercept]:
        text = stimulus.text or ""
        gen = re.search(
            r"(?:write|create|generate|make)\s+(?:me\s+)?(?:a\s+)?(?:function|program|script)?"
            r"[^a-z]*?(?:that\s+)?([\w \-]+)", text, re.I)
        if gen and re.search(r"\b(write|create|generate|make)\b.*\b(function|program|code|script)\b",
                             text, re.I):
            # An explicitly named non-Python language routes to the multi-language
            # scaffold backend (C#, JavaScript, TypeScript, SQL — five dialects);
            # without one the Python template flow answers as before.
            request = parse_code_request(text, preferred_language="python")
            if request and request["language"] != "python" and request["language"] != "unknown":
                result = generate_scaffold(request["description"], request["kind"],
                                           request["language"])
                display = language_display_name(result["language"])
                return CodePercept(
                    description=(f"I wrote a {display} scaffold for "
                                 f"\"{request['description']}\": " + " ".join(result["notes"])),
                    confidence=0.8, kind="generation", language=result["language"],
                    details={"code": result["source"], "function": result["name"],
                             "explanation": "a scaffold — replace the TODOs with real logic"},
                )
            code, name, explanation = self.generate(gen.group(1).strip(" .?!"))
            return CodePercept(
                description=f"I wrote a Python function '{name}': {explanation}",
                confidence=0.8, kind="generation", language="python",
                details={"code": code, "function": name, "explanation": explanation},
            )

        # Fenced blocks (``` or ~~~) are analyzed line by line with the
        # string-aware analyzer and the fence's language; unfenced text keeps
        # the classic path.
        fenced = extract_fenced_blocks(text)
        if fenced:
            analyses = [self._analyze_snippet(source, lang)
                        for source, lang in fenced]
            if len(analyses) == 1:
                language, summary, findings = analyses[0]
                return CodePercept(
                    description=f"Analyzed {language} code: {summary}",
                    confidence=0.75, kind="analysis", language=language,
                    details={"lines": None, "findings": findings},
                )
            return CodePercept(
                description=(f"Analyzed {len(fenced)} snippets ("
                             + ", ".join(a[0] for a in analyses) + "): "
                             + "; ".join(a[1] for a in analyses)),
                confidence=0.75, kind="analysis", language=analyses[0][0],
                details={"snippets": len(fenced),
                         "languages": [a[0] for a in analyses],
                         "findings": [f for a in analyses for f in a[2]]},
            )

        code_block = self._extract_block(text)
        lang = detect_language(code_block)
        if lang == "python":
            analysis = analyze_python(code_block)
        else:
            analysis = self._heuristic_analysis(code_block, lang)
        return CodePercept(
            description=f"Analyzed {lang} code: {analysis.summary()}",
            confidence=0.75 if lang != "unknown" else 0.4,
            kind="analysis", language=lang,
            details={"lines": analysis.lines,
                     "functions": [f["name"] for f in analysis.functions],
                     "classes": analysis.classes, "imports": analysis.imports,
                     "issues": analysis.issues, "quality": analysis.quality},
        )

    def _analyze_snippet(self, code: str, lang_hint: Optional[str]
                         ) -> Tuple[str, str, List[str]]:
        """Analyzes one snippet with the string-aware analyzer; returns
        (language, one-line summary, findings)."""
        metrics = analyze_code(code, language=lang_hint)
        verdict = ("Nothing to complain about." if not metrics.findings
                   else " ".join(metrics.findings[:3]))
        return (metrics.language, metrics.summarize() + " " + verdict,
                metrics.findings)

    # ------------------------------------------------------------------ generation
    def generate(self, spec: str) -> Tuple[str, str, str]:
        """Match a spec like 'add two numbers' to a template."""
        spec_l = spec.lower()
        best, best_score = None, 0
        for keywords, name, code in _GENERATORS:
            score = sum(1 for k in keywords if k in spec_l)
            if score > best_score:
                best, best_score = (name, code), score
        if best is None:
            name = re.sub(r"\W+", "_", spec.strip())[:30] or "task"
            code = (f'def {name}(input):\n    """TODO: {spec}"""\n'
                    f'    raise NotImplementedError')
            return code, name, "a starting stub for your task"
        doc_parts = best[1].split('"""')
        explanation = doc_parts[1].strip().rstrip(".") if len(doc_parts) > 1 else "does the job"
        return best[1], best[0], explanation

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _extract_block(text: str) -> str:
        m = re.search(r"```(?:\w+)?\s*\n(.*?)```", text, re.S)
        if m:
            return m.group(1)
        return text

    @staticmethod
    def _looks_like_code(text: str) -> bool:
        markers = ["def ", "import ", "return ", "class ", "function", "const ",
                   "public ", "{", "}", ";", "=>", ": "]
        hits = sum(1 for m in markers if m in text)
        newlines = text.count("\n")
        return hits >= 3 and (newlines >= 2 or text.strip().startswith(("def", "class")))

    @staticmethod
    def _heuristic_analysis(code: str, lang: str) -> CodeAnalysis:
        result = CodeAnalysis(language=lang or "unknown", lines=len(code.splitlines()))
        result.functions = [{"name": m, "args": [], "docstring": False, "lines": 0}
                            for m in re.findall(r"(?:def|function)\s+(\w+)", code)]
        result.classes = re.findall(r"class\s+(\w+)", code)
        result.imports = re.findall(r"(?:import|using|#include)\s+([\w.<>]+)", code)
        for i, line in enumerate(code.splitlines(), 1):
            if len(line) > 100:
                result.issues.append(f"line {i} exceeds 100 characters")
        result.quality = max(0, 100 - 12 * len(result.issues))
        return result


# ======================================================================
# Code tools parity: language registry, SQL dialects, the string-aware
# analyzer, scaffolds and fence parsing (mirrors the C# Code round).
# ======================================================================
from dataclasses import dataclass as _dataclass
from enum import Enum as _Enum


class SqlDialect(_Enum):
    """SQL flavor a generated query is written for."""

    POSTGRES = "postgres"
    MYSQL = "mysql"
    SQLITE = "sqlite"
    SQLSERVER = "sqlserver"
    ORACLE = "oracle"


_LANGUAGE_ALIASES = {
    "c#": "csharp", "csharp": "csharp", "cs": "csharp",
    "py": "python", "python": "python", "python3": "python",
    "js": "javascript", "javascript": "javascript", "node": "javascript",
    "ecmascript": "javascript",
    "ts": "typescript", "typescript": "typescript",
    "postgres": "sql", "postgresql": "sql", "mysql": "sql", "sqlite": "sql",
    "plsql": "sql",
}


def normalize_language(language: Optional[str]) -> str:
    """Canonical name for a language alias ("c#" -> "csharp"); unknown names
    come back lower-cased."""
    name = (language or "").strip().lower().replace(" ", "").replace("-", "")
    return _LANGUAGE_ALIASES.get(name, name)


def is_supported_language(language: Optional[str]) -> bool:
    """True for the languages the template backend scaffolds natively."""
    return normalize_language(language) in ("csharp", "python", "javascript", "typescript", "sql")


def language_extension(language: Optional[str]) -> str:
    """Usual file extension for a language (".cs", ".py", ...; ".txt" unknown)."""
    return {
        "csharp": ".cs", "python": ".py", "javascript": ".js", "typescript": ".ts",
        "sql": ".sql", "java": ".java", "go": ".go", "rust": ".rs",
        "cpp": ".cpp", "c++": ".cpp", "c": ".cpp", "ruby": ".rb", "php": ".php",
        "bash": ".sh", "shell": ".sh", "html": ".html", "css": ".css",
        "json": ".json", "yaml": ".yaml",
    }.get(normalize_language(language), ".txt")


def language_display_name(language: Optional[str]) -> str:
    """Display name ("C#" rather than "csharp")."""
    name = normalize_language(language)
    if name in ("csharp",):
        return "C#"
    if name in ("javascript",):
        return "JavaScript"
    if name in ("typescript",):
        return "TypeScript"
    if name in ("go",):
        return "Go"
    if name in ("rust",):
        return "Rust"
    if name in ("cpp",):
        return "C++"
    if not name:
        return "unknown"
    return name[0].upper() + name[1:]


def uses_hash_comments(language: str) -> bool:
    """Languages whose lines are commented with '#' (everywhere, not just directives)."""
    return normalize_language(language) in ("python", "ruby", "bash", "shell", "yaml",
                                            "toml", "r", "make", "perl")


# ------------------------------------------------------------------ SQL dialects
_SQL_SERVER_WORDS = re.compile(r"\b(sql\s*server|mssql|t\s*-?\s*sql|transact)\b", re.I)
_MYSQL_WORDS = re.compile(r"\b(mysql|maria\s?db)\b", re.I)
_SQLITE_WORDS = re.compile(r"\bsqlite\b", re.I)
_ORACLE_WORDS = re.compile(r"\b(oracle|pl\s*/?\s*sql)\b", re.I)

#: Every engine name a request may mention (also PostgreSQL); removed before an
#: identifier is derived.
SQL_ENGINE_WORDS = re.compile(
    r"\b(sql\s*server|mssql|t\s*-?\s*sql|transact|mysql|maria\s?db|sqlite|oracle|"
    r"pl\s*/?\s*sql|postgres(?:ql)?)\b", re.I)


def infer_dialect(description: Optional[str],
                  fallback: SqlDialect = SqlDialect.POSTGRES) -> SqlDialect:
    """Detects the SQL dialect a description asks for; fallback when silent."""
    if not description or not description.strip():
        return fallback
    if _SQL_SERVER_WORDS.search(description):
        return SqlDialect.SQLSERVER
    if _MYSQL_WORDS.search(description):
        return SqlDialect.MYSQL
    if _SQLITE_WORDS.search(description):
        return SqlDialect.SQLITE
    if _ORACLE_WORDS.search(description):
        return SqlDialect.ORACLE
    return fallback


def sql_since_days(dialect: SqlDialect, column: str, days: int) -> str:
    """Condition that keeps rows from the last `days` days."""
    if dialect == SqlDialect.MYSQL:
        return f"{column} >= NOW() - INTERVAL {days} DAY"
    if dialect == SqlDialect.SQLITE:
        return f"{column} >= DATE('now', '-{days} days')"
    if dialect == SqlDialect.SQLSERVER:
        return f"{column} >= DATEADD(DAY, -{days}, CAST(GETDATE() AS date))"
    if dialect == SqlDialect.ORACLE:
        return f"{column} >= SYSDATE - {days}"
    return f"{column} >= CURRENT_DATE - INTERVAL '{days} days'"


def sql_select_list(dialect: SqlDialect, columns: str, limit: Optional[int]) -> str:
    """The SELECT list for a limited query (TOP goes up front in T-SQL)."""
    if dialect == SqlDialect.SQLSERVER and limit and limit > 0:
        return f"SELECT TOP ({limit}) {columns}"
    return f"SELECT {columns}"


def sql_limit_clause(dialect: SqlDialect, limit: Optional[int]) -> str:
    """The row-limit clause that follows the ORDER BY (empty for T-SQL, which
    uses TOP)."""
    if not limit or limit <= 0:
        return ""
    if dialect == SqlDialect.SQLSERVER:
        return ""
    if dialect == SqlDialect.ORACLE:
        return f"FETCH FIRST {limit} ROWS ONLY"
    return f"LIMIT {limit}"


def sql_quote_identifier(dialect: SqlDialect, identifier: str) -> str:
    """Quotes an identifier the way the dialect expects."""

    def quote(safe: str) -> str:
        if dialect == SqlDialect.MYSQL:
            return f"`{safe}`"
        if dialect == SqlDialect.SQLSERVER:
            return f"[{safe}]"
        return safe

    safe = "".join(c for c in identifier if c.isalnum() or c == "_")
    if not safe or safe[0].isdigit():
        return quote("t_" + safe)
    return quote(safe)


def sql_dialect_name(dialect: SqlDialect) -> str:
    return {SqlDialect.MYSQL: "MySQL", SqlDialect.SQLITE: "SQLite",
            SqlDialect.SQLSERVER: "SQL Server", SqlDialect.ORACLE: "Oracle",
            SqlDialect.POSTGRES: "PostgreSQL"}[dialect]


# ------------------------------------------------------------------ analyzer
@_dataclass
class CodeMetrics:
    """Structural facts measured from the actual source text, with strings and
    comments already excluded."""

    language: str = "unknown"
    lines: int = 0
    blank_lines: int = 0
    code_lines: int = 0
    comment_lines: int = 0
    max_nesting_depth: int = 0
    brackets_balanced: bool = True
    first_unbalanced_line: int = 0
    unbalanced_bracket: str = ""
    frequent_tokens: List[str] = field(default_factory=list)
    todo_count: int = 0
    long_lines: int = 0
    max_line_length: int = 0
    trailing_whitespace_lines: int = 0
    mixed_indentation: bool = False
    findings: List[str] = field(default_factory=list)

    @property
    def comment_ratio(self) -> float:
        """Comment lines as a share of non-blank lines (0..1)."""
        if self.code_lines + self.comment_lines > 0:
            return round(self.comment_lines / (self.code_lines + self.comment_lines), 2)
        return 0.0

    @property
    def complexity_score(self) -> float:
        """A rough complexity score: code lines x nesting depth / 10."""
        return round(self.code_lines * max(1, self.max_nesting_depth) / 10.0, 1)

    def summarize(self) -> str:
        return (f"{language_display_name(self.language)} code, {self.lines} lines "
                f"({self.code_lines} code, {self.comment_lines} comment), "
                f"quality {100 - 12 * len(self.findings) if False else max(0, 100 - 12 * len(self.findings))}/100.")


def normalize_hint(language: Optional[str]) -> Optional[str]:
    """Canonical language name for a hint ("csharp" from "C#"); None when the
    hint says nothing."""
    if not language or not language.strip():
        return None
    name = normalize_language(language)
    if not name:
        return None
    if name == "c":
        return "cpp"
    if name in ("sh", "shell", "console"):
        return "bash"
    if name == "yml":
        return "yaml"
    if name == "md":
        return "markdown"
    return name


_LANGUAGE_MARKERS: List[Tuple[str, str, int]] = [
    # C#
    ("csharp", r"\busing\s+[\w.]+\s*;", 3),
    ("csharp", r"\bnamespace\s+[\w.]+\s*[;{]", 4),
    ("csharp", r"\bConsole\.(Write|Read)", 4),
    ("csharp", r"\bpublic\s+(?:sealed\s+|static\s+|abstract\s+|partial\s+)*(?:class|struct|record|interface|enum)\b", 3),
    ("csharp", r"\bstring\s+\w+\s*[=;)]", 2),
    ("csharp", r"\[(?:Http(?:Get|Post)|Route)\b", 4),
    # Java
    ("java", r"\bimport\s+java\.", 5),
    ("java", r"\bSystem\.out\.print", 5),
    ("java", r"\bpublic\s+static\s+void\s+main\s*\(\s*String", 5),
    ("java", r"@Override\b", 4),
    # TypeScript (checked before JavaScript)
    ("typescript", r"\b\w+\??\s*:\s*(?:string|number|boolean|any|unknown|never|void)\b(?!\s*[=!])", 3),
    ("typescript", r"\binterface\s+\w+", 4),
    ("typescript", r"\bimplements\s+\w+", 3),
    # JavaScript
    ("javascript", r"\bfunction\s+\w+\s*\(", 3),
    ("javascript", r"\b(?:const|let)\s+\w+\s*=", 3),
    ("javascript", r"\bconsole\.log\(", 4),
    ("javascript", r"\bmodule\.exports\b", 4),
    ("javascript", r"\brequire\(['\"]", 3),
    ("javascript", r"=>", 2),
    ("javascript", r"===", 2),
    # Python
    ("python", r"\bdef\s+\w+\s*\(.*\)\s*:", 5),
    ("python", r"\belif\b", 5),
    ("python", r"\bself\b", 4),
    ("python", r"(?m)^\s*import\s+\w+", 3),
    ("python", r"\bprint\(", 2),
    ("python", r"(?m)^\s*@\w+", 2),
    # Go
    ("go", r"\bfunc\s+(?:\(\w+\s+\*?\w+\)\s+)?\w+\s*\(", 5),
    ("go", r"\bpackage\s+\w+", 5),
    ("go", r":=", 4),
    # Rust
    ("rust", r"\bfn\s+\w+\s*(?:<[^>]*>)?\s*\(", 5),
    ("rust", r"\blet\s+mut\b", 4),
    ("rust", r"\bimpl\b", 4),
    ("rust", r"\bpub\s+fn\b", 5),
    # C / C++
    ("cpp", r"#include\s*<", 5),
    ("cpp", r"\bstd::", 4),
    ("cpp", r"\bint\s+main\s*\(", 4),
    # Ruby
    ("ruby", r"(?m)^\s*def\s+\w+[?!]?\s*$", 4),
    ("ruby", r"\bputs\s+", 3),
    ("ruby", r"\bdo\s*\|", 3),
    # PHP
    ("php", r"<\?php", 6),
    # SQL
    ("sql", r"(?is)\bSELECT\b.+\bFROM\b", 6),
    ("sql", r"\bINSERT\s+INTO\b", 6),
    ("sql", r"\bCREATE\s+TABLE\b", 6),
    ("sql", r"(?is)\bJOIN\b.+\bON\b", 4),
    # Shell
    ("bash", r"(?m)^#!\s*/bin/\w+", 6),
    ("bash", r"(?m)^\s*(?:fi|then|done|esac)\s*$", 3),
    # Markup / data
    ("html", r"(?i)<!DOCTYPE\s+html|<html\b|<(?:div|span|p|body|head)\b", 5),
    ("css", r"[.#]\w+\s*\{[^}]*:[^}]*\}", 4),
    ("json", r'(?m)^\s*"[^"\r\n]+"\s*:\s*(?:"|\{|\[|-?\d|true|false|null)', 4),
    ("yaml", r"(?m)^[ \t]*-\s+\w+:.*$|^\w+:\s*$", 3),
]

_IDENTIFIER_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TODO_PATTERN = re.compile(r"\b(TODO|FIXME|HACK|XXX)\b")
_EMPTY_CATCH_PATTERN = re.compile(r"catch\s*(\([^)]*\))?\s*\{\s*\}")
_EMPTY_EXCEPT_PATTERN = re.compile(r"except(\s+\w+(\s+as\s+\w+)?)?\s*:\s*\n\s*pass\b")
_C_DIRECTIVE_PATTERN = re.compile(
    r"^\s*#\s*(if|elif|else|endif|define|undef|region|endregion|include|pragma|error|"
    r"warning|line|nullable|checksum)\b")


def guess_language(source: str) -> str:
    """Heuristic language detection from syntax markers: every marker that
    matches adds weight to its language and the best score wins."""
    if not source or not source.strip():
        return "unknown"
    scores: Dict[str, int] = {}
    for language, pattern, weight in _LANGUAGE_MARKERS:
        if re.search(pattern, source):
            scores[language] = scores.get(language, 0) + weight
    if not scores:
        return "unknown"
    # TypeScript is a superset of JavaScript: a file only counts as JavaScript
    # when its plain-JS signal clearly beats the typed one.
    js, ts = scores.get("javascript", 0), scores.get("typescript", 0)
    if js > 0 and ts > 0 and js > ts + 1:
        scores.pop("typescript", None)
    elif ts > 0 and js > 0:
        scores.pop("javascript", None)
    # Java looks like C# to the generic markers; specific Java evidence wins.
    java, csharp = scores.get("java", 0), scores.get("csharp", 0)
    if java > 0 and csharp > 0 and java >= csharp:
        scores.pop("csharp", None)
    elif java > 0 and csharp > 0:
        scores.pop("java", None)
    best = max(scores.items(), key=lambda kv: (kv[1], -_rank(kv[0])))
    return best[0]


_LANGUAGE_ORDER = sorted({marker[0] for marker in _LANGUAGE_MARKERS})


def _rank(language: str) -> int:
    return _LANGUAGE_ORDER.index(language) if language in _LANGUAGE_ORDER else 0


def analyze_code(source: str, max_line_length: int = 120,
                 language: Optional[str] = None) -> CodeMetrics:
    """Analyzes a snippet of source code. A small scanner skips string literals
    and comments before counting, so a "(" inside a string never unbalances a
    snippet. Pass `language` when the caller already knows it (a Markdown
    fence info string); otherwise it is inferred."""
    metrics = CodeMetrics()
    if not source or not source.strip():
        return metrics

    crlf = "\r\n" in source
    lone_lf = bool(re.search(r"(?<!\r)\n", source))
    text = source.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    metrics.lines = len(lines)

    language = normalize_hint(language) or guess_language(source)
    metrics.language = language
    hash_everywhere = uses_hash_comments(language)
    slash_slash = language not in ("python", "sql", "bash", "shell", "yaml", "html", "xml")
    block_comment = language not in ("python", "sql", "bash", "shell", "yaml")
    html_comment = language in ("html", "xml")
    dash_comment = language in ("sql", "unknown")
    triple_quotes = language in ("python", "unknown")
    backticks = language in ("javascript", "typescript", "go", "sql", "unknown")

    paren = square = brace = max_brace = max_indent_depth = 0
    saw_tab_indent = saw_space_indent = False
    token_counts: Dict[str, int] = {}
    code_text: List[str] = []
    state = "normal"
    quote = ""

    for line_index, raw in enumerate(lines):
        code_chars: List[str] = []
        has_comment = False
        i = 0
        while i < len(raw):
            c = raw[i]
            nxt = raw[i + 1] if i + 1 < len(raw) else ""

            if state == "line_comment":
                has_comment = True
                break
            if state == "block_comment":
                has_comment = True
                terminator = "-->" if quote == "<" else "*/"
                end = raw.find(terminator, i)
                if end < 0:
                    break
                i = end + len(terminator)
                state = "normal"
                continue
            if state in ("string", "triple_string"):
                triple = state == "triple_string"
                close = _find_string_end(raw, i, quote, triple)
                if close < 0:
                    # Unterminated on this line: a single-quoted string ends at
                    # the newline (most languages); a triple-quoted one continues.
                    if not triple:
                        state = "normal"
                    code_chars.append(" " * (len(raw) - i))
                    break
                length = close + (3 if triple else 1) - i
                code_chars.append(" " * length)
                i += length
                state = "normal"
                continue

            # Normal state -------------------------------------------------
            if c == "/" and nxt == "/" and slash_slash:
                state = "line_comment"
                continue
            if c == "/" and nxt == "*" and block_comment:
                state = "block_comment"
                quote = "/"
                has_comment = True
                i += 2
                continue
            if html_comment and c == "<" and nxt == "!" and i + 2 < len(raw) and raw[i + 2] == "-":
                state = "block_comment"
                quote = "<"
                has_comment = True
                i += 3
                continue
            if dash_comment and c == "-" and nxt == "-" and _is_comment_start(raw, i):
                state = "line_comment"
                continue
            if c == "#":
                # '#' comments: everywhere in hash languages, a shebang on line 1,
                # and a line-leading '#' that is not a C-style preprocessor directive.
                shebang = line_index == 0 and i == 0 and nxt == "!"
                if (hash_everywhere or shebang
                        or (_is_comment_start(raw, i) and not _C_DIRECTIVE_PATTERN.match(raw))):
                    state = "line_comment"
                    continue
            if c in ('"', "'"):
                triple = triple_quotes and i + 2 < len(raw) and raw[i + 1] == c and raw[i + 2] == c
                state = "triple_string" if triple else "string"
                quote = c
                continue  # the string branch consumes it from the opening quote
            if c == "`" and backticks:
                state = "string"
                quote = c
                continue

            code_chars.append(c)
            if c == "(":
                paren += 1
            elif c == ")":
                _record_close(metrics, line_index, ")", paren == 0)
                if paren > 0:
                    paren -= 1
            elif c == "[":
                square += 1
            elif c == "]":
                _record_close(metrics, line_index, "]", square == 0)
                if square > 0:
                    square -= 1
            elif c == "{":
                brace += 1
                max_brace = max(max_brace, brace)
            elif c == "}":
                _record_close(metrics, line_index, "}", brace == 0)
                if brace > 0:
                    brace -= 1
            i += 1

        if state == "line_comment":
            state = "normal"  # line comments end with the line
        code_line = "".join(code_chars)
        if has_comment and not code_line.strip():
            metrics.comment_lines += 1
        elif code_line.strip():
            metrics.code_lines += 1
        elif not has_comment:
            metrics.blank_lines += 1

        # Indentation (tabs count as 4 columns).
        trimmed_start = raw.lstrip(" \t")
        if trimmed_start and len(trimmed_start) < len(raw):
            lead = raw[:len(raw) - len(trimmed_start)]
            tabs = lead.count("\t")
            spaces = len(lead) - tabs
            if tabs:
                saw_tab_indent = True
            if spaces:
                saw_space_indent = True
            line_indent = (tabs * 4 + spaces + 3) // 4
            max_indent_depth = max(max_indent_depth, line_indent)

        if len(raw) > max_line_length:
            metrics.long_lines += 1
        metrics.max_line_length = max(metrics.max_line_length, len(raw))
        if raw and raw[-1] in " \t":
            metrics.trailing_whitespace_lines += 1

        for m in _IDENTIFIER_PATTERN.finditer(code_line):
            token_counts[m.group(0)] = token_counts.get(m.group(0), 0) + 1
        metrics.todo_count += len(_TODO_PATTERN.findall(raw))

        code_text.append(code_line)

    indentation_based = language in ("python", "yaml", "unknown")
    metrics.max_nesting_depth = (max(max_brace, max_indent_depth) if indentation_based
                                 else max_brace)
    metrics.brackets_balanced = (paren == 0 and square == 0 and brace == 0
                                 and metrics.first_unbalanced_line == 0)
    if not metrics.brackets_balanced and not metrics.unbalanced_bracket:
        metrics.unbalanced_bracket = ("(" if paren > 0 else "[" if square > 0
                                      else "{" if brace > 0 else "")
    metrics.mixed_indentation = saw_tab_indent and saw_space_indent
    ranked = sorted(((t, n) for t, n in token_counts.items() if n > 1 and len(t) > 3),
                    key=lambda kv: (-kv[1], kv[0]))
    metrics.frequent_tokens = [t for t, _ in ranked[:5]]
    metrics.findings = _build_findings(metrics, "\n".join(code_text),
                                       crlf and lone_lf, max_line_length)
    return metrics


def _record_close(metrics: CodeMetrics, line_index: int, bracket: str, unmatched: bool) -> None:
    if unmatched and metrics.first_unbalanced_line == 0:
        metrics.first_unbalanced_line = line_index + 1
        metrics.unbalanced_bracket = bracket


def _is_comment_start(line: str, index: int) -> bool:
    """True when a '--' at index starts a SQL comment (line start or after whitespace)."""
    for k in range(index - 1, -1, -1):
        if not line[k].isspace():
            return False
    return True


def _find_string_end(line: str, start: int, quote: str, triple: bool) -> int:
    """Index of the closing quote of the string that starts at start; -1 when
    not on this line."""
    i = start + (3 if triple else 1)
    while i < len(line):
        if line[i] == "\\":
            i += 2
            continue
        if line[i] != quote:
            i += 1
            continue
        if not triple:
            return i
        if i + 2 < len(line) and line[i + 1] == quote and line[i + 2] == quote:
            return i
        i += 1
    return -1


def _build_findings(metrics: CodeMetrics, code: str, mixed_line_endings: bool,
                    max_line_length: int) -> List[str]:
    findings: List[str] = []
    if not metrics.brackets_balanced:
        if metrics.first_unbalanced_line > 0:
            findings.append(f"Unbalanced '{metrics.unbalanced_bracket}' on line "
                            f"{metrics.first_unbalanced_line}: it closes nothing.")
        else:
            findings.append(f"A '{metrics.unbalanced_bracket}' is opened but never closed.")
    if _EMPTY_CATCH_PATTERN.search(code) or _EMPTY_EXCEPT_PATTERN.search(code):
        findings.append("An empty exception handler swallows errors silently.")
    if mixed_line_endings:
        findings.append("Line endings mix CRLF and LF.")
    if metrics.mixed_indentation:
        findings.append("Indentation mixes tabs and spaces.")
    if metrics.max_nesting_depth > 5:
        findings.append(f"Nesting reaches depth {metrics.max_nesting_depth}; "
                        "consider extracting a method.")
    if metrics.long_lines > 0:
        findings.append(f"{metrics.long_lines} line(s) exceed {max_line_length} characters "
                        f"(longest {metrics.max_line_length}).")
    if metrics.trailing_whitespace_lines > 0:
        findings.append(f"{metrics.trailing_whitespace_lines} line(s) end with trailing whitespace.")
    if metrics.todo_count > 0:
        findings.append(f"{metrics.todo_count} TODO/FIXME marker(s) remain.")
    return findings


# ------------------------------------------------------------------ scaffolds
_FILLER_WORDS = {
    "the", "a", "an", "for", "that", "this", "with", "and", "or", "of", "to", "in", "on",
    "from", "into", "write", "create", "make", "generate", "code", "please", "some", "my",
    "me", "give", "show", "implement", "csharp", "c", "sharp", "python", "java",
    "javascript", "typescript", "ts", "js", "py", "sql", "using", "class", "function",
    "method", "loop", "query", "endpoint", "api", "rest", "script", "program", "scaffold",
    "snippet", "simple", "basic", "new", "which", "should", "can", "returns", "return",
    "takes", "given", "when", "uses", "use", "very", "it", "is", "be", "by", "as", "at",
    "table", "called", "named", "out",
}
_PYTHON_KEYWORDS = {
    "false", "none", "true", "and", "as", "assert", "async", "await", "break", "class",
    "continue", "def", "del", "elif", "else", "except", "finally", "for", "from", "global",
    "if", "import", "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise",
    "return", "try", "while", "with", "yield", "match", "case",
}
_JS_KEYWORDS = {
    "break", "case", "catch", "class", "const", "continue", "debugger", "default",
    "delete", "do", "else", "export", "extends", "finally", "for", "function", "if",
    "import", "in", "instanceof", "let", "new", "return", "super", "switch", "this",
    "throw", "try", "typeof", "var", "void", "while", "with", "yield", "await", "async",
    "of",
}
_SQL_RESERVED = {
    "select", "from", "where", "order", "group", "table", "user", "index", "insert",
    "update", "delete", "create", "drop", "join", "on", "and", "or", "not", "null",
    "default", "key", "values", "set", "having", "limit", "union", "order_by", "group_by",
}

SCAFFOLD_KINDS = ("class", "function", "loop", "endpoint", "query", "generic")


def scaffold_identifier(suggested: Optional[str], description: str,
                        kind: str = "generic", language: str = "csharp") -> str:
    """Derives a legal identifier from a suggestion or a description: only
    letters and digits survive, language/kind words and filler are dropped,
    and the result never collides with a keyword."""
    normalized = normalize_language(language)
    source = suggested if suggested and suggested.strip() else (description or "")
    parts: List[str] = []
    current = []
    for ch in source.lower():
        if ch.isalnum():
            current.append(ch)
        elif current:
            parts.append("".join(current))
            current = []
    if current:
        parts.append("".join(current))
    # A name the caller chose is kept as-is (only sanitized); filler words are
    # dropped only when the name is derived from a description.
    explicit_name = bool(suggested and suggested.strip())
    if not explicit_name:
        parts = [w for w in parts if len(w) > 1 and w not in _FILLER_WORDS]
    parts = parts[:8 if explicit_name else 4]
    if not parts:
        parts = ["report" if kind == "query" else "process" if kind == "loop" else "thing"]

    def pascal(word: str) -> str:
        return word[:1].upper() + word[1:] if word else ""

    if normalized == "python":
        identifier = ("".join(pascal(p) for p in parts) if kind == "class"
                      else "_".join(parts))
    elif normalized == "sql":
        identifier = "_".join(parts)
    elif normalized in ("javascript", "typescript"):
        if kind == "class":
            identifier = "".join(pascal(p) for p in parts)
        else:
            rest = "".join(pascal(p) for p in parts[1:])
            identifier = (parts[0][:1].lower() + parts[0][1:] + rest) if parts else ""
    else:
        identifier = "".join(pascal(p) for p in parts)
    if not identifier:
        identifier = "thing"
    if identifier[0].isdigit():
        identifier = ("n_" if normalized in ("python", "sql") else "N") + identifier

    reserved = {"python": _PYTHON_KEYWORDS, "javascript": _JS_KEYWORDS,
                "typescript": _JS_KEYWORDS, "sql": _SQL_RESERVED}.get(normalized, set())
    key = identifier.lower() if normalized in ("python", "sql") else identifier
    if key in reserved:
        identifier += "_data" if normalized == "sql" else "_"
    return identifier


def scaffold_comment(text: str, style: str) -> str:
    """Makes a description safe to embed in a comment: one line, no comment
    terminators."""
    one_line = text.replace("\r", " ").replace("\n", " ").replace("\t", " ").strip()
    one_line = one_line.replace("*/", "* /")
    if style == '"""':
        one_line = one_line.replace('"""', "'''").replace("\\", "\\\\")
    return one_line


def generate_scaffold(description: str, kind: str = "class", language: str = "csharp",
                      name: str = "", namespace: str = "Generated",
                      dialect: SqlDialect = SqlDialect.POSTGRES,
                      suggested_name: str = "") -> Dict[str, Any]:
    """Template-based code generation: real, compilable-in-spirit scaffolds
    for the common intents (class, function, loop, query, endpoint) in C#,
    Python, JavaScript, TypeScript and SQL (five dialects). Returns a dict
    with source, language, kind and notes."""
    kind = kind if kind in SCAFFOLD_KINDS else "generic"
    normalized = normalize_language(language)
    dialect = infer_dialect(description, dialect)
    clean_description = description.strip() if description and description.strip() else "the task"
    # The engine named in the request selects the dialect, not the identifier.
    name_source = SQL_ENGINE_WORDS.sub(" ", clean_description)
    identifier = scaffold_identifier(suggested_name or name, name_source, kind, normalized)

    lines: List[str] = []
    notes = ["This is a scaffold — replace the TODOs with real logic."]
    summary = scaffold_comment(clean_description, "///")

    if normalized == "python":
        doc = scaffold_comment(clean_description, '"""')
        lines.append(f"# Generated by Cognify — {kind} scaffold for: "
                     f"{scaffold_comment(clean_description, '#')}")
        lines.append("")
        if kind == "class":
            lines.append(f"class {identifier}:")
            lines.append(f'    """{doc}"""')
            lines.append("")
            lines.append("    def __init__(self) -> None:")
            lines.append("        # TODO: add state")
            lines.append("        pass")
            lines.append("")
            lines.append("    def describe(self) -> str:")
            lines.append(f'        """{doc}"""')
            lines.append("        return type(self).__name__")
        elif kind == "loop":
            lines.append(f"def {identifier}(items):")
            lines.append(f'    """{doc}"""')
            lines.append("    # TODO: process each item")
            lines.append("    for item in items:")
            lines.append("        print(item)")
        else:
            lines.append(f"def {identifier}(items):")
            lines.append(f'    """{doc}"""')
            lines.append("    # TODO: implement the actual logic")
            lines.append("    results = []")
            lines.append("    for item in items:")
            lines.append("        results.append(item)")
            lines.append("    return results")
        language_out = "python"
    elif normalized == "javascript":
        lines.append(f"// Generated by Cognify — {kind} scaffold for: "
                     f"{scaffold_comment(clean_description, '//')}")
        lines.append("")
        if kind == "class":
            lines.append(f"/** {scaffold_comment(clean_description, '*/')} */")
            lines.append(f"class {identifier} {{")
            lines.append("  constructor() {")
            lines.append("    // TODO: add state")
            lines.append("  }")
            lines.append("}")
            lines.append("")
            lines.append(f"module.exports = {{ {identifier} }};")
        elif kind == "loop":
            lines.append(f"/** {scaffold_comment(clean_description, '*/')} "
                         f"@param {{string[]}} items */")
            lines.append(f"function {identifier}(items) {{")
            lines.append("  // TODO: process each item")
            lines.append("  for (const item of items) {")
            lines.append("    console.log(item);")
            lines.append("  }")
            lines.append("}")
            lines.append("")
            lines.append(f"module.exports = {{ {identifier} }};")
        else:
            lines.append(f"/** {scaffold_comment(clean_description, '*/')}")
            lines.append(" * @param {string[]} items")
            lines.append(" * @returns {string[]}")
            lines.append(" */")
            lines.append(f"function {identifier}(items) {{")
            lines.append("  // TODO: implement the actual logic")
            lines.append("  return items.map((item) => item);")
            lines.append("}")
            lines.append("")
            lines.append(f"module.exports = {{ {identifier} }};")
        language_out = "javascript"
    elif normalized == "typescript":
        doc = scaffold_comment(clean_description, "*/")
        lines.append(f"// Generated by Cognify — {kind} scaffold for: {doc}")
        lines.append("")
        if kind == "class":
            lines.append(f"/** {doc} */")
            lines.append(f"export class {identifier} {{")
            lines.append("  constructor() {")
            lines.append("    // TODO: add state")
            lines.append("  }")
            lines.append("}")
        elif kind == "loop":
            lines.append(f"/** {doc} @param items the items to process */")
            lines.append(f"export function {identifier}(items: string[]): void {{")
            lines.append("  // TODO: process each item")
            lines.append("  for (const item of items) {")
            lines.append("    console.log(item);")
            lines.append("  }")
            lines.append("}")
        else:
            lines.append(f"/** {doc}")
            lines.append(" * @param items the items to process")
            lines.append(" * @returns the processed items")
            lines.append(" */")
            lines.append(f"export function {identifier}(items: string[]): string[] {{")
            lines.append("  // TODO: implement the actual logic")
            lines.append("  return items.map((item) => item);")
            lines.append("}")
        language_out = "typescript"
    elif normalized == "sql":
        table = sql_quote_identifier(dialect, identifier.lower())
        column = "created_at"
        lines.append(f"-- Generated by Cognify — query scaffold for: "
                     f"{scaffold_comment(clean_description, '--')} ({sql_dialect_name(dialect)})")
        lines.append(f"{sql_select_list(dialect, '*', 100)}   -- TODO: pick real columns")
        lines.append(f"FROM {table}")
        lines.append(f"WHERE {sql_since_days(dialect, column, 7)}   -- TODO: pick a real filter")
        lines.append(f"ORDER BY {column} DESC")
        limit = sql_limit_clause(dialect, 100)
        if limit:
            lines.append(limit)
        lines.append(";")
        language_out = "sql"
        kind = "query"
        notes = [
            f"Written for {sql_dialect_name(dialect)}; set the SQL dialect or name the "
            "engine in the request to change it.",
            "Adjust the table name, columns and filters to your schema.",
        ]
    else:  # csharp (and anything without its own template)
        lines.append(f"// Generated by Cognify — {kind} scaffold for: "
                     f"{scaffold_comment(clean_description, '//')}")
        lines.append("using System;")
        if kind == "loop":
            lines.append("using System.Collections.Generic;")
        if kind == "endpoint":
            lines.append('// Needs a web project: add <FrameworkReference '
                         'Include="Microsoft.AspNetCore.App" />.')
            lines.append("using Microsoft.AspNetCore.Builder;")
            lines.append("using Microsoft.AspNetCore.Http;")
        lines.append("")
        if namespace and namespace.strip():
            lines.append(f"namespace {namespace.strip()};")
            lines.append("")
        if kind == "function" or kind == "query":
            lines.append("/// <summary>")
            lines.append(f"/// {summary}")
            lines.append("/// </summary>")
            lines.append(f"public static class {identifier}Extensions")
            lines.append("{")
            lines.append("    /// <summary>")
            lines.append(f"    /// {summary}")
            lines.append("    /// </summary>")
            lines.append(f"    public static double {identifier}(this double[] values)")
            lines.append("    {")
            lines.append("        // TODO: replace with the real calculation")
            lines.append("        return values.DefaultIfEmpty().Average();")
            lines.append("    }")
            lines.append("}")
        elif kind == "loop":
            lines.append("/// <summary>Processes every item in the collection.</summary>")
            lines.append(f"public static class {identifier}Runner")
            lines.append("{")
            lines.append("    /// <summary>")
            lines.append(f"    /// {summary}")
            lines.append("    /// </summary>")
            lines.append(f"    public static void {identifier}(IEnumerable<string> items)")
            lines.append("    {")
            lines.append("        foreach (var item in items)")
            lines.append("        {")
            lines.append("            // TODO: process item")
            lines.append("        }")
            lines.append("    }")
            lines.append("}")
        elif kind == "endpoint":
            lines.append("/// <summary>Maps a minimal HTTP endpoint.</summary>")
            lines.append(f"public static class {identifier}Endpoint")
            lines.append("{")
            lines.append("    /// <summary>")
            lines.append(f"    /// {summary}")
            lines.append("    /// </summary>")
            lines.append("    public static void Map(WebApplication app)")
            lines.append("    {")
            lines.append(f'        app.MapGet("/{identifier.lower()}", () =>')
            lines.append("        {")
            lines.append(f"            // TODO: {summary}")
            lines.append('            return Results.Ok(new { status = "ok" });')
            lines.append("        });")
            lines.append("    }")
            lines.append("}")
        else:
            lines.append("/// <summary>")
            lines.append(f"/// {summary}")
            lines.append("/// </summary>")
            lines.append(f"public sealed class {identifier}")
            lines.append("{")
            lines.append("    /// <summary>Creates a new instance.</summary>")
            lines.append(f"    public {identifier}() {{ }}")
            lines.append("")
            lines.append("    /// <summary>Returns the name of this type.</summary>")
            lines.append(f"    public override string ToString() => nameof({identifier});")
            lines.append("")
            lines.append("    // TODO: add fields, properties and behavior")
            lines.append("}")
        language_out = "csharp"
        if normalize_language(language) != "csharp" and not is_supported_language(language):
            notes.append(f"No {language_display_name(language)} template yet — "
                         "a C# scaffold is shown instead.")

    return {"source": "\n".join(lines) + "\n", "language": language_out,
            "kind": kind, "name": identifier, "notes": notes}


# ------------------------------------------------------------------ fences
_FENCE_PATTERN = re.compile(
    r"(?ms)^[ \t]*(?P<fence>`{3,}|~{3,})[ \t]*(?P<info>[^\r\n]*)\r?\n"
    r"(?P<body>.*?)\r?\n[ \t]*(?P=fence)[`~]*[ \t]*\r?$")
_LINE_QUESTION = re.compile(r"\?(?:\s*$|\s*[)\"])", re.M)


def extract_fenced_blocks(text: str) -> List[Tuple[str, Optional[str]]]:
    """Markdown fenced code blocks (``` or ~~~), with the language token of
    the info string when present. Handles several blocks per message."""
    blocks: List[Tuple[str, Optional[str]]] = []
    if not text:
        return blocks
    for match in _FENCE_PATTERN.finditer(text):
        body = match.group("body")
        if not body.strip():
            continue
        blocks.append((body, fence_language(match.group("info"))))
    return blocks


def fence_language(info: str) -> Optional[str]:
    """Language token of a fence info string ("csharp" from 'csharp title=...')."""
    tokens = info.strip().split()
    if not tokens:
        return None
    return normalize_hint(tokens[0])


def extract_unfenced_snippet(text: str) -> Optional[Tuple[str, str]]:
    """Unfenced text that is still clearly code: at least three lines, a known
    language, and no line ending in a question mark."""
    lines = text.replace("\r\n", "\n").split("\n")
    if sum(1 for l in lines if l.strip()) < 3:
        return None
    if _LINE_QUESTION.search(text):
        return None
    language = guess_language(text)
    if language == "unknown":
        return None
    return text.strip(), language


# ------------------------------------------------------------------ requests
_REQUEST_VERBS = re.compile(
    r"\b(write|create|generate|make|give me|show me|scaffold|build|implement|code)\b", re.I)
_CODE_NOUNS = re.compile(
    r"\b(code|class|function|method|loop|query|sql|endpoint|script|program|module|"
    r"service|api|route|controller)\b", re.I)
_MEDIA_INTENT = re.compile(
    r"\b(?:generate|create|make|draw|paint|render|animate|show|sing|play|synthesi[sz]e)\s+"
    r"(?:me\s+)?(?:an?\s+|the\s+)?(?:image|picture|photo|drawing|video|animation|gif|"
    r"audio|music|song|speech|sound)\b", re.I)
_REQUEST_PREFIX = re.compile(
    r"^\s*(?:hey\s+\w+[,.!]?\s*)?(?:please\s+)?(?:can|could|would)\s+you\s+?(?:please\s+)?"
    r"(?:write|create|generate|make|give|show|scaffold|build|implement)\s+(?:me\s+)?"
    r"(?:a|an|the)?\s*(?:c#|csharp|python|javascript|typescript|sql|java|golang|rust)?\s*|"
    r"^\s*(?:please\s+)?(?:write|create|generate|make|give me|show me|scaffold|build|implement)"
    r"\s+(?:me\s+)?(?:a|an|the)?\s*(?:c#|csharp|python|javascript|typescript|sql|java|golang|rust)?\s*",
    re.I)
_TRAILING_PLEASE = re.compile(r"\s*,?\s*please\s*[.!]?\s*$", re.I)
_QUERY_KIND = re.compile(r"\bsql\b|\bquer(?:y|ies)\b|\bselect\b.*\bfrom\b", re.I)
_ENDPOINT_KIND = re.compile(r"\bendpoint\b|\bapi\b|\brest\b|\bcontroller\b|\broute\b|\bweb\s*service\b", re.I)
_LOOP_KIND = re.compile(r"\bloop\b|\bforeach\b|\bfor\s+each\b|\biterate\b|\biteration\b", re.I)
_FUNCTION_KIND = re.compile(r"\bfunction\b|\bmethod\b|\broutine\b|\bhelper\b", re.I)
_CLASS_KIND = re.compile(r"\bclass\b|\bobject\b|\bstruct\b|\brecord\b|\bentity\b|\bmodel\b", re.I)
_REQUEST_LANGUAGE_HINTS = [
    (re.compile(r"\bc\s*#|csharp|c\s*sharp|(?<![\w.])\.net\b|dotnet"), "csharp"),
    (re.compile(r"\bpython\b|\bpy\b"), "python"),
    (re.compile(r"\btypescript\b"), "typescript"),
    (re.compile(r"\bjavascript\b|\bjs\b|\bnode(?:\.js)?\b|ecmascript"), "javascript"),
    (re.compile(r"\bsql\b|postgres|mysql|maria\s?db|sqlite|t\s*-?\s*sql"), "sql"),
    (re.compile(r"\bjava\b(?!script)"), "java"),
    (re.compile(r"\bgolang\b|\bgo\s+lang\b|\bgo\b(?=\s+(?:code|function|class|program|script))"), "go"),
    (re.compile(r"\brust\b"), "rust"),
]


def parse_code_request(text: str, preferred_language: str = "csharp"
                       ) -> Optional[Dict[str, str]]:
    """Parses a natural-language code request. The language comes from the
    text when it names one ("a python function..."), otherwise from
    preferred_language. Returns {'description', 'kind', 'language'} or None
    for text that is not a code request (questions, media requests, prose)."""
    trimmed = (text or "").strip()
    if not trimmed:
        return None
    # A media request ("generate an image of a cat") is not a code request.
    if _MEDIA_INTENT.search(trimmed):
        return None
    if not _REQUEST_VERBS.search(trimmed) or not _CODE_NOUNS.search(trimmed):
        return None

    lower = trimmed.lower()
    language = normalize_language(preferred_language)
    for pattern, candidate in _REQUEST_LANGUAGE_HINTS:
        if pattern.search(lower):
            language = candidate
            break

    kind = "generic"
    if _QUERY_KIND.search(lower):
        kind = "query"
    elif _ENDPOINT_KIND.search(lower):
        kind = "endpoint"
    elif _LOOP_KIND.search(lower):
        kind = "loop"
    elif _FUNCTION_KIND.search(lower):
        kind = "function"
    elif _CLASS_KIND.search(lower):
        kind = "class"

    description = _REQUEST_PREFIX.sub("", trimmed, count=1).strip()
    description = _TRAILING_PLEASE.sub("", description).strip()
    if not description:
        description = trimmed
    return {"description": description, "kind": kind, "language": language}
