# 25 — Code

> **C#:** `src/Cognify/Code/` (CodeModule.cs, CodeBackend.cs, CodeAnalyzer.cs) · **Python:** `cognify/capabilities/code.py` · **Tests:** `CodeTests`, `CodeCompatibilityTests` (+ `test_code_compat.py`, `test_capabilities.py`)

## What it is

A compiler's eye: template code generation in **five languages** (C#, Python, JavaScript, TypeScript, SQL) with keyword-safe identifiers and per-dialect SQL, plus a **string-aware** static analyzer and markdown fence parsing. `ICodeBackend` is pluggable for real LLM generation.

## Generation

`mind.CodeEngine.Generate(description, CodeRequestKind, language?, name?)` — kinds: `Class, Function, Loop, Query, Endpoint, Generic` (request parsing prefers Query → Endpoint → Loop → Function → Class). The request parser requires a request verb **and** a code noun, and rejects media intents first. Language comes from hints (`csharp/python/typescript/javascript/sql` + aliases `c#`, `py`, `js`, `node`, `postgres`…) else `CodeOptions.PreferredLanguage` (default `"csharp"`).

- **Compilable endpoint scaffold** — the C# endpoint emits a `public static class {Name}Endpoint` with `public static void Map(WebApplication app)` and a minimal-API `app.MapGet("/{name}", …)` returning `Results.Ok(...)`: drop it into an ASP.NET Core project and it compiles.
- **Keyword-safe identifiers** — `TemplateCodeBackend.Identifier(suggested, description, kind, language)`: per-language casing conventions, filler words dropped, digit-leading names prefixed, reserved words suffixed — against Python/JS/SQL keyword sets, but only when the name is *derived* (an explicitly suggested name stays as-is).
- **SQL dialects** — `SqlDialect { Postgres, MySql, Sqlite, SqlServer, Oracle }`; `Infer` reads dialect hints from the request; per-dialect date arithmetic (`NOW() - INTERVAL`, `DATE('now','-n days')`, `DATEADD(DAY, -n, …)`, `SYSDATE - n`, `CURRENT_DATE - INTERVAL 'n days'`), select lists (`SELECT TOP (n)` for T-SQL), limit clauses (`LIMIT n` / `FETCH FIRST n ROWS ONLY` / TOP), and keyword-safe `QuoteIdentifier` (backticks MySQL, brackets SQL Server). Choose with `WithCode(c => c.WithSqlDialect(SqlDialect.MySql))`.

## Analysis

`Analyze(source, maxLineLength = 120, language?)` → `CodeMetrics`: lines/blank/code/comment counts and ratio, max nesting depth, **bracket balance plus the first unbalanced line**, complexity score (`codeLines · max(1, nesting)/10`), frequent tokens, language guess, TODO count, long lines, trailing-whitespace and mixed-indentation findings, empty-catch/except-pass detection — computed by a scanner that **skips string literals and comments** first, so `"}"` inside a string can't fake imbalance. `GuessLanguage` weights marker regexes across 16 languages.

## Fence parsing

`ExtractFencedBlocks` (public static) handles ```` ``` ````/`~~~` fences with matching-fence close rules and info strings (`FenceLanguage`); `ExtractUnfencedSnippet` rescues bare ≥3-line snippets in a recognized language that don't end in a question. When `AnalyzeInput = true`, code found in the input is analyzed and reported (styleId 860 `"code-analysis"`, conf 0.6 +0.1 when brackets balance).

## Routing & API

`CodeModule` (Order 46): non-perception stimuli → fenced/unfenced code detection → analysis reply; else request parsing → `Backend.Generate` → reply (styleId 861 `"code-generation"`, conf 0.55). There is no `Mind.GenerateCode` — generation goes through the module or the cycle.

```csharp
var mind = MindBuilder.Create("Dev").WithCode(c => c.Language("python")).Build();
Console.WriteLine(mind.Ask("write a python function to reverse a string").Content);
var metrics = mind.CodeEngine!.Analyze("def f(x):\n  return x");
Console.WriteLine(metrics.Summarize());
```

## Options & defaults

`CodeOptions`: `PreferredLanguage = "csharp"`, `Namespace = "Generated"`, `AnalyzeInput = true`, `SqlDialect = SqlDialect.Postgres`, fluent `.Language(...)`/`.WithSqlDialect(...)`.

## Python twin

Full parity — `generate_scaffold` (including endpoints), the same `SqlDialect` enum and dialect helpers, string-aware `analyze_code`, `extract_fenced_blocks`, multi-language detection (`test_code_compat.py` mirrors the compatibility corpus).

## Gotchas

- `Identifier` preserves explicitly suggested names — reserved-word safety applies to derived names only.
- The analyzer is heuristic (regex markers + a real scanner), not a parser: it's honest about `LanguageGuess = "unknown"` for prose.
- SQL dialect choice changes date/limit syntax everywhere a query is generated — set it before generation, not after.
