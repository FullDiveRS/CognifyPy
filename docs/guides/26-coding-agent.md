# 26 — Coding agent

> **C#:** `src/Cognify/CodingAgent/CodingAgentModule.cs` · **Python:** `cognify/capabilities/coding_agent.py` · **Tests:** `CapabilityPackTests` (C#) · `test_capability_packs.py` (Python)

## What it is

A self-contained code-writing pipeline: **PLAN → DRAFT → AUDIT → REVISE → VERIFY**. A request like *"write a python class for a robot"* is recognized automatically and run through the five stages, each recorded in a trace the mind can show. Part of the capability packs — available in **both twins** since the parity round (Python: `cognify/capabilities/coding_agent.py`, enabled with `MindBuilder("Dev").enable_coding_agent()`).

## The five stages

1. **PLAN** — `DetectLanguage` (python / typescript / javascript / csharp; python by default) and `DetectTask` (`class`, `function`, `script`) from the natural-language request.
2. **DRAFT** — `DraftCode` emits a clean scaffold for the language+task pair (doc comments, `__init__`/constructor, a `run`/`Main` entry).
3. **AUDIT** — `AuditCode` runs the static checks, each finding carrying severity, line, message and a concrete `FixHint`: string/comment-aware bracket balance, debug prints left in, TODO/FIXME/XXX/HACK markers, shadowing of Python builtins (`def list(…)`), tab indentation, trailing whitespace, lines beyond `CodingAgentOptions.LongLineLimit` (default 100), missing docstrings. Findings are severity-ranked and deduplicated: `AuditFinding(Severity, Line, Message, FixHint)`.
4. **REVISE** — `ReviseCode` applies the safe repairs mechanically — strips trailing whitespace, converts tabs to spaces, adds a docstring stub — and returns the new source plus exactly what it applied.
5. **VERIFY** — a Python compile gate. In CognifyPy the gate is real: `verify_python` runs `compile()` and reports the line and message of any syntax error (confidence 0.85 → 0.5 on failure). In C# `VerifyPython` returns null — the gate is deliberately delegated to the CognifyPy twin, which owns Python execution.

## What comes back

The spoken reply carries the code; the full trace, findings and final source ride in `context.Bag`: `"coding_agent.trace"`, `"coding_agent.findings"`, `"coding_agent.code"` (source tag `"coding-agent"`).

```csharp
using var dev = MindBuilder.Create("Dev").WithCodingAgent(o => o.LongLineLimit = 120).Build();
var reply = dev.Ask("write a python class for a robot");
Console.WriteLine(reply.Content);
```

## Options & defaults

`CodingAgentOptions`: `Enabled = true`, `LongLineLimit = 100`, fluent `.Enable(bool)`.

## Python twin

Fully ported: `cognify.capabilities.coding_agent` mirrors all five stages, the audit rules (string-aware bracket balance, debug prints, TODO/FIXME/XXX/HACK markers, builtin shadowing, tab indentation, trailing whitespace, long lines, missing docstrings), the mechanical revision pass — and it owns the real VERIFY gate (`compile()`), which the C# side defers here by design.

## Gotchas

- The audit is deliberately conservative: it repairs only mechanical issues and *reports* the rest with fix hints.
- LongLineLimit is an audit threshold, not a hard error — findings are advisory.
- Without the twin's compile gate, VERIFY is a confidence adjustment, not a correctness proof.
