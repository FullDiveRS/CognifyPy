# 23 — Tools

> **C#:** `src/Cognify/Tools/` (ITool.cs, ToolRegistry.cs, ToolModule.cs, BuiltinTools.cs, MathSniffer.cs) · **Python:** `cognify/capabilities/tool_use.py` · **Tests:** `ToolUseTests` (+ `test_capabilities.py`)

## What it is

Hands. A declared tool contract, a thread-safe registry, six built-ins in C#, and a careful auto-invocation pipeline that only fires tools when the input *really* asks for one — with reasoning always getting first crack at math.

## The contract

```csharp
public interface ITool
{
    string Name { get; }
    string Description { get; }
    IReadOnlyDictionary<string, string> Parameters { get; }   // name -> hint
    IReadOnlyList<string> Triggers { get; }
    bool ManualOnly => false;                                  // default impl
    ToolResult Execute(ToolInvocation invocation);
}
```

Tools validate their own arguments and return failed `ToolResult`s instead of throwing (`ToolResult.Ok(output, data?)` / `Fail(error)` / `FromException(ex)`). `ToolRegistry` is thread-safe, OrdinalIgnoreCase: `Register` (duplicate replaces), `Unregister`, `Get`, `All` (name-sorted), `Match(text)` — which **skips ManualOnly tools** and scores +2 for a name match, +3 for a trigger match.

## The built-ins (C#)

| Tool | Triggers | Result |
|---|---|---|
| `clock` | "what time", "what's the time", "current time", "what date", "today's date" | "It is currently HH:mm:ss UTC on yyyy-MM-dd (weekday)." + data `utc`/`unix`/`weekday` |
| `calculator` | "calculate", "what is", "how much is", "compute"; param `expression` | `"<expr> = <value>"`; recursive-descent parser: `+ - * / %`, parentheses, unary ±, decimals; normalizes `×`/`÷`, thousands commas; division/modulo by zero fail cleanly |
| `text-stats` | "count words", "how many words", "text stats", "word count" | words, characters, sentences, reading seconds (≈200 wpm) |
| `web-search` | **ManualOnly** — never auto-fires | ranked hits (+ optional read-into-result exploration) |
| `web-fetch` | **ManualOnly** | one page's readable text |
| `web-explore` | **ManualOnly** | multi-page site preview |
| `random number` | "random number", "pick a number", "roll a dice/die", "flip/toss a coin" | dice (d6), coin (heads/tails), or a number in a range — inverted bounds still roll |
| `unit convert` | "convert", "how many miles/km", "in celsius/fahrenheit" | `10 km in miles`, `100 f to c`; km↔mi, kg↔lb, C↔F; unknown pairs fail honestly |

Both twins now ship the same five local built-ins (clock, calculator, text-stats, random-number, unit-convert) plus the three ManualOnly web tools; Python plans tool calls with a NL planner, C# with the trigger/argument pipeline above. Tool names differ slightly across twins (`text-stats` vs `text stats`, `clock` vs `current time`) — the C# names are API history, the new tools use the Python-parity names.

## Auto-invocation (the careful part)

`ToolModule` (Order 45, gated on `AutoInvoke`, skipped for perception/feedback stimuli) tries, in order:

1. **Explicit command** — "use tool / call tool / run tool / invoke tool `<name>` [key=value …]" (styleId 850, conf 0.85);
2. **Trigger match** over `Registry.Match` — the calculator is skipped when reasoning already answered (`Bag["reasoning.mathAnswered"]`) unless explicitly requested; arguments are extracted per parameter hint (`expression` via `MathSniffer.FindExpression` + a strict math-shape gate that fails soft; `text`/default = whole input); success → styleId 850 conf 0.8, failure → 851 conf 0.4;
3. **Bare arithmetic** ("2+2*3") with no triggers;
4. **Word problems** when reasoning flagged `mathAttempted` but didn't answer — a mechanical fill-in with a transparency note;
5. **Knowledge-gap lookup** (only when `AutoFetchWeb`): no math, no reasoning answer, a real topic (not identity/smalltalk), a non-conversation memory must not already cover it, one lookup per topic per session, failures stay silent (styleId 852 `"auto-web-lookup"`, conf 0.65).

Every invocation raises `Mind.ToolInvoked`. `mind.InvokeTool(name, args)` is the direct path.

## Custom tools

```csharp
var dice = new MyDiceTool();                       // implements ITool
mind.Tools!.Registry.Register(dice);
var result = mind.InvokeTool("dice", new Dictionary<string, string> { ["sides"] = "20" });
```

Python: `@tool`-decorated functions register into `ToolRegistry` with a `ToolSpec` derived from the signature.

## Options & defaults

`ToolOptions`: `UseBuiltinTools = true`, `AutoInvoke = true`, `AllowWebSearch = false` (the web tools only register when set), `WebSearchBackend` (pluggable), `AutoFetchWeb = false`, `ExploreMaxPages = 3` (1..6), `WebPageFetcher` (pluggable), `WebExploration` (fluent options object), `InvokeTriggers` (the command list).

## Gotchas

- ManualOnly tools never fire from conversation — that's why the mind never goes online unprompted ([24 — Web](24-web.md)).
- The math gate prefers silence over wrong answers: ambiguous input fails soft and normal cognition handles it.
- A tool that throws gets a `FromException` result and an event — it never breaks the cycle.
