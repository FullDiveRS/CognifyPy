# 27 — Data analytics

> **C#:** `src/Cognify/DataAnalytics/DataAnalyticsModule.cs` · **Python:** `cognify/capabilities/data_analytics.py` · **Tests:** `CapabilityPackTests` (C#) · `test_capability_packs.py` (Python)

## What it is

Spreadsheets in, spoken insight out. Paste a table (or a fenced markdown table) into a question and the module parses it, computes real statistics, and answers with the numbers *and* the narrative. Dependency-free and deterministic — available in **both twins** since the parity round (Python: `cognify/capabilities/data_analytics.py`, enabled with `MindBuilder("Quinn").enable_data_analytics()`).

## Parsing

`ParseTable` sniffs the delimiter — `,` `\t` `;` `|` — by cell-shape consistency (the best dialect wins), handles RFC-4180-style quoted cells, and extracts fenced markdown tables from pasted text.

## Analysis

`AnalyzeTable` computes in one call:

- **Per-column stats** (`ColumnStats`): mean/median/standard deviation/min/max for numeric columns; most-frequent values for text ones;
- **Pearson correlations** for every numeric pair;
- **Least-squares regression** of the last numeric column on the first — slope, intercept, r²;
- **Z-score outliers** (`FindOutliers`, threshold `DataAnalyticsOptions.OutlierZ` default 2.5);
- **Extractive summaries** (`SummarizeText`): frequency-keyed top sentences with positional ordering preserved.

The result dict keys: `rows`, `columns`, `stats`, `correlations`, `regression`, `outliers`. The reply speaks the headline findings and carries the full analysis (source tag `"data-analytics"`).

```csharp
using var analyst = MindBuilder.Create("Quinn").WithDataAnalytics().Build();
var reply = analyst.Ask(@"analyze this: name,sales
Ada,120
Grace,135
Linus,90");
Console.WriteLine(reply.Content);
```

## Options & defaults

`DataAnalyticsOptions`: `Enabled = true`, `OutlierZ = 2.5`, fluent `.Enable(bool)`.

## Python twin

Fully ported: `cognify.capabilities.data_analytics` mirrors delimiter sniffing (`,`/`\t`/`;`/`|`), RFC-4180 quoted cells, fenced tables, per-column stats, Pearson correlations, least-squares regression with r², z-score outliers (2.5) and the frequency-keyed summarizer.

## Gotchas

- Regression picks *last numeric column on first numeric column* — pass tables ordered accordingly.
- Delimiter sniffing needs consistency; a messy mixed-delimiter paste parses as one weird column.
- Outliers are z-score flags, not deletions — the data is never modified.
