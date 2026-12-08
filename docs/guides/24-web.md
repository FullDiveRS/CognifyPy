# 24 — Web search & exploration

> **C#:** `src/Cognify/Tools/WebSearchTool.cs`, `WebExplorer.cs`, `WebFetchTool.cs`; `src/Cognify/Core/Mind.WebLearn.cs` · **Python:** `cognify/capabilities/web_fetch.py` + `core/mind.py` web methods · **Tests:** `WebSearchTests`, `WebExplorerTests`, `ExploreSiteTests`, `ConversationalWebTests` (+ `test_web_search.py`, `test_conversational_web.py`)

## What it is

The internet, on the mind's terms: search is **manual-only** and excluded from auto-invocation, every reader shares one fetch stack, search results are *read into* (not just listed), and site walks follow relevance instead of crawling blind.

## Search (`mind.SearchWeb(query, focus?)`)

Backend chain: **Google News RSS → Wikipedia (keyless API) → Bing RSS** (DuckDuckGo removed by design; per-engine timeout 10 s; browser UA; Bing `/ck/a` links unwrapped). Guardrails: a relevance gate requires every query content word (3+ letters, stopword-filtered) to appear in some title/snippet/host; a topic retry uses the top three substantial words; failure states an honest reason (`Offline`, `Blocked`, `NoResults`).

**Reading into the best result**: after a successful search the mind fetches top-ranked pages (bounded by the exploration budget) until one is readable **and** matches the query on title/text — a URL that merely contains the query word doesn't count. An unreadable first result gives the second its chance; the page text becomes `Web page: …` memories, distilled facts (capped at confidence 0.7) and LM input. Switch: `WithWebSearch(t => t.Exploration(e => e.Explore(false)))`. Search learning also marks query words as spoken and feeds the language models.

## Exploration (`WebExplorer`)

- `WebExplorer.ExploreSite(startUrl, focus?)` — same-host breadth-first walk: follows internal links whose address or anchor text best matches the focus (plural/singular folded — "flowers" matches "Flower"), bounded by `WebExplorationOptions.MaxPages` (default 2, clamp 1–6), unreadable pages skipped.
- `Mind.ExploreUrl(url, focus?)` — the mind-level site walk; learns from every readable page (`LearnFromPages`).
- `Mind.ExploreWeb(url)` — single-page reader (C#-only; accepts scheme-less URLs like `site.example/wiki/Flower`).
- `WebExplorationOptions` fluent: `.Pages(n)`, `.Follow(bool)`, `.Explore(bool)`, `.Chars(n)` (default 4000, clamp 200–20000).

## The fetch stack

One abstraction reaches every reader (`Mind.ExploreUrl`, `Mind.ExploreWeb`, `WebFetchTool`, `WebExploreTool`, search exploration): `IWebPageFetcher.Fetch(url)` + `HtmlRead` (main-fragment picker `mw-content-text` → `<main>` → `<article>` → `<body>`; title from `<title>`/og:title; text extraction dropping lines < 40 chars; ≤ 200 links). `HttpWebPageFetcher`: 12 s timeout, browser-like headers, then **one honest retry** as `CognifyBot/2.1` (+ project URL) when a site bot-checks it — served where spoofed Chrome is 403'd (the Wikimedia pattern); binary magic-byte check. A custom fetcher (cache, offline mirror, test fixtures) plugs in via `Tools.WebPageFetcher`.

`WebRelevance` (public) scores title ×3 / URL ×2 / text ×1 with trailing-s folding; `KeySentences(text, keywords, max = 8, maxChars = 700)` picks the readable summary. Results: `WebPage(Url, Title, Text, Links)`, `WebExploration(StartUrl, Pages, CombinedText, KeySentences)`.

## Wiring

```csharp
var mind = MindBuilder.Create("Aria").WithWebSearch(t => t.Exploration(e => e.Pages(3))).Build();
var result = mind.SearchWeb("what is a quokka", focus: "habitat");
var site = mind.ExploreUrl("https://example.com/wiki/Flower", focus: "pollination");
```

```python
result = mind.search_web("what is a quokka", max_results=4)
site = mind.explore_url("https://example.com/wiki/Flower", focus="pollination")
```

Python's twin: `WebExplorer.read_page` / `extract_links` / site walk, learning via `_learn_from_web_results` / `_learn_from_pages`, plus the opt-in knowledge-gap auto-lookup.

## Gotchas

- Web tools are ManualOnly: conversation never triggers them; only `mind.SearchWeb`/`ExploreUrl`/`ExploreWeb` (or the explicit tool command) go online.
- Everything the mind reads online becomes memory/facts with source `"web"` and capped confidence (0.6–0.7) — web knowledge is deliberately second-class to taught facts.
- The knowledge-gap lookup (`WithAutoWebFetch`) is opt-in, one-shot per topic, and silent on failure.
