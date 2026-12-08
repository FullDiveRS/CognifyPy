# 03 — Reasoning & arithmetic

> **C#:** `src/Cognify/Reasoning/` (Fact.cs, KnowledgeBase.cs, InferenceEngine.cs, ReasoningModule.cs, ArithmeticEngine.cs) · **Python:** `cognify/reasoning/` · **Tests:** `ReasoningTests`, `ArithmeticReasoningTests`, `ArithmeticRoutingTests`, `ArithmeticComprehensionTests`, `FactPhrasingTests`, `ReasoningBudgetTests` (+ `test_reasoning.py`, `test_reasoning_budget.py`, `test_taught_arithmetic.py`, `test_comprehension.py`)

## What it is

A symbolic knowledge layer: sentences parsed into **facts**, stored in a thread-safe `KnowledgeBase`, expanded by **forward-chaining inference**, and queried in plain English. Arithmetic is part of reasoning — but it is *taught* arithmetic: the engine learns number facts from sentences and derives new ones from what it was taught, rather than parsing arbitrary expressions (the calculator tool is the expression evaluator, and reasoning deliberately falls back to it, not the reverse).

## Facts and parsing

`Fact(subject, predicate, object, confidence, source)` — `"birds is-a animals"`. `FactParser.Parse(sentence)` splits on sentence boundaries and, per sentence:

- **rejects questions** (`?` or a question-starter first word anywhere) and "if"-conditionals — no facts from those;
- normalizes verbs through a fixed map: *are→is-a, is, has/have, can, eats/eat, lives→lives-in, likes/loves→likes, hates, needs/wants→needs, makes, uses, knows, means*;
- strips articles, naively singularizes (keeping *-ness*/*-ss*), guards against existential "there is/are", "can be" copulas and negations in subject/object;
- emits one fact per sentence at confidence 0.9, source `"parsed"`.

Arithmetic-shaped sentences are routed first to the arithmetic engine (`TryTeach`); a **wrong** taught result ("2+2 is 5") is rejected, never stored as a wrong fact.

## The store and rules

`KnowledgeBase`: subject and object indexes, dedup on add, wildcard queries (`Query(subject: null, predicate: "is-a", object: null)`) ordered by confidence, `AddRule(LogicRule)`, `Remove(...)` with nulls as wildcards, `FactAdded` event. A `LogicRule` is `When: [FactPattern…] → Then: FactPattern` with `?x` variables and a default confidence 0.8.

## Inference

`InferenceEngine.ForwardChain(maxDepth)` runs up to `depth` passes; each pass matches every rule against the accumulated facts, instantiates conclusions via recursive variable binding (confidence = product of antecedent confidences × rule confidence) and re-queues new facts until the depth is exhausted or nothing new derives. Helpers: `AncestorsOf(entity)` (cycle-safe is-a BFS) and `Induce(coOccurrence, threshold)` — pairs seen together ≥ threshold times become `related-to` facts (confidence `min(0.75, 0.4 + count·0.05)`). `Abduce(observation)` is public API but deliberately not wired into the cycle.

Depth comes from the reasoning ladder: **Low 2, Medium 6, High 8, VeryHigh 10, Max 12** passes (or a custom `Depth`). A token budget (`TokensFor(level)`, defaults 50/100/200/300/400) trims explanation lines beyond the budget — facts are always kept.

## What the module does per cycle

`ReasoningModule` (Order 30): (0) parse + store facts from the input itself; (0b) feed number sequences to the counting ladder; (1) try to answer directly — math first, then knowledge; (1b) if the input looked like math but got no answer, flag `Bag["reasoning.mathAttempted"]` so the calculator tool can take a turn; (2) forward-chain and keep the first five derived facts as explanations; (3) track co-occurrence and induce relations at the configured threshold.

`AnswerQuestion(question)` understands: identity questions (`who are you` → `Mind.DescribeSelf()`), arithmetic and word problems, "what is the meaning of X" / "define X" (means-facts), "what/who is X" (direct facts **plus unspoken ancestors** — "X is a kind of Y"), "is/are X Y" (yes/no claim checking with skeleton/prefix matching). It also exposes `KnownContradiction(text)` — detecting "X is not Y" against taught facts — which the emotion module uses to startle (Surprise 0.45).

## Taught arithmetic

- `TryTeach(sentence)`: single-operation sentences ("two plus two is four", "6*7 = 42") become `("2+2", "equals", "4")` facts at confidence 0.95 — **only if the stated result is correct**.
- `TryAnswerQuestion`: looks up taught facts, else **derives** from related taught facts (count-on from a neighbor, inverse lookup: knowing 2+3=5 answers 5−3).
- Word problems: `TryWordProblem` extracts quantities including "no X" = 0 and "an/one X" = 1; a mechanical variant backs the calculator fallback path.
- `TeachSequence`: ≥5 consecutive integers build a counting ladder (`MaxSteps = 32`); overlapping ranges extend, disjoint ranges replace.
- Operators: `+ - * /` (with word forms) — deliberately nothing more.

## Wiring & API

```csharp
using var mind = MindBuilder.Create("Aria").WithReasoning(r => r.Depth(8).InduceAfter(4)).Build();
mind.Teach("a sparrow is a bird");
mind.Teach("a bird is an animal");
mind.Teach("two plus two is four");
Console.WriteLine(mind.Ask("what is a sparrow?"));   // "a sparrow is a bird. a bird is an animal."
Console.WriteLine(mind.Ask("what is two plus two?")); // "4"
var reasoning = mind.Reasoning!;
reasoning.Learn(new Fact("paris", "capital-of", "france"));
foreach (var f in reasoning.Knowledge.Query("sparrow", null, null)) Console.WriteLine(f);
```

Python: `mind.teach(...)`, `mind.ask(...)`; the module exposes `knowledge` and the same query surface.

## Options & defaults

`ReasoningOptions`: `Level = Medium`, `Ceiling = Only5`, `InductionThreshold = 5`, `AllowInduction = true`, `AllowAbduction = true`, `MaxInferenceDepth` (level-mapped unless `Depth(int)` was called), `TokenBudget = 0` (per-level budgets 50/100/200/300/400).

## Python twin

Same fact grammar, verb map, forward chaining, ladder and taught-arithmetic behavior (mirrored tests: `test_reasoning.py`, `test_taught_arithmetic.py`, `test_comprehension.py`).

## Gotchas

- "X is not Y" never creates a negative fact — negations are rejected at parse time (contradictions are *detected*, not stored).
- Word problems route through reasoning; bare expressions ("2+2*3") route through the calculator tool ([23 — Tools](23-tools.md)).
- Induction only fires after `InductionThreshold` co-occurrences, so one mention never invents a relation.
