# 07 — Goals

> **C#:** `src/Cognify/Goals/` (GoalModule.cs, Goal.cs, Drive.cs) · **Python:** `cognify/goals/` · **Tests:** `GoalTests` (+ `test_memory_goals.py`)

## What it is

Intrinsic motivation: four **drives** that grow over time and force goals to exist, a goal lifecycle with priorities and deadlines, and a small planner that turns the current focus goal into a suggested action for the rest of the mind to act on.

## Drives

| Drive | Growth (per tick) | Spawns goals about |
|---|---|---|
| `curiosity` | 0.02 | exploring and connecting new things |
| `social` | 0.014 | engaging warmly, asking about others |
| `achievement` | 0.017 | finishing concrete tasks |
| `calm` | 0.01 | keeping things measured and reassuring |

Growth multiplies `GoalOptions.DriveGrowth` (0.02). Levels start at 0.15 and cap at 1. When a drive crosses `DriveSpawnThreshold` (0.75) it **auto-spawns** a `satisfy-<drive>` goal (priority `min(0.95, 0.5 + level·0.4)`, tagged with the drive) unless one already exists, then relieves itself by 0.15. Achieving a tagged goal satisfies the matching drive by 0.45.

## Goals

`Goal`: `Id`, `Name`, `Description`, `Priority` (0..1), `Tags`, `Target` (min 0.01), `Progress`, `Status` (`Active`/`Achieved`/`Abandoned`), optional `Deadline`. `Completion = progress/target`. **Urgency** — what picks the focus — is `priority × incompleteness(min 0.05) × deadlinePressure`, where deadline pressure is 1.5 when overdue and `1 + max(0, 0.5 − remainingDays/30)` otherwise.

The lifecycle API: `AddGoal(name, description = "", priority = 0.5, tags = null, target = 1.0, deadline = null)`, `ReportProgress(goal, amount)` (completion ≥ 1 → Achieved + event), `Abandon(goal)`, `ActiveGoals()` (urgency-desc), `AllGoals()`. Initial goals come from `GoalOptions.InitialGoals` (`AddGoal(name, priority, tags)` in config).

## The planner

Each cycle the most urgent active goal becomes `FocusGoal`, published with a `SuggestedAction` chosen by tag: curiosity → *"explore something new and connect it to what I already know"*; social → *"engage warmly and ask about the other's perspective"*; achievement → *"focus on the task and deliver something concrete"*; calm → *"keep responses measured and reassuring"*; default → *"make progress on it with whatever the next turn offers"*. Thinking's deliberation reads the focus goal for style bias (social wording nudges Encouraging/Empathetic) — **the goal itself is never spoken**. Progress in conversation: if any goal tag appears in the stimulus, that goal gains 0.05 progress.

## API & wiring

```csharp
var mind = MindBuilder.Create("Aria")
    .WithGoals(g => g.AddGoal("learn sailing", priority: 0.8, "curiosity", "achievement"))
    .Build();
var goals = mind.GoalSystem!;
foreach (var goal in goals.ActiveGoals()) Console.WriteLine($"{goal.Name} {goal.Completion:P0} urgency {goal.Urgency(DateTimeOffset.UtcNow):0.00}");
goals.ReportProgress(goals.ActiveGoals()[0], 0.2);
mind.Tick();   // drives grow even without conversation
```

Python: `mind.goals` exposes the same lifecycle (`add_goal`, `report_progress`, `active_goals`).

## Options & defaults

`GoalOptions`: `DriveGrowth = 0.02`, `DriveSpawnThreshold = 0.75`, `InitialGoals`. `GoalSpec` describes a configured goal (`Name`, `Description`, `Priority = 0.5`, `Tags`, `Target = 1.0`). Drives persist with their levels (`drives` table), goals as payloads (`goals` table).

## Python twin

Same drives, growth multipliers, urgency formula and planner texts (mirrored by `test_memory_goals.py`).

## Gotchas

- `Tick()` is what grows drives — a mind that never ticks never wants anything.
- Auto-spawned goals are real goals: `Abandon` one and the drive will spawn another when it next overflows.
- Tag-matched progress (0.05 per mention) is intentionally small; use `ReportProgress` for real movement.
