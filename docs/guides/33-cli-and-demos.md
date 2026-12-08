# 33 — CLI & demos

> **C#:** `demo/Cognify.Demo/`, `demo/Cognify.Yume/` · **Python:** `cognify/demo.py`, `cognify/cli.py`, `cognify/__main__.py`, `demo/cognify_demo.py`, `examples/`, `corpus/`, `samples/` · **Tests:** the demos are exercised indirectly by the suites; corpora feed `TrainingTests`

## What they are

Two runnable showcases per language. They are the fastest way to see every module working together — and their slash commands double as an interactive API tour.

## Cognify.Demo (C#)

`dotnet run --project demo/Cognify.Demo` — a scripted tour building "Aria" with nearly every capability (personality, emotions, reasoning, thinking, learning, memory, goals, vision, audio, embeddings, multilingual, tools, code, media generation, persistence), then teaching facts, asking, seeing, hearing, detecting language, measuring similarity — followed by a chat loop: `/exit`, `/teach <s>`, `/feel <emotion>`, `/reward <n>`, `/see`, `/hear`, `/similar <a>|<b>`, `/generate <p>`, `/state`, `/goals`, `/memories`, `/save`.

## Cognify.Yume (C#)

`dotnet run --project demo/Cognify.Yume` — the "activate Yume" program: restore-or-create against `yume.db`, then a full chat shell. Startup flags: `--train/-t <file>`, `--thinking <level>`, `--thinking-ceiling`, `--thinking-tone`, `--no-thinking`, `--show-feelings`, `--show-internals`, `--no-followups`. Slash commands include `/teach`, `/train <file>` (also reads text out of images), `/look <image>`, `/searchweb "<q>" [focus]`, `/explore <url> [focus]`, `/autofetch on|off`, `/automatic`, `/improve`, `/predict`, `/trainbrain [epochs]`, `/brain`, `/transcribe <wav>`, `/clone <wav>`, `/voice`, `/convert <wav> <hz>`, `/separate <wav>`, `/edit <wav> <op>`, `/media`, `/vocab`, `/sayings`, `/gender <x>`, `/pronouns <set>`, `/who`, `/feeling`, `/feelings`, `/followups`, `/thinking`, `/showthinking`, `/level`, `/ceiling`, `/tone`, `/meta`, `/exit`. Shipped corpora: `demo/Cognify.Yume/corpus/yume-starter.txt` (67 lines) and `words-and-meanings.txt` (1,186 lines — the training-stress corpus from the transformer-parity fix).

## CognifyPy demo & CLI

`python -m cognify` (also `python -m cognify.demo`, or `python demo/cognify_demo.py`) — startup flag `--train/-t <corpus>`; a menu of seven scripted sections (1 reasoning, 2 thinking, 3 emotions, 4 self-learning with the hybrid Q + neural style net, 5 capabilities, 6 memory & goals, 7 persistence with SQLite save/reload), then free chat with the same slash family: `/teach`, `/train <file>`, `/searchweb|/search <q> [focus]`, `/explore <url>`, `/autofetch`, `/automatic`, `/improve`, `/predict`, `/trainbrain [epochs 1-100]`, `/export [dir]` (full export bundle to `export/`), `/brain`, `/vocab`, `/sayings`, `/gender`, `/pronouns`, `/who`, `/feeling`, `/feelings`, `/followups`, `/thinking`, `/showthinking`, `/level`, `/ceiling`, `/tone`, `/meta`, `/exit`. There is no console-script entry point — it's `python -m cognify` by design.

## Shipped assets (Python repo)

- `examples/` — `quickstart.py` (a 15-line mind with preset + tool use), `persistence.py` (SQLite save/load), `capabilities.py` (the capability modules + media synthesis);
- `corpus/` — `mind-starter.txt` (67 lines), `words-and-meanings.txt` (1,186 lines);
- `samples/` — `greeting-corpus.txt` (72 lines).

```bash
# C#
dotnet build Cognify.sln
dotnet run --project demo/Cognify.Yume -- --train demo/Cognify.Yume/corpus/yume-starter.txt --thinking high

# Python
python -m pytest tests -q
python -m cognify --train corpus/mind-starter.txt
```

## Python twin

The demo menus mirror each other section-for-section; slash commands match with the documented exceptions (Python adds `/export`, C# adds the audio suite `/transcribe`/`/clone`/`/convert`/`/separate`/`/edit` and `/look`).

## Gotchas

- Demos write real artifacts (`cognify_media/`, `*.db`, `export/`) into the working directory.
- `--train` corpora are plain text files — one line per utterance; questions and conditionals are skipped as sayings ([09 learning](09-learning-engines.md)).
- `/trainbrain N` runs N transformer epochs inline; on the default config that's seconds, not minutes.
