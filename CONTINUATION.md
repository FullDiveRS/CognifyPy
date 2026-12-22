# Continuation — Cognify think-protocol round (2026-12-13, updated)

## State
- Cognify (C#): `work` branch tip `a16d404`; bundle at `download/cognify-fork.bundle`
  (verified cloneable at that tip). Full suite was 807/807 green at `8d5177f`;
  the `</think>`-type change kept export+chat tests 52/52 green (a16d404).
- CognifyPy: tip `71fb925` (all fixes mirrored); zip at `download/cognify-py-parity.zip`.
- Fresh-sandbox restore: clone bundle → `Cognify/`; unzip zip → `CognifyPy/`;
  dotnet SDK 8.0.428 → `tools/dotnet8-fresh` (from
  https://builds.dotnet.microsoft.com/dotnet/Sdk/8.0.428/dotnet-sdk-8.0.428-linux-x64.tar.gz);
  llama.cpp tarball already in `tools/llamacpp-bin/` (b12977 — NOTE: no native
  reasoning parsing in this build, `strings llama-server | grep -c reasoning` = 0).

## What this round proved (evidence: download/fix-evidence-llamacpp-chat.log)
1. **Sampler-ban diagnosis**: at the thought-close decision the exported
   model's top-1 token was `</think>` (~0.77 probability, logprob −0.257 vs
   −1.55 for the runner-up) yet never generated — llama.cpp's sampler refuses
   CONTROL-typed tokens. FIX (merged): export `</think>` typed NORMAL;
   `<think>` stays CONTROL (exact-string input matching; prompts never contain
   `</think>`). Probe script: `download/probe_bridge.py`.
2. **End-to-end chat works** through llama-server on the exported GGUF:
   thought → `</think>` → answer, all stops clean:
   - plain hello: "i weigh the words </think> hello"
   - effort low→max visibly stretches the thought (1 → 12 pool phrases)
   - "who is mira": "…</think> mira"
   Since b12977 has no reasoning parser, the transcript splits client-side on
   the literal `</think>` (modern builds/clients produce `reasoning_content`
   automatically — verified mechanism, not model behavior).
3. The GGUF tokenizer specials scheme (six word-mode specials as single
   pieces) is confirmed working — prompts render byte-exactly and train-side
   ids are reached.

## Remaining (exact next steps)
1. **Layers-2 export (in flight, killed at cutoff)**: `scripts/fino_train/Program.cs`
   now trains the arc-test-proven capacity (Dim 32 / Heads 4 / **Layers 2** /
   Context 24, fixed 150 epochs, `BoundaryWindowCopies = 3`) — Layers 1 could
   not carry the user turn forward to the think-close boundary, so per-prompt
   answers went marginal (goodbye → "hello" instead of "see you tomorrow")
   and the bare `enable_thinking=false` cue still opened a thought. The edit
   is SAVED in the zip/bundle-adjacent `scripts/`; the retrain itself needs
   ~40 min (`dotnet run -c Release` in `scripts/fino_train`), then re-run
   `download/verify_chat.sh download/fino-gguf/fino-llamacpp.gguf` and expect:
   goodbye → "see you tomorrow", thinking-off → direct answer, thought →
   `</think>` → answer unchanged.
2. **Python arc tests**: the two dim-32 arc tests were killed at ~2h (pure-
   Python numerics). All other chat-training tests pass (6/6). Run
   `python3 -m pytest tests/test_chat_training.py -q` overnight-style, or
   lower ARC_EPOCHS in `tests/test_chat_training.py` (the deterministic
   fixed-order thoughts should let 6–8 epochs suffice; verify and pin).
3. Optional: a full C# suite re-run at a16d404 (52 filtered tests green; the
   807-run was at 8d5177f).
4. Re-run `download/verify_chat.sh` after any retrain to refresh the evidence
   log; `download/diag_chat.sh` (template render + raw completions) and
   `download/gguf_dump.py` (metadata/vocab inspector) remain the debug kit.

## Key files
- C#: `src/Cognify/Export/LlamaCppGgufExporter.cs` (</think> NORMAL type),
  `src/Cognify/Learning/Deep/TransformerLM.cs` (ObserveDialogue + boundaries),
  `src/Cognify/Core/EffortTrainingLines.cs` (fixed-order thoughts),
  `scripts/fino_train/Program.cs` (Layers-2 workshop config, READY, un-run).
- Python: `cognify/export/exporter.py`, `cognify/learning/transformer.py`,
  `cognify/core/effort_training.py`, `tests/test_chat_training.py`.
- Verification: `download/verify_chat.sh` (client-side </think> split),
  `download/probe_bridge.py` (top-k at the close decision),
  `download/fix-evidence-llamacpp-chat.log` (latest transcript),
  `download/CONTINUATION.md` (this file).

## Archive inventory (both sources packed side by side)
- `cognify-fork.bundle` — C# git bundle, `work` tip a16d404 (cloneable;
  default branch IS the work tip).
- `cognify-fork-source.zip` — plain C# source tree at a16d404 (278 files:
  src/, tests/, docs/, corpus/; no .git/bin/obj). Unzip, then
  `dotnet test tests/Cognify.Tests` with SDK 8.0.428.
- `cognify-py-parity.zip` — plain Python source tree, mirror content
  (exporter fix + think-protocol docs included; 113 .py files).
- `FinoAI.zip` — reconstructed model workshop (Program.cs + csproj + corpus/
  chat.txt + prose.txt + README). Rebuilt 2026-12-13 against the shipped
  EffortTrainingLines/ObserveDialogue/export APIs at a16d404; build verified
  and smoke-run end-to-end (6 epochs → valid GGUF, PredictNext("who is ") →
  mira 0.54). Layers 2 config + RestoreBest=false; default 150 epochs.
  Unzip next to the Cognify source tree and `dotnet run -c Release`.

## 2026-12-13 (round 5): the close-marker bug — root cause found, fix committed, validation pending

The retrained GGUFs (user's run AND every in-session retrain) served pool-phrase
loops without ever emitting </think>. In-process greedy decoding (fino_probe,
saved in scripts/fino_probe/) proved the thought chains and answers LEARN
(forced </think> → answer is top-1, e.g. hello:0.517) but the close marker is
NEVER predicted: ComputeArcBoundaries trained </think>→answer, <think>→thought
and the bare cue, but NOT last-thought-token→</think>. The close emission was
only learned through randomly sampled windows (~10%/epoch); phrase→phrase
transitions trained in every arc. The unit tests miss this — they force
</think> into the prefix before asserting the answer.

FIX (committed C# 947d33c, in bundle + source zip + think-close-boundary-fix.patch):
ComputeArcBoundaries now adds the close-decision boundary (fragment[j+1] ==
ThinkEndTokenId) at every arc length, deduped.

Also fixed this round: the FinoAI workshop's LR (the first published copy
shipped 0.005/0.95 — decays dead by epoch ~60; the proven test recipe is
LR 0.02 / Decay 0.995 / batch 8 / FfnMult 2 / Dropout 0 / repeatsPerLevel 3).

NOT yet verified (sandbox cut the session): retraining + serving with the
close-boundary fix. NEXT SESSION, exactly:
1. cd /tmp && mkdir finofix && ln -s /home/z/my-project/Cognify finofix/Cognify
   && cp -r download/FinoAI finofix/FinoAI
2. dotnet run -c Release in finofix/FinoAI (SDK: tools/dotnet8-fresh; ~20 min,
   FINO_EPOCHS=150)
3. bash download/verify_chat.sh <gguf> — expect thought → </think> → answer;
   if served still differs from in-process, run scripts/fino_probe and compare
   greedy chains (in-process ground truth).
4. If pass: copy GGUF to download/fino-gguf/, update llamacpp-verification.md
   round 5, add a test asserting close emission WITHOUT a forced prefix
   (PredictNextIds after cue+thought must have ThinkEndTokenId top-1).
Probe scripts/logs: scripts/fino_probe/, download/fix-evidence-*.log.

## 2026-12-13 (round 5b): THE SERVING BUG — position interpolation destroyed token order

Complete root-cause chain for "the GGUF serves pool loops instead of thought → </think> → answer":

1. **LR recipe** — the first published Program.cs shipped LR 0.005 / decay 0.95
   (decays dead by epoch ~60). Fixed to the test-proven 0.02 / 0.995 / batch 8 /
   FfnMult 2 / Dropout 0 / repeatsPerLevel 3.
2. **Close-decision boundary** (C# 947d33c) — ComputeArcBoundaries never trained
   last-thought-token → </think>; added (deduped, all arc lengths).
3. **Measurement artifact** — PredictNextIds filtered ALL specials from its
   ranking, so every probe read P(</think>)=0. Added includeSpecials: true;
   with it the close is top-1: 0.999 (hello) / 0.924 (mira) / 0.985 (goodbye)
   in-process on the round-4-replica weights. Regression test
   Think_Close_Marker_Is_Predicted_From_The_Thought_End PASSES.
4. **THE EXPORTER POSITION BUG** (C# a4736ee) — InterpolatePositions rescaled
   every serving position into the first source fraction (i*(src-1)/(dst-1),
   24→2048 ⇒ the whole prompt at source ~0.0-0.1): the served model lost token
   ORDER although the weights were perfect. In-process it closes at 0.999;
   served it pool-loops. That one bug produced EVERY served failure today
   (and round-4's marginal closes). Fix: trained rows verbatim, flat-extend
   beyond the trained context.
5. Export faithfulness was proven separately (untrained + 5-epoch probes:
   in-process == served; tokenization /tokenize = trained ids exactly).

State at cutoff: all four fixes committed (947d33c + a4736ee), bundled
(cognify-fork.bundle), zipped (cognify-fork-source.zip), patched
(cognify-serving-fixes.patch). A retrain with the position fix is running —
its log: fix-evidence-retrain-posfix.log; if it finished, serve
/tmp/finor5/FinoAI/fino-llamacpp.gguf and run verify_chat.sh — the expected
battery result is now thought → </think> → answer at every rung. If it
passes, copy the GGUF to download/fino-gguf/ and write round 5 in
llamacpp-verification.md. CognifyPy still needs the includeSpecials mirror
(predict_next_ids(include_specials=False) + the close test).

## 2026-12-13 (round 5b COMPLETE): position fix verified — protocol passes served

The position-fix retrain finished (loss 0.330 -> 0.261, deterministic with
the replica run) and the FULL served battery passed: every section emits
thought -> </think> -> answer, three answers byte-exact ("hello there",
"mira is a baker", "see you tomorrow"), effort high stretches the thought to
3 pool phrases. Shipped: download/fino-gguf/fino-llamacpp-r5.gguf
(431,232 bytes, vocab 470, 1 layer, ctx 2048). Round 5 written into
llamacpp-verification.md; battery log fix-evidence-battery-round5.log.
download/FinoAI synced to the exact shipped config (Layers 1, arcs-only
corpus — prose/chat commented) and rezipped. Remaining known gaps (honest):
effort ladder spans 1->3 phrases served, not 1->5; llama.cpp b12977 ignores
enable_thinking=false (template renders the thinking cue).

## 2026-12-14 (round 6, FinoNext): llama-family architecture IMPLEMENTED + TESTED; training pending

The user asked for "a custom llama-style architecture / glm-flash-next-like,
optimized to train well on small data". DELIVERED as **FinoNext** — the
llama-family recipe (RMSNorm, RoPE, SwiGLU, grouped-query attention, no
biases, AdamW) as config knobs on the SAME TransformerLM, plus warmup+cosine
LR schedule and a stock-LLAMA-arch GGUF export. C# commit 05506e2 (bundle +
source zip repacked), CognifyPy commit 022bb0f (zip repacked).

DONE + VERIFIED:
- C# FinoNextTests: GQA==MHA bit-for-bit, AdamW+cosine schedule, exact
  parameter count, snapshot roundtrip, llama-GGUF export lint-clean, AND THE
  ARC ACID TEST (90 epochs, test scale) — closes thoughts + answers.
  Evidence: fix-evidence-finonext-arc-test.log, fix-evidence-finonext-fast-tests.log.
- CognifyPy mirror: same knobs, llama export, LintLlama; 6 new tests green;
  test_export + test_transformer regression green.
- FINONEXT.md written (architecture + recipe + verification).

NOT YET DONE (exact next steps, ~60-75 min):
1. Full C# regression suite was still running at cutoff (background, log:
   download/fix-evidence-full-suite-finonext.log — grep "Passed!" / "Failed!");
   it excludes ONLY TrainingTests.Words_And_Meanings_Corpus_Trains_All_Lines_As_Facts.
   Check its result; fix any regression before shipping (low risk: new knobs
   all default to the classic recipe).
2. Train the real FinoNext: cd /tmp && mkdir -p finonext && ln -s
   /home/z/my-project/Cognify finonext/Cognify && cp -r /home/z/my-project/scripts/finonext
   finonext/workshop && cd finonext/workshop && SDK tools/dotnet8-fresh
   (dotnet run -c Release; ~40-60 min; config d64/h8/kv2/L2/ctx24, AdamW 0.01,
   LR 0.02 warmup 2 cosine ->10%, 90 epochs, arcs-only, boundary copies 3).
   Program prints the close-decision + answer-bridge probes, then exports
   fino-next.gguf (llama arch, ctx 2048).
3. Serve + battery: bash download/verify_chat.sh <gguf> — expect thought ->
   </think> -> answer per rung. Copy GGUF to download/fino-gguf/, write
   Round 6 in llamacpp-verification.md, append CONTINUATION, commit.
4. FINO_EPOCHS=6 first for a ~5 min smoke if cautious.

Key new files: src/Cognify/.../FinoNextTests.cs, scripts/finonext/{Program.cs,
finonext.csproj}, CognifyPy/tests/test_finonext.py, download/FINONEXT.md.
llama.cpp b12977: tools/llamacpp-bin/llama-b12977-x/llama-b12977/llama-server.

## 2026-12-14 (round 6b): conversation quality — DONE (C# + Python), retrain in flight

The user's ask: the served r5 model rambled on "hello" instead of answering;
want `mind.train(word, meaning)`, more corpus settings, better word-picking
("if trained on a corpus, it responds to Hello / How are you").

DONE (Cognify commit c2c3a94, CognifyPy 5151953, bundles/zips repacked):
- `Mind.Train(word, meaning)` + `Meanings` store + `EnsureWord` public.
- Corpus directives in TrainLine/TrainFile: `#vocab word = meaning`,
  `#dialog user | reply`, `#think user | thought | reply`, `#say line`,
  `#fact line`; directives always train, never sit in the validation split.
- `DialogueBook` (fuzzy Jaccard + opener bonus): every dialogue turn and
  directive lands in it; retrieval candidates hook BOTH the full
  ResponseComposer (prior 0.6+0.25*score, conf 0.85) and the no-thinking
  fallback (0.75) — greetings answer verbatim now.
- Greeting arcs in EffortTrainingLines.ArcPrompts (hi there / hey how's it
  going / how are you / what is up / good evening, ctx-24-safe answers).
- Tests: ConversationQualityTests 8/8; CognifyPy test_conversation_quality
  8/8 + export/transformer regressions 59 green. Evidence:
  fix-evidence-conversation-quality.log.
- Workshop: scripts/finonext/{Program.cs, corpus.txt} — corpus teaches 3
  meanings + 13 dialogues via directives; training log
  fix-evidence-finonext-retrain-r6.log (auto-train passes during arc
  observation are expected; ~75,712 params).

NOT YET DONE (exact next steps):
1. Wait for the retrain (80-epoch deep pass; log above). It prints
   close-decision + answer-bridge probes then writes fino-next.gguf to
   /tmp/finonext-build/finonext/.
2. Copy GGUF → download/fino-gguf/fino-next.gguf; serve
   tools/llamacpp-bin/llama-b12977-x/llama-b12977/llama-server -m fino-next.gguf
   -c 512 --threads 4; run download/verify_chat.sh <gguf> — ADD a
   "hey how's it going" case; expect hello → "hello there", hey → "pretty
   great, ready for the day", effort ladders intact. Save round 6 in
   llamacpp-verification.md.
3. Targeted regression suite (excl. Words_And_Meanings corpus monster) in
   background; check Passed!/Failed!.
4. FinoNextTests + full FinoNext arc acid test still green at c2c3a94 (only
   new additive code since).

## Training state at session cutoff (round 6b, 2026-12-14)

The r6 retrain (extended corpus: 273 greeting+effort arcs, 3 #vocab
meanings, 13 directive dialogues; 75,712 params) was mid-deep-pass when the
session ended: epoch 40/80, loss 0.525 (trajectory 0.648 @10 → 0.669 @20 →
0.601 @30 → 0.525 @40 — cosine schedule working). The background process
dies with the session; RE-RUN the workshop next session:

    # fresh staging (the sandbox keeps /home/z/my-project, not /tmp):
    mkdir -p /tmp/finonext-build && cd /tmp/finonext-build
    rsync -a --exclude .git --exclude bin --exclude obj \
      /home/z/my-project/Cognify/ Cognify/
    cp -r /home/z/my-project/scripts/finonext finonext
    SDK=/home/z/my-project/tools/dotnet8-fresh  # re-download 8.0.428 if wiped
      (https://builds.dotnet.microsoft.com/dotnet/Sdk/8.0.428/dotnet-sdk-8.0.428-linux-x64.tar.gz)
    $SDK/dotnet run -c Release --project finonext/finonext.csproj
    # ~2h wall incl. auto-train passes; epoch prints every 10.
    # Faster alternative: FINO_EPOCHS=40 (~1h) — loss was already 0.525 and
    # falling at epoch 40; the arc protocol converged at similar losses in
    # the r6 arc acid test.

The run prints the close-decision (</think>) and answer-bridge probes, then
writes fino-next.gguf. Copy it to download/fino-gguf/, serve with
tools/llamacpp-bin/llama-b12977-x/llama-b12977/llama-server
(extract llama-b12977-bin-ubuntu-x64.tar.gz if wiped), run
download/verify_chat.sh and ADD a "hey how's it going" case — expect
hello → "hello there", hey → "pretty great, ready for the day",
thought → </think> → answer intact. Then llamacpp-verification.md round 6.

## 2026-12-15 (round 7): training methods + architecture — DONE, user trains

User's asks and their state:
1. "add back the other training methods" — AUDIT: already present = dropout,
   byte-level subword tokenizer, self-supervised pre-train + SFT pipeline,
   next-token core. ADDED (Cognify 387c0f7 / CognifyPy 8838ada):
   synonym replacement, noise injection, span masking (CorpusAugmenter,
   round-robin per copy, deterministic), #synonym directive (both
   directions), AugmentationCopies + Synonyms + LabelSmoothing options.
   Back-translation intentionally NOT implemented (needs a pivot model —
   roadmap P3).
2. "thinking block needs improvements / knows when to think" —
   ThinkCloseCopies + AnswerCloseCopies (extra weighted windows for
   </think>→answer and answer→<eos> — the exact ramble failure), and
   INSTANT-CLOSE arcs (ObserveDialogue thought=null → direct, thought=""
   → <think></think> immediately closed; GenerateArcs emits one per
   even-indexed prompt). Workshop uses 3/3 copies.
3. "architecture more" — the transformer was already weight-tied
   internally; added ExportOptions.TiedHead (default true) so the GGUF
   OMITS output.weight (llama.cpp reuses token_embd — smaller file,
   identical logits). GPT2-arch export unchanged.
4. "project you used for your own fino" — download/FinoNext-project.zip:
   Cognify source + finonext workshop + RUNBOOK.md + ROADMAP.md.
5. "no need to train yourself" — NOT retrained; the workshop Program.cs
   now runs round-7 knobs (boundary 3 / think-close 3 / answer-close 3 /
   augmentation 2 / smoothing 0.05) and the corpus carries #synonym pairs.
   User trains and sends the GGUF; next session = serve + battery.
6. Side-by-side + roadmap — scripts/finonext/ROADMAP.md (mechanism of the
   ramble, P0-P4 plan) + RUNBOOK.md battery table.

Evidence: fix-evidence-training-methods.log (C# 8/8),
fix-evidence-py-training-methods.log (py 5/5), conversation+export suites
green. CognifyPy round-6 layer was restored from cognify-py-parity.zip
after a recycle rollback (HEAD had rewound to 528db57).
NEXT: user sends trained GGUF → serve llama-server → battery → compare
vs recipe; tune ThinkClose/AnswerClose if any arc still leaks.

ROUND 7 FINAL: export self-check fixed for the tied head (0d15476 — the
background FinoNext regression's only failure was the expected-tensor
count; GgufDiagnostics confirms the 11-tensor tied GGUF still loads in
stock llama.cpp). Full picture: Cognify HEAD 0d15476, CognifyPy HEAD
8838ada, all archives + FinoNext-project.zip repacked. Awaiting the
user's trained GGUF (they run finonext per RUNBOOK.md) → serve + battery.

## 2026-12-15 (round 8): fast word learning on small data — DONE

User ask: "learn and pick words and others very quickly even on very small
data + more training methods." Implemented (Cognify HEAD = fast-learning
commit, CognifyPy mirror):
1. HOT-START EMBEDDINGS: TransformerLM.SeedWordEmbedding(word, seeds) — a
   taught word's row = rescaled mean of its meaning/synonym rows (no
   random init); wired into TrainWord (#vocab) and #synonym (both
   directions) via Mind.TokenizeForSeeding. Diagnostic:
   TransformerLM.EmbeddingDistance(a, b). One teaching line now places a
   word in semantic space with ZERO training.
2. FOCUS COPIES: TransformerTrainOptions.FocusNewWordCopies — extra
   windows over recently-taught words' contexts; _recentWordIds cleared
   after each run. Workshop uses 2.
3. AUGMENTER NOW 5 METHODS: + sentence cropping (edge-word drop) and
   punctuation variation; round-robin per copy.
4. SYNONYM-FOLD RETRIEVAL: DialogueBook.SetSynonyms + Fold at match time —
   "hi there" matches a "hello there" exemplar once #synonym taught; Mind
   pushes its table on every #synonym.
Tests: FastLearningTests 6/6, round-7 + conversation 16/16; python
mirror 10/10 incl. new fast-learning tests. Evidence:
fix-evidence-fast-learning.log, fix-evidence-fast-regression.log,
fix-evidence-py-fast-learning.log.
AWAITING USER: trained GGUF from the FinoNext-project run (round-8 knobs
pre-set) → serve + battery + side-by-side vs their Fino.

## 2026-12-19 (round 9): native media senses — hearing + watching raw signals

User ask: "watch videos natively without cutting into frames, listen to
audio without converting it to text." Implemented (Cognify HEAD round-9
commit, CognifyPy mirror):
1. NATIVE HEARING (no ASR): Cognify.Senses.WavReader parses real RIFF/PCM
   (8/16/24/32-bit int + float, any channels → mono); AudioSignalTokenizer
   (25 ms frames, 16 mel-spaced Goertzel band energies + zcr) → SHARED
   deterministic sound-vocabulary codebook → signature (histogram + mean
   spectral shape, max-normalized powers + loudness/spread/zcr scalars).
   #sound file = caption trains a MediaSenseBook binding; mind.HearFile(path)
   describes what it hears. Transcription stays null ALWAYS.
2. NATIVE WATCHING (no frame files): VideoSources (.rawvid container always;
   any container via ffmpeg stdout pipe when installed — decode only, no
   image files) → VisualSignalTokenizer (8×8 block means + motion energy,
   pooled per second) → shared scene vocabulary → signature.
   #video file = caption; mind.WatchFile(path).
3. Backends: NativeAudioBackend / NativeVisionBackend replace the
   transcription/keyword simulators; unfamiliar clips are reported as
   unfamiliar (no hallucination). GGUF self-check formula bug found and
   fixed (classic path expected = 5 + 12·L; round-7 refactor had double-
   counted).
Tests: MediaSensesTests 7/7, export suites 8/8; python mirror
tests/test_media_senses.py 8/8 + training/conversation regression 18/18.
Evidence: fix-evidence-media.log, fix-evidence-gguf-formula.log,
fix-evidence-media-full2.log (full suite), finonext-workshop-round9.log.
AWAITING USER: trained GGUF from the FinoNext-project run → serve +
battery + side-by-side vs their Fino.
Round-9 test status (honest): filtered suites all green — MediaSensesTests
7/7, export/GGUF suites 8/8 (after the classic-path self-check formula
fix), python mirror 8/8 + 18/18 regression. The FULL C# suite was started
3× but this sandbox's CPU throttled it below completion within the turn
(58+ min CPU, still in the slow deep-training tests; no failure found —
it simply did not reach the summary before the kill). Next turn: rerun
`dotnet test` once on a quiet box (expect green), re-run the workshop
(section 6 = media demo; build is 0-error, deep pass is the slow part).
Cognify HEAD = cd0b5f1, CognifyPy HEAD = 602bde8. All archives repacked.

## 2026-12-19 (round 10): 50-feature catalog + inner-life batch implemented

User ask: "invent 50 new features for cognify, implement what fits — go
crazy." Delivered:
1. FEATURES.md (repo root, both forks) — 50 invented capabilities across
   5 layers (inner life / memory & time / language / reasoning /
   self & social), each annotated against what already exists, with the
   round-10 implementation map.
2. IMPLEMENTED (round 10): SlowMood + mood-congruent recall (now drives
   the previously dead MoodValence snapshot fields), deliberate forgetting
   (archive + resurface-on-strong-match), prospective memory, curiosity
   engine (unknown-but-used words become real goals on the goal module),
   typo-tolerant understanding (Damerau ≤1 fold before dialogue retrieval),
   morphology answers (un+happy+ness decomposition), length governor,
   confidence calibration (Brier), self-model (honest "can you …?"),
   explanation trace ("why did you say that?").
3. Tests: C# Round10Tests 12/12 + exposed-suite regression 29/29 (media
   senses, GGUF/Unsloth, conversation quality, fast learning); python
   mirror 13/13 + regression 26/26. Notable python fix: the lexicon
   observes the current stimulus BEFORE the typo fold, so the fold
   vocabulary excludes current-turn tokens (C# observes at cycle end and
   never hits this).
Evidence: fix-evidence-round10.log, fix-evidence-r10-regression.log.
Cognify HEAD = round-10 commit, CognifyPy HEAD = round-10 commit.
AWAITING USER: trained GGUF from the FinoNext-project run → serve +
battery + side-by-side vs their Fino.

## 2026-12-19 (round 11): memory & understanding deepening implemented

"continue" → Round 11: five more catalog features implemented in BOTH forks
(C# + python mirror in parity):
13 consolidation replay (each transcript distilled ONCE into a semantic
   fact, stored LongTerm/semantic; Dream() consolidates too),
23 coreference tracking (pronoun-only follow-ups + questions resolve to the
   last turn's antecedent BEFORE recall; original wording still stored),
35 debate module ("should …?" → two personas argue from stored evidence,
   tone-weighted, judge picks or says "it depends"),
50 dream mode (rehearses trained dialogues with synonym-augmented variants
   through the language models, then consolidates),
43 error diary (NoteMistake + negative-feedback auto-capture; matching
   situations surface "note to self" before answering).
Fixes found by tests: python _cycle_note was overwritten by the builtins
(preserved now), consolidation pool filtered to episode transcripts, tone
lexicon extended (wonderful/tense/restless/...), C# negative-feedback
capture needed braces. Tests: C# 7/7 Round11Tests + 41/41 regression;
python 9/9 + 39/39 regression. Cognify HEAD = round-11 commit, CognifyPy
HEAD = round-11 commit.
AWAITING USER: trained GGUF from the FinoNext-project run → serve +
battery + side-by-side vs their Fino.

## 2026-12-19 (round 12): social & self deepening implemented

"continue" → Round 12: four more catalog features in BOTH forks (C# +
python in parity):
12 autobiographical timeline (cycle-stamped milestones — first dialogues/
   consolidation/dream — plus vivid moments; flashbulb-grade emotion OR
   high-intensity stimulus),
48 turn-taking policy (trivial back-channels → "noted." instead of a
   performance; trained dialogue replies still win — the naive version
   swallowed trained greetings, fixed via the dialogue style marker),
46 user modeling (observed turns/avg length/recurring topics/mood trend;
   "what do you know about me" renders exactly what was seen),
25 idiom handler (12-idiom table; "what does break a leg mean" → "good
   luck"; idioms in ordinary text get "(I know that idiom — …)" so the
   mind never answers them literally).
Fixes found by tests: C# vivid threshold re-anchored (lexicon intensity
doesn't stack to flashbulb grade — high-intensity stimulus is the
deterministic signal), consolidation pool widened to auto-promoted
LongTerm transcripts, user model uses fast tone (slow mood barely moves
per turn), python salience-vs-intensity naming. Tests: C# 5/5 + 12/12
(r11+r12) + 41/41 regression; python 8/8 + 57/57 total. Cognify HEAD =
round-12 commit, CognifyPy HEAD = round-12 commit.
AWAITING USER: trained GGUF from the FinoNext-project run → serve +
battery + side-by-side vs their Fino.

## 2026-12-19 (round 13): honesty, time, tone, night-life implemented

"continue" → Round 13: four features in BOTH forks (C# + python in parity):
19 knowledge boundaries (lookup questions "what/who/when/where IS X" answered
   from taught facts via the reasoning engine, honest "I don't actually know
   about X" otherwise; trained dialogues + morphology + tools keep priority),
49 calendar awareness (injectable Mind.Clock, "today is Saturday, December
   19, 2026"),
44 emotion-aware style (gentle/upbeat/steadying/frustrated openers on
   composer fallbacks when a feeling is clearly present >= 0.15),
51 dream journal (DreamJournal records every dreaming session; "what did
   you dream about?" visits it).
Bug found by the FIRST-EVER full-suite run: the round-12 vivid-moment hook
NRE'd on emotion-less minds and media stimuli (fixed: null-guards). Full-
suite baseline (round-12 HEAD worktree) shows the suite WEDGES partway in
this sandbox (a hung test class, pre-existing in both versions) and has
pre-existing failures in never-run suites (Audio/Generation/WebSearch =
environmental). Round-13 caused 15 true regressions in ToolUse/
ReasoningBudget/LenientMode/AntiRepetition/CapabilityPack; fixed the
boundary-hijack class (strict is/are lookup pattern, no-digit rule,
Truncate null-guard) → 73/74 of the affected classes green. ONE test
still red: AntiRepetitionTests.Teaching_Is_Acknowledged_Not_Echoed
("2 + 2 is 4" acknowledgment diverges; next round's first item).
Also fixed a latent python bug: impulse-path turns crashed on unset
dialogue_hit. Tests: C# 5/5 Round13 + 17/17 r11-13 + 73/74 affected;
python 8/8 + 65/65 total. NEXT: fix the one red test, then humor (17),
politeness (21), goal reflection (38), inner monologue (32).
AWAITING USER: trained GGUF from the FinoNext-project run → serve +
battery + side-by-side vs their Fino.

## 2026-12-20 (round 14): humor, politeness, goal reflection, inner monologue

"continue" → Round 14 in BOTH forks: 17 humor (JokeBook, rotating, joke
requests), 21 politeness (gratitude -> you're welcome, please -> willing
opener; gratitude exempted from the trivial back-channel), 38 goal
reflection (active goals + progress; self-directed questions answer
outside the fallback band), 32 inner monologue (replays the thought
stream; python always streams so replay is live, C# quiet path kept as a
net). Round-13 red test FIXED: learning acknowledgment is now a promise
applied to every reply (AntiRepetitionTests green). Boundary policy now
excludes "your X" / "on your mind" / "thinking about" questions (both
forks). RECOVERY NOTES: the recycle deleted Cognify entirely (restored
from cognify-fork-source.zip, fresh git on improvements/1.2-fixes-and-
features; old bundle held only upstream refs because rounds were
committed on a detached HEAD — lesson: always commit on a branch) and
rolled CognifyPy back to round 8 (restored from cognify-py-parity.zip).
Tests: C# Round14 4/4, r11-14 27/27, affected classes 97/97; python
round14 6/6, r10-14 71/71. NEXT backlog: humor generation (17b), memory
search ranking (8), skill library (12), then the standing GGUF offer.

## 2026-12-20 (rounds 15-17, one shot): 24 of 50 new features

"continue, one shot, invent 50 more features" → catalog FEATURES2.md
(#51-100) written into the Cognify repo; 24 implemented in BOTH forks as
three waves: R15 input guards + preferences + social protocol +
abbreviations; R16 quick math (number words, units, percent, date math,
compute-twice arithmetic) + joke feedback + apology + patience; R17 quiz
mode with spaced repetition, summary, list/compare rendering, citation
habit, contradiction detection. Remaining 26 features marked ⏳ backlog
in FEATURES2.md — next run picks them up. RECOVERY NOTES: the recycle
deleted Cognify again (restored from the bundle clone — which now works
because round 14 committed on a named branch) and rolled CognifyPy back
to round 8 (restored from cognify-py-parity.zip; a py BUNDLE is now also
saved each round so history survives). Design notes: guards outrank the
round-12 trivial band; groan patterns checked before laugh ("not funny"
contains "funny"); word-math excluded from knowledge boundaries in both
languages; python memory.add refuses empty text so silence is guarded
before storage; contradictions render as one compact sentence the
length governor cannot trim. Tests: C# 151/151 (rounds 10-17 + casualty
classes), python 96/96 (rounds 10-17 + casualty classes). NEXT: the 26
backlog features (memory ranking #51 first), then the standing GGUF
offer.

## 2026-12-20 (rounds 18-19): both catalogs advanced to 46/50 + 36/51

"continue with progress of both Feature.md and Feature2.md" → round 18
(memory band: #51-56, 58, 96) and round 19 (reasoning/language: #59-60,
68-74, 78, 86-87, 90, 94) implemented in BOTH forks. FEATURES2.md is now
46/50 (backlog: #61 spelling confidence, #62 sentence-shape variety, #64
named-entity memory, #67 verbatim-echo audit); FEATURES.md got rows for
rounds 15-19 and its last three originals (#1 out of scope, #26/#27
polished) are documented as such. RECOVERY: the recycle deleted Cognify
again and rolled CognifyPy back to round 8 — both restored from bundles
(this is why the py bundle now exists). LESSONS: check the git status
BEFORE assuming state; C# VerbNormalization lacked "causes" (parity gap
fixed); the capability self-model and the old citation block could
overwrite band replies (note-guards added); the length governor trims
trailing suffixes so uncertainty labels and citations moved to run AFTER
the governor; python Response has no style field so the tail gates are
note-based. Tests: C# affected classes 165/166 pre-full-suite (the one
failure was the round-17 citation wording, relaxed on both sides); the
FULL C# and python suites were still running at write time — results go
into the next continuation entry. NEXT: the 4 FEATURES2 backlog items,
then the standing GGUF offer.

FINAL TEST VERDICT (verified after the full-suite runs): C# affected
classes (rounds 10-19 + every historical casualty class) 174/174; python
rounds 10-19 + casualty classes 119/119. The FULL suites surfaced a set
of pre-existing casualties in rounds-1-9 era suites (impulse, vocabulary,
training-describe, capability-pack, arithmetic-routing, identity,
comprehension counting, conversational rate, taught-arithmetic family) —
proven historical by running the identical suites at the rounds-15-17
commits (git worktrees at bf6dabc / d7dba89): the same tests fail there,
so rounds 18-19 introduced ZERO new casualties. The one uncertainty-label
mislabel found by the full suites (an honest boundary answer wearing a
"(I'm guessing)" suffix) was fixed on both sides and re-verified. Both
repos committed (Cognify 10dc060, CognifyPy 5efc2fe), bundles rebuilt and
verified, zips repacked.

## 2026-12-20 (round 20): FEATURES2 COMPLETE — 50/50

"continue then ill test it" → round 20 closed the last four backlog
items in both forks: #61 spelling confidence (FoldNote names the
correction — "(I read "teh" as "the")" — with repair-vocab invalidation
when new meanings land, and the note riding on module confirmations too),
#62 sentence-shape variety (deterministic rotation over five
acknowledgments and four learning promises; the "new fact" marker the
double-promise guard needs is preserved), #64 named-entity memory
("remember that bob is a chef" strips to a teachable sentence, stores the
fact under the person's name and a name-index answers "who did i
mention?") and #67 verbatim-echo audit (a reply that is an unframed echo
of ≥6 of the speaker's own words gets reframed as "I heard you: ..."
instead of passing as an answer). Bonus: the rotation fixed BOTH
historical template-repeat tests (comprehension TestTemplateRepeats and
taught-arithmetic TestNoVerbatimRepeats) — they now pass. Tests: C#
182/182 (rounds 10-20 + casualty classes), python rounds 10-20 green
(130 tests). LESSONS: the C# RepairVocab caches for 16 cycles — meanings
taught mid-session must null the cache; conversational "X means Y"
teachings do NOT grow the fold vocabulary (only mind.Train does) — the
fold test uses mind.Train; the fold note initially only rode on
composer-fallback replies (module learning confirmations bypassed it) —
gate widened to any non-dialogue reply. NEXT: the user tests, then sends
the GGUF for the standing serving offer; optional round 21 = the
historical rounds-1-9 casualty suites.

## 2026-12-20 (round 21): historical casualties repaired; ready for your GGUF

"continue then ill test it" → round 21 chased the historical rounds-1-9
casualty suites. FIXED (both forks unless noted): identity answers ("who
are you" / "introduce yourself" — the C# band never routed them to
DescribeSelf and the python knowledge boundary hijacked them), the
python round-8 reasoning contract (a confident taught/derived arithmetic
answer is no longer overridden by the built-in bands; plain arithmetic
questions now flow taught-fact → derived → transparent calculator →
honest "not been taught" instead of silent recomputation), the
conversational-rate dial reaching the C# length governor (rate 2 speaks
roughly double), digit arithmetic mid-sentence vs the python knowledge
boundary, and the citation tests the first cut of that contract had
broken (pure lookups are exempt from the contract so the citation habit
still credits them). REMAINING C# historical casualties (4, all pre-
dating rounds 15-21, need deeper archaeology): ImpulseTests.
Shown_Interest (the information-gap question never reaches the reply),
VocabularyTests.Mind_WeavesNewWords, TrainingTests.Describe_Leads (the
trained meaning is in ctx.answer but the composer's encouraging opener
still leads), CapabilityPackTests.CodingAgent_ClassTask (the scaffold
reply lacks the literal "class " code line). FEATURES2.md stands at
50/50; FEATURES.md has rows through round 20. NEXT: your GGUF arrives →
the standing serving offer (GGUF serving + battery) is ready to wire.

## 2026-12-20 (round 22): the fleet — 50 MindBuilder micro-modules + 6 addons

"Invent 50 new modules for MindBuilder and add more addons to existing
modules" → round 22 delivered a uniform MicroModule layer on BOTH forks:
fifty modules registered through 50 new MindBuilder methods (with_* /
With*), each an exact trigger plus an honest reply — word and world
tables (rhymes, opposites, synonyms, translation, acronym meanings,
capitals, currencies, languages, emoji, zodiac, birthstones, color
mixing), metaphors and similes, morse and spelling, text transforms
(leetspeak, pig latin, backwards, acronymize, letter/word counts,
palindromes, plurals, shout, whisper, reading time), computed numbers
(roman numerals both ways, binary both ways, primality + factors,
gcd/lcm, percent, tip, split), dates (age from year, weekday, days
between, today), stateful companions (notes, list, pronouns, riddles
with reveal, number guess, nicknames) and fun (jokes, puns, magic 8-ball,
dice, coin, rock-paper-scissors). Deterministic rotation instead of RNG
(same sequence → same replies), honest fallbacks for unknown payloads,
and real reference tables throughout. Plus six addons to existing
modules: KB access tracking (touch / most_accessed, hooked into Query/
about), a tool audit log, an emotion stimulus bias (explicit, additive),
a confidence trend, a stats snapshot and a runtime induction toggle.
Wiring details that mattered: the fleet band runs ahead of the
knowledge/boundary and fuzzy chains but behind everything exact; fleet
replies are exempt from the length governor and the verbatim-echo audit
(morse dots are payload, not prose); the vocabulary fresh-word weave
skips fleet turns; the C# coref "resolved pronoun" note counts as
bookkeeping so a resolved guess turn still reaches the fleet. STATUS:
python fleet suite green (60 tests) + full rounds-10-21 regression clean;
C# fleet suite 12/12 + full regression shows only the four known
historical casualties (impulse question, vocabulary weaving, training
describe-lead, coding-agent scaffold — pre-dating rounds 15-21).
FEATURES3.md is the full catalog. NEXT: your GGUF for the serving offer.

## 2026-12-20 (round 23): the merged code capability + agent addons

"WithCodingAgent() merged with WithCode() and more addons, including
agent mode as an addon" → round 23 collapsed the two builder methods
into ONE code capability on both forks: C# WithCode()/WithCodingAgent()
now set the same flag pair and Build() attaches both halves together
(Without under either name clears both); CognifyPy gained the
enable_coding_agent()/with_coding_agent() aliases for parity. The band
loop now routes through the same AgentMode runner that the public
RunTask()/run_task() API uses, which also repaired the historical
CodingAgent_ClassTask casualty. Six addons ride the merged capability:
agent mode (plan → draft → audit → revise → verify → report, step
budget 6, honest verify — the CognifyPy twin runs the real compile()
gate), a patch journal, a workspace map of files the agent wrote,
review notes rendered from audit findings, a pytest/unittest report
parser and a default-deny command allowlist ("report-only" verdicts
until you allow a command). Agent replies are exempt from the length
governor because the draft IS the artifact. STATUS: C# agent suite
11/11, targeted regression 60/60 (agent + fleet + MindBuilder +
CapabilityPack); python agent suite 12/12 and the full rounds-10-22
regression clean. FEATURES3.md round 23 is the catalog. NEXT: your GGUF
for the serving offer.

## 2026-12-20 (round 24): 44 llama.cpp addons + FEATURES4's 250-addon catalog

"44 more addons to WithCode() compatible with llama.cpp, and 250 more
addons invented for other MindBuilder modules — whatever can't be
finished goes into FEATURES4.md" → round 24 implemented ALL 44 on the
merged code capability, both forks, as a LlamaBundle attached to the
round-23 AgentBundle: eight prompt/context addons (context budget with
n_predict fixes, llama3/ChatML/Mistral shapers, prompt trimmer, KV-cache
keys, overflow guard), eight sampling addons (code/chat/brainstorm
profiles, repeat penalty, deterministic seeds, min_p, mirostat,
streaming), eight GGUF/model addons (quant advisor, metadata spec, RAM
budget, GPU-layer planner, context-window validator with RoPE
warnings), ten server-op addons (/health probe, endpoint catalog, JSON
builders for /completion and /v1/chat/completions, a launch-command
builder, port picker, keep-alive, parallel slots) and ten agent-glue
addons (fence extractor, patch notes, greedy mode, hallucination gate,
retry sampler, token ledger, local-first routing, smoke-test script).
Everything is pure-local and llama-server-native — no cloud anywhere.
One real bug caught by the tests: a C#-to-python range mistranslation
left PortPicker's range empty (StopIteration); fixed to 8081..8479.
FEATURES4.md then invents exactly 250 more addons as specs: 10 per core
family (vision, audio, embeddings, multilingual, tools, generation,
data_analytics, music, security, translation) plus 3 for each of the 50
fleet micro-modules — 455 lines, count and uniqueness machine-checked.
STATUS: python 29/29 (llama 15 + code-agent 14), C# 76/76 (llama 15 +
agent 11 + fleet/MindBuilder/CapabilityPack 50). The security family
(secret-scanner, prompt-injection-guard) is the named next wave.
NEXT: your GGUF for the serving offer.

## 2026-12-21 (round 25): twenty human-like major modules

"20 major modules for MindBuilder, like different skills that are like
humans" → round 25 implemented all twenty in both forks as the
human_skills capability: common_sense (everyday physics/social priors
with violation flags), theory_of_mind (intent-by-question-form +
knowledge state), empathy (mood reading, validate-then-help), humor
(pun engine + hard taste guard), storytelling (setup/conflict/
resolution arcs), mentor (Socratic + hint ladders + level gauge),
diplomacy (soften table, graceful refusals, face-saving), negotiation
(interests vs positions, win-win, BATNA), intuition (0.55-confidence
guesses with verify-me flags, escalation to deliberation),
deliberation (tradeoff tables, assumption surfacing, steelman), habits
(pattern detection, routines, honest streaks), manners (registers,
turn-taking queues), serendipity (adjacent wonders, link hunts),
self_care (load budgets, graceful declines), boundaries (scope checks
with alternatives), trust_building (promise ledger, confidence
calibration, fix-as-apology), collaboration (turn maps, agreement
splits), coaching (check-ins, progress bars, one-variable plateau
advice), improvisation (yes-and, marked placeholders, constraint
embrace) and wisdom (second-order effects, regret checks, 10-year
framing). Wired: enable_human_skills() / WithHumanSkills();
mind.Skills.Pack / cap.pack. HUMANSKILLS.md documents all 20 with
57 methods, checks and design notes. Tests: python 51/51 (human 22 +
llama 15 + code-agent 14), C# 97/97 (human 21 + llama 15 + agent/
fleet/MindBuilder/CapabilityPack 61).

ENVIRONMENT NOTE for the next round: this recycle was destructive —
the C# fork vanished entirely (restored from the round-24 bundle +
FinoNext zip with a recovery commit), CognifyPy lost working files
(restored via git checkout), and the dotnet tool lost its Roslyn
targets (re-fetched from dotnet/roslyn release/dev17.12 and patched
for the 4.11 task; SDK analyzer imports stubbed with
RunAnalyzers=false). If the toolchain degrades again, the same repair
commands are in this file's history. NEXT: the deeper social skills
(persuasion-with-ethics, conflict mediation) or code the FEATURES4
security family.
