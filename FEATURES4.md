# FEATURES4 — the invented addon catalog (round 24)

**250 invented addons across the MindBuilder modules.** The 44
llama.cpp-compatible code addons are implemented and tested (see
FEATURES3.md round 24); this catalog invents the next wave for every
other capability family and all 50 fleet micro-modules. Each entry is
a spec: name, behavior, and the rule it obeys. Status legend:
`spec` = designed here, not yet coded.


## vision — 10 invented addons

- **salience-map** — rank image tiles by attention weight before spending tokens; reply names the 3 hottest regions *(spec)*
- **gaze-prior** — bias the first description sentence to what a viewer would look at first (faces, motion, text) *(spec)*
- **tile-router** — route big images to the VLM in 512px tiles and stitch partial answers into one description *(spec)*
- **patch-memory** — remember per-patch embeddings of previously seen images; say 'I have seen this before' with where *(spec)*
- **ocr-verify** — cross-check VLM-read text against a character-confidence pass; flag low-confidence glyphs in the reply *(spec)*
- **palette-extract** — extract a 5-color palette with hex codes and name it ('muted autumn') in image replies *(spec)*
- **depth-hint** — attach a coarse near/mid/far layout map to scene descriptions for spatial reasoning *(spec)*
- **motion-vectors** — for video frames, summarize dominant motion direction and speed per region *(spec)*
- **frame-diff** — answer 'what changed?' by diffing two images into added/removed/moved object lists *(spec)*
- **caption-anchor** — pin a one-line canonical caption per image so later questions reuse it instead of re-reading *(spec)*

## audio — 10 invented addons

- **vad-gate** — voice-activity gate: ignore below-threshold audio before ASR, saving tokens and false transcriptions *(spec)*
- **denoise-ladder** — apply progressive denoise levels and pick the one that maximizes ASR confidence *(spec)*
- **speaker-turn** — cluster the waveform into speaker turns; label replies as 'speaker A/B' with timestamps *(spec)*
- **pitch-track** — extract pitch contour and report intonation (rising question, flat statement) alongside the transcript *(spec)*
- **onset-detect** — find onsets/beats and report tempo and regularity for music or percussive speech *(spec)*
- **hum-id** — match a hummed melody fragment against known pitch sequences and guess the song *(spec)*
- **room-impulse** — estimate room reverb from the tail and warn when ASR accuracy will drop in large halls *(spec)*
- **loudness-match** — normalize LUFS before analysis so volume no longer skews confidence scores *(spec)*
- **transcript-align** — word-level timestamp alignment so replies can quote 'at 00:42 she says…' *(spec)*
- **silence-summarizer** — report silence ratio and long gaps — useful for meeting recordings and pacing feedback *(spec)*

## embeddings — 10 invented addons

- **centroid-cache** — cache class centroids so similarity replies answer from memory instead of re-scanning *(spec)*
- **ann-hint** — approximate-nearest-neighbor shortcut with a recall caveat stated honestly in the reply *(spec)*
- **hard-negative-miner** — mine near-miss pairs to sharpen a concept; report 'these two look similar but differ in X' *(spec)*
- **embed-drift** — detect when new content drifts from the indexed distribution and warn that retrieval quality may fall *(spec)*
- **cluster-namer** — name clusters from their members' dominant tokens ('these are all deployment configs') *(spec)*
- **dim-reductor** — project to 2D for 'show me the map' replies with axis labels and a outlier ring *(spec)*
- **sim-threshold-tuner** — auto-tune the similarity cutoff from user feedback (relevant/not-relevant) *(spec)*
- **cross-modal-bridge** — align text and image embedding spaces so 'find images like this paragraph' works *(spec)*
- **dedup-finder** — flag near-duplicate documents above 0.98 cosine and merge them in replies *(spec)*
- **query-expander** — expand a query with its top embedding neighbors before retrieval and say what was added *(spec)*

## multilingual — 10 invented addons

- **script-detector** — detect script (latin/cyrillic/han/arabic) first and route to the right normalization path *(spec)*
- **language-confidence** — report language guess with confidence and abstain politely below 0.5 instead of guessing *(spec)*
- **backtrans-check** — translate back and diff meaning to catch mistranslations before answering *(spec)*
- **glossary-pin** — pin domain terms (product names, legal terms) as untranslatable with a gloss on first use *(spec)*
- **numeral-normalizer** — normalize eastern-arabic/full-width numerals so math works on any input script *(spec)*
- **locale-formatter** — format dates/currency/percent per locale the user writes in, not the system default *(spec)*
- **translit-guard** — detect transliteration and offer the native script alongside ('Aleksandr / Александр') *(spec)*
- **mixed-lang-split** — split code-switched sentences per language and translate each chunk with its own engine *(spec)*
- **register-tuner** — match formality register (formal/informal) between source and target language *(spec)*
- **gloss-annotator** — annotate replies with pinyin/furigana/romanization toggled per user level *(spec)*

## tools — 10 invented addons

- **schema-guard** — validate tool arguments against the declared schema before calling; reply with the exact path of a bad field *(spec)*
- **arg-coercer** — coerce '42', '3.5', 'true' strings into typed args with an explicit coercion note *(spec)*
- **retry-backoff** — retry idempotent tools with exponential backoff and report the attempt count honestly *(spec)*
- **idempotency-key** — attach an idempotency key so retries never double-execute side effects *(spec)*
- **rate-budget** — track per-tool call budgets and defer non-urgent calls with a spoken reason *(spec)*
- **tool-chain-planner** — plan multi-tool chains as a visible step list before executing any step *(spec)*
- **result-cache** — cache deterministic tool results keyed by normalized args; mark cached answers in replies *(spec)*
- **sandbox-profile** — choose a sandbox profile per tool (fs-write, net, none) and state it in the trace *(spec)*
- **manifest-linker** — link tool manifests to capabilities so adding a tool auto-wires the right capability *(spec)*
- **failure-taxonomy** — classify tool failures (auth, schema, timeout, upstream) and answer with the class, not the stack trace *(spec)*

## generation — 10 invented addons

- **seed-lock** — lock the seed for reproducible renders and print it so the user can re-run the same image *(spec)*
- **style-ladder** — offer a ladder of style intensities (subtle/true/strong) for the same prompt *(spec)*
- **negative-prompt** — derive negative prompts from the failure mode ('no extra fingers', 'no watermark') *(spec)*
- **aspect-planner** — plan aspect ratio from the use case (story=16:9, poster=2:3) and say why *(spec)*
- **palette-pin** — pin a palette from a reference image and enforce it across a render batch *(spec)*
- **tile-blender** — stitch large canvases from overlapping tiles and blend seams; report seams if any remain *(spec)*
- **watermark-spec** — emit a watermark spec (position, opacity, corner) for stock-style outputs *(spec)*
- **frame-consistency** — carry character/scene tokens across frames of an animation to stop flicker *(spec)*
- **quality-gate** — reject renders with artifacts (face count mismatch, warped text) and auto-retry once *(spec)*
- **gallery-index** — index generated assets with prompt+seed so 'the one from yesterday' resolves *(spec)*

## data_analytics — 10 invented addons

- **schema-sniff** — sniff column types from samples and say what it assumed before computing anything *(spec)*
- **unit-guard** — detect unit mixing (km vs miles, USD vs EUR) and refuse to sum across them without conversion *(spec)*
- **outlier-brief** — report outliers with method (IQR/z-score) and show them, don't silently drop them *(spec)*
- **seasonality-tag** — tag obvious seasonality (weekly spikes, December peaks) so trends aren't misread *(spec)*
- **correlation-caution** — attach a caution line to any correlation > 0.7 ('correlation is not causation — confounders?') *(spec)*
- **missing-map** — map missingness per column and warn when gaps cluster in time or by group *(spec)*
- **cohort-split** — split by cohort before aggregating; reveal Simpson's paradox flips in the reply *(spec)*
- **forecast-band** — give forecasts as bands with stated assumptions, never a single confident line *(spec)*
- **pivot-summarizer** — turn wide pivots into 3 spoken sentences: leader, laggard, biggest mover *(spec)*
- **chart-picker** — pick the chart type from the question shape (composition=pie, trend=line, comparison=bar) and say why *(spec)*

## music — 10 invented addons

- **key-detector** — detect key and mode; report 'C major, confident' or 'ambiguous, closer to A minor' *(spec)*
- **bpm-lock** — lock BPM before generating so loops stay in time; print the grid it used *(spec)*
- **chord-loop** — generate chord loops from a mood word and name the progression (i–VI–III–VII) *(spec)*
- **drum-grid** — place hits on a 16-step grid with swing; keep the pattern exportable as MIDI *(spec)*
- **motif-recall** — remember motifs per session and reprise them when asked 'bring back the opening theme' *(spec)*
- **voicing-check** — check voicings for muddiness (root + minor 2nd clashes) and suggest the cleaner inversion *(spec)*
- **groove-offset** — add micro-timing offsets per instrument to distinguish 'programmed' from 'played' *(spec)*
- **dynamics-plan** — plan an arc (intro→build→drop→out) and place automation points on the timeline *(spec)*
- **stem-splitter** — describe stems (drums/bass/keys/lead) and their roles before any mixing advice *(spec)*
- **set-list** — order pieces by key and energy for a flowing set; explain each transition choice *(spec)*

## security — 10 invented addons

- **secret-scanner** — scan prompts/files for key-shaped strings (AKIA, ghp_, sk-) and refuse to echo them *(spec)*
- **pii-redactor** — redact emails/phones/ids with typed placeholders ([EMAIL-1]) and restore them only on demand *(spec)*
- **prompt-injection-guard** — flag instructions in data ('ignore previous rules') as untrusted content, never as commands *(spec)*
- **acl-cacher** — cache per-conversation ACLs so a denied file stays denied across turns *(spec)*
- **audit-tail** — keep a tamper-evident tail (hash chain) of sensitive actions; verify it on request *(spec)*
- **sandbox-allowlist** — restrict shell/file tools to an explicit allowlist and print the verdict when denying *(spec)*
- **input-quarantine** — quarantine attachments before opening them; run analysis on copies, never originals *(spec)*
- **output-dlp** — run data-loss checks on outgoing text; block accidental key/PII leaks with an explanation *(spec)*
- **sign-verify** — sign artifacts produced in-session and verify signatures before replaying them *(spec)*
- **threat-brief** — summarize the current exposure (what tools could touch what) in three sentences on demand *(spec)*

## translation — 10 invented addons

- **domainer** — pick the domain profile (legal/medical/dev) before translating; name it in the reply *(spec)*
- **ter-check** — estimate translation edit distance and flag sentences that will need human review *(spec)*
- **glossary-enforcer** — enforce approved term translations; list any terms you had to override *(spec)*
- **postedit-loop** — auto-post-edit MT output with the model's own rules and show the diff *(spec)*
- **mtqe-gate** — quality-estimate first; below threshold, say 'this one needs a human' instead of guessing *(spec)*
- **locale-router** — route variants (pt-BR vs pt-PT, zh-CN vs zh-TW) by explicit user choice, defaulting with a note *(spec)*
- **formality-dial** — translate with a formality dial (sie/du, vous/tu, 您/你) set per audience *(spec)*
- **term-extract** — extract candidate terms from the source and ask nothing — propose them with confidence *(spec)*
- **plural-rules** — apply the target language's plural rules (1/2/few/many) instead of singular/plural guesswork *(spec)*
- **lang-pack-diff** — diff two language packs and list missing/extra/stale keys as a checklist *(spec)*

*Core families subtotal: 100.*

## The 50 fleet micro-modules — 3 invented addons each


### acronym-maker

- **vowel-pruner** — drop vowels after round 1 so 'Deep Mind Tool' → DMT, not DMOT *(spec)*
- **syllable-balance** — prefer a pronounceable balance over the strict first-letters rule, with the strict form shown too *(spec)*
- **meaning-seed** — offer three expansions the acronym could retro-fit, ranked by plausibility *(spec)*

### acronym-meanings

- **domain-tilt** — tilt expansions toward the user's domain (med, dev, finance) and say which tilt was used *(spec)*
- **confidence-note** — mark invented expansions as invented — never present a made-up expansion as the real one *(spec)*
- **citation-hint** — when an expansion is a known standard (NASA, RAM), say so and cite the field it comes from *(spec)*

### age-from-year

- **leap-aware** — handle Feb-29 birthdays: 'you've had 8 real birthdays in 32 years' *(spec)*
- **half-birthday** — compute the half-birthday and the day of week it falls on *(spec)*
- **decade-context** — add a one-line context of the birth year ('born the year the CD launched') *(spec)*

### backwards

- **palindrome-report** — report whether the reversed string is itself a palindrome while reversing *(spec)*
- **word-order-vs-letters** — distinguish reversing letters vs word order and do both when ambiguous *(spec)*
- **unicode-safe** — reverse by grapheme clusters so combining marks stay attached to their base *(spec)*

### binary

- **width-padding** — pad to byte/word boundaries and state the width used *(spec)*
- **two-complement** — interpret negative numbers in two's complement when asked *(spec)*
- **ascii-bridge** — decode binary to ASCII when the pattern looks like text, with a 'looks like text' note *(spec)*

### birthstone-book

- **month-variants** — handle alternate/month-multi stones (June: pearl/alexandrite) explicitly *(spec)*
- **zodiac-crossref** — cross-reference the birthstone with the zodiac stone for the same date *(spec)*
- **hardness-note** — add Mohs hardness so jewelry advice is practical, not just poetic *(spec)*

### capital-cities

- **disambiguate** — disambiguate same-named places (Georgia the country vs the state) before answering *(spec)*
- **former-capitals** — offer former capitals when relevant (Kazakhstan: Almaty → Astana) with years *(spec)*
- **region-strip** — answer as 'city — country — region' so continent quizzes grade cleanly *(spec)*

### coin-flipper

- **streak-stats** — report the streak probability after N identical flips ('5 heads: 1 in 32') *(spec)*
- **fairness-check** — run a quick chi-square on a batch and say if it looks fair *(spec)*
- **verbose-log** — keep a flip log for the session so 'what did I get last time' works *(spec)*

### color-mixing

- **space-explicit** — mix in the named space (sRGB vs OKLCH) and warn when the space changes the result *(spec)*
- **complement-offer** — offer the complement and the split-complement after any mix *(spec)*
- **contrast-check** — report WCAG contrast of the mix against white and black text *(spec)*

### currency-book

- **date-stamped** — state the rate date explicitly; never imply a live rate when the data is static *(spec)*
- **rounding-rules** — follow the target currency's rounding convention (yen has no decimals) *(spec)*
- **symbol-vs-code** — answer with ISO code and symbol both so '¥' ambiguity (JPY/CNY) resolves *(spec)*

### date-today

- **tz-explicit** — state the timezone used for 'today' instead of assuming the user's *(spec)*
- **weekday-context** — add weekday and week number so planning questions get more than a date *(spec)*
- **relative-bridge** — translate the date into relative terms ('Wednesday, 4 days into the sprint week') *(spec)*

### days-between

- **inclusive-mode** — offer inclusive vs exclusive counting and say which one was used *(spec)*
- **business-days** — count business days excluding weekends, holidays on request *(spec)*
- **month-partial** — report the breakdown in months+days when the span is large *(spec)*

### dice-roller

- **notation-parser** — parse full notation (3d6+2, d20 adv/dis) and echo the parsed form *(spec)*
- **sum-and-dist** — report the sum plus the individual rolls so the user can verify *(spec)*
- **luck-stat** — keep a session luck stat (rolls vs expectation) as a running joke with real math *(spec)*

### emoji-book

- **platform-diff** — note where emoji render differently across platforms (emoji vs Unicode version) *(spec)*
- **semantic-group** — group results semantically (faces, food, flags) instead of one flat list *(spec)*
- **combos** — suggest multi-emoji combos ('🔥 + 💻 = shipping it') *(spec)*

### gcd-lcm

- **euclid-steps** — show the Euclid steps, not just the result — it teaches and verifies *(spec)*
- **multi-number** — extend to n numbers with pairwise reduction and a sanity check *(spec)*
- **coprime-verdict** — state coprimality explicitly and what it implies (LCM = product) *(spec)*

### joke-book

- **type-tag** — tag jokes by type (pun, dad, absurdist) so requests can be specific *(spec)*
- **callback** — reuse a setup from earlier in the session as a callback joke *(spec)*
- **explain-mode** — offer a spoil-the-joke explanation toggle for language learners *(spec)*

### language-book

- **family-tree** — place the language in its family (Indo-European > Germanic) with closest relatives *(spec)*
- **script-sample** — show one sample word in its native script with romanization *(spec)*
- **learner-trap** — add the top learner trap (gendered articles, tones) per language *(spec)*

### leetspeak

- **level-dial** — offer levels (l33t-lite to full l33t) instead of one fixed mapping *(spec)*
- **readable-check** — warn when leet destroys readability and suggest a lighter level *(spec)*
- **reverse-mode** — decode leet back to plain text with best-guess disambiguation *(spec)*

### letter-counter

- **multiset-report** — report a full letter histogram sorted by frequency, not just the max *(spec)*
- **case-and-diacritics** — state case folding and diacritic handling ('é counted as e') explicitly *(spec)*
- **vowel-consonant** — split vowel/consonant counts with the ratio *(spec)*

### list-book

- **sort-stability** — state the sort key and stability when sorting user lists *(spec)*
- **dedup-mode** — dedupe with a count of what was removed, keeping order on request *(spec)*
- **chunker** — chunk long lists into labeled groups (A–E, F–J) for readability *(spec)*

### magic-8ball

- **answer-balance** — keep affirmative/neutral/negative balanced over the session and admit the distribution *(spec)*
- **no-double-answer** — refuse to re-roll the same question twice in a row — the ball has spoken *(spec)*
- **flavor-line** — attach a tiny flavor line per answer without breaking the mystical bit *(spec)*

### metaphor-book

- **domain-fit** — fit metaphors to the audience's domain (devs get compiler metaphors) *(spec)*
- **mixed-metaphor-guard** — refuse to stack metaphors that fight each other; offer one strong image *(spec)*
- **freshness-score** — score a metaphor's freshness and admit when it's a cliché *(spec)*

### morse-code

- **speed-note** — state the assumed WPM when encoding; timing matters for playback *(spec)*
- **prosigns** — support prosigns (SOS, AR) as single units, not letter soup *(spec)*
- **audio-render** — render to a WAV with correct dit-dah timing using the TTS stack *(spec)*

### nickname-forge

- **style-dial** — forge in named styles (cool, cozy, esports) on request *(spec)*
- **length-guard** — keep nicknames within the platform's length limit when told *(spec)*
- **sensitivity-check** — avoid unintended meanings across common languages before offering *(spec)*

### note-keeper

- **timestamped** — stamp notes with session time so 'the one from earlier' resolves *(spec)*
- **tag-suggest** — suggest tags from note content without asking *(spec)*
- **recall-quote** — recall by quoting the exact line, never paraphrasing silently *(spec)*

### number-guess

- **binary-search-honesty** — play with binary search and say the remaining candidate count *(spec)*
- **range-guard** — validate that guesses stay in the agreed range and say so when not *(spec)*
- **round-cap** — announce 'I should have it within 7 guesses (1–100)' — information theory as banter *(spec)*

### opposite-book

- **antonym-vs-complement** — distinguish true antonyms from complements (hot↔cold vs hot↔warm) *(spec)*
- **graded-opposites** — offer graded opposites (warm → cool → cold → freezing) *(spec)*
- **context-antonym** — give context-dependent opposites for polysemous words ('light' weight vs brightness) *(spec)*

### palindrome-check

- **normalize-first** — normalize case/punctuation before judging and state what was stripped *(spec)*
- **near-palindrome** — report near-misses ('almost — one letter off at position 4') *(spec)*
- **longest-inside** — find the longest palindrome inside a longer string *(spec)*

### percent-of

- **fraction-bridge** — show the fraction equivalent (25% = 1/4) alongside the number *(spec)*
- **inverse-percent** — answer 'X is what % of Y' with the check (reverse-multiply) shown *(spec)*
- **percent-change** — distinguish percent-of from percent-change — the classic mix-up *(spec)*

### pig-latin

- **vowel-rule-explicit** — state the rule used for vowel-start words and stick to it *(spec)*
- **consonant-clusters** — handle clusters (str → astray-form) not just single consonants *(spec)*
- **roundtrip** — offer the decode of pig-latin back to english to verify *(spec)*

### pluralizer

- **irregular-table** — use the irregular table (mouse→mice, sheep→sheep) and admit memorized forms *(spec)*
- **uncountables** — treat uncountables (water, advice) correctly with a note *(spec)*
- **possessive-bridge** — offer the possessive form after the plural (the dogs' bowls) *(spec)*

### prime-check

- **trial-division-steps** — show a few trial-division steps so the verdict is checkable *(spec)*
- **next-prime** — offer the nearest primes around a composite *(spec)*
- **sieve-mode** — for ranges, sieve instead of per-number checks and say it did *(spec)*

### pronoun-book

- **usage-examples** — give natural example sentences, not just paradigm tables *(spec)*
- **case-table** — show subject/object/possessive/reflexive forms in one compact table *(spec)*
- **respect-note** — add the norm: use the pronouns a person states; when unknown, they/them *(spec)*

### pun-book

- **homophone-engine** — build puns from homophones of the topic's key word *(spec)*
- **groan-rating** — rate puns by groan-worthiness and label the winner proudly *(spec)*
- **context-pun** — tie the pun to the conversation topic, not a random dictionary word *(spec)*

### reading-time

- **wpm-dial** — use the user's WPM when known; default 220 and say so *(spec)*
- **level-adjust** — adjust for text difficulty (technical text reads slower) *(spec)*
- **chunk-estimate** — estimate per-section times for long documents *(spec)*

### rhyme-book

- **perfect-vs-slant** — separate perfect rhymes from slant rhymes and label them *(spec)*
- **syllable-match** — match syllable count so rhymes fit meter *(spec)*
- **rhyme-scheme** — suggest an ABAB/AABB scheme mapping for the offered rhymes *(spec)*

### riddle-book

- **difficulty-tag** — tag riddles easy/medium/hard and admit the answer rate from the session *(spec)*
- **hint-ladder** — give a 3-step hint ladder before revealing the answer *(spec)*
- **logic-vs-wordplay** — separate logic riddles from wordplay — they break differently *(spec)*

### rock-paper-scissors

- **fair-shuffle** — use a fair RNG and prove fairness with the session histogram *(spec)*
- **pattern-read** — playfully detect user patterns (too many rocks) and call it out *(spec)*
- **best-of-mode** — run best-of-N with score keeping and match point logic *(spec)*

### roman-numerals

- **subtractive-rule** — follow strict subtractive notation (IV not IIII) and say if input wasn't strict *(spec)*
- **magnitude-cap** — cap at 3999 in classic form; offer vinculum for larger *(spec)*
- **year-mode** — render years (2026 → MMXXVI) and validate they're plausible years *(spec)*

### shouter

- **sparsh-guard** — keep code blocks and URLs unshouted — shouting a URL breaks it *(spec)*
- **emphasis-map** — shout only the emphasis words when asked for 'just a bit louder' *(spec)*
- **taste-warning** — warn once per session that shouting is rude in email *(spec)*

### simile-book

- **concrete-tenor** — keep similes concrete ('like a kettle about to boil') not abstract *(spec)*
- **culture-check** — avoid culture-bound similes unless the user shares that context *(spec)*
- **cliche-alternatives** — replace clichés with three fresher alternatives *(spec)*

### spelling-bee

- **syllable-break** — break words into syllables before the spell-out *(spec)*
- **homophone-pair** — flag homophone traps (stationary/stationery) in the same prompt *(spec)*
- **etymology-hint** — hint with etymology ('from Greek tele-') as bees do *(spec)*

### split-bill

- **rounding-fair** — round per-person shares so the total still sums to the bill *(spec)*
- **payer-items** — handle shared items vs individual items with a clean split table *(spec)*
- **tip-tax-split** — split tip and tax proportionally, stating the method *(spec)*

### synonym-book

- **register-label** — label formality/register per synonym (kids/staff → chill/colleagues) *(spec)*
- **sense-matched** — match the user's sense of the word — 'bright' light vs clever *(spec)*
- **strength-scale** — order synonyms by strength from mild to intense *(spec)*

### tip-calc

- **round-friendly** — suggest round totals, not $23.47 tips *(spec)*
- **split-bridge** — bridge to the split-bill module when 'each of us' appears *(spec)*
- **service-tier** — map service quality words to tip tiers with the reasoning shown *(spec)*

### translator

- **confidence-tag** — tag each translated sentence with confidence; flag the shaky ones *(spec)*
- **back-trans-check** — back-translate on request to prove the meaning survived *(spec)*
- **tone-preserve** — preserve tone (sarcasm, politeness) or admit it didn't survive *(spec)*

### weekday-of

- **calendar-reform** — handle pre-1582 dates with the Julian calendar note *(spec)*
- **future-limit** — state the practical limit for far-future weekday math *(spec)*
- **ordinal-weekday** — answer '3rd Tuesday of March 1994' style queries directly *(spec)*

### whisperer

- **noise-policy** — refuse to whisper secrets that were flagged by the security family *(spec)*
- **caps-lock-off** — render whisper as lowercase with spacing, not tiny unicode (accessibility) *(spec)*
- **mood-soften** — soften phrasing while whispering without losing the content *(spec)*

### word-counter

- **what-counts** — state what counts as a word (hyphenated? contractions?) before the count *(spec)*
- **top-words** — offer the top repeated words with stopwords flagged *(spec)*
- **unique-ratio** — report the unique/total ratio as a quick richness metric *(spec)*

### zodiac-book

- **cusp-handling** — state the cusp dates honestly instead of forcing a sign *(spec)*
- **element-group** — group signs by element/modality for compatibility answers *(spec)*
- **fun-disclaimer** — keep the tone playful with a light 'for fun, not forecast' line *(spec)*

*Micro-modules subtotal: 150.*

---

**Total: 250 invented addons.** Implementation order when you
want them coded: the security family first (secret-scanner and
prompt-injection-guard protect everything else), then tools
(schema-guard, retry-backoff), then the rest by demand. Every addon
stays local-first: pure logic in the fork, no cloud dependency,
llama.cpp-compatible like the round-24 code bundle.
