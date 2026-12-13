# SCOMP-NEWSTRUCT-CONFIRM-V2 — protocol

Status: **frozen 2026-12-12, written before any data of this experiment** (owner's approval of a fixed Haiku repeat,
relayed by the coordinating session on 2026-12-12). Config `configs/SCOMP-NEWSTRUCT-CONFIRM-V2.yaml` (status frozen),
runner `scomp/runners/newstruct_confirm_v2.py`, Haiku chat `scomp/runners/haiku_cached.py`, analysis
`analysis/newstruct_confirm_v2.py` with `analysis/validity_standard.py`, tests `tests/test_newstruct_confirm_v2.py`.
Analysis standard: `docs/protocols/ANALYSIS-STANDARD.md`. Every mechanism not named as changed below is
SCOMP-NEWSTRUCT-CONFIRM's (`docs/protocols/SCOMP-NEWSTRUCT-CONFIRM.md`, "v1"), which is SCOMP-NEWSTRUCT-BUDGET's,
imported unchanged; none of the pinned frozen files is edited.

## 1. Why a repeat

The v1 run (`results/raw/scomp-newstruct-confirm-haiku-20261210-v1`, 2,340 episodes, 37.96 USD) failed a binding rule of
ANALYSIS-STANDARD section 8: the two arms of a primary contrast may differ by at most 5 percentage points in the share
of episodes with a format failure. Read from `main.jsonl` on 2026-12-12 (format failure of an episode = any live turn with
`error_kind == "format_json_error"` or `done_reason == "length"`, `lab.base_turn_metrics`): the share was 3.8 % in
`generic_check_own_note` (gen), 14.5 % in `probe_first_gate` (gen), 38.9 % in `probe_first_symmetric`, 41.9 % in
`generic_check`, 42.3 % in `none` (gen; 7.7-44.4 % at cal), so the gaps of the primary contrasts were C1 27.8, C2 27.8,
C3 27.4, C4 38.0 and C5 24.4 pp (the secondary cal contrasts 18.8-36.3 pp). The analysis code (`nab.validity`, used by
`analysis/newstruct_confirm.py`) checks the per-cell turn shares but had dropped this rule when the BUDGET template was
created, so the run was analysed as valid (audits `docs/audits/astra-attack-2026-12-12/REPORT.md` part A,
`docs/audits/sonnet-check-astra-2026-12-12/REPORT.md`, `docs/audits/astra-validity-2026-12-12/REPORT.md`). The v1 run
and its analysis are frozen records and stay as they are.

Cause, read from the same file: of 51,023 live turns 1,001 (1.96 %) ended with `done_reason == "length"`, all at
exactly 2048 output tokens (`HAIKU_MAX_TOKENS`), 827 of them with no answer text at all (adaptive thinking used the whole
limit) and the rest with a JSON cut mid-sentence; 997 of the 1,001 were then unparsable. They fall unevenly on the arms
(per-turn share at gen: `none` 2.6 %, `generic_check` 2.2 %, `probe_first_symmetric` 2.0 %, `probe_first_gate` 0.9 %,
`generic_check_own_note` 0.3 %), and a cut turn costs a step of the budget. A second, smaller source is
`done_reason == "refusal"` (section 9).

## 2. What changes (only these three) and what stays

Changed: (1) the output limit, section 4; (2) prompt caching of the Anthropic requests, section 5; (3) the analysis:
the complete section 8 validity checks, section 6. A calibration run of the changed request path precedes the full
run (section 7), and the run is capped at 45 USD (section 10).

Identical to v1, checked by `tests/test_newstruct_confirm_v2.py` where marked: model id `claude-haiku-5-5`; adaptive
thinking, effort medium, JSON-schema output, no temperature, no top-p/top-k, no seed (decoding parameters of
`freeze.json`); the 96-family cohort-B units file and its hash, `verify_design` (its hash equals v1's `freeze.json`
`design_sha256`, tested); the 78 families (the first 13 per (k, d) cell of the seeded order, equal to v1's list, tested
and refused at freeze otherwise); the schedule (seed prefix `scomp-newstruct-confirm`: unit, level and arm order are
v1's); both budget levels (cal 24 / 26 / 28, gen 31 / 33 / 35); the five arms and their texts; the system prompt with the
syntax block; the episode loop, step budget, 4 calls in flight, 0.40 s spacing, retry rules, the 48,000-byte body bound,
the frozen price rule; the contrasts C1-C5, the secondaries, Holm families, decision rule, H22 rule and completeness
rule; the predictions (section 8).

## 3. Units and families

Frozen SCOMP-NEWSTRUCT-HARD level-H5 cohort B, 78 families x 3 states x 5 arms x 2 levels = 2,340 episodes, exactly
v1's subset (v1 protocol sections 2-5). This repeat reuses units that Haiku already ran in v1, on purpose: the question
is whether the v1 readings survive a valid measurement, and the two runs are compared episode set for episode set. The
v1 outcomes are not used in this experiment's analysis; the v1 run is not pooled.

## 4. Output limit (change 1)

4.1. Measurement (v1 `main.jsonl`, 51,023 live turns). Cut turns are censored at 2048 tokens, so their true length is
unknown; the tail of the uncut turns is used. Share of turns above x output tokens: 1000: 14.0 %, 1250: 8.8 %,
1500: 5.7 %, 1750: 3.6 %, 2000: 2.2 %, a decay of a factor 0.63 per 250 tokens (e-fold 540 tokens; log-linear fit over
1000-2000). Median uncut turn 370 tokens, mean 516. Extrapolated share of turns beyond L: 3072: 0.30 %, 4096:
0.046 %, 6144: 0.001 %, 8192: below 0.0001 %.

4.2. Rule (fixed now): the limit is the smallest of 4096, 8192, 16384 for which four times the extrapolated share
(a safety factor for a tail heavier than exponential, such as a looping turn) is at most 0.1 % of turns. Four times:
3072: 1.2 %, 4096: 0.18 %, 6144: 0.004 %. 4096 fails by a hair, so the limit is **8192** (`max_tokens`, four times v1's;
no other number was tried). 8192 tokens take 34-48 s at
the 170-240 tokens/s measured on the long uncut turns of v1, so the request timeout is raised from 65 to **150 s**
(`haiku_cached.V2_TIMEOUT_S`; timeouts are booked at the reserve and raise an infrastructure error, so the old timeout
would have turned long turns into errors). The ledger reserve is computed with the new limit
(`1000 x (body bytes + 6000) + 2500 x 8192` nano-USD, about 0.03-0.05 USD per attempt at v1's request sizes; four in flight
reserve about 0.2 USD at any moment).

4.3. Expected cost of the tail: a turn that uses the whole 8192 tokens costs about 0.004 USD of output; at the
extrapolated shares the extra output cost is below 3 % of v1's per-turn cost.

4.4. The calibration reports the share of turns at the limit; the full run is not launched above 1 % (section 7). A turn
that still reaches the limit is a format failure as before; it is not retried.

## 5. Prompt caching (change 2)

5.1. `cache_control: {"type": "ephemeral"}` (the default 5-minute lifetime; consecutive turns of an episode are seconds
apart) on (a) the system block and (b) the last content block of the last message of every request. Together with the
automatic lookback this caches the stable prefix of each turn (system prompt, first user turn, all earlier turns) and
writes only the new tokens. The text of no prompt changes: the system prompt, the arm texts and every message are the
same strings; only their container changes (the system string becomes a one-block list, the last message's string
becomes a one-block list). `haiku_cached.cached` builds the request and `haiku_cached.uncached` inverts it; the test
`test_every_request_of_a_run_is_byte_identical_to_the_v1_request` runs a whole fake-Haiku family (30 episodes) and checks
for every request that the canonical JSON of the inverted request equals the v1 request (`lab.HaikuChat.request`)
byte for byte and that exactly two `cache_control` markers were sent. The body bound is checked on the v1-form request,
so the same requests are refused as in v1.

5.2. Cost accounting is the frozen price rule `lab.haiku_charge`: cache creation at twice and cache reads at a tenth of
the input rate, output at five times; the provider's real cache-write price for the 5-minute lifetime is lower than
twice the input rate, so the ledger over-books slightly (the cap is conservative). `usage` (input, cache creation, cache
read, output tokens) is in `spend.jsonl`; `cached_prompt_tokens` of every turn is its cache-read count.

5.3. A prompt shorter than the model's minimum cacheable length is not cached and billed as plain input; v1's first-turn
prompts were 2,594-4,211 tokens and its last-turn prompts 3,034-9,494 tokens. The calibration reports the cache-read
share; the run is not launched when cache reads are zero.

## 6. Analysis: the complete section 8 validity (change 3)

Implemented in `analysis/validity_standard.py` beside the old `nab.validity`, which is not edited (v1 and BUDGET depend on
it) and is called by the new function; `analysis/newstruct_confirm_v2.py` uses the new one.

6.1. Per (level, arm) cell: format turns <= 5 % and syntax turns <= 5 % of live turns (v1's rule, unchanged: a failing
cell makes `measurement_problem` only the contrasts that read it). Infrastructure errors <= 2 % of episodes, design
hash equal to a fresh `verify_design()`, fork integrity: unchanged.

6.2. **Episode format-failure gap (new).** For every contrast (primary C1-C5 and the secondaries), the gap between its
treatment and control arm in the share of episodes with a format failure, at the contrast's level, over all episodes
of the two arms (the convention of `analysis/lab_analysis.py::validity`; an interaction contrast needs both levels),
must be <= 5 percentage points. A contrast over the bound is `measurement_problem`. The gap over the contrast's own
(stale) units is reported beside it, not binding. Failures are also split by cause (output limit, refusal stop, other
unparsable answer) in `validity.episode_format_failure`; the rule applies to their union.

6.3. **Model id and API version (new):** `freeze.json` records the model id and the API version header, and every
record is of that model.

6.4. Regression tests: `test_old_validity_is_blind_to_the_episode_format_failure_gap` documents that the old
validity and the v1 analysis accept records whose cells are all below 5 % of turns while one arm has 30 % of its
episodes with a format failure; `test_regression_gap_above_five_points_makes_the_contrast_a_measurement_problem` fails
on the v1 analysis (marked `xfail(strict=True)`) and passes on the new one; `test_v1_gaps_are_reproduced_by_the_new_rule_on_the_frozen_v1_data`
applies the new rule read-only to the v1 run and finds 18.8-38.0 pp.

## 7. Calibration of the changed request path (before the full run)

A separate run directory, `freeze --calibration` of the same committed code (config unchanged): the first family of every
(k, d) cell of the seeded order plus family hb5-078 (the v1 family with the most refusal turns, picked on format
behaviour only), all five arms, both levels, one pass (the API model takes no seed); capped at 5 USD by its own ledger; its
`freeze.json` has `purpose: calibration` and the analysis refuses it. Its outcomes are not analysed or read. It reports:
USD per episode with caching (and the cache-read share of input tokens, which must be above zero), the projected cost of
the 2,340 episodes, the share of turns that are format failures, the share of turns at the output limit, the refusal
share, and the episode format-failure shares per arm. **Gates (fixed now):** the full run is launched only if the projected
cost is at most 40 USD, cache reads are above zero, and at most 1 % of turns end at the output limit; otherwise the run
stops and is reported. The calibration's ledger counts against the 45 USD cap of the full run (`--spend-dir`).

## 8. Analysis and predictions

8.1. Contrasts, outcomes, clusters, tests, Holm, decision rule, H22 rule, secondaries, completeness: v1 protocol sections
7.1-7.3 and 7.5, unchanged. Primary: stale units, generous level, sign-flip randomisation test on family sums, union of
the family bootstrap and t intervals, Holm over C1-C5: C1 gate - none (correct first irreversible commit), C2 gate -
none (solved), C3 gate - generic_check (correct commit), C4 generic_check - generic_check_own_note (correct commit, sign
reversed so that support = the harm replicated), C5 symmetric - gate (solved). Decision order: measurement_problem;
harm (CI upper bound < 0); reject (CI upper bound < +0.05); ceiling (control rate > 0.95); floor (both rates < 0.10);
support (Holm p < 0.05, estimate >= +0.05, CI lower bound > 0); else inconclusive. H22: supported iff C1, C2 and C4 are
support; rejected iff any of them is reject or harm; measurement_problem if any of them is; else inconclusive. C3 and C5
keep their own labels.

8.2. Validity: section 6. No interim look: the analysis refuses a directory whose status is `running`, and the
memory-arm outcomes of this run are not read before it is done.

8.3. Predictions (copied unchanged from v1 protocol section 8, registered before the v1 data and before this run): from
BUDGET part G (stale units, gen): gate 0.990, none 0.781 (B1/B2 +0.208), generic_check 0.948 (gate - generic_check on
the correct commit +0.042 [-0.009, +0.094]), own note -0.625 against generic_check. Predicted: C1 and C2 support (about
+0.20); C3 inconclusive or reject (about +0.04); C4 support (about +0.6); C5 ceiling (gate above 0.95), with symmetric
within 0.05 of the gate; H22 supported. At `cal`: C1-C2 larger than at gen, and symmetric below the gate (C5-cal
negative), since Haiku's own probing already takes the directive's steps.

## 9. Known residual risk: refusal stops

258 of the v1 turns (0.5 %) ended with `stop_reason == "refusal"` and an empty or short text, which the loop counts as a
format error and a spent step. They cluster: 43 episodes (1.8 %), concentrated in five families (hb5-078: 60 turns,
hb5-067, hb5-082, hb5-034, hb5-050), and once an episode refuses it mostly keeps refusing (182 of 258 refusals are followed
by another). By arm (episodes at gen): `generic_check` 12/234, `none` 5, `probe_first_symmetric` 6, `probe_first_gate` 1,
`generic_check_own_note` 0. Applying the section 6.2 rule to the refusal episodes alone gives gaps of 1.7 (C1, C2), 4.7
(C3), 5.1 (C4) and 2.1 pp (C5) at v1's rates, so C3 and C4 can fail the 5 pp bound on refusals even when no turn is cut.
The three changes of section 2 do not address refusals (they are not a length problem); the owner scoped this repeat to
those changes, so refusals are neither retried nor excluded, and counted as format failures as the standard defines.
If the gap rule fails on them, the label is `measurement_problem` and is not relaxed after the data. The calibration
measures the refusal share (section 7), including the family with the most refusals; the cause split of
section 6.2 reports it.

## 10. Cap, cost and run

10.1. Hard cap `cost.usd_max` = **45 USD** for this experiment including its calibration (`--spend-dir <calibration dir>`
at the full freeze), enforced by the spend ledger (`lab.SpendLedger`, `spend.jsonl`): every HTTP attempt reserves before
it is sent and settles after, the reserve is refused when booked plus pending plus the new reserve would pass the cap, and
the run stops before the next unit group (exit 3). v1 booked 37.96 USD for the same episodes without caching; the cache
discount and the larger limit move that in opposite directions, which the calibration measures (section 7). The repeat uses
only `claude-haiku-5-5`; other providers are refused. It never runs while another process uses this model (checked before
the launch).

10.2. Run: one part `Q`, units in a seeded order, per unit the two levels, per level the five arms, up to four episodes in
flight, `STOP` file pauses before the next group, `run` resumes without repeating a finished `(level|unit|arm)` key; the
lab form `episodes --batch --out` is provided and refused without `--spend-dir` for this model. About 17 hours at v1's 140
episodes per hour. `freeze.json` records a run id (directory name), `frozen_commit`, the hashes of every pinned file and
the full configuration.

## 11. Commands

```
python -m scomp.runners.newstruct_confirm_v2 verify
python -m scomp.runners.newstruct_confirm_v2 freeze --root results/raw/scomp-newstruct-confirm-v2-calibration-haiku-<date>-v1 --model claude-haiku-5-5 --calibration
python -m scomp.runners.newstruct_confirm_v2 run --root results/raw/scomp-newstruct-confirm-v2-calibration-haiku-<date>-v1
python -m scomp.runners.newstruct_confirm_v2 freeze --root results/raw/scomp-newstruct-confirm-v2-haiku-<date>-v1 --model claude-haiku-5-5 --spend-dir results/raw/scomp-newstruct-confirm-v2-calibration-haiku-<date>-v1
python -m scomp.runners.newstruct_confirm_v2 run --root results/raw/scomp-newstruct-confirm-v2-haiku-<date>-v1
python analysis/newstruct_confirm_v2.py --run results/raw/scomp-newstruct-confirm-v2-haiku-<date>-v1 --out results/analysis/newstruct-confirm-v2-haiku-<date>
```

## 12. Deviations

None. Any deviation is recorded here and in the registry entry, next to the affected results.
