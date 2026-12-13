# Prediction written before looking: does naming one item to check crowd out the check that matters?

2026-12-13, about 04:20 EET, Claude Opus 5.5 (agent). **Status: the idea is post hoc.** It was found today in completed runs
(`hidden.py`, `hidden.csv`; the same count by hand-run code on the PROBE, HARD, BUDGET-Haiku and CONFIRM v1 runs). This file fixes
what it predicts for two data sets whose draws I have not examined.

**Measure.** Stale units in which the workable branch is hidden (`infeasible_unknown`), generous level. `found` = the raw item of the
workable branch was drawn successfully (`Got`) before the first valid craft. Intervals: family bootstrap, 10,000 draws.

**Known so far (`found`).** Gemma 4 12B and Qwen3.5 9B: generic check 97-100 %, none 90-96 %, pointer 83-84 %, pointer + note 57-69 %,
pointer + note + sentence naming the other products 9-28 %, symmetric list 99-100 %. Mistral Small: generic 99 %, none 51 %, pointer
38 %, pointer + note 7 %. Claude Haiku: none 52-62 %, generic 89-96 %, own note 22-48 %, pointer + note 90-98 %, symmetric 100 %.

## A. SCOMP-LIST-ORDER (fresh families, run finished 2026-12-12)

I have seen its completion, its first commits and three raw episodes, not this measure.

- A1. `gate_explicit`, both positions pooled: found below 40 % for Gemma and for Qwen.
- A2. `probe_first_symmetric`, both positions pooled, Qwen: found at least 95 %.
- A3. `gate_explicit`: position changes `found` by less than 15 pp, although it changes completion by 17 pp (Gemma) and 62 pp (Qwen).

## B. SCOMP-NEWSTRUCT-CONFIRM-V2 (Claude Haiku, still running, 2,230 of 2,340 episodes; no arm outcome seen)

Same families as v1, so this is a repeat with a corrected output format and not evidence on new families.

- B1. none: 45-75 %. B2. generic check: at least 85 %. B3. own note + generic check: at most 45 %.
- B4. pointer + note: at least 85 %. B5. symmetric: at least 95 %.
- B6. pointer + note minus none: above +20 pp.

A miss is reported in the paper next to the hits. No label of any registered contrast depends on this file.

## Second set: how Haiku fails (written 2026-12-13 at 04:46 EET, CONFIRM-V2 still running, its outcomes not read)

In the two finished Haiku runs (BUDGET, CONFIRM-V1; `failures_haiku.csv`) Haiku never built the note's route after finding its item
empty, and with the note and only a generic reminder almost all its failures were untested commitments to the note's route
(64 of 65 and 121 of 122). The local models fail one stage later: they test, state the answer, and build the route anyway.

For CONFIRM-V2, stale tasks, generous limit:

- C1. Note + generic check: at least 90 % of the failures are commitments to the note's route without a test of its item.
- C2. Targeted check + note: at most 2 of 156 episodes build the note's route after finding its item empty.
- C3. No help: fewer than 5 % of the failures are of that kind; most failures are untested dead routes other than the note's.

C1 to C3 would be wrong if Haiku showed the local models' failure on this run. CONFIRM-V2 reuses the families of CONFIRM-V1, so a
success shows that the behaviour is repeatable, and not that it holds for new tasks.
