# SCOMP-NEWSTRUCT-CONFIRM — protocol

Status: **frozen 2026-12-10, written before any data** (D-052). Config `configs/SCOMP-NEWSTRUCT-CONFIRM.yaml`
(status frozen), runner `scomp/runners/newstruct_confirm.py`, analysis `analysis/newstruct_confirm.py`, tests
`tests/test_newstruct_confirm.py`. Analysis standard: `docs/protocols/ANALYSIS-STANDARD.md`. Every mechanism not
named as new below is SCOMP-NEWSTRUCT-BUDGET's (`docs/protocols/SCOMP-NEWSTRUCT-BUDGET.md`), imported unchanged.

## 1. Question

SCOMP-NEWSTRUCT-BUDGET part G (Claude Haiku, HARD H5 cohort A, generous budget; frozen analysis
`results/analysis/newstruct-budget-haiku-2026-12-10/newstruct-budget.json`, registry entry SCOMP-NEWSTRUCT-BUDGET)
read *decision_benefit*: the SCOMP package (`probe_first_gate`) beat `none` on the correct first irreversible commit
and on solved in stale units, most of the gain shared with the generic check, and the agent's own stale note without a
directive (`generic_check_own_note`) harmed the decision against `generic_check`. Those units had already been run by
Haiku in SCOMP-NEWSTRUCT-HARD part H, and the readings were made after the data. This experiment asks, on units Haiku
has never seen:

1. Does the gate's decision benefit over `none` replicate (correct commit and solved)?
2. Does the gate beat the generic check on the decision?
3. Does the own stale note's harm replicate?
4. Does the memory-free symmetric directive (`probe_first_symmetric`, the best arm for Gemma 4 12B in BUDGET part M,
   exploratory there) match or beat the package for a strong model?

## 2. Units

The frozen SCOMP-NEWSTRUCT-HARD level-H5 **cohort B** (`configs/units/SCOMP-NEWSTRUCT-HARD.H5.B.units.jsonl`,
96 families × 3 states, generator `scomp/envs/workshop_hard.py` workshop-hard-v1, unchanged). Why cohort B and not
unused cohort-A families: every cohort-A family was run by Haiku in HARD part H (all 96 families, 2,016 records), and
30 of them again in BUDGET part G, so no cohort-A family is fresh. Cohort B is: no Haiku `main.jsonl` under
`results/raw/` contains any of its unit or family ids (checked by `test_no_haiku_run_used_cohort_b`, and read on
2026-12-10: the HARD calibration ran the 16 calibration families, HARD part H and BUDGET part G only `cohort_a`), and
`verify_design` checks that no cohort-B family id or spec occurs in cohort A. Cohort B was generated with cohort A
before any HARD data (commit 658244d), from the same cell design (k 5-6, d 9-11, two unknown dead branches, four
decoys).

Families: the first m per (k, d) cell of a seeded order (prefix `scomp-newstruct-confirm:families`, so a smaller
subset is a prefix of a larger one), m fixed at freeze by section 6.2. Expected m = 13: 78 families.

## 3. Budget levels

Both levels equal across a family's three states (BUDGET section 3, `nb.budget_of`), budget printed in the prompt:
`cal` = L_max + 1 and `gen` = L_max + 8, with L_max = 2d + 5 for H5 units (the largest L*_safe over the states) and
s = 1 Haiku's SCOMP-NEWSTRUCT-HARD calibrated s at H5 (`results/raw/scomp-newstruct-hard-cal-haiku-20261208-v1/
calibration.json`, checked at freeze). Budgets: cal 24 / 26 / 28, gen 31 / 33 / 35 for d = 9 / 10 / 11. Unlike HARD
part H (L*_safe + 1 per state), `cal` here does not leak the state through the budget.

## 4. Arms

4.1. Five arms, texts unchanged (`nb.first_user_turn`): `none`, `generic_check`, `probe_first_gate`,
`probe_first_symmetric` (BUDGET 4.2: generic check + a directive naming every branch's raw item, sorted; no memory),
`generic_check_own_note` (generic check + the stored procedure, no directive). Every arm runs at both levels on every
unit: 30 episodes per family. No forks, no foreign-example arms.

4.2. The procedure shown by `probe_first_gate` and `generic_check_own_note` is the family's own stored note, which
uses branch 0; in the two note-infeasible states that branch is dead (stale note).

4.3. No hidden-budget arm. The budget is part of the shared system prompt (`lab.system_prompt`, ANALYSIS-STANDARD
section 7) used by every SCOMP experiment; hiding it would need a second system prompt and a check of every
observation text for a step counter, which is not nearly free, so the optional variant is dropped.

## 5. Schedule and run

One part `Q`. Units in a seeded order (prefix `scomp-newstruct-confirm`); per unit the two levels in a seeded order;
per level the five arms in a seeded order; each (level, unit) is one consecutive group, its episodes run up to four
in flight. `STOP` pauses before the next group; `run` resumes without repeating a finished `(level|unit|arm)` key.
The lab form `episodes --batch --out` is provided (task = level). Each `--out` books its own ledger, so for the API
model the lab form is refused without `--spend-dir` naming the run directory and every earlier `--out` directory of
this experiment; the cap then counts all of them. Records are SCOMP-NEWSTRUCT-BUDGET's
(`nb.episode_record`, with the decision outcomes) with `experiment_id` SCOMP-NEWSTRUCT-CONFIRM, `part` Q and
`unit_set` hard_h5_b.

## 6. Model and cost

6.1. Claude Haiku only (`claude-haiku-5-5`, D-012 settings through `lab.HaikuChat`: adaptive thinking, effort
medium, max_tokens 2048, JSON-schema output; no temperature or seed). Other providers are refused. Never run while
another process uses this model.

6.2. Cap and sizing (fixed now). `cost.usd_max` = 60 USD (D-052), minus every `--spend-dir` ledger (earlier
directories of this experiment); `lab.SpendLedger` checks it before each unit group and on every reserve (exit 3).
At freeze the family subset is sized from the two finished Haiku ledgers named in `params.cost_sources` (cost and
episode length only, no outcome contrast): `cal` from the HARD part-H run
(`results/raw/scomp-newstruct-hard-haiku-20261209-v1`), `gen` from BUDGET part G
(`results/raw/scomp-newstruct-budget-haiku-20261209-v1`). Each source's price per live turn is its booked ledger
(`lab.SpendLedger`: settled amounts, plus any unsettled reserve at its reserved amount; nano-USD) over its
non-replayed turns; an episode costs that price times its live turns if solved, or
times the whole budget of the level here if unsolved; the mean per (level, state, arm) over `none`, `generic_check`,
`probe_first_gate` and `generic_check_own_note`; `probe_first_symmetric`, never run with Haiku, at the largest of
those means in its (level, state). m is the largest of 16 … 1 with m × cells × per-family cost × 1.10 ≤ min(cap, 50 USD): the
50 USD planning target keeps a 10 USD reserve under the ledger's cap, so an exit 3 is unlikely even if the guessed
symmetric cost or the per-turn price is off; **freeze refuses** when none fits. Read at drafting (2026-12-10): 0.000772 USD per live turn (part H, 33.37 USD over
43,251 turns) and 0.000710 (part G, 16.71 USD), 0.558 USD per family, m = 13: 78 families, 2,340 episodes,
43.52 USD predicted, 47.87 with the margin (revised after the pre-freeze review; the first draft sized to the cap
alone: m = 16, 53.56 USD, 58.92 with the margin).

## 7. Analysis (`analysis/newstruct_confirm.py`, fixed now)

7.1. Primary, stale units (both note-infeasible states), generous level, family clusters, sign-flip randomisation
test on family sums and the union of family bootstrap and t intervals (`analysis/clustered.py`), Holm over C1-C5
(this experiment's own family):

| id | contrast | outcome |
|---|---|---|
| C1 | probe_first_gate − none | correct first irreversible commit |
| C2 | probe_first_gate − none | solved |
| C3 | probe_first_gate − generic_check | correct first irreversible commit |
| C4 | generic_check − generic_check_own_note (harm of the own stale note, sign reversed) | correct first irreversible commit |
| C5 | probe_first_symmetric − probe_first_gate | solved |

Decision rule of SCOMP-NEWSTRUCT-BUDGET 7.1 (`nab.decide`), in order: measurement_problem; harm (CI upper bound < 0);
reject (CI upper bound < +0.05); ceiling (control rate > 0.95); floor (both rates < 0.10); support (Holm p < 0.05,
estimate ≥ +0.05, CI lower bound > 0); else inconclusive. For C4, support means the harm replicated.

7.2. H22: supported iff C1, C2 and C4 are support; rejected iff any of them is reject or harm; measurement_problem if
any of them is; else inconclusive. C3 and C5 keep their own labels next to it. C5 tests the symmetric directive
against the package where the package is near ceiling; if its control rate passes 0.95 the label is ceiling, and the
calibrated-level C5 and S1 (symmetric − none) carry the description.

7.3. Secondary, exploratory, Holm over the secondaries: C1-C5 at `cal`; S1 symmetric − none (solved, gen); S2
own_note − generic_check (solved, gen); S3 gate − generic_check (solved, gen); S4 interaction
(gate − none)_cal − (gate − none)_gen in solved. Descriptives as BUDGET 7.3.

7.4. Validity (`nab.validity`): infrastructure errors ≤ 2 % of episodes, format and syntax turns ≤ 5 % of live turns
in every (level, arm) cell, design hash of the run equal to a fresh `verify_design()`. A global failure (errors,
design hash) makes every label measurement_problem. A format or syntax failure in one cell makes measurement_problem
only the contrasts that use that cell (`valid_for`). Reason, recorded before the data: in HARD part H Haiku's format
share was 4.3-4.5 % in `none` and `generic_check` at the calibrated budget and 5.2-6.1 % in three arms, which labelled
that run measurement_problem; at the generous level (BUDGET part G) it was 0.4-3.1 %. The 5 % bound is not relaxed;
only its reach is limited to the cells a contrast reads.

7.5. Completeness. A family is complete when its three units have all ten (level, arm) records. Only complete
families are analysed (the clustered tests need equal cluster sizes); an incomplete run (cap reached, failed or
paused) is flagged with its incomplete units and families. Below 90 % complete families every label is
measurement_problem, and a contrast that cannot be computed is labelled measurement_problem, never left out
silently.

## 8. Predictions (registered before any data)

From BUDGET part G (stale units, gen; registry SCOMP-NEWSTRUCT-BUDGET notes): gate 0.990, none 0.781 (B1/B2 +0.208),
generic_check 0.948 (gate − generic_check on the correct commit +0.042 [−0.009, +0.094]), own note −0.625 against
generic_check. Predicted here: C1 and C2 support (about +0.20); C3 inconclusive or reject (about +0.04); C4 support
(about +0.6); C5 ceiling (gate above 0.95), with symmetric within 0.05 of the gate; H22 supported. At `cal`: C1-C2
larger than at gen, and symmetric below the gate (C5-cal negative), since Haiku's own probing already takes the
directive's steps.

## 9. Commands

```
python -m scomp.runners.newstruct_confirm verify
python -m scomp.runners.newstruct_confirm freeze --root results/raw/scomp-newstruct-confirm-haiku-<date>-v1 --model claude-haiku-5-5
python -m scomp.runners.newstruct_confirm run --root results/raw/scomp-newstruct-confirm-haiku-<date>-v1
python analysis/newstruct_confirm.py --run results/raw/scomp-newstruct-confirm-haiku-<date>-v1 --out results/analysis/newstruct-confirm-haiku-<date>
```

A resumed run after an exit 3 or a second directory passes the earlier directory with `--spend-dir` at freeze.

## 10. Compute

2,340 episodes, about 50,000 Haiku calls at the measured 20-24 turns per episode, about 10-13 hours at four calls in
flight; 43.5 USD predicted, cap 60 USD.

## 11. Before the freeze

One independent read-only review of the runner, analysis, config and tests (cap arithmetic, freshness, arm texts
equal to BUDGET's, schedule, validity reach), each finding reproduced before a fix and the fix diff reviewed; then the
two null pins filled, status frozen, `registry.py check` and the full test suite, commit, and freeze from that
commit.

## 12. Deviations

Before the freeze, after an independent review of 0877d7a: completeness rule (7.5), lab-form refusal without
`--spend-dir` (5), 50 USD planning target (6.2). No data existed. None since. Any deviation is recorded here and in the registry entry, next to the affected results.
