# SCOMP-NEWSTRUCT-CONFIRM-LOCAL — protocol

Status: **frozen 2026-12-10, written before any data** (D-054). Config `configs/SCOMP-NEWSTRUCT-CONFIRM-LOCAL.yaml`
(status frozen), runner `scomp/runners/newstruct_confirm_local.py`, analysis `analysis/newstruct_confirm_local.py`,
tests `tests/test_newstruct_confirm_local.py`. Analysis standard: `docs/protocols/ANALYSIS-STANDARD.md`. Sibling of
SCOMP-NEWSTRUCT-CONFIRM (Claude Haiku); every mechanism not named as new is SCOMP-NEWSTRUCT-BUDGET's
(`docs/protocols/SCOMP-NEWSTRUCT-BUDGET.md`), imported unchanged.

## 1. Question

In SCOMP-NEWSTRUCT-BUDGET (cohort A, Gemma 4 12B; registry entry SCOMP-NEWSTRUCT-BUDGET, frozen analysis
`results/analysis/newstruct-budget-gemma4-2026-12-09`), the memory-free symmetric directive
(`probe_first_symmetric`, part M, exploratory) solved 0.958 of the stale units at the generous level, against 0.818
for `none` and 0.693 for the SCOMP package (`probe_first_gate`, which was harmful there, B1/B2 harm). The symmetric
arm was added after the PROBE-FIRST results and read after the data. On fresh units and at both budget levels, for
the weaker local models: does the symmetric directive beat no instruction and beat the package (H23)? And do the
package's effect against `none` and the own stale note's harm against the generic check hold (labels reported next
to H23)?

## 2. Units

SCOMP-PROBE-NEWSTRUCT cohort B (`configs/units/SCOMP-PROBE-NEWSTRUCT.B.units.jsonl`, 96 families × 3 states, k 2-3,
d 3-5), unchanged. Fully unseen NEWSTRUCT units do not exist for these models; read on 2026-12-10 in every
`main.jsonl` of these models under `results/raw/`:

- SCOMP-PROBE-NEWSTRUCT part B ran cohort B for both models (1,152 records each: `probe_first_gate`,
  `probe_first_cue`, `generic_check_own_note`, `generic_check_foreign_example`), at the NEWSTRUCT budget
  (L*_safe + 2 per state, not equal across states);
- SCOMP-CONDITIONAL-REVEAL ran cohort B for Gemma 4 12B (2,016 records, `probe_first_gate` among seven arms);
- SCOMP-NEWSTRUCT-BUDGET, EXPERIENCE-TRANSFER, the calibrations and the bridge did not touch it.

So cohort B is the freshest option: the symmetric reading was made on cohort A only; `none`, `generic_check` and
`probe_first_symmetric` never ran on cohort B; no state-equalised budget ever ran on it. L1-L3 (the symmetric
contrasts) are therefore estimated on data never seen in any form; L4 and L5 pair new arms with arms run before on
these units at another budget. A new cohort would need new vocabulary in the frozen, pinned generator
(`scomp/envs/workshop_probe.py`, per-cohort word lists), which is not done here. The models keep no memory between
episodes; the freshness concern is the analyst's selection of findings, not the model's. `verify_design` checks that
no cohort-B family id or spec occurs in cohort A.

All 96 families for both models (no paid calls, no sizing).

## 3. Budget levels

As SCOMP-NEWSTRUCT-BUDGET section 3, equal across a family's states, budget printed: `cal` = 2d + 3 + s_cal with
s_cal = 2 for both models (their NEWSTRUCT calibrations, checked at freeze by `nb.check_model_plan`), `gen` =
2d + 3 + 8. Budgets: cal 11 / 13 / 15, gen 17 / 19 / 21 for d = 3 / 4 / 5.

## 4. Arms

`none`, `generic_check`, `probe_first_gate`, `probe_first_symmetric`, `generic_check_own_note`, texts unchanged
(`nb.first_user_turn`); every arm at both levels on every unit: 30 episodes per family, 2,880 per model. No forks.

## 5. Schedule and run

One part `L`. Units in a seeded order (prefix `scomp-newstruct-confirm-local`); per unit the two levels in a seeded
order; per level the five arms in a seeded order; each (level, unit) one consecutive group. Decoding per model as in
SCOMP-NEWSTRUCT-BUDGET (`nb.options_for`: Gemma num_ctx 16384 / num_predict 1024, Qwen3.5 32768 / 4096,
temperature 0), per-step Ollama seed from NEWSTRUCT's derivation. `STOP` pauses before the next group; `run` resumes
without repeating a finished key; `run` refuses when the frozen `design_sha256` differs from a fresh
`verify_design()` (new here). The lab form `episodes --batch --out` is provided (task = level).

## 6. Models and lanes

Gemma 4 12B (`gemma4:12b-it-q4_K_M`) on the local RTX 3060 (Ollama 127.0.0.1:11434); Qwen3.5 9B (`qwen3.5:9b-q4_K_M`)
on the rented RTX 5090 through the tunnel 127.0.0.1:11435, after its SCOMP-NEWSTRUCT-BUDGET run. Digests pinned in
the config and checked at freeze and during the run; the lane is recorded in freeze.json (`--lane`),
and `run` refuses when OLLAMA_HOST differs from the frozen `lane.ollama_host`. Never two
processes on the same model and lane. API providers are refused.

## 7. Analysis (`analysis/newstruct_confirm_local.py`, fixed now)

7.1. Primary, per model, stale units (both note-infeasible states), generous level, family clusters, sign-flip
randomisation test on family sums and the union of family bootstrap and t intervals, Holm over L1-L5 within each
model:

| id | contrast | outcome |
|---|---|---|
| L1 | probe_first_symmetric − none | solved |
| L2 | probe_first_symmetric − none | correct first irreversible commit |
| L3 | probe_first_symmetric − probe_first_gate | solved |
| L4 | probe_first_gate − none | solved |
| L5 | generic_check − generic_check_own_note (own stale note's harm, sign reversed) | correct first irreversible commit |

Decision rule of SCOMP-NEWSTRUCT-BUDGET 7.1 (`nab.decide`): measurement_problem; harm; reject; ceiling (control
> 0.95); floor; support (Holm p < 0.05, estimate ≥ +0.05, CI lower bound > 0); inconclusive.

7.2. H23 per model: supported iff L1 and L3 are support; rejected iff L1 or L3 is reject or harm; measurement_problem
if either is; else inconclusive. Over the two models: supported if both supported, partially_supported if one is and
neither is rejected, rejected if both are rejected, else inconclusive. L2, L4 and L5 keep their own labels.

7.3. Secondary, exploratory, Holm over the secondaries per model: L1-L5 at `cal`; S1 symmetric − generic_check
(solved, gen); S2 own_note − generic_check (solved, gen); S3 interaction (symmetric − none)_cal − (..)_gen in solved.
Descriptives as SCOMP-NEWSTRUCT-BUDGET 7.3.

7.4. Validity: SCOMP-NEWSTRUCT-BUDGET's `validity` (infrastructure errors ≤ 2 %, format and syntax turns ≤ 5 % per
(level, arm) cell, context overflow ≤ 1 %, digest, design hash against a fresh `verify_design()`). A global failure
voids every label; a format or syntax failure of one cell voids only the contrasts using that cell (the rule of
SCOMP-NEWSTRUCT-CONFIRM 7.4, `anc.valid_for`).

7.5. Completeness: a family is complete when its three units have all ten (level, arm) records; only complete families
are analysed (equal cluster sizes), incomplete units and families are flagged; below 90 % complete families every
label is measurement_problem, and a contrast that cannot be computed is measurement_problem.

## 8. Predictions (registered before any data)

Gemma 4 12B, from BUDGET cohort A at gen (symmetric 0.958, none 0.818, gate 0.693 solved in stale units): L1 support
(about +0.14), L2 support, L3 support (about +0.26), L4 harm (about −0.12), L5 support (BUDGET own note −0.292
against generic_check in solved); H23 supported for Gemma. Qwen3.5 9B: no BUDGET part-M data when this was written
(its BUDGET run is still running); predicted the same direction with smaller margins, H23 at least inconclusive. Over
both models: partially supported or supported. At `cal`: the package's deficit against `none` smaller or reversed (the
BUDGET interaction), symmetric still above `none`.

## 9. Commands

```
python -m scomp.runners.newstruct_confirm_local verify
OLLAMA_HOST=http://127.0.0.1:11434 python -m scomp.runners.newstruct_confirm_local freeze --root results/raw/scomp-newstruct-confirm-local-gemma4-<date>-v1 --model gemma4:12b-it-q4_K_M --lane "RTX 3060, local"
OLLAMA_HOST=http://127.0.0.1:11434 python -m scomp.runners.newstruct_confirm_local run --root results/raw/scomp-newstruct-confirm-local-gemma4-<date>-v1
OLLAMA_HOST=http://127.0.0.1:11435 python -m scomp.runners.newstruct_confirm_local freeze --root results/raw/scomp-newstruct-confirm-local-qwen35-<date>-v1 --model qwen3.5:9b-q4_K_M --lane "RTX 5090, rented box via tunnel 127.0.0.1:11435"
OLLAMA_HOST=http://127.0.0.1:11435 python -m scomp.runners.newstruct_confirm_local run --root results/raw/scomp-newstruct-confirm-local-qwen35-<date>-v1
python analysis/newstruct_confirm_local.py --runs <gemma run> <qwen run> --out results/analysis/newstruct-confirm-local-<date>
```

## 10. Compute

2,880 episodes per model. From the BUDGET status.json throughput (Gemma 339.8 episodes/h on the RTX 3060 with forks'
copies included; Qwen3.5 152.6 on the RTX 5090): Gemma about 9-11 h, Qwen3.5 about 19 h. No paid calls.

## 11. Before the freeze

One independent read-only review of runner, analysis, config and tests; findings reproduced before fixes and the fix
diff reviewed; the two null pins filled, digests read on both lanes, status frozen; `registry.py check` and the full
test suite; freeze from that commit.

## 12. Deviations

Before the freeze, after an independent review of 59bf2f7 (no blocker): the freshness test skips this
experiment's own records; `run` checks the frozen `lane.ollama_host` (section 6). No data existed. None since.
