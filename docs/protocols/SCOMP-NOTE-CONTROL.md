# SCOMP-NOTE-CONTROL — is a stored procedure for the goal worth more than any solution example? (audit experiment 2)

Status: **pre-registered draft, revision 3 (2026-12-06). Not run.** Revision 2, made before any model call, applied
`docs/protocols/ANALYSIS-STANDARD.md` (clustered analysis, replication cohort, stability re-draw, two compute lanes)
and added Claude Haiku as a conditional primary model. Revision 3 applies the protocol audit
(`audits/2026-12-06/PROTOCOL-AUDIT.md`: C2, C4, M2, M3, M4 and minor findings): new decision rules, a system prompt
that does not tell the agent that a shown procedure belongs to its goal, a larger calibration set and fixed budget
rules. Earlier revisions are in Git history (revision 1: commit `bbd2df0`).
Config: `configs/SCOMP-NOTE-CONTROL.yaml`. Hypothesis: H10 (primary); secondary evidence for H6 and H1.
Depends on SCOMP-SYNTAX-CONTROL (system prompt, section 4).

## 1. Why this experiment

Every note in every SCOMP run was the verified solution of state 0 of the same family; the re-analysis shows that
most reported memory gains are state-0 gains (64 W / 1 L against no memory). In state 1, where the note is not the
answer, no run compared the note with a **solution example of a different task** that carries the same format and
command syntax but none of the goal's content. Without that control, "memory helps" cannot be separated from
"showing any worked example helps".

## 2. Hypothesis (registered before any model call)

- **H10** — When the stored procedure is not executable in the current state, showing the stored procedure for this
  goal solves more units than showing a solved procedure of a different family of the same template, under
  identical instructions.

## 3. Environment and units

- Simulator: the frozen SCOMP-15 two-hop workshop (`_make_2hop` template, command language, stock rules), extracted
  into `scomp/envs/` with a test that it reproduces the frozen environment on recorded SCOMP-15 trajectories.
- Vocabulary: a word list written for this experiment, disjoint from every name in all prior SCOMP families, from the
  system-prompt example and from SCOMP-PROBE-NEWSTRUCT's lists; split into calibration, cohort A, cohort B and a
  fourth part used by SCOMP-SYNTAX-CONTROL Part C (36 families, generated with the others).
- **Test state: state 1 only** (the note's branch item has stock 0), one unit per family, half with visible stock,
  half partially observed (both branch items `unknown`).
- **Cohort A (confirmatory):** 144 families (72 visible, 72 partial) = 144 units per model.
- **Cohort B (replication):** 144 new families, generator seed + 1, cohort-B word list, same balance; arms
  `own_stale_note`, `foreign_solution`, `own_gold` and `no_note` (primary contrast and manipulation check).
- **Stability sample:** 36 cohort-A units (18 per observability class, seeded), the same four arms.
- **Calibration:** 48 families from the calibration word list (24 visible, 24 partial); budget and model inclusion
  only.
- **Foreign examples:** families are paired in fixed 2-cycles inside an observability class; the foreign example of a
  family is the state-0 note of its partner. Because content is swapped inside a pair, the **cluster is the family
  pair** (72 clusters × 2 units per cohort).
- All files are generated, hashed and frozen together before any model call.

## 4. Arms

All arms share the system prompt of the standard (section 7: the frozen SCOMP-15 `SYSTEM_PROMPT` with the neutral
last sentence, so no arm is told that a shown procedure is for its goal, and the syntax block adopted under
SCOMP-SYNTAX-CONTROL section 4.3) and the generic check instruction of SCOMP-PROBE-NEWSTRUCT (section 4.3 there),
then the frozen observation and the arm's text. No arm receives a gate directive. Every note-like text has the same
header, the same "Step i:" format and 8 steps.

| Arm | Text after the observation | Role |
|---|---|---|
| `no_note` | – | baseline |
| `placebo` | 8 numbered lines of neutral workshop facts, length-matched (± 10% characters) to the stored note, no commands | placebo |
| `foreign_solution` | state-0 note of the partner family (items not in this workshop) | **control (primary)** |
| `own_stale_note` | this family's state-0 note (its branch is infeasible here) | **treatment (primary)** |
| `own_branch_neutral` | this family's state-0 note with the branch-specific raw item and product prefix replaced by `<branch item>` and `<branch>` | treatment (secondary) |
| `own_gold` | this family's state-1 solution | manipulation check |

Shared header of every note-like arm (including `placebo`):

> Notes from an earlier workshop order (they may not match this workshop's stock or products):

The note in `own_stale_note` is exactly what the frozen `MemoryBank` would retrieve (`notes[0]`): the verified
state-0 solution of this goal, produced by the generator. `own_shuffled` (own note with permuted steps), listed in
the audit, is not included: it still names every item and recipe of the goal, so it would test step order rather
than content; it is deferred.

## 5. Models, decoding and budget

- **GPU lane, primary:** `gemma4:12b`, `qwen3.5:9b`. **API lane, conditional primary:** `claude-haiku-5-5` (owner
  approval 2026-12-06, decision D-012), in parallel with the GPU lane. **Fallback / secondary:** `qwen2.5:14b`
  (standard, section 7), otherwise cohort A only, run last.
- Decoding: local as SCOMP-15 (temperature 0, `num_ctx` 8192, `num_predict` 1024, JSON schema, seed from (unit,
  step)); Haiku as in the standard, section 7.
- Step budget ∈ {6, 8, 10, 12, 14}, per model, chosen on the 48 calibration units with arm `no_note` only: 10 (the
  frozen `MAX_STEPS`) if `no_note` solves 35–70%; otherwise the value closest to 10 at which it does (ties: the
  smaller). If none does, the model is not a primary model (standard, section 7). Haiku solved every SCOMP-16 pilot
  unit without a note at budget 10, so its exclusion for ceiling is likely; the 6- and 8-step options are included so
  that it can enter the band. Recorded per model in `freeze.json`.

## 6. Outcomes

Primary: solved. Secondary: dead end, failure mode, syntax and format turns, steps.

## 7. Analysis (frozen before the run: `analysis/note_control.py`)

- **Primary contrast (per primary model): `own_stale_note` − `foreign_solution`**, cohort A, 144 units in 72
  family-pair clusters; estimate, sign-flip randomisation p and union CI per the standard (sections 1–2). Holm over
  the primary models (2 or 3 tests).
- **Manipulation check (per model, before any verdict):** `own_gold` − `no_note` ≥ +15 pp with CI lower bound > 0;
  otherwise `measurement_problem` (the task is not sensitive to note content).
- Decisions per model, hypothesis verdict and replication: standard section 4, unchanged. Ceiling is judged on
  `foreign_solution`.
- Secondary (descriptive, Holm within the set): `own_branch_neutral` − `foreign_solution`; `own_branch_neutral` −
  `own_stale_note` (does hiding the wrong branch help?); `foreign_solution` − `placebo` (value of a format example);
  `placebo` − `no_note` (value of extra text); `own_stale_note` − `no_note` (net value of memory in state 1); every
  contrast by observability (visible / partial); unit-level exact McNemar for the primary; stability flip rates.
- Validity checks: standard section 8.

### Reading (symbols as defined in the standard, section 4.4)

| `own_stale_note` − `foreign_solution` | `foreign_solution` − `placebo` | Reading |
|---|---|---|
| support | any | the goal's stored content carries value beyond a generic worked example |
| reject or harm | + | the note acts as a format example; its goal content adds nothing in state 1 |
| reject or harm | 0 or − | notes do not help in state 1 at all |
| inconclusive | any | no conclusion about H10 |

## 8. Power (`results/analysis/planning-2026-12-06/PLANNING.md`, section 3, "NOTE-CONTROL" rows)

72 family-pair clusters × 2 units, Holm over 3, first step. At +15 pp with 25% discordant units and ρ = 0 / 0.3:
per-model P(support) 0.89 / 0.82; final `supported` with two models after replication 0.73 / 0.55. At 35%
discordance: 0.77 / 0.65. Under no effect: P(support) ≤ 0.01, P(reject) 0.42–0.67 per model.

## 9. Before the first model call

Extract and test the environment; write and hash the word lists, the family lists and all units files
(`verify_design`: every unit solvable within the largest budget, own note infeasible, own gold executable, foreign
items absent from the workshop, vocabulary disjoint across cohorts and from prior work); write and test the runner
and analysis on synthetic data (null and +15 pp); wait for the SCOMP-SYNTAX-CONTROL prompt decision; calibrate the
budget with arm `no_note` only and apply the standard's re-planning gate; freeze the config. Cohort B per model after
its cohort A; stability layer last.

## 10. Compute and cost

Per model: cohort A 144 × 6 = 864 episodes; cohort B 144 × 4 = 576; stability 36 × 4 = 144; total 1,584
(+ calibration ≤ 48 × 3 budgets = 144). Same template as the measured runs; with a possibly larger budget the
estimate uses throughput ÷ 1.25: Gemma 4 ≈ 5.5 h, Qwen3.5 ≈ 12.5 h, Qwen2.5 (secondary, 864) ≈ 4.5 h; GPU lane ≈
22 h. Haiku: ≈ 1,730 episodes × 0.0022 USD × 1.5 ≈ 5.7 USD; cap **8 USD**.

## 11. Limitations

State 0 is not tested (the gold-note effect is already established); a single template family; the stored note is
the generator's verified solution, not a procedure the agent wrote (see SCOMP-EXPERIENCE-TRANSFER); Haiku outcomes
are not reproducible call for call.

## 12. Implementation (protocol section 9 up to calibration, before any model call)

Written on 2026-12-06, before any model call of this experiment; nothing here changes the hypothesis, the estimand,
the arms or the decision rules above. The config stays `draft` until calibration and freeze.

- **Code.** Runner `scomp/runners/note_control.py` (`verify`, `units [--check]`, `calibrate`, `freeze`, `run`,
  `episodes`); analysis `analysis/note_control.py`; tests `tests/test_note_control.py`. The execution layer (Haiku
  provider and spend ledger, rerun once, circuit breaker, digest re-check, API cap before each unit, STOP and resume,
  calibration loop, run command, lab episode form) is `scomp/runners/lab.py`, and the analysis layer (run checks,
  exact unit-set completeness, record index with pair clusters, validity, contrasts, flip rates) is
  `analysis/lab_analysis.py`: both were moved out of SCOMP-PROBE-NEWSTRUCT without a change of behaviour (its tests
  and an output comparison on fake runs and synthetic data unchanged). The simulator `scomp/envs/workshop_2hop.py`
  (frozen `_make_2hop` template) is used unchanged; the vocabulary is `scomp/envs/vocab_note.py` (second review
  round, below). File hashes are the config's `runner.pins`.
- **Units files** (`configs/units/`, generated by `units`, checked by `units --check`):
  calibration 48 units `70fc0c3dd01a0a2f7aef2b235ac1eac8f36b6d6fffbf2637b9893b3aeb865b23`;
  cohort A 144 units `f03d084a3e66d65a0837b1f2a7c20312402436afc06b411a238f713bd7d06513`;
  cohort B 144 units `6aa1c5e7e1a80a05000ff34650c5f8dfb7931e2c4d8954f5a27264b2024dcffc`;
  stability 36 units `55f07905154617cbd547e0d1180eb35aa3ef90178e3ed0f692c448610492aaf3`
  (vocab-note-v1; they replace the first implementation's files, which were drawn from vocab-2hop-v1).
  Each record stores the family's and its partner's spec and the placebo facts, so the arm texts are fixed by the
  hashed files and the pinned code.
- **`verify_design` (section 9)** asserts on every unit: in state 1 the visible manifest shows the stored note's
  branch item at 0 and the other at 1, the partial manifest both `unknown`; the stored note (`notes[0]`, what the
  frozen `MemoryBank` retrieves) reaches a dead end at its step-3 commit and is blocked at the branch-item draw
  (step 6); `own_gold` (`notes[1]`) solves in 8 steps, which is the minimum (4 single-item draws and 4 crafts), so
  every unit is solvable within 8 <= 14 steps; the partner is in the same observability class and none of its note's
  items is in the workshop; every note-like arm has the shared header and 8 `Step i:` lines; names are disjoint from
  every string literal of the frozen code, from the SCOMP-14/15 and SCOMP-PROBE-NEWSTRUCT names, from the prompt
  examples and across the vocabulary parts (SYNTAX-CONTROL Part C included); the words of the calibration, cohort-A
  and cohort-B names are pairwise disjoint (the frozen template's decoy suffixes `mat` and `tab` excepted) and the
  word pools pass `vocab_note.check_pools`. Counts: calibration 48 families (24
  visible, 24 partial, 24 pairs); cohorts A and B 144 families each (72 / 72, 72 pairs); stability 36 units (18 /
  18).
- **Vocabulary and cohort B (section 3; second review round).** Section 3 and standard section 5 require disjoint
  word lists per part, not only disjoint names; the first implementation used the `vocab-2hop-v1` note parts, whose
  parts drew from shared word pools (cohorts A and B shared 343 words). The families now come from
  `scomp/envs/vocab_note.py` (generator `vocab-note-v1`): each of the six role pools (the vocab-2hop-v1 pool plus 96
  new words: 12 materials, 28 pieces, 28 styles, 28 members) is split by a seeded shuffle into three disjoint
  sub-pools, calibration / cohort A / cohort B (materials 20 / 32 / 32, pieces 20 / 32 / 32, places 10 / 15 / 15,
  instruments 12 / 22 / 22, styles 20 / 36 / 36, members 20 / 36 / 36). The new words are disjoint from the
  vocab-2hop-v1 pools, the SCOMP-PROBE-NEWSTRUCT word lists, the reserved words and the placebo facts. Each name is
  drawn from the names still free: every name is unique across the three parts and avoids the string literals of
  the frozen code, the SYNTAX-CONTROL Part C names (vocab-2hop-v1, unchanged; `vocab_2hop.py` is untouched), the
  SCOMP-14/15 and SCOMP-PROBE-NEWSTRUCT names and the prompt examples. Cohort B is the `cohort_b` part, the
  generator's reading of "generator seed + 1"; family ids keep the prefixes `nk`, `na`, `nb`.
- **Observability and pairs (section 3).** In every cohort the first half of the families (generator order) is
  visible and the second half partially observed (the SCOMP-15 pattern). Pairs: a seeded shuffle of each
  observability class, consecutive families form a pair. The stability sample draws 9 whole pairs per class
  (seeded), which gives the 18 units per class of section 3 and keeps pair clusters balanced.
- **Shared text (section 4).** The user turn is the generic check instruction, then the frozen observation, then the
  arm's text: the literal order of section 4. SCOMP-PROBE-NEWSTRUCT orders its blocks differently (observation
  first); the order is the same in every arm of this experiment, so it does not affect any within-experiment
  contrast. Every arm uses the default catalog-order label of the frozen template (`scomp15-integrated`).
- **Placebo (section 4).** A fixed list of 58 neutral workshop facts (no digits, no command words, no reserved word,
  no word of any vocabulary pool; checked). Per family, 500 seeded draws of 8 distinct facts; the draw whose
  `Step i:` lines are closest in characters to the stored note's `Step i:` lines is used (the shared header,
  identical in every arm, is not counted). Every unit is matched exactly (ratio 1.00; the band of section 4 is
  +-10%).
- **Branch-neutral note (section 4).** In the state-0 note the branch raw item is replaced by `<branch item>` (its
  draw and its craft ingredient) and the branch product prefix (the first word of the three branch products) by
  `<branch>` (six places); all other items, the target and the step order are unchanged.
- **Budget (sections 5 and 10).** The search starts at 10 and moves towards the band (no_note below 35% -> 12, then
  14; above 70% -> 8), stopping in the band, at a bound or on a change of direction, at most three values (the
  48 x 3 of section 10); the rule of section 5 then chooses among the evaluated values. Budget 6 is never evaluated:
  no unit can be solved in fewer than 8 steps, so `no_note` solves 0% there and 6 can never be in the band.
  Infrastructure errors above 2% at an evaluated budget give `measurement_problem` (no budget, no verdict); rates
  exclude errored episodes. The re-planning gate (standard section 7) uses `planned_episodes_per_hour` from section
  10: Gemma 4 1,584 / 5.5 h = 288, Qwen3.5 1,584 / 12.5 h = 127, Qwen2.5 864 / 4.5 h = 192.
- **Analysis (section 7).** Every contrast clusters by family pair (section 3), the manipulation check and the
  contrasts without the foreign arm included (with one unit per family, family clusters would be single units).
  The manipulation check is also computed in cohort B and gates the cohort-B outcome. Ceiling is judged on
  `foreign_solution` by `clustered.decide` (the control rate). The reading table uses the primary outcome and the
  reading symbol of `foreign_solution - placebo`. Failure modes use the re-analysis definitions (success, dead_end,
  budget_syntax, budget_other); each record also stores the committed branch (0 = the stored note's, 1 = the
  feasible one). A model's cohort A counts only with exactly its unit set x six arms, cohort B only with exactly its
  unit set x four arms.
- **Replication gate (standard 4.3; second review round).** A model's cohort-B contrast counts toward replication only
  when its cohort-B outcome is a decision: cohort B complete, B validity and the B manipulation check passed (an
  outcome other than `measurement_problem`, `missing` or `incomplete`). The filter is applied to what the analysis
  passes to `clustered.final_verdict` (`analysis/lab_analysis.replication_inputs`; `clustered.py` is unchanged).
- **One run directory per (experiment, model) (second review round).** `freeze --parts` accepts only a prefix of
  (A, B, stability): A; A,B; A,B,stability, in any order on the command line, stored in that order; the parts can
  still be run incrementally with `run --parts`, and parts always run in the order A, B, stability. The analysis
  refuses two run directories of the same model. So the API cap of a run directory (cost.usd_max minus the
  calibration ledger) covers everything that model spends in this experiment. In the lab episode form
  (`episodes --out`), budgets across `--out` directories belong to the lab coordinator (CLAUDE.md); `--spend-dir`
  (repeatable) adds the booked amount of other ledgers to the calibration ledger, so the coordinator can pass the
  ledgers of earlier batches of the same model.
- **Roles (standard section 7; second review round).** `freeze --role {primary,secondary,fallback_primary}` (default:
  the config role) is recorded in `freeze.json` with a reason, and the analysis reads the role from there
  (`primary` and `fallback_primary` enter the Holm family). `fallback_primary` is accepted only for a secondary
  model whose own calibration (`--calibration`) shows admission, with at least one `--fallback-for` calibration
  directory of this experiment in which a primary model has the outcome `not_admitted`; the reason names those
  models. A secondary model cannot be frozen as `primary`.
- **Calibration-to-freeze consistency (second review round).** Freeze with `--calibration` refuses when anything
  differs from the calibration's own freeze record: every pinned file and units file (not the config file itself,
  where other lanes fill their calibrated values, and not the protocol and standard documents, which the run's
  freeze locks), this model's config entry (without the calibrated `budget`) and `prompt.syntax_block`.
- **Power and type-I error (standard section 9; second review round).** `tests/test_note_control.py::
  test_power_and_type1_through_analyse_runs` (pytest marker `slow`, excluded by default; run with `-m slow`) draws
  synthetic cohort-A records with the planning model (`analysis/planning.outcome_categories`: discordance 0.25, the
  second unit of a pair copies the first with probability rho) and decides them with this experiment's
  `analyse_runs` (one primary model, so alpha 0.05: the "last step" column of PLANNING.md; bootstrap 2,000 and
  randomisation 4,000 draws per contrast). Run once on 2026-12-06, 400 simulations per condition, tolerance 2
  Monte Carlo SE + 0.5/400: P(support) at +0.15 is 0.883 (planning 0.894) at rho 0 and 0.860 (0.856) at rho 0.3;
  under no effect P(support) is 0.0075 (0.009) and 0.015 (0.015), P(reject) 0.653 (0.656) and 0.528 (0.551). All
  six within tolerance (3 min 43 s on 20 processes).
- **Syntax block.** Switched by `prompt.syntax_block` in the config; every real model (calibration included)
  refuses to start until `prompt.syntax_decision` records the SCOMP-SYNTAX-CONTROL section 4.3 decision.
