# SCOMP-NEWSTRUCT-BUDGET: protocol (registered 2026-12-09, before any data)

Status: revision 1, draft. Written with its config (`configs/SCOMP-NEWSTRUCT-BUDGET.yaml`, `status: draft`), runner
(`scomp/runners/newstruct_budget.py`), analysis (`analysis/newstruct_budget.py`) and offline tests before any model
call of this experiment. Frozen when the coordinating session sets the config to `status: frozen` with every hash
filled and commits it with the code, after the review of section 11. Decision D-050 adopts it; hypotheses H18-H20
and the predictions of section 8 are registered before any data.

Revision 1 (2026-12-09, before any data; D-051): Claude Haiku joins as a third model on the SCOMP-NEWSTRUCT-HARD H5
units (section 6.2), hypothesis H21. Its calibrated level is the SCOMP-NEWSTRUCT-HARD part-H run (HARD revision 3: the
seven part-A arms at H5/s1 on all 96 cohort-A families); this experiment adds the generous, state-equalised level on
the same units and arms (part G), paired by unit, within what the shared 67.04 USD Haiku cap leaves after that run.
The arm `generic_check_own_note` joins part M for the local models, so that stale-note harm (own note −
`generic_check`) is estimated for every model (S10, S11); the fixes of the first independent review (section 11).

## 1. Question

Are the SCOMP gains in stale-note NEWSTRUCT units a **decision benefit** (the package makes the irreversible commit
better) or only **step economy** (the package's step template saves steps under a budget that was calibrated so that
the control arms run out of steps)?

Why this is open. Two independent analyses of the finished NEWSTRUCT runs (2026-12-08, findings audit on branch
`claude/findings-audit-d2a3bd`, `docs/audits/FINDINGS-AUDIT-2026-12-08.md`; Fable analysis on branch
`claude/fable-analysis-561c88`, `docs/audits/FABLE-ANALYSIS-2026-12-08.md`) found, each from the raw data:

- In the 192 cohort-A note-infeasible units the control arms fail mostly by running out of steps with the goal still
  reachable, the gate arm mostly by irreversible dead ends. Gemma 4 12B, out of steps / dead end of 192:
  `generic_check` 77 / 21, `probe_first_gate` 17 / 56 (`results/raw/scomp-probe-newstruct-gemma4-20261206-v1`).
- On the first irreversible commit (a budget-free decision measure) the gate arm is the worst of the memory-free and
  memory arms: correct first commit in stale units, Gemma 4 12B `none` 0.844, `generic_check` 0.875,
  `probe_first_cue` 0.786, `probe_first_gate` 0.708; Qwen3.5 0.911 / 0.875 / 0.849 / 0.786. (Recomputed for this
  protocol from the `main.jsonl` files of the two NEWSTRUCT runs with `scomp.runners.conditional_reveal.commit_branch`;
  equal to the audit's `decision_quality.json`.)
- `none` (no instruction, no memory) solves as many or more stale units than the gate for Gemma 4 12B (0.677 vs
  0.620) and Mistral Small.
- The calibrated budget `L*_safe + s` is `2d + 2 + s` when the note is feasible and `2d + 3 + s` when it is not, and
  it is printed in the system prompt and in every turn (`scomp/runners/lab.py`, `system_prompt` and `episode_loop`).
  So the budget leaks the note's feasibility, and every comparison across states carries one extra step of slack in
  stale units.

The registered NEWSTRUCT gains in stale units are over `generic_check` and its foreign-example variant (P1) and over
the cue (P3): Gemma 4 12B gate − generic_check +0.130 in solved, Qwen3.5 +0.140. This experiment asks whether they
survive a budget that no arm runs out of, measured on the decision itself.

## 2. Environment and units (unchanged)

Two unit sets, each frozen and unchanged; each model runs one (`params.units`):

- **NEWSTRUCT cohort A** (the local models, below).
- **HARD H5 cohort A** (Claude Haiku only, section 6.2): `configs/units/SCOMP-NEWSTRUCT-HARD.H5.A.units.jsonl`
  (sha256 `7afa9d39…7eec6`), generator `workshop-hard-v1`, k ∈ {5, 6} branches, d ∈ {9, 10, 11}, two unknown dead
  branches and four decoys, 96 families × 3 states; r_n unknown in every state. Haiku runs the same number of
  families in every (k, d) cell, the first m of a seeded order of the cell's families (`hard_families`, prefix
  `scomp-newstruct-budget:haiku-families`, fixed now, so a smaller subset is a prefix of a larger one); m is sized at
  freeze to the cap left (section 6.2; 5 expected: 30 families, 90 units). The simulator, prompt, syntax block and arm
  texts are the same; HARD's per-step seeds (prefix `scomp-newstruct-hard`) are recorded, and the API model takes no
  seed. On the NEWSTRUCT units Haiku is at ceiling.

NEWSTRUCT cohort A in detail:

- Units: the frozen SCOMP-PROBE-NEWSTRUCT cohort-A file `configs/units/SCOMP-PROBE-NEWSTRUCT.A.units.jsonl` (sha256
  `2e7fea22…8ad69`), 96 families × 3 states (`feasible`, `infeasible_visible`, `infeasible_unknown`), unchanged.
  r_n is unknown in every state; its draw succeeds iff the state is `feasible`.
- Environment, simulator, observation, system prompt, syntax block (D-016), action schema, per-step seeds
  (`scomp.runners.probe_newstruct.step_seed`, prefix `scomp-probe-newstruct`, identical across arms and budget
  levels) and the arm texts of NEWSTRUCT and CONDITIONAL-REVEAL are imported unchanged.
- No cohort B: the replication of this experiment is the second primary model (section 6).

## 3. Budget factor

Two levels, each **equal across the three states of a family**:

| Level | Layer key | Budget | d = 3 / 4 / 5 (s = 2) |
|---|---|---|---|
| calibrated | `cal` | `2d + 3 + s_cal`, s_cal = the model's NEWSTRUCT calibrated s | 11 / 13 / 15 |
| generous | `gen` | `2d + 3 + 8` (`L*_safe + 8` of a stale unit) | 17 / 19 / 21 |

- `2d + 3` is the largest `L*_safe` over the three states of the family (the note-infeasible value). The design check
  asserts it for every family.
- **HARD units (Claude Haiku).** The largest `L*_safe` is `L_max = 2d + 3 + dead_unknown = 2d + 5` (infeasible,
  alternative unknown, worst probe order; HARD protocol 3.4). Haiku runs the generous level only, `2d + 13` (31 / 33 /
  35 for d = 9 / 10 / 11), equal across states. Its calibrated level is the SCOMP-NEWSTRUCT-HARD part-H run at H5/s1,
  whose budget is HARD's frozen `L*_safe + 1`: equal to the state-equalised `2d + 6` in the `infeasible_unknown` units,
  2 steps shorter in `infeasible_visible` and 3 in `feasible` units (so at that level the budget still leaks the state;
  disclosed beside B3). The design check asserts the equalised levels for every family.
- **Equalisation.** At the calibrated level a stale unit has exactly its frozen NEWSTRUCT budget (`L*_safe + s`), so
  its inputs equal the frozen runs' (a bridge, section 7.4). A feasible unit gets one step more than in NEWSTRUCT. The
  alternative (equalising down to `2d + 2 + s`) would change every stale unit's input and lose the bridge; the
  primaries are on stale units, so the budget there stays fixed.
- **Generous.** 8 steps above the stale `L*_safe` is 6 more than the calibrated level. In NEWSTRUCT a failed probe and
  one wasted craft cost about 2 steps, and the controls used 1–3 extra probes; Gemma 4 31B, whose execution is clean,
  had no step-limit failure at s = 2. A validity flag checks that the level does not bind (section 7.4).
- **The budget is still shown** in the system prompt ("have at most N steps total") and in every turn ("Step k/N").
  Reasons: after equalisation it carries no information about the state; hiding it would be a second change of the
  prompt, confounded with the level; and it keeps the calibrated level's stale-unit inputs identical to the frozen
  runs. The factor is therefore "known budget": at the generous level the agent also knows it has slack. A generous
  budget hidden from the agent is not tested.

## 4. Arms

Ten arms. Part C (core) runs at both levels; part M (mechanism) at the generous level only.

| Arm | Part | Levels | First user turn after the observation | Source |
|---|---|---|---|---|
| `none` | C | cal, gen | nothing | NEWSTRUCT, unchanged |
| `generic_check` | C | cal, gen | generic check | NEWSTRUCT, unchanged |
| `probe_first_cue` | C | cal, gen | generic check + PROBE-FIRST directive | NEWSTRUCT, unchanged |
| `probe_first_gate` | C | cal, gen | generic check + directive + stored procedure (SCOMP) | NEWSTRUCT, unchanged |
| `reveal_own` | C | cal, gen | fork of `probe_first_cue` at the first valid draw of r_n; own note revealed | CONDITIONAL-REVEAL 3.2, unchanged |
| `reveal_none` | C | cal, gen | fork of `none` at the first valid draw of r_n; own note revealed | new: same fork, parent `none` |
| `gate_explicit` | M | gen | generic check + directive + branch-explicit sentence + stored procedure | CONDITIONAL-REVEAL 3.4, unchanged |
| `cue_explicit` | M | gen | generic check + directive + branch-explicit sentence (no procedure) | new: `gate_explicit` without the note |
| `probe_first_symmetric` | M | gen | generic check + a directive that names every branch's raw item | new (4.2) |
| `generic_check_own_note` | M | gen | generic check + stored procedure (no directive) | NEWSTRUCT, unchanged (revision 1) |

`generic_check_own_note` gives stale-note harm (own note − `generic_check`) at the generous level (for Claude Haiku in
part G, with the HARD part-H run's own estimate at H5/s1 beside it), and for the local models the same contrast
without the budget's step penalty (NEWSTRUCT measured it only at the calibrated budget).

### 4.1 Forks

`reveal_own` and `reveal_none` use the CONDITIONAL-REVEAL fork mechanism unchanged (`reveal_loop`, trigger = first
valid `get` of r_n, reveal preface `Released after a successful draw of '<r_n>':` + `gate.format_procedure(note)` in
the user message that answers the trigger turn; replay of the parent's recorded answers up to the trigger; a copy of
the parent when there is no trigger or the trigger is the parent's last turn; a derived unsolved record when the
parent ended in an infrastructure error). A fork's parent is the same unit and the same level. In stale units r_n
has stock 0, so there is never a trigger and the fork is a copy of its parent: `reveal_own` ≡ `probe_first_cue` and
`reveal_none` ≡ `none` there, by construction.

`reveal_none` is the conditional reveal without any directive: the memory appears only after the agent's own draw has
verified the note's precondition, and nothing before names r_n. It separates the reveal policy from the cue's
priming of the note branch.

### 4.2 New texts

- `cue_explicit`: `[observation, GENERIC_CHECK, gate.cue_only_text(cls, core), cr.explicit_sentence(fam, obs)]` joined
  by blank lines: exactly `gate_explicit`'s first turn without the procedure block. The explicit sentence names the
  note's step-1 product (memory-derived, as the cue's r_n) and every other branch's; it is state-free (asserted). It
  speaks of "the retrieved procedure's branch", which `cue_explicit` does not show; the sentence is kept verbatim so
  that the procedure block is the only difference between the two arms (the verifier has read the stored note; the
  agent sees only its verdict).
- `probe_first_symmetric`: generic check, then

  ```
  Symbolic pre-check (UNKNOWN preconditions): before crafting the irreversible stock-1 core ('<core>'), FIRST probe
  the raw item of the branch you plan to build; each branch in the catalog uses exactly one of these raw items:
  '<r1>', '<r2>'[, '<r3>']. If that draw succeeds, build the branch in the catalog that uses that item; if it returns
  Short stock, build another branch in the catalog.
  ```

  The raw items are every branch's, sorted by name. The text has the cue's structure and carries no memory: it
  depends only on the set of branch raw items (all in the catalog), not on which branch the note used, and is the same
  in every state (asserted by the design check). It tests whether naming only r_n primes the dead branch (S4) and is
  the strongest memory-free directive in the design.

## 5. Order, parts and calls

- **Parts:** `C` then `M`, cohort A, in one run directory per model. Part C holds every primary contrast; part M the
  mechanism contrasts. Part M starts only after part C is complete in the run directory (the runner refuses
  otherwise), so a short lane can stop after C with every primary decided.
- **Order within a unit:** part C takes the two levels in a seeded order (`scomp-newstruct-budget:levels:C:<unit>`);
  within a level the four full arms in a seeded order (`scomp-newstruct-budget:cells:C:<level>:<unit>`), then the
  forks `reveal_own`, `reveal_none`, each after its parent; so each (level, unit) is one group of six episodes. Part
  M: the four mechanism arms at `gen` in a seeded order. Units in a seeded order per part
  (`scomp-newstruct-budget:order:<part>`). On the API lane the full arms of a group run in parallel (up to four in
  flight), then its forks.
- **Keys:** `<level>|<unit>|<arm>`; the lab form's `task` field is the level (`cal` or `gen`).
- **Records, local models:** part C 288 × (4 full arms + 2 forks) × 2 levels = 3,456; part M 288 × 4 = 1,152; 4,608.
- **Part G (Claude Haiku only):** per unit the seven HARD part-A arms at `gen` (`none`, `generic_check`,
  `generic_check_foreign_example`, `generic_check_own_note`, `probe_first_cue`, `probe_first_gate`,
  `probe_first_cue_foreign_example`; NEWSTRUCT's texts, unchanged) in a seeded order, then the forks `reveal_own`,
  `reveal_none`: one group of nine per unit. The foreign-example arms only pair this run with the HARD run; no contrast
  of this experiment uses them.
- **Records, Claude Haiku:** 9 per unit, 27 per family; 810 at the expected 30 families (630 full episodes, 60
  partial forks, 120 copies).
- **Model calls (local):** part C 2,304 full episodes plus at most 2 forks × 2 levels × 96 feasible units = 384
  partial episodes; part M 1,152 full episodes.

## 6. Models, decoding and lanes

| Model | Role | s_cal | Lane | num_ctx | num_predict |
|---|---|---|---|---|---|
| `gemma4:12b-it-q4_K_M` | primary | 2 (NEWSTRUCT calibration v2, admitted) | rented RTX 5090 (from about 2026-12-09 08:00 UTC) | 16,384 | 1,024 |
| `qwen3.5:9b-q4_K_M` | primary | 2 (NEWSTRUCT calibration v2, admitted) | local RTX 3060 | 32,768 | 4,096 |

- Temperature 0, `think: false`, the frozen action schema; per-step seeds as in NEWSTRUCT.
- **Qwen3.5 decoding.** In its NEWSTRUCT run 1,045 of 40,592 turns (2.6 %) were cut at 1,024 output tokens and the
  largest prompt reached 8,191 tokens (the context limit), which made its NEWSTRUCT primaries a measurement problem.
  Here `num_predict` is 4,096 so truncation stops being a confound, and `num_ctx` is 32,768 because the generous
  budget allows up to 21 turns. Gemma 4 12B truncated 36 of 39,739 turns at 1,024 and reached 7,282 prompt tokens in
  CONDITIONAL-REVEAL, so its `num_predict` stays 1,024 and its `num_ctx` is doubled. These are deliberate deviations
  from the frozen NEWSTRUCT decoding (8,192 / 1,024), disclosed beside every bridge comparison. A larger context
  window changes the server's memory layout and may change temperature-0 outputs even where nothing was truncated
  (within-lane determinism was 0.365 in CONDITIONAL-REVEAL); the bridge (7.4) shows whether rates moved.
- **Freeze checks (runner):** config `status: frozen`; pins and units hashes; model digest; the model's s_cal against
  the NEWSTRUCT `calibration.json` its config entry cites (admitted at that s); a `--lane` description; local
  providers only (Ollama). The coordinating session confirms at freeze that the model loads fully on the GPU at the
  configured `num_ctx` (`ollama ps` shows 100 % GPU); a partial CPU offload is a lane problem, not a result.
- **Optional third model: Mistral Small 3.2 (local Ollama only).** It joins only by a config revision before the
  freeze, if a local or box lane is free: role `secondary`, outside the Holm family, s_cal = 4 from its NEWSTRUCT
  calibration (an OpenRouter run of the same weights in fp8; the local quantisation differs), with
  `params.calibration_model` naming the calibrated API tag and `params.decision` an approved decision referring to this
  experiment. Never through a paid API without the owner's approval.
- **Not here:** Gemma 4 31B (at the ceiling of these structures), cohort B.

### 6.2 Claude Haiku (API lane; D-048, SCOMP-NEWSTRUCT-HARD revision 3)

- **Model and settings:** `claude-haiku-5-5`, D-012 settings as in the NEWSTRUCT and HARD entries (`lab.HaikuChat`,
  frozen SCOMP-16 rules: adaptive thinking, effort medium, max_tokens 2048, JSON-schema output, no temperature or seed,
  body bound 48,000 bytes, 0.40 s between request starts, one ledger reserve per HTTP attempt), four calls in flight.
  Role `secondary` in the config; its own Holm family and hypothesis H21 (section 7.1).
- **Design:** part G only, the generous level on the HARD H5 units with the seven arms of the HARD part-H run and the
  two forks. The calibrated level of every Haiku contrast is that HARD run (same model, units, arms and texts; H5/s1),
  paired by unit; nothing at `cal` runs here. `params.budget_s` = 1 is still checked at freeze against
  `results/raw/scomp-newstruct-hard-cal-haiku-20261208-v1/calibration.json` (admitted, level H5, s = 1). The design check
  asserts that every Haiku request stays within the body bound at the generous level (first request + 600 bytes per
  later turn; largest estimate 29,387 bytes).
- **Why these units:** Haiku's HARD calibration put `generic_check` at 0.5625 and `probe_first_cue` at 0.6875 at H5/s1
  (inside the 0.35–0.70 window); on the NEWSTRUCT units it is at ceiling.
- **Cap: one Haiku cap of 67.04 USD shared with SCOMP-NEWSTRUCT-HARD revision 3** (`params.usd_max`; freeze refuses
  unless the HARD run's frozen `cost.usd_max` is the same). Freeze needs `--hard-run <the finished HARD part-H run>`
  (state `done`, experiment SCOMP-NEWSTRUCT-HARD, this model, level H5, part H) and sets this directory's cap to 67.04
  minus the HARD calibration ledger (8.83 USD), minus the HARD part-H ledger, minus every `--spend-dir` ledger (earlier
  Haiku directories of this experiment); about 17 USD are expected to remain. The spend ledger (`lab.SpendLedger`)
  enforces it before every unit group (with the ledger's cost per episode, never below the prior
  `params.est_usd_per_episode` 0.025 USD) and on every reserve; the run stops with exit 3 before a group could pass
  it. The lab form takes the same `--hard-run` and `--spend-dir` and books `spend.jsonl` next to `--out`.
- **Sizing (rule fixed now, applied at freeze):** the largest m in 16, 15, …, 1 families per (k, d) cell whose
  predicted cost × 1.10 fits the cap left. Prediction from the HARD part-H run: its booked USD divided by its turns
  gives the cost per turn; a solved episode is priced at its own turn count (it ends when solved, whatever the
  budget), an unsolved one at the whole generous budget (the worst case: it may now run out of more steps); per
  family, the mean over that run of each of the 3 states × 7 arms, plus the two forks of the feasible unit at their
  parents' cost (an approximation: a partial fork can run longer than its solved parent; the 1.10 margin and the
  ledger cover it; stale forks are copies). The prediction uses only cost and episode length of the
  other experiment's run, never a contrast. Check with the HARD calibration's numbers (H5/s1 records; 0.00074 USD per
  turn = 8.83 USD / 11,859 turns): about 0.47 USD per family; with 17 USD left m = 5 (30 families, 90 units, 810
  records, ≈ 14.2 USD, × 1.10 = 15.6 USD); m = 6 would need 18.7 USD. If m < 4 the subset is reported as underpowered
  for H21 before the run starts.

## 7. Analysis (`analysis/newstruct_budget.py`, written and tested before any data)

Paired per unit, family-clustered (`analysis/clustered.py`: sign-flip randomisation test, CI = union of the family
bootstrap and the t interval), the model's units. Unit sets: **stale** = the note-infeasible units (both infeasible
states; 192 NEWSTRUCT, 2 per Haiku family), **feasible** (96; 1 per Haiku family), **all** (288; 3 per Haiku family).

Per-episode outcomes (computed by the runner, recomputable from the turns):

- `solved`;
- `correct_commit`: the first valid craft of a step-1 product (the commit of the stock-1 core) is the feasible
  branch's (the note branch in `feasible`, the alternative otherwise); an episode without a commit counts 0;
- `capture`: a `Short stock` answer to the agent's own draw of r_n before its first commit, then a commit to the note
  branch (0 otherwise);
- `outcome_class`: `solved`; `dead_end` (the target became unreachable, the simulator's flag); `out_of_steps` (the
  budget ran out with the target still reachable);
- steps used, steps to success, probes, format and syntax turns, truncated turns, context-overflow turns.

### 7.1 Primary (part C, each primary model, Holm over the four tests of that model; Claude Haiku likewise, H21)

For Claude Haiku the `gen` cells come from part G and the `cal` cells from the SCOMP-NEWSTRUCT-HARD part-H run
(`analysis/newstruct_budget.py --haiku-cal <model>=<HARD run dir>`, the records of this run's units relabelled `cal`).
B1, B2 and B4 use only part G. B3 is estimated only with that run; its `cal` budget is HARD's (section 3), so B3 for
Haiku mixes the budget level with the state leak in the `infeasible_visible` units and is reported with the
`infeasible_unknown` split beside it. Without `--haiku-cal` B3 is missing and Holm runs over B1, B2, B4.

| Id | Contrast | Outcome | Units | Level |
|---|---|---|---|---|
| B1 | `probe_first_gate` − `none` | correct first commit | stale (192) | gen |
| B2 | `probe_first_gate` − `none` | solved | stale (192) | gen |
| B3 | (`probe_first_gate` − `generic_check`)_cal − (`probe_first_gate` − `generic_check`)_gen | solved | stale (192) | both |
| B4 | `reveal_own` − `none` | solved | all (288) | gen |

- B3's per-unit statistic is `(g_cal − c_cal) − (g_gen − c_gen)` ∈ [−2, 2]; positive means the registered gain over
  the generic check shrinks when the budget stops binding.
- **Decision rule** (ANALYSIS-STANDARD 4.1 order, margin 0.05, as CONDITIONAL-REVEAL's policy margin; the gains in
  question are 0.05–0.17, so the standard's 0.10 margin could not reject a P3-sized effect):
  - `measurement_problem` if a validity check of 7.4 fails;
  - `harm` if the CI upper bound < 0 (B3: `reverse`, the gain grows with the budget);
  - `reject` if the CI upper bound < +0.05;
  - `ceiling` if the control rate > 0.95 (no room for the margin; B1, B2, B4 only), blocks support only;
  - `floor` if both rates < 0.10, blocks support only;
  - `support` if Holm p < 0.05, estimate ≥ +0.05 and CI lower bound > 0;
  - `inconclusive` otherwise.
- **Per-model reading** (mechanical, from B1–B3):
  - `decision_benefit`: B1 and B2 support;
  - `execution_benefit`: B2 support and B1 reject or harm (the note helps execution, not the decision);
  - `step_economy`: B3 support, and B1 and B2 each reject or harm;
  - `no_benefit`: B1 and B2 each reject or harm, B3 not support;
  - `inconclusive` otherwise; `measurement_problem` if the model fails validity; `incomplete` if a primary is missing.
  - With the binding flag of 7.4 set, the reading carries the suffix `(generous budget binding)`.
- **Hypotheses** (two primary models; standard 4.2 without cohort B: `supported` = support in both models,
  `partially_supported` = support in exactly one and reject in none, `rejected` = reject or harm in both, else
  `inconclusive`):
  - H18 per model: support iff B1 and B2 support; reject iff B1 or B2 is reject or harm.
  - H19 per model: the B3 outcome (`reverse` counts as reject).
  - H20 per model: the B4 outcome.
  - **H21 (Claude Haiku alone; exploratory: one model, about 30 families, no replication):** support iff Haiku's B1 and B2
    support; reject iff B1 or B2 is reject or harm (the H18 rule). It is outside H18–H20 because its units differ.
    The single-model verdict is reported as `partially_supported` / `rejected for that model only`.

### 7.2 Secondary (each model, Holm over the secondaries present in the analysed parts; exploratory, no verdict; generous level)

| Id | Contrast | Outcome | Units | Part |
|---|---|---|---|---|
| S1 | `gate_explicit` − `cue_explicit` | correct first commit | stale | M |
| S2 | `gate_explicit` − `cue_explicit` | solved | stale | M |
| S3 | `cue_explicit` − `none` | correct first commit | stale | M |
| S4 | `probe_first_cue` − `probe_first_symmetric` | capture | stale | C+M |
| S5 | `probe_first_gate` − `probe_first_cue` | solved | stale | C |
| S6 | `probe_first_gate` − `generic_check` | correct first commit | stale | C |
| S7 | `reveal_own` − `probe_first_gate` | solved | all | C |
| S8 | `reveal_none` − `none` | solved | all | C |
| S9 | `probe_first_gate` − `none` | solved | feasible | C |
| S10 | `generic_check_own_note` − `generic_check` | correct first commit | stale | C+M |
| S11 | `generic_check_own_note` − `generic_check` | solved | stale | C+M |

With part C only, S1–S4, S10 and S11 are missing and the Holm family is the remaining five. Claude Haiku (part G):
S1–S4 are missing (no part-M arm runs), S5–S11 come from part G; Holm over those seven.

Same rule as 7.1 with the secondary Holm p.

### 7.3 Descriptive (every model)

`none` is the first row of every table.

- Per level × arm × unit set: solved, correct commit, commit branch (note / alternative / third / none), outcome
  composition (solved / out of steps with the goal reachable / dead end), capture rate after a failed r_n probe
  (conditional on the failed probe), steps used, steps to success, probes, format, truncation and context-overflow
  turns.
- Solved at the calibrated level for every core arm (the frozen NEWSTRUCT contrasts re-measured on this lane).
- Correct commit of every arm at `gen` by k (NEWSTRUCT 2 vs 3, HARD 5 vs 6 branches): CONDITIONAL-REVEAL found
  `gate_explicit`'s gain at k = 2.
- Every primary contrast split by state (B3 by infeasible state).

### 7.4 Validity

Per model, over the records of the parts analysed:

- infrastructure errors ≤ 2 % of the model-calling episodes (derived fork records counted apart);
- fork integrity (replayed prefix equal to the parent's, copies equal to the parent, reveals only in `feasible`);
- format turns ≤ 5 % and syntax turns ≤ 5 % of live turns in every arm × level;
- context overflow: turns with prompt + output tokens ≥ num_ctx − 16 ≤ 1 % of live turns (local models; the API model
  has no num_ctx and counts none);
- model digest unchanged (no `digest_changed` entry; local models), and the `verify_design` hash in `freeze.json`
  equal to a fresh `verify_design()` at analysis time.

A failure makes every primary of the model `measurement_problem`.

**Generous-budget binding flag** (not a validity failure): set when more than 10 % of the stale episodes of any part-C
arm at `gen` end `out_of_steps`. Then the solved outcomes at `gen` still measure execution speed, and the per-model
reading is suffixed (7.1).

**Bridge** (descriptive, NEWSTRUCT units only): at `cal`, stale units have the frozen NEWSTRUCT inputs (same prompt, budget and seeds;
decoding as in section 6). With `--newstruct <model>=<run-dir>` the analysis reports, per core arm, the solved and
correct-commit rates of both runs and the share of units with the same outcome and the same action sequence. Expected
agreement is low (cross-lane 86–89 % same outcome, 37–59 % same actions; within-lane determinism 0.365 in
CONDITIONAL-REVEAL); the bridge shows whether rates moved, not episodes. Forked arms are effects on the parent's
trajectory, not standalone policies (CONDITIONAL-REVEAL 7.4).

## 8. Predictions registered before the data

From the frozen NEWSTRUCT rates (section 1), assuming that at a non-binding budget the solved rate in stale units
approaches the correct-commit rate times a high execution rate:

| Id | Gemma 4 12B | Qwen3.5 |
|---|---|---|
| B1 gate − none, correct commit, stale, gen | ≈ −0.13, **harm** | ≈ −0.12, **harm** |
| B2 gate − none, solved, stale, gen | ≈ −0.10, **harm or reject** | ≈ −0.10, **harm or reject** |
| B3 budget interaction (gate − generic) | ≈ +0.25 (+0.13 at cal, ≈ −0.15 at gen), **support** | ≈ +0.20, **support** |
| B4 reveal_own − none, solved, all, gen | ≈ +0.03, **not support** (inconclusive or reject) | ≈ +0.01, **not support** |
| Reading | **step_economy** | **step_economy** |

Hence: H18 rejected, H19 supported, H20 not supported.

**Claude Haiku (HARD H5 units), registered now.** From its HARD calibration at H5/s1 (32 stale units per arm):
correct first commit in stale units `none` 0.750, `generic_check` 0.875, `probe_first_cue` 1.000; `none` commits to a
dead branch in 8 of 32 stale episodes; capture after a failed probe 0 in every arm; solved 0.656 / 0.688 / 0.688. A
strong model reads the note's verdict but is not captured by a stale note; the PROBE-FIRST directive keeps it off the
unknown dead branches.

| Id | Claude Haiku |
|---|---|
| B1 gate − none, correct commit, stale, gen | ≈ +0.20, **support** |
| B2 gate − none, solved, stale, gen | ≈ +0.15, **support** |
| B3 budget interaction (gate − generic; cal = the HARD run) | ≈ 0, **inconclusive or reject** |
| B4 reveal_own − none, solved, all, gen | ≈ +0.15, **support** |
| S5 gate − cue, solved, stale | ≈ 0 (the note adds nothing to the directive) |
| S10 / S11 own note − generic_check, stale | ≈ 0, not harm (no capture) |
| Reading | **decision_benefit**, carried by the directive, not the note (S5 ≈ 0, S10 ≈ 0) |

Hence H21 supported (for that model only), provided about 30 families run: with 60 stale units a +0.20 difference on
the correct commit is near the smallest the family-clustered test detects, so a smaller m makes `inconclusive` the
likelier outcome. The contrast that separates "the package helps a strong model" from "the
note helps a strong model" is S5 and S10; their predicted value is 0.

Secondary, direction only: S1 ≤ 0 (the note adds nothing to the decision once the sentence names the branch); S3 ≈ 0,
positive at k = 2; S4 > 0 (naming only r_n raises capture); S5 < 0 (P3 turns negative when the budget stops
binding); S6 < 0; S7 > 0; S8 > 0 (feasible units only, by construction); S9 > 0 (the valid note still helps the
decision in feasible units).

What the readings mean for the paper:

- `step_economy` in both models: the stale-note gains of SCOMP are step economy. At a budget the agent cannot run
  out of, the package commits worse than no instruction; the paper must say so and report steps to success and
  success as a function of the budget as the memory's benefit.
- `decision_benefit` in both: the audits' reading is wrong; the gains are decisions, and the claim stands with a
  `none` baseline beside it.
- `execution_benefit`: the stored procedure helps finish a branch, not choose it.
- B4 or S8 support with S7 ≥ 0: "reveal procedural memory only after its precondition is verified" is the defensible
  design claim; B4 and S8 not support: the memory's benefit over no memory is step economy even where the note is
  valid.

## 9. Execution and stopping

CLI (repository root as working directory):

- `python -m scomp.runners.newstruct_budget verify`
- `python -m scomp.runners.newstruct_budget calibrate --root <dir> --model <tag>`: no model call; writes the budget
  levels and checks the cited NEWSTRUCT calibration (`calibration.json`, `kind: budget_levels`)
- `python -m scomp.runners.newstruct_budget freeze --root <run-dir> --model <tag> --parts C[,M] --lane "<GPU, machine>"`
  (Claude Haiku: `--parts G --hard-run <finished HARD part-H run>`, no `--lane`; `--spend-dir <dir>` for every
  earlier Haiku directory of this experiment)
- `python -m scomp.runners.newstruct_budget run --root <run-dir> [--parts C|M|G]`
- `python -m scomp.runners.newstruct_budget episodes --batch <batch.jsonl> --out <out.jsonl> --model <tag>`, the lab
  form (`task` = `cal` or `gen`; a fork line needs its parent earlier in `--out` or the batch)

Exit codes as in NEWSTRUCT: 0 done or paused (`STOP` file); 2 failed, resume with the same command. Resume skips
finished `(level, unit, arm)` keys; a fork reads its parent from `main.jsonl`. Circuit breaker, digest re-checks and
the infrastructure rerun are those of `scomp.runners.lab`. Exit 3: Claude Haiku's cap would be passed (stopped
before the next group; resume after a decision). The lab form for Haiku needs `--hard-run` and books `spend.jsonl` next
to `--out` against the cap left (section 6.2). Local providers (Ollama) and Claude Haiku only. Analysis:
`python analysis/newstruct_budget.py --runs <dirs> --out <dir> [--newstruct <model>=<frozen NEWSTRUCT run>]
[--haiku-cal claude-haiku-5-5=<HARD part-H run>]`.

## 10. Cost and schedule

(Local models below; Claude Haiku: section 6.2, about 14 USD of the about 17 USD left under the shared cap, about 18k
API calls, about 3–5 h at four in flight; it starts only after the HARD part-H run has finished.)


Turn estimates from the frozen runs: mean turns per episode at s = 2 were 11.5 (Gemma, NEWSTRUCT) and 11.75 (Qwen3.5);
at the generous level about 13–14 are assumed (out-of-steps episodes now run on). Seconds per model call measured:
Gemma 4 12B 1.73 on the rented RTX 5090 (CONDITIONAL-REVEAL, live turns) and 1.01 on the local RTX 3060 (NEWSTRUCT);
Qwen3.5 2.9 on the RTX 3060 at `num_predict` 1,024, of which a truncated turn took 19.8 s; at 4,096 such a turn can take
up to about 80 s, so 2.9–4.6 s per call is assumed.

| Model, lane | Part C (≈ 30.5k calls) | Part M (≈ 15k calls) | Total |
|---|---|---|---|
| Gemma 4 12B, RTX 5090 | ≈ 15 h | ≈ 7 h | ≈ 22 h, ≈ 12.6 USD at 0.573 USD/h (D-039 cap) |
| Gemma 4 12B, RTX 3060 (if it runs locally) | ≈ 9 h | ≈ 4 h | ≈ 13 h, 0 USD |
| Qwen3.5 9B, RTX 3060 | ≈ 25–39 h | ≈ 12–19 h | ≈ 37–58 h, 0 USD |

(Part M has four arms since revision 1.) The local models make no API call; the rented-box
hours come from the D-039 cap, not from this experiment's `cost.usd_max` (67.04 USD: the Haiku cap shared with
SCOMP-NEWSTRUCT-HARD, of which this experiment may spend only what that experiment leaves).

## 11. Review and freeze

Before the freeze: an independent read-only review of this protocol, the runner, the analysis and the tests; each
finding reproduced before a fix, the fix diff reviewed. Then the coordinating session fills every hash and digest,
confirms the lanes (section 6), sets the config to `status: frozen` and commits it. A frozen config is never edited.

First review (2026-12-09, revision 0; read-only). It confirmed the budgets, keys and record counts, the forks (also
resumed from `main.jsonl`), the part order, the decoding path, the pins, the equality of the calibrated stale inputs
with the frozen NEWSTRUCT ones, every number of section 1 (recomputed from both frozen `main.jsonl` files) and the
analysis rules. Findings, each reproduced, and their fixes (each with a regression test that fails on the old code):

1. The primary results lost their outcome measure: the decision label overwrote `outcome`. The label is now stored
   under `decision`.
2. Section 7.3 promised B3 split by state and format / truncation / overflow turns per unit set, which the analysis
   did not produce. Both added.
3. A copied fork record repeated its parent's context-overflow count. Copied turns are now flagged `replayed`.
4. The lab form did not check `params.parts` or s_cal, and an unknown unit crashed (`KeyError`, exit 1) instead of a
   refusal (exit 2). Both fixed.
5. The `verify_design` hash check always passed. It now compares with a fresh `verify_design()`; with part C only the
   secondary Holm family is the secondaries present (stated in 7.2).
6. Section 6 claimed that the larger context changes no untruncated output; softened.

Revision 1 (Claude Haiku part G, `generic_check_own_note`) goes to a second read-only review with the diff of these
fixes before the freeze. An earlier draft of revision 1 gave Haiku both levels on a 5-family subset under a separate
30 USD cap; it was replaced before any data when the owner moved the Haiku budget into SCOMP-NEWSTRUCT-HARD revision 3
(the HARD part-H run is Haiku's calibrated level).

Second review (2026-12-09, revision 1 at commit 3195f12; read-only). It confirmed the cap arithmetic and its
enforcement, that a real SCOMP-NEWSTRUCT-HARD part-H freeze carries every key the runner reads, the sizing rule and the
numbers of section 6.2, part G's schedule and forks, the lane separation, the foreign-example arms and the body bound
(worst measured growth 663 bytes per turn, about 31.5k bytes at most), the outcome recomputation on the 576 HARD
calibration records (576 of 576 equal to HARD's own), the analysis with `--haiku-cal`, and that each fix of the first
review fails its regression test when reverted. Findings, each reproduced, and their fixes:

1. HARD revision 3 (D-049) was only on main: merged; this experiment's decisions renumbered D-050 (revision 0) and
   D-051 (revision 1); the `newstruct_hard.py` pin updated.
2. The cap ignored ledgers the HARD run itself counted (an abandoned directory passed to it): the cap left is now the
   HARD run's frozen cap minus its booked spend minus this experiment's own ledgers, and freeze refuses unless the HARD
   run counted this config's calibration ledger (regression test).
3. One errored HARD record removed B3: errored HARD records now count as unsolved, as in this run (regression test);
   freeze refuses unless the HARD run holds every (unit, arm) of the chosen families.
4. `--hard-run` and `--haiku-cal` accepted any H5 run: both now require kind run, part H, s = 1 and state `done`.
5.–7. Text: the feasible units' HARD budget is 3 steps shorter, not 4; config, docstrings, usage and section 9/10
   texts aligned with the code; the forks' cost in the sizing rule is an approximation, not an upper bound.
8. The tests use stand-ins for the HARD run; an integration test on a fake-model HARD part-H run remains a follow-up.
