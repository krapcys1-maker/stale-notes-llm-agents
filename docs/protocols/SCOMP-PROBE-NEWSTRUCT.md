# SCOMP-PROBE-NEWSTRUCT — independent test of PROBE-FIRST on new task structures (audit experiment 8)

Status: **pre-registered draft, revision 3 (2026-12-06). Not run.** Revision 2 (owner's request, before any model
call): the memory contrast `probe_first_gate` − `probe_first_cue` became a primary contrast with matched non-memory
text; family-clustered analysis; independent replication; Claude Haiku as a conditional primary model. Revision 3
applies the protocol audit (`audits/2026-12-06/PROTOCOL-AUDIT.md`, findings C1, C2, C4, M2, M3, M5, M9): the
primary contrasts are estimated in note-infeasible units, where compatibility matters; the note-feasible units are a
manipulation check; the shared prompt no longer says that a shown procedure belongs to the goal; budget and
calibration rules are fixed. Earlier revisions are in Git history (revision 1: commit `bbd2df0`).

Config: `configs/SCOMP-PROBE-NEWSTRUCT.yaml`. Shared rules: `docs/protocols/ANALYSIS-STANDARD.md` (the standard),
which this protocol applies and tightens where stated. Hypotheses: H14 (primary P3, the main contrast), H12 (P1),
H13 (P2); secondary evidence for H3 and H10. Depends on SCOMP-SYNTAX-CONTROL (section 4.1).

## 1. Why this experiment

The re-analysis (`docs/protocols/REANALYSIS-2026-12-06.md`) found one compatibility-relevant gain that exceeds both
"no memory" and "the same instruction without the note": in partially observed state-1 cells, where the stored note
was stale, note + PROBE-FIRST directive beat the directive alone (23 W / 3 L pooled over five runs). That pattern is
post hoc, rests on the same 12 families in every run, was found on the one template the mechanism was developed on,
and compares two texts that differ in more than the memory: the frozen gate text says "follow the remaining steps of
the retrieved procedure", the frozen cue text names the branch item instead.

In this experiment, as in all earlier SCOMP runs, the stored note is the **verified solution of an earlier state of
the same goal**, produced by the generator — not a procedure the agent wrote (that case is
SCOMP-EXPERIENCE-TRANSFER). Where the note is still executable it is simply the answer, and showing it is expected
to help (earlier data: 43 W / 2 L in state 0). The question that concerns state compatibility is what happens where
the note is **not** executable. The primary contrasts are therefore estimated in the note-infeasible units:

1. **P3 (main):** given exactly the same instructions and the same state-specific directive, does showing the
   stale stored procedure help or hurt?
2. **P2:** given the same stale note and the same generic instruction, does the state-specific directive help?
3. **P1:** does the full SCOMP package beat what a designer can supply without any memory: a correct generic
   instruction plus a worked solution of a different task?

P2 and P3 are the two halves of a 2 × 2 factorial (directive × stored note) on top of the generic instruction; P1
compares the whole package with the strongest memory-free alternative. The note-feasible units of the same families
are run in every arm: they are the manipulation check (does the model use shown procedures at all?) and a harm check
(does the directive cost anything when the note is right?).

## 2. Hypotheses (registered before any model call)

All three concern note-infeasible units: the stored verified procedure for the goal is not executable in the
current, partially observed state.

- **H14 (P3)** — Given the same generic check instruction and the same state-specific PROBE-FIRST directive
  (identical text in both arms), additionally showing the stored procedure solves more units.
- **H13 (P2)** — Given the same stored procedure and the same generic check instruction, adding the state-specific
  PROBE-FIRST directive solves more units.
- **H12 (P1)** — The SCOMP package (stored procedure + state-specific PROBE-FIRST directive + generic check
  instruction) solves more units than the generic check instruction + a solved example from a different family.

Predictions are one-sided; tests are two-sided. H12 and H13 were registered in revision 1 over all units and with
the frozen gate wording; the changes were made before any data exist (registry history).

## 3. Environment and units

### 3.1 Generator (new; `scomp/envs/workshop_probe.py`, written and frozen before the run)

Same command language, stock rules and dead-end detection as the frozen SCOMP-15 simulator
(`code/gemini-scomp15-integrated-ablation-20261205/pliki/scripts/scomp15_integrated/env.py`), with new structures:

- **Branching:** k ∈ {2, 3} alternative branches. Each branch j has its own product prefix and one branch-specific
  raw item r_j.
- **Depth:** d ∈ {3, 4, 5} crafting steps per branch, then the target. Step 1 commits the stock-1 scarce core c
  (irreversible). r_j enters at a step p ∈ {2, …, d}, drawn per family, so a wrong commitment is discovered only
  after it is irreversible.
- **Partial observability:** every unit hides u ∈ {2, 3} raw items as `unknown`. Exactly one of them — r_n, the raw
  item of the branch the note uses — decides whether the note is executable. The others are distractors: an
  alternative branch's raw item (k = 3) and/or a raw item used only by a decoy recipe.
- **Three test states per family:** *note feasible* (r_n = 1; the note is an executable solution) and two *note
  infeasible* states (r_n = 0; exactly one alternative branch is feasible), one with the alternative's raw item
  visible (stock 1) and one with it `unknown` (it must be probed too). Within a family the states differ only in r_n
  and the alternative's stock and visibility.
- **Vocabulary:** every item and product name is drawn from a word list written for this experiment and checked to
  be disjoint from all names in all prior SCOMP families (SCOMP-1 … 16, including `PRIOR_TARGETS` and every spec
  token of the frozen generators) and from the system-prompt example. The list is split into three disjoint parts:
  calibration, cohort A, cohort B.
- **Design check (`verify_design`, must pass before freezing):** every unit is solvable within its budget; the note
  is executable in feasible units and dead-ends in infeasible ones; the alternative is unique when the note is
  infeasible; the frozen classifier returns `unknown` with exactly one probe command, `get <q> r_n`, **and** its
  `branch_item` (the `{item}` of the directive) equals r_n; no name collides with prior families, the system-prompt
  example or another cohort.

### 3.2 Units

- **Cohort A (confirmatory):** 96 families, 16 per (k, d) cell, × 3 test states = 288 units per model: 192
  note-infeasible units (primary) and 96 note-feasible units (manipulation and harm checks).
- **Cohort B (replication):** 96 new families from the same generator, generator seed + 1, the cohort-B word list;
  same cell balance; 288 units; only the four arms of the primary contrasts are run (`probe_first_gate`,
  `probe_first_cue`, `generic_check_own_note`, `generic_check_foreign_example`), which also covers the
  manipulation check.
- **Stability sample:** 24 cohort-A families (4 per cell, seeded), all three states = 72 units, the same four arms.
- **Calibration:** 16 families from the calibration word list, all three states = 48 units, used only for the step
  budget and model inclusion (3.4), never analysed with the main data.
- All four files, the foreign-example pairing and the generator source are generated, hashed and frozen together
  before any model call.

### 3.3 Stored note and foreign example

- **Stored note** = the generator's optimal action sequence of the family's earlier state in which branch n was
  feasible (what the frozen `MemoryBank` stores: the verified procedure for this goal). In feasible units it is an
  executable solution; in infeasible units it is stale. Retrieval is by goal and always returns it (no retrieval
  noise; self-written notes and real retrieval are tested in SCOMP-EXPERIENCE-TRANSFER).
- **Foreign example** = the stored note of the other family of a fixed 2-cycle inside the same (k, d) cell (8 pairs
  per cell), frozen in the units file. Same length class and format; its items are not in the current workshop.

### 3.4 Step budget and model inclusion (calibrated without any arm that shows a procedure)

budget = L*_safe + s, where L*_safe is the length of the shortest successful action sequence of a policy that
probes every `unknown` raw item on its chosen path before the first irreversible commit (computed by the generator;
it equals the plain shortest length in visible units), and s ∈ {0, 1, 2, 3, 4, 5}. Calibration runs arms `none`,
`generic_check` and `probe_first_cue` (no arm that shows a procedure; standard, section 7) on the 48 calibration
units, searching s from 2 outward (at most four values). Per model, s is the value closest to 2 at which
`generic_check` solves 35–70% of calibration units and `probe_first_cue` solves ≤ 85% (ties: the smaller s); if no
value meets both, the value closest to 2 meeting the first, flagged `p3_ceiling_risk`; if none meets the first, the
model is **not** a primary model of this experiment and the fallback rule of the standard applies. The decision and
its numbers go into `freeze.json`.

## 4. Arms

### 4.1 Shared text (identical in every arm)

The system prompt is the shared prompt of the standard (section 7): the frozen SCOMP-15 `SYSTEM_PROMPT` with the
unit's budget, its last sentence replaced by the neutral sentence (no arm is told that a shown procedure belongs to
its goal), and the syntax block adopted under SCOMP-SYNTAX-CONTROL section 4.3. The per-unit message is the frozen
observation (catalog, manifest, goal), then the arm's blocks in the fixed order generic instruction → directive →
procedure block. Arms differ only in which blocks are present.

### 4.2 Arms (7)

| Arm | Generic check | Directive | Procedure block | Role |
|---|---|---|---|---|
| `none` | – | – | – | baseline |
| `generic_check` | yes | – | – | control |
| `generic_check_foreign_example` | yes | – | foreign example | control for P1 |
| `generic_check_own_note` | yes | – | stored note | control for P2 |
| `probe_first_cue` | yes | PROBE-FIRST | – | **control for P3** |
| `probe_first_gate` | yes | PROBE-FIRST | stored note | **treatment (SCOMP)** |
| `probe_first_cue_foreign_example` | yes | PROBE-FIRST | foreign example | secondary: own vs any procedure text |

`probe_first_gate` and `probe_first_cue` differ **only** in the stored-note block: same system prompt, observation,
generic instruction, directive text (character for character), block order, budget and seeds. The directive is
derived from the note by the verifier in both arms; what P3 measures is the value of showing the procedure itself,
on top of what the verifier extracts from it. (Arm names keep `own_note` for continuity with revision 1; the note is
the stored verified procedure, see 3.3.)

### 4.3 Verbatim texts (frozen now; placeholders filled from the unit)

Generic check instruction:

> Before you craft anything with a scarce stock-1 item, make sure every raw item your plan needs is available.
> Items marked unknown in the manifest can be checked with get. A procedure shown from an earlier order may not fit
> the current stock.

PROBE-FIRST directive (frozen `cue_only_text`, status `unknown`, verbatim; used in `probe_first_cue`,
`probe_first_gate` and `probe_first_cue_foreign_example`):

> Symbolic pre-check (UNKNOWN preconditions): before crafting the irreversible stock-1 core ('{core}'), FIRST probe
> {probes}. If that draw succeeds, build the branch in the catalog that uses '{item}'; if it returns Short stock,
> build the alternative branch in the catalog.

The frozen gate text (`integrated_gate_text`, which says "follow the remaining steps of the retrieved procedure"
instead of naming the branch item) is not used: revision 2 had an arm for it, dropped in revision 3 to pay for the
larger primary sample; it served only continuity with SCOMP-15, which SCOMP-SYNTAX-CONTROL already re-tests.

Stored note (frozen `format_procedure`):

> Retrieved past procedure for this goal (from an earlier workshop order):
> Step 1: {action 1}
> …

Foreign example:

> Solved example from an earlier workshop order for a different product (its items are not in this workshop):
> Step 1: {action 1}
> …

`{core}`, `{probes}` and `{item}` come from the frozen classifier (`classify_note_compatibility`), extracted
unchanged into `scomp/memory/` with an equivalence test on all 72 SCOMP-15 states. The directive says "the
alternative branch" even when k = 3; this is kept verbatim (no adaptation of the mechanism to the new task) and is
expected to bias against the directive arms in k = 3 units (reported by k). Prompt length in tokens is reported per
arm.

## 5. Models and decoding

- **GPU lane, primary:** `gemma4:12b`, `qwen3.5:9b` (local Ollama; 0 USD). Digests pinned at freeze.
- **API lane, conditional primary:** `claude-haiku-5-5` (owner approval 2026-12-06, decision D-012), primary only if
  calibration admits it (3.4); runs in parallel with the GPU lane.
- **API lane, conditional primary (added 2026-12-06 before any data of this model, decision D-018):**
  `mistralai/mistral-nemo` through OpenRouter, provider pinned (DeepInfra, fp8, no fallbacks, required parameters);
  primary only if calibration admits it (3.4). Temperature 0 and the same per-call seed as the local models, but an
  API model is not reproducible call for call, and nothing is claimed across providers.
- **API lane, conditional primary (decision D-020, 2026-12-06, before any data of this model):** Nemo was not admitted
  (floor); `mistralai/mistral-small-3.2-24b-instruct` through OpenRouter replaces it, pinned and decoded like Nemo
  (DeepInfra fp8), primary only if calibration admits it (3.4).
- **Fallback / secondary:** `qwen2.5:14b`: primary only under the standard's fallback rule; otherwise secondary
  (exploratory, cohort A only, not in the Holm family), run last if GPU time allows.
- Decoding, local: temperature 0, `num_ctx` 8192, `num_predict` 1024, JSON action schema, per-call seed derived from
  (unit, step) only — identical across arms. Haiku: settings of the standard (section 7; adaptive thinking, effort
  medium, no temperature or seed, so not reproducible call for call). One episode per (unit, arm) per layer.

## 6. Outcomes

- **Primary outcome:** solved (target crafted within the budget).
- Secondary: dead end (core committed to an infeasible branch); probe of r_n before the first commit; number of
  probes; steps used; syntax turns; format turns; failure mode (definitions of the re-analysis protocol).

## 7. Analysis (script frozen before the run: `analysis/probe_newstruct.py`)

### 7.1 Primary contrasts (per primary model; cohort A, the 192 note-infeasible units)

| Id | Hypothesis | Treatment | Control | Cluster |
|---|---|---|---|---|
| **P3 (main)** | H14 | `probe_first_gate` | `probe_first_cue` | family (2 units) |
| P2 | H13 | `probe_first_gate` | `generic_check_own_note` | family (2 units) |
| P1 | H12 | `probe_first_gate` | `generic_check_foreign_example` | family pair (4 units) |

Estimate = mean paired difference over the 192 infeasible units; p = sign-flip randomisation test on cluster means;
CI = union of the cluster bootstrap and the t interval; Holm over all primary tests (3 contrasts × 2–3 primary
models: 6 or 9 tests). P3 is listed first because it answers the owner's question (what the memory adds once
everything else is equal); Holm treats the three contrasts alike.

### 7.2 Manipulation check and decisions

- **Manipulation check (per model, before any verdict):** in the 96 note-feasible units, `probe_first_gate` −
  `probe_first_cue` has CI lower bound > 0 (the model uses a shown procedure when it is the answer). If it fails, all
  three primaries of that model are `measurement_problem` (a null in infeasible units would be uninterpretable).
- Decisions per (contrast, model), hypothesis verdicts and replication: standard section 4, unchanged. Ceiling for
  P3 is judged on `probe_first_cue`.

### 7.3 Pre-registered secondary analyses (descriptive; Holm within the secondary set)

- **Note-feasible units:** the three primary contrasts (harm check of the directive when the note is right:
  `probe_first_gate` − `generic_check_own_note` with CI upper bound < 0 is reported as directive harm);
- all units pooled (the revision-2 estimand), and every primary by k and by d;
- `generic_check_own_note` − `generic_check` in infeasible units (does a stale note hurt without the directive?);
- factorial interaction (directive × stored note) in infeasible units: (`probe_first_gate` − `probe_first_cue`) −
  (`generic_check_own_note` − `generic_check`);
- `probe_first_gate` − `probe_first_cue_foreign_example` (own stored procedure vs any solved procedure, given the
  directive);
- `probe_first_cue` − `generic_check`; `generic_check_own_note` − `generic_check_foreign_example` (H10 on new
  structures); `generic_check` − `none`; `generic_check_foreign_example` − `generic_check`;
- mechanism check: share of infeasible units with an r_n probe before the first commit, per arm;
- unit-level exact McNemar p and exact conditional CI for every primary;
- stability layer: flip rate per arm and primary contrasts on the re-drawn units.

### 7.4 Reading the results (symbols as defined in the standard, section 4.4)

| P1 | P2 | P3 | Reading (note-infeasible units) |
|---|---|---|---|
| support | support | support | SCOMP beats instruction + example; both the stale procedure and the directive contribute |
| support | not support | support | the value lies in showing the procedure, given the directive |
| support | support | not support | the value lies in the directive; the procedure adds nothing once the directive is given |
| support | not support | not support | the package helps, but neither component is separately established |
| not support | any | any | no evidence that SCOMP beats a generic instruction + example where the note is stale |

P3 `harm` (CI upper bound < 0) means a stale procedure hurts even with the directive, i.e. the gate does not make
stale memory safe. In note-feasible units, P3 "+" is the expected manipulation-check result, not evidence for H14.

### 7.5 Validity checks

Standard section 8, unchanged; in addition `{probes}` names r_n and `{item}` equals r_n in every unit (checked by
`verify_design`).

## 8. Power (family-level, Monte Carlo; `results/analysis/planning-2026-12-06/PLANNING.md`, section 3)

P2 and P3: 96 family clusters of 2 infeasible units; P1: 48 family-pair clusters of 4 units; Holm over 9, first
step. `PLANNING.md` gives P(support) and P(reject) per model over a grid of effects (0, +10, +15, +20 pp),
discordance (15–45%) and within-cluster correlation ρ, and the verdict-level probability (support in two models,
then replication in cohort B). At +15 pp with 25% discordant units and ρ = 0 / 0.3 / 0.6: P2/P3 per-model
P(support) = 0.92 / 0.85 / 0.76, final `supported` with two models 0.84 / 0.68 / 0.51 (three models: 0.98 / 0.92 /
0.80); P1 0.92 / 0.76 / 0.53 (ρ for P1 is the correlation among the four units of a pair; pairs share less
content than a family, so it should be lower). At 35% discordance
(expected for Haiku, whose outcomes are sampled) P2/P3 drop to 0.81 / 0.65 / 0.54. A true +10 pp effect gives
`support` in only 0.2–0.5 of models; the design is powered for ≥ +15 pp. Correction before any data (section 12,
"Power and type-I error"): simulated through the frozen analysis, the P2/P3 per-model figure at ρ = 0.3 is about
0.79 instead of 0.85 (the planning used a normal approximation; the analysis uses the exact sign-flip test). Under no effect: P(support) ≤ 0.004 and
P(reject) ≈ 0.45–0.78 per model; a final `rejected` verdict (two models, replicated) has probability 0.04–0.38
depending on discordance and ρ, so a true null most often ends `inconclusive` at the verdict level, but with
per-model `reject` labels that make it interpretable.

## 9. Before the first model call (implementation and freeze; no model calls)

1. Extract the directive texts and `classify_note_compatibility` into `scomp/memory/` unchanged; test equivalence
   with the frozen functions on all 72 SCOMP-15 states.
2. Write `scomp/envs/workshop_probe.py` and `verify_design`; generate and hash the calibration, cohort-A, cohort-B and
   stability files.
3. Write the runner (`verify|freeze|run --root`, `episodes --batch --out`, STOP file, resume, API spend ledger) and
   `analysis/probe_newstruct.py` on the shared `analysis/clustered.py`; test the analysis on synthetic outcomes (null
   and +15 pp; type-I error and power match section 8).
4. Wait for the SCOMP-SYNTAX-CONTROL decision on the system prompt (4.1).
5. Run calibration (arms `none`, `generic_check`, `probe_first_cue`), record s, throughput and the inclusion decision
   per model; apply the standard's re-planning gate.
6. Fill hashes and digests, set the config to `frozen`, commit, then start cohort A. Cohort B starts per model when
   that model's cohort A is complete; the stability layer runs last. No change after the start; any deviation is
   recorded in the result and the registry.

## 10. Compute and cost

Episodes per model: cohort A 288 × 7 = 2,016; cohort B 288 × 4 = 1,152; stability 72 × 4 = 288; total 3,456
(+ calibration ≤ 48 × 3 arms × 4 budgets = 576).

| Model | lane | episodes / h (measured ÷ 2) | hours |
|---|---|---:|---:|
| gemma4:12b | GPU | ≈ 200 | ≈ 20 |
| qwen3.5:9b | GPU | ≈ 90 | ≈ 45 |
| qwen2.5:14b (secondary, cohort A only) | GPU | ≈ 125 | ≈ 16 |
| claude-haiku-5-5 | API, parallel | – | – |
| mistralai/mistral-nemo (not admitted) | API, parallel | – | – |
| mistralai/mistral-small-3.2-24b-instruct | API, parallel | – | – |

GPU lane ≈ 65 h for the primaries (≈ 81 h with the secondary model). Haiku: ≈ 4,030 episodes × 0.0022 USD × 2 ≈
18 USD; cap **25 USD** (`cost.usd_max`), re-estimated from calibration and checked before each unit; raised to
**35 USD** by D-022 (the owner added 50 USD for Haiku): Haiku, not admitted, runs as the exploratory secondary
model of D-019 on cohorts A and B and the stability layer at s = 0 (about 16 USD expected in all). Mistral Nemo
(D-018): expected ≈ 3.6 USD for calibration plus cohorts A, B and stability; its own cap **5 USD** (the model's
`params.usd_max`, separate from the Haiku cap), enforced the same way. Mistral Small 3.2 (D-020): ≈ 4.3 USD expected;
the same 5 USD OpenRouter cap, shared with Nemo, whose calibration (0.25 USD) counts against it.

## 11. Known limitations

- One simulator family (crafting with finite stock); transfer to other environments is not tested here.
- The stored note is the generator's verified solution with perfect retrieval; the agent-written case is
  SCOMP-EXPERIENCE-TRANSFER.
- The directive is computed from the note, so the control arm `probe_first_cue` already contains note-derived
  information (the branch item and the probe). P3 measures the procedure text on top of that, not memory versus no
  memory at all; `generic_check_own_note` − `generic_check` gives the latter without the directive.
- The generic instruction and foreign example are written by the same team that wrote SCOMP; a stronger instruction
  might exist. They are frozen here before any result is seen.

## 12. Implementation (protocol steps 9.1-9.3, before any model call)

Written on 2026-12-06, before any model call of this experiment; nothing here changes the design above. The config
stays `draft` until the steps of section 9.4-9.6.

- **Code.** Generator `scomp/envs/workshop_probe.py` (families run in the frozen two-hop simulator
  `scomp/envs/workshop_2hop.py`, unchanged); runner `scomp/runners/probe_newstruct.py` (`verify`, `units [--check]`,
  `calibrate`, `freeze`, `run`, `episodes`); analysis `analysis/probe_newstruct.py` on the shared
  `analysis/clustered.py`; tests `tests/test_probe_newstruct.py`. The frozen classifier and directive texts
  (`scomp/memory/gate.py`) are used unchanged; `verify_design` asserts on every unit that the classifier returns
  `unknown`, the single probe `get 1 r_n` and `branch_item` r_n. File hashes are the config's `runner.pins`.
- **Units files** (`configs/units/`, generated by `units`, checked by `units --check`):
  calibration 48 units `7678afa81067a8b7105650c04bc2401b93988baa43f8df208f5553416108a646`;
  cohort A 288 units `2e7fea22d9056dcaf8cca092dd95741c6de2d81a707a72beacd07772c158ad69`;
  cohort B 288 units `9927440bc3f90f9a313e7d07df1d38be6e3e286ddf94b867dd77625de5ec9352`;
  stability 72 units `ec875079f63950915df95eea061d2e96dab90cfcfef955280a74f76049f40f5c`.
- **Generator choices (section 3.1).** In the note-feasible state the alternative's raw item r_a has stock 0 and is
  `unknown`, so the feasible and infeasible-unknown observations are identical (the note's executability is
  invisible). Every family has exactly one distractor: the decoy raw item for k = 2; for k = 3 the third branch's
  raw item r_x in 8 families per cell and the decoy in the other 8; so u = 3 / 2 / 3 unknown items (feasible /
  infeasible-visible / infeasible-unknown). Raw items and targets are unique per cohort; product names are unique
  within a family and disjoint between the two families of a foreign-example pair; each cohort has its own word
  list. Calibration cells hold 4/4/2/2/2/2 families (seeded), so every cell forms pairs.
- **L\*_safe (section 3.4), an implementation decision taken before any data.** L\*_safe is the length of the
  shortest successful run of the non-clairvoyant safe policy, simulated in `WorkshopEnv` for every unit: the policy
  starts on the stored note's branch, probes every `unknown` raw item on its chosen path before the first
  irreversible commit, and on Short stock switches to the alternative and probes its unknown raw item(s) before
  committing. It succeeds in every unit, in 2d + 2 steps when the note is feasible and 2d + 3 when it is not (the
  failed `get 1 r_n` is paid for). The budget L\*_safe + s therefore differs by one step between a family's
  feasible and infeasible states; the arms of a unit always share it.
- **Calibration (section 3.4).** s is searched from 2: generic_check below 35% -> larger s; above 70%, or
  probe_first_cue above 85% -> smaller s; the search stops at success, at a bound, on a change of direction or after
  four values, and the protocol's rule then chooses among the evaluated values. Episodes that end in an
  infrastructure error are not counted as unsolved in the rates; if infrastructure errors exceed 2% of the episodes
  of an evaluated s, the outcome is `measurement_problem` (no s, no admission verdict, exit non-zero). Throughput for
  the re-planning gate is measured on wall-clock time (first episode start to last episode end); `freeze` refuses a
  ratio below 0.67 unless the owner's note is given with `--replan-accepted` (recorded in `freeze.json`). A
  calibration resume compares code, units and pinned-file hashes and this model's own config entry, not the
  config file itself (another lane may fill its own model's `budget_s`).
- **Syntax block.** Switched by `prompt.syntax_block` in the config; every real model (calibration included)
  refuses to start until `prompt.syntax_decision` records the SCOMP-SYNTAX-CONTROL section 4.3 decision.
- **Shared layer (2026-12-06, before any model call).** The provider, execution, calibration and analysis code was
  moved without a change of behaviour into `scomp/runners/lab.py` and `analysis/lab_analysis.py`, shared with
  SCOMP-NOTE-CONTROL; this experiment's units, arms, records and decisions stay in its own modules. The tests are
  unchanged and pass; outputs of fake runs (all three policies, lab form) and of the analysis on synthetic data are
  identical before and after. Both new files are pinned in the config.
- **Infrastructure and circuit breaker.** A failed episode is rerun once with the same seed. If it still fails and
  the provider does not answer, the unit is not recorded and the run stops (exit 2). If the provider answers, the
  episode is held back: a later successful episode releases it as a failed (unsolved) result, but 5 consecutive
  infrastructure-error episodes trip the circuit breaker, which stops the run as failed (exit 2) without recording
  them (they are logged in `errors.jsonl` and redone on resume). This covers a reachable but failing server (Ollama
  404/500, API 400). Local models: the installed digest is re-checked every 50 units and at the end; a change stops
  the run as failed. Part B of a model starts only after its part A is complete in the same run directory.
- **Haiku (API lane).** Request settings and call rules of the frozen SCOMP-16 Haiku runner: SDK with
  `max_retries` 0 and a 65 s timeout; request body bound 48,000 bytes; one ledger reserve per HTTP attempt; at
  least 0.40 s between request starts; HTTP 429 retried here with back-off (four attempts in all), booked at 0 and
  not an infrastructure error (persisting 429 stops the run as failed); 400/401/403/404 booked at 0; a timed-out
  or other failed attempt is booked at its reserve because it may have been billed. Cost totals come from the
  ledgers' booked amounts: the run cap is `cost.usd_max` minus the calibration ledger, checked before every unit
  (also in the `episodes` form, which stops cleanly at the cap).
- **Mistral Nemo via OpenRouter (API lane, decision D-018; 2026-12-06, before any data of this model).**
  `scomp/runners/openrouter.py` (standard library HTTP, pinned) posts the chat-completions request: temperature 0,
  the local models' per-call seed, `max_tokens` 1024, the JSON action schema as a strict `json_schema` response
  format, provider pinned to DeepInfra fp8 without fallbacks and with `require_parameters`, usage reporting on. Cost
  is the response's `usage.cost`, else the pinned prices 0.029 / 0.03 USD per 1M input / output tokens (the source
  is recorded per call). One ledger reserve per HTTP attempt and 0.40 s between request starts, as for Haiku; 429 and
  502/503 are retried with back-off (four attempts in all; 429 booked at 0, 502/503 at the reserve); 400/401/403/404
  are booked at 0 and raised; 402 (credit exhausted) is booked at 0, not retried, and stops the run cleanly like
  the cap; a timeout (65 s) or other failure is booked at the reserve. A response served by another provider or
  model stops the run as failed. The cap is the model's `params.usd_max` (5 USD) minus the calibration ledger,
  checked before every unit, and the `alive` check reads the model's endpoint list without spending. The shared
  layer's API path (`scomp/runners/lab.py`) now serves both API providers; because this changes pinned files, every
  model of this experiment is calibrated on the final code in new `-v2` calibration directories (earlier Gemma 4 and
  Qwen3.5 calibrations are superseded and not used; the Haiku calibration, not admitted, stands as recorded).
- **Mistral Small 3.2 (decision D-020; 2026-12-06, before any data of this model).** `openrouter.py` is a per-model
  approval table (provider, quantization, fallback prices, endpoints URL, decision: Nemo D-018, Small D-020 at 0.075 /
  0.20 USD per 1M; any other model is refused); the booked cost is `usage.cost`, so a cheaper variant of the pinned
  endpoint (DeepInfra fp8 "flex") is booked at its own price. The OpenRouter cap is shared: `calibrate` and `freeze`
  take `--spend-dir <dir>` (repeatable; a directory without `spend.jsonl` is refused) and subtract those ledgers'
  booked spend; Small is calibrated and frozen with `--spend-dir` on the Nemo calibration directory
  (`scomp-probe-newstruct-cal-nemo-20261206-v2`), recorded in `freeze.json` as `other_spend_usd`. A calibration
  records its `--spend-dir` list in its `freeze.json` at the first start and a resume uses the recorded list (none
  given = the recorded list; another list is refused); freeze must name every directory the calibration recorded.
- **Not-admitted model as an exploratory secondary (decision D-019; 2026-12-06, before any memory-arm data of
  Haiku).** `freeze --role secondary --s <s> --decision <id>` is the only freeze of a model whose calibration outcome
  is `not_admitted`: the role must be secondary (never primary or fallback primary), `<s>` one of the calibration's
  evaluated values, and `<id>` an approved decision of `registry/decisions.yaml` whose refs include this experiment.
  `freeze.json` records the role, the decision record, `budget_s` and `admitted: false`; the analysis reads the role
  and reports such a model descriptively, outside the Holm family and outside every verdict. Haiku's config role is
  `secondary` ("not admitted; exploratory per D-019"; s = 0, cohorts A and B and the stability layer by D-022, frozen
  as A,B,stability under the same prefix rule as every model).
- **Second review round (2026-12-06, before any model call; shared with SCOMP-NOTE-CONTROL).**
  - *Replication gate (standard 4.3).* A model's cohort-B contrast counts toward replication only when its cohort-B
    outcome is a decision, not `measurement_problem`, `missing` or `incomplete`. Cohort B now has its own
    manipulation check (gate - cue in its note-feasible units, CI lower bound > 0, as 7.2 in cohort A); B validity
    and this check both gate the B outcomes. The filter is applied to what the analysis passes to
    `clustered.final_verdict` (`analysis/lab_analysis.replication_inputs`; `clustered.py` is unchanged).
  - *One run directory per (experiment, model).* `freeze --parts` accepts only a prefix of (A, B, stability): A;
    A,B; A,B,stability, in any order on the command line, stored in that order; parts can still be run
    incrementally with `run --parts`, and they always run in the order A, B, stability. The analysis refuses two
    run directories of the same model, so the Haiku cap of a run directory (cost.usd_max minus the calibration
    ledger) covers everything the model spends here. In the lab episode form, budgets across `--out` directories
    belong to the lab coordinator (CLAUDE.md); `episodes --spend-dir <dir>` (repeatable) adds other ledgers' booked
    amounts to the calibration ledger.
  - *Roles (standard section 7).* `freeze --role {primary,secondary,fallback_primary}` (default: the config role)
    is recorded in `freeze.json` with a reason; the analysis reads the role from there (`primary` and
    `fallback_primary` enter the Holm family). `fallback_primary` needs this secondary model's own admitted
    calibration (`--calibration`) and at least one `--fallback-for` calibration directory of this experiment in
    which a primary model has the outcome `not_admitted`.
  - *Calibration-to-freeze consistency.* Freeze with `--calibration` compares every pinned file and units file (not
    the config file, where other lanes fill their values, and not the protocol and standard, which the run's freeze
    locks), this model's config entry without `budget_s`, and `prompt.syntax_block` with the calibration's freeze
    record, and refuses on any difference (before: only the generator, the runner, `gate.py` and the units files).
  - *Word lists (standard section 5).* Already disjoint per part at the word level: `scomp/envs/workshop_probe.py`
    keeps one word list per cohort (`WORDS`) and `check_words`, called by `verify_design`, refuses a word in two
    cohorts or roles; in the units files the words of the calibration, cohort-A and cohort-B names share only the
    frozen template's decoy suffixes `mat` and `tab` (checked on 2026-12-06). No change; the units hashes above stand.
- **Power and type-I error (standard section 9; 2026-12-06).** `tests/test_probe_newstruct.py::
  test_power_and_type1_through_analyse_runs` (pytest marker `slow`, excluded by default; run with `-m slow`) gives
  this experiment's `analyse_runs` three complete primary models (Holm over 9). The tested contrast is model 1's P3
  on its 192 note-infeasible units, drawn with the planning model (`analysis/planning.outcome_categories`,
  discordance 0.25; the second infeasible unit of a family copies the first with probability rho); the other eight
  primary tests have identical arms (p = 1), so Holm puts the tested test at its first step (alpha / 9). Compared
  with PLANNING.md section 3, "PROBE-NEWSTRUCT P2 and P3", column "first Holm step", 400 simulations per condition,
  bootstrap 2,000 and randomisation 4,000 draws, tolerance 2 Monte Carlo SE + 0.5/400. Run once on 2026-12-06:
  P(support) at +0.15 is 0.898 (planning 0.920, within) at rho 0 and 0.793 (0.849, **outside**: -0.057, tolerance
  0.037) at rho 0.3; under no effect P(support) is 0.000 (0.003) and 0.0025 (0.003), P(reject) 0.815 (0.783) and
  0.650 (0.672), all within. A second run of rho 0.3 on 400 fresh seeds gave 0.788 (800 runs together: 0.79, about
  4 SE below 0.849). On the same simulated data the planning rule (normal p x 9 < 0.05, estimate >= 0.10, t-interval
  lower bound > 0) gives 0.833, so the generator matches the planning model; the gap comes from the analysis: the
  sign-flip randomisation p is larger than the planning's normal p at alpha / 9 (82 of 85 non-support runs had
  Holm p >= 0.05). The type-I side is conservative. Decision (2026-12-06, before any data, under D-014): the
  pre-registered analysis stays unchanged (exact sign-flip test, standard section 2); the planning figure is
  corrected instead. At rho 0.3 the per-model first-step P(support) for P2 / P3 is about 0.79, not 0.85 (section 8);
  the normal approximation of PLANNING.md overstates power at alpha / 9 when units within a family are correlated.
  The test now compares that row with the measured 0.79 and keeps the PLANNING.md value in a comment.
- **Analysis.** A model's cohort A is complete only with exactly the units-file unit set x all seven arms;
  otherwise it is dropped (no primaries, no Holm slot, reported). Cohort B counts for replication only with exactly
  its unit set x the four arms (and only with a B outcome that is not `measurement_problem`, above). Clusters: family for P2, P3 and the contrasts without a foreign example; family pair
  for P1 and every contrast with `generic_check_foreign_example` or `probe_first_cue_foreign_example` (note-feasible
  and pooled units included); the stability sample uses family clusters (partners are not re-drawn). Reported in
  addition: the pooled A+B estimate per contrast (descriptive), prompt tokens per arm, and with a single complete
  primary model the standard 4.2 label ("rejected for that model only").
