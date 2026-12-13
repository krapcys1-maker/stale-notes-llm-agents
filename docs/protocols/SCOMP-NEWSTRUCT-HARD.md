# SCOMP-NEWSTRUCT-HARD — PROBE-FIRST at a difficulty matched to a strong model

Status: **pre-registered draft, revision 2 (2026-12-08). Not run; no model call has been made for this experiment.**
Revision 2 (before any data): the Claude Haiku path (section 5.2, owner's request of 2026-12-08), and the fixes of the
independent review (section 12).
Config: `configs/SCOMP-NEWSTRUCT-HARD.yaml` (status `draft`). Shared rules: `docs/protocols/ANALYSIS-STANDARD.md` (the
standard). Design source: `docs/protocols/SCOMP-PROBE-NEWSTRUCT.md` (NEWSTRUCT, frozen), whose arms, texts, prompt,
decoding, outcomes and analysis vocabulary are reused unchanged unless this protocol says otherwise. Hypotheses: H14
(P3), H13 (P2), H12 (P1), all **exploratory** here (section 2).

## 1. Why this experiment

- **D-029** adopted the owner's suggestion of harder structures for a model that is too easy for the frozen NEWSTRUCT
  structures even at the smallest step budget (then Claude Haiku: `generic_check` 0.77 at s = 0).
- **SCOMP-NEWSTRUCT-SCALE** showed the same for Gemma 4 31B on the frozen structures. Its calibration gave
  `generic_check` 1.000 / 0.979 / 0.729 and `probe_first_cue` 1.000 / 1.000 / 0.896 at s = 2 / 1 / 0. In its part A
  the manipulation check failed at ceiling. The post-probe capture M1 was 0/192, against M3 (own-note first
  commits to the stale branch) 0.865 for 31B and 0.380 for 12B. On those structures a strong model is never
  captured once it has probed, so P3 cannot show anything: the control arm is at ceiling.
- **D-045** (2026-12-08, owner's standing approval) widens this study from Haiku to Gemma 4 31B first, on the rented
  RTX 5090 (no API cost). Claude Haiku follows as a conditional model (owner, 2026-12-08): the same calibration right
  after Gemma 4 31B, then a run sized to the remainder of its D-029 budget (section 5.2). The owner's session
  launches its calls; no agent calls the API on its own.
- Question: **at a difficulty where the arms without a procedure solve 35–70%, does the PROBE-FIRST directive with the
  own stale note beat the directive alone (P3), the note alone (P2) and a foreign example (P1)? And is a strong model
  then captured by the stale note after a failed probe (M1)?**
- The difficulty knob changes from the step budget to the task structure: deeper chains, more branches and more
  unknown distractors. NEWSTRUCT's frozen generator is not changed. This is a new generator version beside it
  (section 3.1).
- D-030 asked this study to carry the conditional-reveal arm of SCOMP-CONDITIONAL-REVEAL. That arm is **not** in this
  revision. It joins by a protocol revision only after SCOMP-CONDITIONAL-REVEAL has its own result and after the
  calibration here has fixed the grid point, so the calibration and the seven NEWSTRUCT arms are not changed by it.

## 2. Status of the results (accounts and exploratory readings)

- One model per run, one lane, one difficulty per model. The study is **exploratory**: it is outside the NEWSTRUCT Holm family and its
  hypothesis verdicts. Its decisions (`support`, `harm`, ...) are labels of this single-model test, written as
  "exploratory support" and so on. They do not change the registry verdicts of H12–H14.
- Accounts that the results are read against (registered now, before any data):
  - **capture account** (NEWSTRUCT, 12B): after a failed probe a weaker model still commits to the stale branch,
    and the gate's value lies in stopping that. Prediction at matched difficulty for 31B: M1 > 0 and P3 > 0.
  - **size account** (SCALE, 31B): a strong model is not captured once it probes. Prediction: M1 near 0 at every
    difficulty. P3 ≈ 0 or negative, the stale note adding length and steps without protecting anything.
  - **budget account**: the frozen structures were simply too easy. Prediction: at matched difficulty, P3 behaves
    as in the 12B NEWSTRUCT run.
- No account is a hypothesis with a verdict. The report states which one the data favour, with the intervals.

## 3. Environment and units

### 3.1 Generator (new; `scomp/envs/workshop_hard.py`, version `workshop-hard-v1`)

- **Simulator.** The frozen two-hop simulator `scomp.envs.workshop_2hop.WorkshopEnv`, with the frozen command
  language, stock rules, dead-end detection and observation format. The frozen NEWSTRUCT generator
  (`scomp/envs/workshop_probe.py`) is pinned by hash and unchanged.
- **Structure.** NEWSTRUCT's structure, widened along three axes:
  - k branches: the note branch n, the alternative a (feasible exactly when the note is not), and k − 2 dead
    branches whose raw item has stock 0 in every state;
  - depth d: d crafting steps per branch, then the target. Step 1 commits the stock-1 scarce core, which is
    irreversible. The branch raw item enters at step p ∈ {2..d}; every other step uses a shared auxiliary raw item
    (stock 2, exactly what one branch needs);
  - unknown distractors:
    - `dead_unknown` dead branches whose raw item is shown as `unknown` (the other dead branches show 0);
    - `decoys` decoy raw items (stock 2, `unknown`), each used only by two decoy recipes in the frozen `mat` / `tab`
      pattern. Crafting a decoy `tab` spends an auxiliary item that a branch needs.
- **States**, as in NEWSTRUCT:
  - `feasible`: r_n = 1, r_a = 0 (unknown);
  - `infeasible_visible`: r_n = 0, r_a = 1 (shown);
  - `infeasible_unknown`: r_n = 0, r_a = 1 (unknown).
  - r_n and every distractor are `unknown` in every state, so the feasible and infeasible-unknown observations are
    identical.
- **Note.** The stored note is branch n's optimal action sequence (2d + 2 actions), in the frozen pattern.
- **Vocabulary.**
  - Three new word lists (calibration, cohort A, cohort B), pairwise disjoint.
  - They are also disjoint from the NEWSTRUCT word lists, from the vocab-2hop pools, and from every name in the
    NEWSTRUCT units files.
  - Names are unique within a family, and targets are unique within a (level, cohort).
  - The two families of a foreign-example pair share no name.

### 3.2 Difficulty grid (fixed now, before any data)

| Level | k (branches) | d (depth) | dead_unknown | decoys | mean L*_safe (cohort A) | max context estimate, any file (tokens) |
|---|---|---|---|---|---|---|
| H1 | 3, 4 | 5, 6, 7 | 1 | 1 | 15.0 | 5622 |
| H2 | 3, 4 | 6, 7, 8 | 1 | 2 | 17.0 | 6097 |
| H3 | 4, 5 | 7, 8, 9 | 2 | 2 | 19.3 | 6902 |
| H4 | 4, 5 | 8, 9, 10 | 2 | 3 | 21.3 | 7360 |
| H5 | 5, 6 | 9, 10, 11 | 2 | 4 | 23.3 | 8106 |

- NEWSTRUCT itself is k ∈ {2, 3}, d ∈ {3, 4, 5} with no unknown distractor besides r_n and r_a. H1 is already harder
  on every axis.
- Within a level, cohorts A and B have 16 families in each (k, d) cell. The calibration's 16 families have 4 in two
  cells and 2 in the other four; the two larger cells take different k and the smallest and largest d, so the
  calibration keeps cohort A's k balance and mean d (hence its mean L*_safe). The entry step p of the branch raw item
  is drawn per family.
- **Grid points** (level, s), easier to harder, where budget = L*_safe + s:
  0 = H1/s2, 1 = H2/s2, 2 = H3/s2, 3 = H4/s2, 4 = H5/s2, 5 = H5/s1, 6 = H5/s0.
  - s = 2 is NEWSTRUCT's admitted slack for both Gemma 4 models. Structure moves first; the budget is cut only at
    the hardest level.
- **Context check** (`verify_design`, per unit, in every file):
  - the estimate is (system prompt + the longest real first user turn over the seven arms, with the pair partner's
    note as the foreign example) characters / 3.0 + 150 tokens per later turn + num_predict 1024, at the level's
    largest slack, and it must be ≤ num_ctx 8192;
  - the constants are conservative against gemma4:31b NEWSTRUCT records: at least 3.47 characters per token (mean
    3.72), and a mean prompt growth per turn of 92 tokens (p99 169);
  - H5 was set to dead_unknown 2 and decoys 4, after dead_unknown 3 and decoys 3 failed this check (estimate 8260).

### 3.3 Units

- Per level, three files (`configs/units/SCOMP-NEWSTRUCT-HARD.<level>.{calibration,A,B}.units.jsonl`):
  - calibration: 16 families, 48 units;
  - cohort A: 96 families, 288 units (192 note-infeasible);
  - cohort B: 96 families, 288 units, an independent replication with its own word list.
- Each family appears in all three states. Families are paired for the foreign example as in NEWSTRUCT.
- There is no stability layer.
- The files are generated deterministically by `python -m scomp.runners.newstruct_hard units`. Their hashes are
  pinned in the config, and `units --check` rebuilds them and compares.
- `verify_design` checks every family. NEWSTRUCT's assertions are generalised to k, d and the distractors:
  - the frozen classifier `gate.classify_note_compatibility` returns `unknown`, the single probe `get 1 r_n` and
    branch item r_n;
  - the note is executable exactly in the feasible state;
  - the safe policy succeeds within L*_safe in every order of the unknown alternatives, with every failed probe
    before its commit;
  - in each state exactly one branch can be completed (the note's when feasible, the alternative's otherwise), and
    a commit to an infeasible branch is a dead end at the failed draw;
  - names are disjoint as described in 3.1;
  - the context bound holds.

### 3.4 Step budget, calibration and model inclusion

- **L*_safe is the longest run of the safe policy over the orders of the unknown alternatives.** It is
  2d + 2 (note feasible), 2d + 3 (infeasible, alternative visible) and 2d + 3 + dead_unknown (infeasible, alternative
  unknown).
  - This departs from NEWSTRUCT on purpose. NEWSTRUCT took the shortest run, which with at most one unknown
    alternative equals the longest. Here, with up to two unknown dead alternatives, the shortest run would reward a
    lucky order of probes.
- **Calibration arms:** `none`, `generic_check` and `probe_first_cue`. None of them shows a procedure. 48 calibration
  units × 3 arms = 144 episodes per grid point.
- **Search.**
  - Start at grid point 2 (H3/s2) and evaluate at most four points.
  - Move one point **harder** if `generic_check` > 0.70, or if `generic_check` is inside [0.35, 0.70] and
    `probe_first_cue` > 0.70.
  - Move one point **easier** in the mirror cases (`generic_check` < 0.35, or inside the window with
    `probe_first_cue` < 0.35).
  - Stop when a point has both arms inside the window, on a reversal of direction, at the end of the grid, or after
    four points.
- **Choice.**
  - The easiest evaluated point at which `generic_check` and `probe_first_cue` are both inside [0.35, 0.70].
  - Otherwise, among the points with `generic_check` inside the window, the one whose `probe_first_cue` is closest
    to the window (ties: the easier point). It is flagged `p3_ceiling_risk` (cue above) or `cue_floor_risk` (cue
    below).
  - Otherwise the model is **not admitted**. It gets no full run (D-029 rule) unless a recorded question and cost
    are added by decision. `lab.not_admitted_secondary` handles that case with the explicit `--grid-point`.
- `none` is reported only. Rates exclude errored episodes. Per-state rates of each arm are reported descriptively.
  When the chosen point's `probe_first_cue` exceeds 0.90 in feasible units, the result carries
  `manipulation_ceiling_risk` (section 6). It does not change the choice.
- **Validity of a point.** A point is invalid, and never chosen, if more than 1% of its episodes came within 64
  tokens of num_ctx. Infrastructure errors above 2% of a point's episodes give `measurement_problem`.
- **Freeze.** The chosen point is written into `params.grid_point` of the model's config entry. `freeze` refuses any
  other value and records level, `budget_s`, `grid_point`, units files and design hash in `freeze.json`.

## 4. Arms and texts

- The seven NEWSTRUCT part-A arms, with NEWSTRUCT's verbatim texts (`scomp/runners/probe_newstruct.py`, imported, not
  copied): `none`, `generic_check`, `generic_check_foreign_example`, `generic_check_own_note`, `probe_first_cue`,
  `probe_first_gate`, `probe_first_cue_foreign_example`.
- Part B uses the four arms `probe_first_gate`, `probe_first_cue`, `generic_check_own_note` and
  `generic_check_foreign_example`.
- The shared prompt, the syntax block (D-016), the foreign-example header and the cell order within a unit are
  NEWSTRUCT's. Seeds use the prefix `scomp-newstruct-hard`.

## 5. Models and decoding

### 5.1 Gemma 4 31B (first)

- `gemma4:31b-it-q4_K_M` (digest `17ba34c0…`), through Ollama on the rented RTX 5090 (D-041 box lane). The
  temperature is 0, num_ctx 8192 and num_predict 1024, as in SCALE. One request at a time. Parts A and B.
- A real-model run requires a frozen config (`status: frozen`) for `run`, a clean checkout of every pinned file, a
  matching model digest and units hashes equal to the config's. Calibration requires the same except the frozen
  status.
- The runner accepts only `ollama`, `anthropic` (Claude Haiku) and `fake`; every other provider is refused.

### 5.2 Claude Haiku (conditional; calibrated right after Gemma 4 31B)

- **Settings:** D-012, as in the SCOMP-PROBE-NEWSTRUCT entry of `claude-haiku-5-5`: adaptive thinking, effort
  medium, max_tokens 2048, JSON-schema output, four calls in flight, no temperature or seed (`lab.HaikuChat`, the
  frozen SCOMP-16 rules: body bound 48,000 bytes, 0.40 s between request starts, one ledger reserve per HTTP
  attempt).
- **Budget, measured.** D-029 funds this study from what remains of the 35 USD Haiku NEWSTRUCT cap. The four
  NEWSTRUCT Haiku ledgers booked 1.5055 + 1.5055 + 1.5115 (calibrations `scomp-probe-newstruct-cal-haiku-20261206-v1`
  to `-v3`) + 13.4368 (run `scomp-probe-newstruct-haiku-20261206-v1`) = 17.9593 USD. The remainder is
  **17.0407 USD**, and the config's hard cap is `cost.usd_max: 17.04`.
- **Hard cap, across every directory.** Every Haiku ledger of this experiment books against the one 17.04 USD cap.
  - Calibration: its ledger, minus the ledgers named with `--spend-dir`, for example an abandoned earlier
    calibration. The list is recorded at the first start, and a resume uses the recorded list.
  - Freeze: the run's cap is 17.04 minus the calibration ledger and minus every `--spend-dir` ledger. Freeze refuses
    unless it names every directory the calibration recorded.
  - Run: `lab.run_plan` checks the cap before every unit, and the ledger checks it on every reserve. It stops with
    exit 3 before the next unit could pass the cap.
  - Lab form (`episodes`): it needs this model's validated calibration directory. Its cap is 17.04 minus that
    ledger, the calibration's recorded directories and every `--spend-dir`; the lab passes the part-H run directory
    and earlier `--out` directories. It runs part H's cohort and arms only.
  - The owner's session keeps the list of Haiku directories and passes them on.
- **Cost model** (from the NEWSTRUCT Haiku run, 3,456 episodes, 0.00389 USD per episode):
  - prices fitted to the ledger: 0.10 USD per million input tokens and 0.50 USD per million output tokens;
  - first-turn input tokens = 79.6 + 0.4656 × characters (system prompt plus first user turn);
  - prompt growth 143.9 tokens per turn, 318.5 output tokens per turn, turns = 0.948 × budget;
  - the model reproduces NEWSTRUCT's cost: 0.00381 predicted against 0.00389 USD per episode observed.
  - Applied to these units, it gives per episode about 0.0071 (H1), 0.0086 (H2), 0.0108 (H3), 0.0126 (H4) and
    0.0153 USD (H5) for the calibration arms. The memory arms cost 3–7% more.
- **Calibration:** the same arms, search and choice as section 3.4. One grid point is 144 episodes: about 1.0 (H1),
  1.2 (H2), 1.6 (H3), 1.8 (H4), 2.2 (H5/s2), 2.1 (H5/s1) or 2.0 USD (H5/s0). Likely two points, about 2.8–3.4 USD; at
  most four, about 7.7 USD (H3, H4, H5/s2, H5/s1).
- **Run, part H.** The full part A (2,016 episodes) would cost 15–31 USD at H1–H5 and does not fit. Part H is
  cohort A of the chosen level with the four part-B arms (`probe_first_gate`, `probe_first_cue`,
  `generic_check_own_note`, `generic_check_foreign_example`).
  - These four arms give P3, P2, P1 and the manipulation check unchanged. They omit `none`, `generic_check` and
    `probe_first_cue_foreign_example`, so stale-note harm (own note − `generic_check`), M3_base and the factorial
    interaction are not estimated for Haiku.
  - **Sizing rule, at freeze.**
    - The run's cost per episode is the calibration's measured cost per episode at the frozen point × 1.10.
    - Families per (k, d) cell is the largest of 16, 12, 8 and 6 whose predicted cost × 1.10 fits the cap left after
      the calibration.
    - The families are whole foreign-example pairs, in a seeded order per cell (`haiku_families`). That gives 96, 72,
      48 or 36 families: 1,152, 864, 576 or 432 episodes.
    - If even 6 per cell does not fit, part H is not run.
  - Expected outcomes of the rule:

| Chosen point (calibration path) | Calibration | Families per cell | Part H episodes | Part H | Total |
|---|---|---|---|---|---|
| H3/s2 (H3, H2) | 2.8 USD | 12 | 864 | 9.8 USD | 12.6 USD |
| H4/s2 (H3, H4) | 3.4 USD | 12 | 864 | 11.5 USD | 14.9 USD |
| H5/s2 (H3, H4, H5/s2) | 5.6 USD | 8 | 576 | 9.3 USD | 14.8 USD |
| H5/s1 (four points) | 7.7 USD | 6 | 432 | 6.6 USD | 14.3 USD |

  - With 48 families, P3 rests on 96 note-infeasible units in 48 family clusters. With 36, it rests on 72 units.
    Its interval is wider than Gemma's (192 units). That is acceptable for an exploratory single-model reading.
- **Context rules.** The num_ctx rule (sections 3.2 and 3.4) is the local lane's bound and does not apply to Haiku.
  `verify_design` checks instead that the largest Haiku request stays within the 48,000-byte body bound. The
  estimate is the request with the longest real first turn, plus 600 bytes per later turn; the measured NEWSTRUCT
  maximum is 521. The largest estimate over all units is 25,952 bytes (H5).
- **Not admitted.** When calibration does not admit Haiku, it gets no run unless a decision records a question and
  its cost (D-029 rule; `freeze --role secondary --grid-point <i> --decision <id>`). The same sizing rule applies.

## 6. Ceilings and floors, per measure (registered now)

Each measure below is computed on cohort A. If its rule triggers, the measure is reported as **unmeasurable** for that
purpose and no label is drawn from it. The other measures stand.

| Measure | Unmeasurable when | What still stands |
|---|---|---|
| Manipulation check (gate − cue, note-feasible units) | `probe_first_cue` > 0.90 in note-feasible units: the note has no room to help when it is the answer | P3, P2 and P1 become `measurement_problem` (NEWSTRUCT rule); M1–M3 are reported |
| P3 (gate − cue, note-infeasible) | `probe_first_cue` > 0.90 → no `support` (standard ceiling); both arms < 0.10 → no `support` (floor) | `harm` and `reject` stay measurable |
| P2 (gate − own note) | `generic_check_own_note` > 0.90, or both < 0.10 | as P3 |
| P1 (gate − foreign example) | `generic_check_foreign_example` > 0.90, or both < 0.10 | as P3 |
| Stale-note harm (own note − `generic_check`, note-infeasible) | `generic_check` < 0.10: a stale note cannot lower the rate measurably | the factorial interaction is reported |
| M1 (gate: first commit to n after a Short stock of r_n) | fewer than 20 eligible episodes (the arm rarely probes r_n first) | a rate of 0 or 1 is a result, reported with its exact interval |
| M2 (the same in `probe_first_cue`) | fewer than 20 eligible episodes | as M1 |
| M3 (own note: first commit to n, over all its note-infeasible episodes) and M3_base (`generic_check`) | fewer than 20 eligible episodes | as M1 |

- The calibration window is chosen to keep the controls of P3, P2 and P1 off both bounds. The table decides what is
  reported if it does not.
- `analysis/newstruct_hard.py` writes these flags under `headroom`.

## 7. Analysis (`analysis/newstruct_hard.py`, frozen with the config)

- **Primaries** (cohort A, the 192 note-infeasible units, cluster as in NEWSTRUCT):
  - P3 = `probe_first_gate` − `probe_first_cue`;
  - P2 = `probe_first_gate` − `generic_check_own_note`;
  - P1 = `probe_first_gate` − `generic_check_foreign_example`.
  - Estimates, intervals and p-values use the frozen NEWSTRUCT functions (`analysis/probe_newstruct.py`,
    `analysis/clustered.py`).
  - Holm runs over the three tests of this one model. Decisions follow `clustered.decide`, with the ceiling and
    floor of section 6.
- **Manipulation check:** gate − cue in the 96 note-feasible units, with CI lower bound > 0 (NEWSTRUCT rule).
- **Capture measures** M1, M2, M3 and M3_base, defined as in SCALE section 5 with the first committed branch of
  `exploratory_failure_modes.classify`. Each is reported with a family-cluster bootstrap interval (2,000 resamples,
  seed 0) and an exact Clopper-Pearson interval, under the estimability rule of section 6.
- **Descriptives:**
  - the share of first commits per branch class: note, alternative, dead or none;
  - probes of the alternatives and of the decoys;
  - validity: errors, `length` endings, maximum prompt plus output tokens against num_ctx, and the near-limit share.
- **Questions** answered in `REPORT.md`:
  - Q1 needs and benefits: does the model need help at this difficulty (`generic_check` ≤ 0.70), and does the gate
    help (P3, P2, P1)?
  - Q2 stale-note harm: own note − `generic_check` in note-infeasible units;
  - Q3 does probe-first protect: M1 against M3.
- **Reference:** `--reference <NEWSTRUCT run>` adds the same capture measures for a frozen NEWSTRUCT run (for
  example the 31B SCALE part A), descriptively.
- **Cohort B**, when run: the same primaries, and replication judged by `clustered.replicates`.
- The analysis refuses a run whose status is `running`.

## 8. Stopping and resuming

- Every command runs unattended from the CLI: `verify`, `units [--check]`, `calibrate`, `freeze`, `run --root
  <dir> --model <model> [--parts A|B]`, and the lab form `episodes --batch <file> --out <file>`.
- A `STOP` file in the run directory stops it cleanly before the next unit. It is checked before each unit's group
  of arms, so the episodes of the current unit finish first (`lab.run_plan`). A rerun resumes without repeating
  any finished (unit, arm) episode; calibration resumes at the same grid point.
- Part B runs only after part A is complete (`lab.cmd_run`, reused unchanged through a per-level shim).

## 9. Compute and cost

- **Basis.** On the RTX 5090, SCALE measured 167.8 episodes/h for 31B, at 10.07 mean turns per episode. The planning
  basis here is about 160 episodes/h at the box's rate of about 0.59 USD/h (0.594 USD/h used below). Episodes on
  harder levels are longer, so the rate is scaled by turns, with turns ≈ mean L*_safe + 0.5. A further 10% margin
  covers longer prompts: eph ≈ 160 × 10.07 / (L*_safe + 0.5) × 0.9.

| Level | eph (scaled) | calibration point (144 ep.) | part A (2016 ep.) | part B (1152 ep.) |
|---|---|---|---|---|
| H1 | ≈ 94 | 1.5 h, 0.91 USD | 21.5 h, 12.8 USD | 12.3 h, 7.3 USD |
| H2 | ≈ 83 | 1.7 h, 1.03 USD | 24.3 h, 14.4 USD | 13.9 h, 8.3 USD |
| H3 | ≈ 73 | 2.0 h, 1.17 USD | 27.6 h, 16.4 USD | 15.8 h, 9.4 USD |
| H4 | ≈ 66 | 2.2 h, 1.29 USD | 30.4 h, 18.0 USD | 17.3 h, 10.3 USD |
| H5 | ≈ 61 | 2.4 h, 1.40 USD | 33.1 h, 19.7 USD | 18.9 h, 11.2 USD |

- **Calibration.**
  - Likely two points (H3, then H4 or H2): about 4 h, about 2.4 USD.
  - Worst case four points (H3, H4, H5/s2, H5/s1): about 8.8 h, about 5.2 USD.
  - On the flat 160 eph basis: at most 576 episodes, 3.6 h, about 2.1 USD.
- **Part A** at H3: about 28 h, about 16 USD (on the flat basis 12.6 h, about 7.5 USD). **Part B** adds about 60%
  of that.
- **Cost rule.**
  - Part A starts only if the box balance covers part A at the chosen level plus D-041's end reserve.
  - Part B starts only if the balance then covers part B plus the reserve.
  - Otherwise the step waits for a decision. The calibration itself fits the current balance.
- **Gemma 4 31B: no API cost.** **Claude Haiku:** at most `cost.usd_max` = 17.04 USD (calibration plus part H),
  enforced by the spend ledger (section 5.2); expected 12.6–14.9 USD.

## 10. Known limitations

- One model and one lane. The result is exploratory and does not generalise to other models without their own
  calibration on this grid.
- Difficulty is matched on the arms without a procedure. The memory arms may still sit at a bound; section 6
  decides what is then reported.
- The grid changes several axes at once (k, d and distractors). The study tests matched difficulty, not the effect
  of one axis.
- The worst-order budget gives slack to lucky orders: up to dead_unknown extra steps. The slack is the same in
  every arm.
- The context constants were measured on NEWSTRUCT prompts. The near-limit rule (3.4) guards against a level whose
  real prompts grow faster.
- The calibration window is checked on 16 families per point (48 units), so its rates have a binomial half-width
  of about ±0.14.

## 11. Implementation (before any model call)

- Code:
  - generator `scomp/envs/workshop_hard.py`;
  - runner `scomp/runners/newstruct_hard.py`, which reuses `scomp/runners/lab.py` and
    `scomp/runners/probe_newstruct.py` without changing them; its own calibration loop exists because lab's assumes
    fixed calibration units across points;
  - analysis `analysis/newstruct_hard.py`;
  - tests `tests/test_newstruct_hard.py` (offline, fake chat).
- `python -m scomp.runners.newstruct_hard verify` runs `verify_design` over all 15 units files (about 90 s).
- The config stays `draft` until the calibration has fixed `params.grid_point`. It is then frozen before any
  memory-arm data, with the review below.

## 12. Review

- One independent read-only review of this protocol, the code and the tests was done before any model call. Each
  finding was reproduced before it was fixed, and the diff of the fixes went to a second read-only review.
- Findings of the first review (2026-12-08) and their resolution:
  1. The analysis did not apply section 6's rule that the manipulation check at its ceiling makes the primaries
     `measurement_problem`. Reproduced: feasible `probe_first_cue` 0.93, the check's interval passed, and P3, P2
     and P1 were `support`. Fixed in `analysis/newstruct_hard.py` (also for cohort B's replication). Regression test
     `test_fix3_…`: it fails on the old code.
  2. Two analysis tests passed whatever the rule under test did. Rewritten so that the ceiling and the context rule
     each change a decision that would otherwise be `support`.
  3. The real-model refusal of a config grid point that differs from the calibrated point had no test; added
     (`test_fix4_…`).
  4. The calibration's two larger cells were seeded and could unbalance k (10:6) and shift the mean L*_safe from
     cohort A's. Fixed in `cell_counts` (section 3.2); the calibration mean L*_safe now equals cohort A's at every
     level.
  5. Section 3.3 claimed two checks that `verify_family` did not make: dead ends for every infeasible branch, and
     pairs sharing no name. Both properties held in all 15 files, and both are now checked.
  6. Section 8 said STOP acts after the current episode; it acts before the next unit (wording corrected).
- Second review (the fix diff and the Haiku path): the Haiku cap held only per directory. A restarted calibration,
  a second part-H directory or a lab-form batch could each book up to the full cap, and the lab form took an
  unchecked calibration path. Reproduced: the lab-form cap was 17.04 USD with a non-existent calibration directory.
  Fixed with `--spend-dir` on calibrate, freeze and episodes (the `lab` functions used by SCOMP-PROBE-NEWSTRUCT), a
  validated calibration directory, and a lab form restricted to part H. Regression test `test_fix5_…`: it fails on
  the old code. The same review confirmed the sizing table, the analysis changes and the generator changes.
- Found while implementing the Haiku path: the first word lists shared 79 words with the SCOMP-EXPERIENCE-TRANSFER
  units. That broke that experiment's design check, which scans every units file. The words were replaced.
  `verify_design` now checks word-level disjointness from every other experiment's units files.

## 13. Revision 3 (2026-12-09, D-049, before any memory-arm data)

**Why.** Claude Haiku's calibration admitted H5/s1 (generic_check 0.5625, probe_first_cue 0.6875), but its ledger booked
8.83 USD (0.0183 USD per episode), and the smallest part H (432 episodes, 9.58 USD predicted) did not fit the 8.21 USD
left under 17.04 USD (section 5.2). The owner then added 50 USD for Claude Haiku. The two audits of 2026-12-08
(`docs/audits/FINDINGS-AUDIT-2026-12-08.md`, `docs/audits/FABLE-ANALYSIS-2026-12-08.md`) found that part H's four arms
cannot estimate the two quantities that matter most for a strong model: stale-note harm (own note − `generic_check`)
and the gate against no instruction (gate − `none`).

**Changes.**

- `cost.usd_max` = 17.04 + 50 = **67.04 USD**, still one hard cap across every Haiku ledger of this experiment.
- **Part H runs all seven part-A arms** (`ARMS_H` = `ARMS_A`): `none`, `generic_check`, `generic_check_own_note`,
  `generic_check_foreign_example`, `probe_first_cue`, `probe_first_gate`, `probe_first_cue_foreign_example`.
  - The sizing rule of section 5.2 is unchanged, with seven arms per unit.
  - At the measured 0.0183 USD per episode × 1.10 and 58.21 USD left, it chooses 16 families per cell: all 96
    cohort-A families of H5, 288 units, 2,016 episodes, about 40.7 USD predicted (44.8 with the margin).
  - Part H at 16 families per cell is part A of H5 for this model. Cohort B is still not run.
- **The analysis** reads part H with the seven arms.
  - P1–P3, the manipulation check, the secondary contrasts and M1–M3/M3_base are estimated as for a part-A run.
  - Stale-note harm and gate − `none` are reported descriptively, as in the NEWSTRUCT runs.
- **The lab form's API check** accepts part H's cohort-A units with the seven arms.
- **Calibration link.** The calibration ran on the earlier runner and analysis files.
  - `CALIBRATION_CODE_REVISION` in the runner records their calibrated hashes. Haiku's freeze compares the
    calibration snapshot against those two hashes, and every other file as before.
  - The freeze records the revision in `freeze.json`.
  - No calibration code changed: only `ARMS_H`, part H's sizing and the lab form's arm check.
- **Haiku's model entry** stays as calibrated, because a changed entry is refused at freeze. Its `inclusion` text still
  says "the four part-B arms". The runner and this section rule.
- **Config.** Frozen on 2026-12-09 with Haiku's `grid_point` 5. Gemma 4 31B was not calibrated, so its `grid_point`
  stays null.

**Tests.**

- `test_part_h_runs_the_seven_arms_regression` fails on the four-arm runner.
- `test_calibration_snapshot_revision_only_for_haiku` checks that only Haiku's two files are compared against
  calibrated hashes, and that those hashes equal the calibration's `freeze.json`.
- The sizing, lab-form and cap tests were updated to the seven arms and the 67.04 USD cap. The scenario of review
  finding 1 keeps its 17.04 USD cap through a patched config.

**What it changes in the reading.**

- Part H was planned as a four-arm, exploratory single-model reading. It is now the full seven-arm cohort-A design for
  Claude Haiku at a calibrated difficulty: still exploratory and outside the NEWSTRUCT Holm family, without
  replication.
- The step budget is still state-dependent and printed in the prompt (a known limitation of section 10). The
  decision-vs-budget experiment addresses it.
