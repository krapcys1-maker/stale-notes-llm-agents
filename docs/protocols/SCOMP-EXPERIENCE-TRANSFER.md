# SCOMP-EXPERIENCE-TRANSFER — self-acquired procedural memory, used on new test instances

Status: **pre-registered draft, revision 2 (2026-12-06). Not run.** Written at the owner's request before any model
call; revision 2 applies the protocol audit (`audits/2026-12-06/PROTOCOL-AUDIT.md`: C2, C3, M2, M3, M7): test states
now differ from training in observability, training attempts are sampled, retrieval shows only a note for the same
goal, the verifier abstains on malformed classifications, and the coverage clause was removed. Revision 1 is in Git
history. Config: `configs/SCOMP-EXPERIENCE-TRANSFER.yaml`. Shared rules: `docs/protocols/ANALYSIS-STANDARD.md`.
Hypotheses: H15 (P1), H16 (P2), H17 (P3); secondary evidence for H3 and H10. Depends on SCOMP-SYNTAX-CONTROL
(system prompt) and uses the SCOMP-PROBE-NEWSTRUCT generator and texts.

## 1. Why this experiment

In every SCOMP run so far the memory was written by the experimenter: the note was the generator's verified
solution of an earlier state (an oracle). Whether SCOMP helps an agent that has to **earn its own memory** — with
imperfect, self-generated procedures and no note at all for tasks it failed — was never tested:

1. **Acquisition:** the agent attempts training tasks without memory; a deterministic writer stores the agent's own
   successful procedure; nothing is supplied by an oracle; the only signal is the environment's success.
2. **Use:** the memory bank is frozen; the agent then faces new test instances of the same goals (different
   observability and stock, never attempted in training) and receives memory through goal-based retrieval.

What is tested is transfer **across instances of trained goals**. Transfer to new goals would need a mechanism that
adapts a note to different items and recipes; SCOMP has none, and this experiment does not add one.

## 2. Hypotheses (registered before any model call)

On new, partially observed test instances of goals the agent trained on, with memory written only from the agent's
own successful training episodes and retrieved by goal:

- **H15 (P1)** — the SCOMP package (generic check instruction + the verifier's directive + the retrieved own
  procedure) solves more units than the generic check instruction alone (no memory).
- **H16 (P2)** — it solves more units than the same retrieved procedure shown with the generic instruction but
  without the verifier's directive (unfiltered memory).
- **H17 (P3)** — it solves more units than the verifier's directive alone with the generic instruction (identical
  text, no procedure): the value of the self-acquired memory content, all else equal.

Predictions one-sided; tests two-sided.

## 3. Environment, tasks and units

### 3.1 Generator

`scomp/envs/workshop_probe.py` of SCOMP-PROBE-NEWSTRUCT (k ∈ {2, 3} branches, depth d ∈ {3, 4, 5}, stock-1 core,
branch item r_j entering after the core), with one extra state per family and its own word-list parts (disjoint from
every other experiment's lists and from all prior names).

### 3.2 States of a family

- **Training state** (phase 1): fully visible stock; only branch n is feasible (r_n = 1; every other branch item
  has stock 0). A successful agent must therefore use branch n, so its procedure, if any, is a branch-n procedure,
  and the test states below can be fixed before the run whatever the agent does.
- **Test states** (phase 2), never attempted in training, all **partially observed** (r_n and 1–2 distractors
  `unknown`), the three states of SCOMP-PROBE-NEWSTRUCT: note feasible (r_n = 1), note infeasible with the
  alternative's raw item visible, note infeasible with it `unknown`.
- **Pinned stock:** every raw item other than r_n, the alternative branch items and the distractors has the same
  stock in training and test, so the agent's own procedure fails in a test state only through r_n. `verify_design`
  checks this, and that every test state differs from the training state in at least the visibility of r_n.

### 3.3 Units

- **Cohort A:** 96 trained families (16 per (k, d) cell) × 3 test states = **288 test units** (96 note-feasible, 192
  note-infeasible).
- **Cohort B (replication):** the same structure with new families (generator seed + 1, cohort-B word list), a new
  training phase and a new bank, fresh calls; arms of the primary contrasts only.
- **Stability:** 24 cohort-A families (4 per cell, seeded) × 3 = 72 units, primary arms only, re-run with fresh
  calls against the same frozen bank.
- **Calibration:** 16 families from the calibration word list: their test states (48 units) for budget and model
  inclusion, and their training states for a coverage pilot (phase 1 only; no arm that shows a procedure).
- All files (calibration, training A/B, test A/B, stability) are generated, hashed and frozen together before any
  model call.

## 4. Phase 1 — acquisition (per model, per cohort)

- Each trained family's training state is attempted with arm `generic_check` (no memory) at the calibrated budget:
  up to **3 attempts**, stopping at the first success. Attempt 1 uses the test decoding (local: temperature 0,
  seeded); attempts 2 and 3 use temperature 0.7 with seeds derived from (family, attempt) (local), so they are real
  new samples. Haiku is sampled on every attempt.
- **Memory writer (deterministic, `scomp/memory/writer.py`, pure):** from the successful episode it keeps the
  actions the environment accepted, removes those whose products or raw items are not on the dependency path to the
  target (backward closure over the agent's own accepted actions), keeps their order, and stores
  `{goal: "craft <target>", actions, provenance: (model, cohort, family, attempt, episode id)}`. A family the agent
  never solved gets no note. No action is added, corrected or taken from the generator.
- The bank is hashed and written to the run directory before phase 2 of that model and cohort starts. Phase 2 never
  writes to memory.
- Reported: coverage (share of trained families with a note, per attempt), note length versus the optimal length,
  and the share of notes equal to an optimal solution.

## 5. Phase 2 — test arms

Shared text as in SCOMP-PROBE-NEWSTRUCT section 4.1 (shared system prompt of the standard, observation, then the
arm's blocks in the order generic instruction → directive → procedure).

**Retrieval (pre-registered deviation from the frozen rule):** the frozen `MemoryBank.retrieve` returns the best
goal-token match even for a different goal; with a self-written bank this would show uncovered families another
goal's note, and the frozen classifier would then produce an incoherent directive (an absent item "has stock 0").
Here a note is shown only if its goal equals the current goal exactly (Jaccard = 1 in the frozen retrieval); for a
family without its own note, **no note is retrieved** and every memory arm shows no procedure and no directive (it
equals `generic_check` for that unit).

**Verifier:** the frozen `classify_note_compatibility` on the retrieved note; the directive is the frozen
`cue_only_text` for its status. In these test states the expected classification is `unknown` with the single probe
`get <q> r_n` and `branch_item` = r_n. Any other result (another status, other probes, `branch_item` ≠ r_n, or a
`None` item) is an **abstention**: no directive in any arm for that unit, and the rate is reported. An abstention
rate > 10% of covered units makes P2 and P3 `measurement_problem` for that model.

| Arm | Generic check | Directive (from the retrieved note) | Procedure block | Role |
|---|---|---|---|---|
| `generic_check` | yes | – | – | **control P1** |
| `own_memory_unfiltered` | yes | – | retrieved own procedure | **control P2** |
| `cue_only` | yes | yes | – | **control P3** |
| `own_memory_scomp` | yes | yes | retrieved own procedure | **treatment** |
| `scomp_gold_reference` | yes | yes (from the gold note) | the generator's optimal training-state solution | reference only |

`own_memory_scomp` and `cue_only` differ only in the procedure block (identical directive text, character for
character); `own_memory_scomp` and `own_memory_unfiltered` differ only in the directive. The procedure block uses
the frozen `format_procedure` header in every arm that shows one. (A `none` arm is not run here; SCOMP-PROBE-NEWSTRUCT
measures it.)

`scomp_gold_reference` is **not** agent memory and enters no primary or hypothesis. Its directive is computed from
the gold note, which is shown for every family, covered or not. It shows how much is lost by self-acquisition
(secondary contrast `scomp_gold_reference` − `own_memory_scomp`); dropping it would change nothing else.

## 6. Models, decoding, budget

- GPU lane, primary: `gemma4:12b`, `qwen3.5:9b`; API lane, conditional primary: `claude-haiku-5-5` (D-012), in
  parallel; fallback `qwen2.5:14b` under the standard's rule. Each model writes and uses its own bank.
- Decoding in phase 2 as in SCOMP-PROBE-NEWSTRUCT section 5 (Haiku: standard section 7).
- Budget = L*_safe + s, s ∈ {0, …, 5}, calibrated per model on the 48 calibration test units with arm
  `generic_check` only, as in SCOMP-PROBE-NEWSTRUCT 3.4 (value closest to 2 with `generic_check` in 35–70%); none →
  the model is not primary. The same budget rule is used in training.

## 7. Analysis (frozen before the run: `analysis/experience_transfer.py`)

### 7.1 Primary (intention to treat over the 288 cohort-A test units)

| Id | Hypothesis | Treatment | Control |
|---|---|---|---|
| P1 | H15 | `own_memory_scomp` | `generic_check` |
| P2 | H16 | `own_memory_scomp` | `own_memory_unfiltered` |
| P3 | H17 | `own_memory_scomp` | `cue_only` |

Cluster = family (3 units). Estimate, randomisation p, union CI, Holm over 3 contrasts × primary models (6 or 9),
decisions, verdicts and replication: standard sections 1–5. Every test unit counts, whether or not the agent earned
a note for its family (for uncovered families all arms but the reference are identical, so their difference is
zero): the result is the value of the whole memory system, including its coverage. Unlike SCOMP-PROBE-NEWSTRUCT, the
note-feasible units belong to the primary here, because the note in them is the agent's own procedure, and using a
correct own procedure is the benefit memory is meant to bring.

### 7.2 Pre-registered secondary analyses (descriptive)

- **Per protocol:** the three primaries on covered families only (the subset is fixed by phase 1, before any test
  arm runs, and is the same for every arm, so the paired contrast stays valid; it is selected on the model's
  ability, so it is not compared with uncovered families).
- Every primary by note feasibility, by k and by d; coverage, note quality (length ratio, optimal or not) and their
  relation to the per-family differences.
- `scomp_gold_reference` − `own_memory_scomp` (cost of self-acquisition).
- Harm checks in note-infeasible units, as in SCOMP-PROBE-NEWSTRUCT 7.3.
- Unit-level exact McNemar per primary; abstention rate; stability flip rates; cohort B replication.

### 7.3 Validity checks

Standard section 8, plus: the writer is deterministic (re-running it on the stored phase-1 trajectories reproduces
the bank hash); every covered family retrieves its own note; phase 2 of a model starts only after its bank is
hashed; abstention rate ≤ 10% of covered units (for P2 and P3).

### 7.4 Reading (symbols as defined in the standard, section 4.4)

| P1 | P2 | P3 | Reading |
|---|---|---|---|
| support | support | support | self-acquired memory with SCOMP beats no memory, raw memory and the directive alone |
| support | not support | support | the memory content helps; the directive adds nothing beyond showing it |
| support | support | not support | the gain comes from the directive, not from the remembered procedure |
| not support | any | any | no evidence that a self-acquired SCOMP memory helps on new instances |

Coverage is reported next to every result and changes no verdict. The verdicts concern the memory system as a whole
at the coverage this model achieved; the per-protocol analysis is descriptive.

## 8. Power (`PLANNING.md`, section 3, "EXPERIENCE-TRANSFER" rows)

96 family clusters × 3 units, Holm over 9, first step. The ITT effect is the effect among covered families times
coverage: with 70% coverage, +20 pp among covered families is +14 pp ITT. The coverage pilot on the 16 calibration
families gives the expected dilution before the freeze; the design (96 families) is not changed by it. For a true
ITT effect of +15 pp with 25% discordant units and ρ = 0 / 0.3 / 0.6: per-model P(support) 0.97 / 0.93 / 0.84, final
`supported` with two models after replication 0.93 / 0.86 / 0.66 (35% discordance: 0.93 / 0.81 / 0.64 per model).
Under no effect, P(support) ≤ 0.004 and P(reject) 0.51–0.92 per model.

## 9. Before the first model call

1. Extend the generator with the training state, pinned stock and its word-list parts; `verify_design` as in
   SCOMP-PROBE-NEWSTRUCT, plus: in the training state only branch n is feasible and solvable within the budget;
   pinned stock and visibility difference as in 3.2.
2. Write `scomp/memory/writer.py` (pure; tests on synthetic trajectories, including failed actions and probes off the
   path) and the bank file format.
3. Write the runner (phase 1 and phase 2 as separate `run` stages of one run directory; `STOP` and resume per stage)
   and `analysis/experience_transfer.py` on the shared `analysis/clustered.py`; test on synthetic outcomes.
4. Wait for the SCOMP-SYNTAX-CONTROL decision; calibrate (budget, inclusion, coverage pilot) and apply the
   standard's re-planning gate; freeze the config; then phase 1, bank hash, phase 2 per model and cohort; stability
   last.

## 10. Compute and cost

Per model: cohort A phase 1 ≤ 288 episodes (96 × ≤ 3 attempts), phase 2 288 × 5 = 1,440; cohort B phase 1 ≤ 288,
phase 2 288 × 4 = 1,152; stability 72 × 4 = 288; total ≤ 3,456 (+ calibration ≤ 48 × 4 budgets + 48 pilot
attempts ≈ 240). At measured throughput ÷ 2: Gemma 4 ≈ 19 h, Qwen3.5 ≈ 41 h; GPU lane ≈ 60 h. Haiku ≈ 3,700 ×
0.0022 × 2 ≈ 16 USD; cap **20 USD**.

## 11. Limitations

- Transfer across instances of trained goals only (see section 1).
- The training state has exactly one feasible branch, so the acquired notes are all branch-n notes; an agent that
  chooses among several feasible branches would produce a more varied bank.
- Training and test share the simulator, the system prompt and the budget rule.
- Exact-goal retrieval is a deviation from the frozen top-1 retrieval, fixed before any data (section 5).

## 12. Implementation (protocol steps 9.1-9.3, before any model call)

Written on 2026-12-07, before any model call of this experiment; nothing here changes the design above. Every
choice below is an implementation decision taken before any data. The config stays `draft` until step 9.4
(calibration, `budget_s` written per model, config frozen).

### 12.1 Code and files

- **Generator** `scomp/envs/workshop_transfer.py` (environment version `1+training-state`): `TransferFamily`
  subclasses the NEWSTRUCT `ProbeFamily` (`scomp/envs/workshop_probe.py`, imported, never edited) without new
  fields; the three test states are the NEWSTRUCT states unchanged; the extra state `training` uses the frozen
  "complete" manifest header of the two-hop template, r_n = 1, r_a = 0 and (k = 3) r_x = 0; every other raw item has
  the same stock in training and in every test state, so the training stock equals the note-feasible test stock and
  the two differ only in the visibility of r_n. Families run in the frozen simulator `scomp/envs/workshop_2hop.py`.
- **Writer and retrieval** `scomp/memory/writer.py` (pure, standard library; writer version
  `own-procedure-writer-v1`).
- **Runner** `scomp/runners/experience_transfer.py` (`verify`, `units [--check]`, `calibrate`, `freeze`,
  `run [--parts] [--stage all|phase1|phase2]`, `episodes`, `bank`), on the shared layer `scomp/runners/lab.py`
  (executor, run plan, `STOP`, circuit breaker, digest re-check, calibration and freeze helpers), all imported
  unchanged; the classifier and directive texts of `scomp/memory/gate.py` are used unchanged.
- **Analysis** `analysis/experience_transfer.py` on `analysis/lab_analysis.py` and `analysis/clustered.py`
  (unchanged); tests `tests/test_experience_transfer.py` (offline, fake models, synthetic outcomes).
- **Units files** (`configs/units/`, written by `units`, checked by `units --check` and `verify`):
  calibration 64 units (48 test + 16 training) `4ab20645b7d9055c25d5e863471fe663c2ca2a42b0a9856d9e1e9bcd66cf5002`;
  A training 96 `7d449839906149ac1f7d16937fd4a8ce18f24fe70be0425db3b9ba6770255b02`;
  A test 288 `ad3fd70fb91a8bfa60ed8c0fddfa1519487248f5cf76a377b511835247a00168`;
  B training 96 `d3e492e6c6c25edb2cd6c377bb5d5b14182679ad3a34651e83b17d5aa98b5e62`;
  B test 288 `3f7d3c9e59c515b8f90b8732cc5017f20642039c728a09b7a1efe5d409aa0940`;
  stability 72 `948c7643764b0b51466f59d5776b42c18da0341a59151713d90ba91dab20c4e2`.
  File hashes of all code are the config's `runner.pins`; the NEWSTRUCT files are pinned at the hashes of the
  SCOMP-PROBE-NEWSTRUCT config (unchanged).

### 12.2 Generator (sections 3.1-3.2)

- Own word lists: three parts (calibration, cohort A, cohort B) × six role pools, pairwise disjoint and disjoint
  from the NEWSTRUCT lists, vocab-2hop-v1, vocab-note-v1 and the reserved words (which add `training`, `test`, `note`,
  `memory`, `bank`, `attempt`); family ids `tk` (calibration), `ta` (A), `tb` (B); cohort B uses A's seed + 1; the
  catalog shuffle uses this experiment's label, so a family's catalog order is identical in its four states and
  unrelated to any NEWSTRUCT family.
- `verify_design` runs the NEWSTRUCT family checks on every test unit and adds: in the training state only branch n
  is feasible and the safe policy solves it in 2d + 2 steps; pinned stock; every test state hides r_n; the gold note
  gives the expected classifier output (`unknown`, single probe `get 1 r_n`, branch item r_n) in every test state.

### 12.3 Phase 1, writer and bank (sections 4-5)

- Attempts run in **rounds**: all attempt-1 episodes of the cohort, then attempt 2 of the families that failed,
  then attempt 3 (layers `phase1-a1..a3`, each a resumable plan). Attempt 1: temperature 0, seed per call from
  (family, `training`, step); attempts 2-3: temperature 0.7, seed per call from (family, attempt, step). An attempt
  that ends in an infrastructure error (after the shared layer's one retry) counts as not solved and the next
  attempt follows; the note comes from the first solved, error-free attempt. Phase 1 uses arm `generic_check` and
  the same budget rule L*_safe + s as phase 2.
- The **writer** keeps the accepted actions (`valid` turns, normalised) that lie on the dependency path to the
  target: a quantity-aware backward closure from one unit of the target, so off-path draws and crafts and surplus
  draws are removed; nothing is added or corrected.
- **Bank file** `bank-A.json` / `bank-B.json` in the run directory: entries sorted by family id (`note_id`
  `own:<family>`, goal, actions, provenance: model, cohort, family, attempt, episode key), `bank_sha256` = sha256 of
  the canonical JSON of the entries, `hashed_utc`, coverage by attempt and note-length statistics. It is written
  before any phase-2 episode of the cohort; every phase-2 record carries `bank_sha256`. On every resume the bank is
  rebuilt from `main.jsonl` and must equal the stored file (otherwise exit 2, `bank_mismatch` in `errors.jsonl`).
  The stability layer uses bank A. The lab's episode form builds the bank with the `bank` command and passes it to
  phase-2 batches with `--bank`; a bank written for another model is refused (each model uses its own bank).
- **Retrieval**: the frozen `MemoryBank.retrieve`, accepted only when the retrieved goal is the query goal
  (identical token set and text). Verifier: the frozen classifier on the retrieved note and the observed stock; any
  output other than `unknown` / single probe `get 1 r_n` / branch item r_n is an abstention (flag `abstained`; no
  directive in any arm of that unit). Reading of section 5 for the reference arm: abstention concerns the
  classification of the own note, so it removes the directive from the arms that use the own note;
  `scomp_gold_reference` keeps the directive computed from the gold note (shown for every family, covered or not,
  section 5; the verifier never abstains on the gold note, `verify_design`). This affects only the secondary
  contrast `scomp_gold_reference` − `own_memory_scomp`.

### 12.4 Phase 2 and execution

- **Prompt-identical arms share one executed episode** within a unit and layer: uncovered families (every memory
  arm equals `generic_check`), abstentions (`cue_only` = `generic_check`, `own_memory_scomp` =
  `own_memory_unfiltered`) and `scomp_gold_reference` = `own_memory_scomp` when the own note is the gold note. The
  first arm in the unit's seeded order runs; the others are recorded as copies with `shared_from` (identity of the
  prompt is checked by its sha256 together with layer, unit, budget, temperature and seed rule). Justification:
  section 7.1 (the difference of such arms is zero by design; decoding at temperature 0 with identical seeds would
  repeat the episode). Copies never cross units or layers; an errored episode is never a source. Records stay one
  per (unit, arm), so the analysis and the standard's completeness rule are unchanged; `result.json` reports
  executed and shared episodes.
- Parts: one run directory per model holds A; A,B; or A,B,stability; B and the stability layer start only after
  this model's part A (phase 2 included) is complete in that directory (standard section 5). Run as one `run`, or
  staged: `--stage phase1` (A's phase 1 and bank), `--stage phase2` (A's phase 2; then pauses because B has no bank),
  `--stage phase1` (B's phase 1 and bank), `--stage phase2` (B's phase 2 and the stability layer). A part named
  with `--parts` whose bank is missing is refused.
- `fake:<policy>` model tags (`oracle`, `note`, `flaky`, the NEWSTRUCT policies, and `learner`, which solves a
  training state with probability 0.55 per attempt after an off-path draw) run offline for tests and dry runs only.

### 12.5 Calibration and coverage pilot (sections 3.3, 6)

- s is searched from 2 with `generic_check` only on the 48 calibration test units (layer `calibration-s<s>`): below
  35% -> larger s, above 70% -> smaller s; stop at success, at a bound, on a change of direction or after four
  values; the chosen s is the evaluated value closest to 2 (ties: smaller) inside 35-70%; none -> not admitted.
  Infrastructure-error handling, the re-planning gate and the resume rule are those of SCOMP-PROBE-NEWSTRUCT section
  12 (shared `lab.calibrate`).
- If admitted, the **coverage pilot** runs phase 1 (up to three attempts) on the 16 calibration training units at
  the chosen s in `<cal-dir>/coverage-pilot/` (a `STOP` file in either directory stops it) and writes its coverage,
  coverage by attempt, note quality and throughput into `calibration.json` (`coverage_pilot`). It changes no design
  (section 8); `freeze` refuses an admitted real model whose calibration has no pilot.
- `planned_episodes_per_hour` (re-planning gate) is the NEWSTRUCT RTX 3060 planning value per model (Gemma 4 200,
  Qwen3.5 90).

### 12.6 Analysis additions (section 7.3)

Phase 1 is a validity condition of its own: phase-1 infrastructure errors above 2% of the cohort's phase-1 episodes,
an attempt after a success, or a missing attempt -> `measurement_problem`. The bank checks of section 7.3 (writer
re-run reproduces entries and hash; own-note retrieval for every covered family and none for the others; bank hash
in every phase-2 record and hashed before the first phase-2 episode) are implemented as listed in the analysis
module's docstring, for cohort-A and cohort-B records and for the stability layer (bank A).

### 12.7 Hand-off: state and next commands

Ready: generator, units files, writer, runner, analysis and tests (offline, no model call made); config filled
(pins, units hashes, model tags and digests, syntax decision D-016) and runnable up to calibration; status `draft`.
Claude Haiku stays conditional: nothing prepared here calls it, and it needs the owner's approval of model and
budget. Not prepared (not part of revision 2): the "teacher" arm discussed in the paper-grounding notes.

Calibration, one directory per model (repository root; for the rented RTX 5090 `OLLAMA_HOST` points at the SSH
tunnel, D-039; for the local RTX 3060 it is unset):

```
python -m scomp.runners.experience_transfer verify
python -m scomp.runners.experience_transfer calibrate --root results/raw/scomp-experience-transfer-cal-gemma4-12b-<yyyymmdd>-v1 --model gemma4:12b-it-q4_K_M
python -m scomp.runners.experience_transfer calibrate --root results/raw/scomp-experience-transfer-cal-qwen35-9b-<yyyymmdd>-v1 --model qwen3.5:9b-q4_K_M
```

Then (section 9.4): write each admitted model's `budget_s` into the config, set `status: frozen` with the frozen
commit, and per model `freeze --root <run-dir> --model <tag> --parts A,B,stability --calibration <cal-dir>`, followed
by `run --root <run-dir>` (resumable; `STOP` file to pause). The runner makes one call at a time per process on the
local lane and does not assume exclusive use of the GPU: two models may run in parallel processes against the same
Ollama server (each with its own run directory), at lower per-model throughput.

Expected volume per model: at most 3,456 records (phase 1 ≤ 2 × 288, phase 2 2,592, stability 288); executed
episodes about 2,500-2,900 at 60-90% coverage because of the sharing in 12.4; calibration ≤ 4 × 48 plus a pilot ≤ 48.
GPU time from the NEWSTRUCT throughput (RTX 3060: Gemma 4 ≈ 310, Qwen3.5 ≈ 100 episodes per hour; RTX 5090 3-5×
faster, D-039): RTX 3060 ≈ 10 h (Gemma 4) and ≈ 30 h (Qwen3.5); RTX 5090 ≈ 2-3 h and ≈ 6-10 h, with calibration
≈ 9-14 h of rented time in all, about 6-9.5 USD at the D-039 rate, inside the 13 USD reserved for this experiment.

Decisions to record in the registry (all taken before any data, this section): the training-state generator and
word lists (12.1-12.2); phase-1 rounds, error handling and seeds (12.3); the quantity-aware writer and the bank file
and hash (12.3); sharing of prompt-identical arms (12.4); calibration search and the coverage pilot with the freeze
refusal (12.5); the phase-1 validity condition (12.6); the planned throughput values (12.5); the config's model tags
(`gemma4:12b-it-q4_K_M`, `qwen3.5:9b-q4_K_M`, fallback `qwen2.5:14b-instruct`) with their digests.
