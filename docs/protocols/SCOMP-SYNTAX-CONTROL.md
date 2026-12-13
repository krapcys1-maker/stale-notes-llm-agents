# SCOMP-SYNTAX-CONTROL — how much of the Qwen2.5 effect is command syntax? (audit experiment 3)

Status: **pre-registered, revision 3 (2026-12-06), implementation fixed in section 12. Not run.** Revision 3 applies the protocol audit
(`audits/2026-12-06/PROTOCOL-AUDIT.md`: M5, M6): the standard's CI rule, a symmetric decision statistic, the
prompt decision judged per later primary model, and a run order that delivers that decision first. Revision 2,
made before any model call, added
an independent replication on new families (Part C), a stability re-draw, and the rule by which the later
experiments use this experiment's result (section 4.3); it applies `docs/protocols/ANALYSIS-STANDARD.md` where that
standard fits a single-model interaction design. Revision 1 is in Git history (commit `bbd2df0`).
Config: `configs/SCOMP-SYNTAX-CONTROL.yaml`. Hypothesis: H11 (primary); secondary evidence for H4 and H5. Also a
fresh replication of SCOMP-15C under the frozen prompt. Runs first: SCOMP-PROBE-NEWSTRUCT, SCOMP-NOTE-CONTROL and
SCOMP-EXPERIENCE-TRANSFER depend on section 4.3.

## 1. Why this experiment

In SCOMP-15C (Qwen2.5 14B) the no-memory arm solved 2/72 and the cue-only arm 3/72; 57 and 53 of their episodes
ended at the step limit with the goal still reachable after command-syntax errors. 373 of the 378 syntax turns in
those two arms are multi-item `get` commands (`get 2 a, 1 b`), which the simulator rejects. The gate arm shows a
note made of one-item `get` steps, i.e. a format example. 76% of the gate's 42 wins over cue-only are control
episodes that failed this way. The same pattern explains SCOMP-14B (drop arm: 30/36 syntax failures) and the
SCOMP-13 floor. No run gave every arm the same syntax information.

## 2. Hypothesis (registered before any model call)

- **H11** — The Qwen2.5 floor and most of the gate's advantage over cue-only in SCOMP-15C are due to command syntax:
  when every arm receives the same one-item-per-`get` rule with an example, the gate − cue-only difference shrinks to
  at most half of its size under the frozen prompt.

## 3. Units and environment

- **Part A (primary):** the 36 frozen SCOMP-15 families × 2 states = 72 units, the frozen SCOMP-15 environment and
  arm texts (`code/gemini-scomp15-integrated-ablation-20261205/pliki/scripts/scomp15_integrated/`), extracted
  unchanged into `scomp/envs/` and `scomp/memory/` with an equivalence test (replaying recorded SCOMP-15 actions
  gives identical observations; the extracted gate gives identical texts on all 72 states).
- **Part B (secondary):** the 36 frozen SCOMP-14 state-1 units and arms (`filter_drop`, `filter_warn_and_adapt`,
  `retrieval_unfiltered`) from `code/gemini-scomp14-warn-vs-drop-20261205/`, extracted the same way.
- **Part C (replication with new families and new calls):** 36 new families from the frozen `_make_2hop` template
  with a fresh word list (the SCOMP-NOTE-CONTROL generator, its cohort-C part, disjoint from every other list), × the
  same 2 states and observability pattern as SCOMP-15 = 72 units; same arms and gate as Part A. Generated and hashed
  with the other units before any model call; run after Part A.
- **Stability re-draw:** 9 Part A families (seeded), both states = 18 units, arms `cue_only_no_memory` and
  `integrated_3way_gate`, both prompts, re-run with fresh calls after an Ollama restart with a cold cache (standard,
  section 5).
- Budget: the frozen `MAX_STEPS = 10` (this experiment re-tests frozen designs; no recalibration).

## 4. Design

### 4.1 Factors

Arm (frozen) × prompt variant, fully crossed, every unit:

- Part A arms: `none`, `retrieval_unfiltered`, `cue_only_no_memory`, `integrated_3way_gate` (frozen texts).
- Part B arms: `filter_drop`, `filter_warn_and_adapt`, `retrieval_unfiltered` (frozen texts).
- Prompt: `frozen` (the frozen `SYSTEM_PROMPT`, byte-identical) or `syntax_rule` (the frozen prompt + the block in
  4.2, inserted right after the frozen "Independent syntax example" sentence).

The `frozen` level is a fresh replication; the analysis compares within this experiment only, never with the
historical runs (models, Ollama and caches may have changed). The historical SCOMP-15C numbers are reported next to
the fresh ones as a drift check.

### 4.2 Syntax block (verbatim, frozen now)

> One raw item per get: to draw two different raw items, use two separate commands, for example 'get 2 toy chips'
> and then 'get 1 toy glue'. Never list several items in one get: 'get 2 toy chips, 1 toy glue' is rejected.

`toy chips` comes from the frozen prompt; `verify_design` checks that `toy glue` and `toy chips` occur in no family.

### 4.3 Use by later experiments (decided by syntax turns only, never by memory-arm outcomes)

The later experiments use the 4.2 block in their shared prompt (standard, section 7) if, under `syntax_rule`, syntax
turns are ≤ 5% of turns in every Part A arm for each of their GPU primary models (`gemma4:12b`, `qwen3.5:9b`). If
not, the block is revised (a new, documented version, never fitted to solve rates) and re-checked on the calibration
units of the next experiment, with its arms that show no procedure only, before that experiment is frozen. Qwen2.5
does not gate this decision: if its syntax turns stay above 5%, it fails the syntax check of the later experiments'
fallback rule. Models that did not run here (Claude Haiku) are checked the same way in each experiment's
calibration. This decision is taken as soon as Part A of the three models is complete (section 9).

## 5. Models

- Primary: `qwen2.5:14b` (local; the model with the syntax floor). Digest pinned at freeze.
- Secondary (Part A only, descriptive): `gemma4:12b`, `qwen3.5:9b` — checks that the block does not change models
  without a syntax problem, and supplies the 4.3 check for the models of the later experiments.
- Not run: Claude Haiku. The question is the Qwen2.5 syntax floor; Haiku's syntax is checked in the later
  experiments' calibration (4.3). All models here run on the GPU lane, one at a time.
- Decoding as in SCOMP-15 (temperature 0, `num_ctx` 8192, `num_predict` 1024, JSON schema, seed from (unit, step)).

## 6. Outcomes

Solved (primary); syntax turns, failure mode, format turns, dead ends.

## 7. Analysis (frozen before the run: `analysis/syntax_control.py`)

### 7.1 Manipulation check (must pass, else `measurement_problem` for H11)

On Qwen2.5 Part A, syntax turns in arms `none` + `cue_only_no_memory` fall by ≥ 70% from `frozen` to `syntax_rule`.

### 7.2 Primary estimand (Qwen2.5, Part A, n = 72 units)

E_f = gate − cue-only under `frozen`; E_s = gate − cue-only under `syntax_rule`; interaction
D = E_s − E_f, estimated as the mean over units of (g_s − c_s) − (g_f − c_f).
Ratio R = E_s / E_f (defined when E_f ≥ +20 pp; otherwise the replication failed and H11 is `inconclusive`).

Decision statistic G = E_s − 0.5 × E_f, estimated as the mean over units of (g_s − c_s) − 0.5 × (g_f − c_f):
G < 0 means the syntax rule removes more than half of the frozen effect (R < 0.5).

- 95% CIs of G and D and p for D = 0: as in the standard, section 2 (union of the 36-family cluster bootstrap with
  20,000 draws and the t interval; sign-flip randomisation test with 200,000 draws, all seeded).
- E_s, E_f: exact McNemar and exact conditional CIs (descriptive).

### 7.3 Decision rule for H11

| Outcome | Rule |
|---|---|
| measurement_problem | manipulation check failed, or a validity check of the standard (section 8, syntax criterion excluded) failed |
| inconclusive (replication failed) | E_f < +20 pp |
| supported | CI upper bound of G < 0 (and the CI of D lies below 0) |
| rejected | CI lower bound of G > 0 |
| inconclusive | otherwise |

### 7.3a Replication (Part C) and stability

- **Replication:** the same statistics on Part C (72 new units, 36 family clusters). A `supported` verdict replicates
  if, on Part C, E_f ≥ +20 pp and the CI upper bound of G < 0; a `rejected` verdict replicates if E_f ≥ +20 pp and
  the CI lower bound of G > 0. A verdict that does not replicate becomes `inconclusive` and both parts are reported;
  the pooled A+C estimate is descriptive only.
- **Stability:** flip rate per arm and prompt on the 18 re-drawn units; a flip rate > 10% is reported as a
  reliability limitation (standard, section 5).

### 7.4 Secondary (descriptive)

- Under `syntax_rule`: gate − none, gate − unfiltered, cue − none, unfiltered − none (Qwen2.5), by state and
  observability (re-analysis strata). These replace the syntax-confounded SCOMP-13/15C readings for H3 and H5.
- Part B under `syntax_rule`: warn − drop and warn − unfiltered (H4), and their interaction with the prompt.
- Secondary models: every Part A contrast under both prompts; the prompt effect on each arm.

## 8. Power

Simulated in `PLANNING.md`, section 4 (36 family clusters × 2 units, E_f at the SCOMP-15C value 42 / 72, E_s with
45% discordance): the 95% CI half-width of D is about 19–20 pp. P(supported) is 0.93 if the syntax rule removes the
whole effect (E_s = 0), 0.61 if E_s = +10 pp, and only 0.07 if E_s = +25 pp (G = −4 pp, close to the boundary);
P(rejected) is 0.67 if E_s = +45 pp. Each part has these probabilities; requiring Part C to replicate lowers them
(roughly squared). The experiment can therefore establish "most of the effect is syntax" only if the residual effect
is small; an intermediate residual will end `inconclusive`, which is reported as such. E_s itself is a descriptive
estimate, not a test.

## 9. Before the first model call

Extract and test environment and gate (equivalence on recorded actions and all states); generate and hash the
Part C and stability units; write the runner and the analysis and test them on synthetic data; pin model digests;
freeze the config. Order: Part A for Qwen2.5, Gemma 4 and Qwen3.5 (≈ 7 h), then the 4.3 decision (which unblocks
the later experiments and the Haiku lane), then Part B, Part C and the stability layer for Qwen2.5 (≈ 4 h, or in GPU
gaps).

## 10. Cost and scale

Part A: 72 units × 4 arms × 2 prompts = 576 episodes; Part B: 36 × 3 × 2 = 216; Part C: 576; stability:
18 × 2 × 2 = 72. Qwen2.5 total 1,440 episodes (≈ 5.9 h at the measured 246 episodes per hour); secondary models
576 each (Gemma 4 ≈ 1.4 h, Qwen3.5 ≈ 3.3 h). GPU lane ≈ 11 h. All local, 0 USD.

## 11. Limitations

One template; the block also adds length to the prompt (equal in all arms of a level); temperature-0 single draws.

## 12. Implementation (fixed at the config freeze, before any model call)

Written after the owner approved the run order (D-013); nothing here changes the design above.

- **Code.** Memory mechanism `scomp/memory/gate.py` (classifier, cue and gate texts, top-1 bank, extracted
  unchanged); simulator and both frozen family lists `scomp/envs/workshop_2hop.py`; word-list generator
  `scomp/envs/vocab_2hop.py`; runner `scomp/runners/syntax_control.py` with `scomp/runners/common.py`; analysis
  `analysis/syntax_control.py` with the shared `analysis/clustered.py`. `tests/test_extraction.py` shows that the
  extracted code reproduces the frozen SCOMP-14/15 code: identical families, observations, classifications and arm
  texts on every state; the frozen `run_episode` and the new one send byte-identical request payloads and record
  identical turns for every unit and arm under the frozen prompt; every recorded action of the five SCOMP-14/15
  runs replays to the recorded observation.
- **Models (exact Ollama tags and digests, the builds used in SCOMP-14/15):** `qwen2.5:14b-instruct`
  (`7cdf5a01…`), `gemma4:12b-it-q4_K_M` (`6114515d…`), `qwen3.5:9b-q4_K_M` (`56671c2a…`); Ollama 0.40.19.
- **Seeds:** the frozen rules with the prefix `scomp-syntax-control`: Parts A, C and stability
  `<prefix>:<family>:<state>:step:<k>`, Part B `<prefix>:<family>:s1:step:<k>`; identical across arms and prompts.
- **Syntax turn:** a turn whose action is a `get` containing a comma (multi-item get) or a `format_syntax_error`
  (the audit's definition; it reproduces the 378 turns of section 1). **Format turn:** a JSON format error or a
  truncated answer.
- **Part C vocabulary:** `vocab-2hop-v1`, part `syntax_c`, generated first (later parts for SCOMP-NOTE-CONTROL
  cannot change it). Every name is unique, and none equals any string literal of the frozen SCOMP code (2,224
  names in 176 files) or the prompt's examples. 24 visible then 12 partial families, as in SCOMP-15.
- **Stability:** 6 visible and 3 partial Part A families (seeded), both states. Instead of restarting the Ollama
  server, the model is unloaded (`keep_alive: 0`) before the layer and after every 24 episodes, which discards
  the prompt cache in the same way.
- **Run directories** (one per model): `results/raw/scomp-syntax-control-<model>-20261206-v1`. Order (section 9):
  freeze Qwen2.5 with Parts A, B, C and stability and run `--parts A`; freeze and run Gemma 4 and Qwen3.5 (Part A);
  run the analysis for the section 4.3 decision; then resume Qwen2.5 for Parts B, C and stability.
- **Infrastructure:** a failed call is rerun once with the same seed; if the episode still fails and the Ollama
  server does not answer, the episode is not recorded and the run stops (resume repeats it); if the server answers,
  the episode is recorded as failed (unsolved). Runs stop on a `STOP` file and resume without repeating episodes.
