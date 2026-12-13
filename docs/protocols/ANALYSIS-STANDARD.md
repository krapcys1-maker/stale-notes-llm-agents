# Analysis, replication and compute standard for pre-registered SCOMP experiments

Status: pre-registered 2026-12-06, revision 2 (after the protocol audit `audits/2026-12-06/PROTOCOL-AUDIT.md`),
before any model call of the experiments that cite it (SCOMP-SYNTAX-CONTROL, SCOMP-PROBE-NEWSTRUCT,
SCOMP-NOTE-CONTROL, SCOMP-EXPERIENCE-TRANSFER). A protocol may tighten a rule here; it may not loosen one.
Planning numbers: `analysis/planning.py` → `results/analysis/planning-2026-12-06/` (measured compute, within-family
dependence, clustered power).

## 1. Units, clusters and estimand

- A **unit** is one task instance (family × state). Every arm is run on every unit (paired design).
- A **cluster** is the set of units that share generated content: normally one family (its states); where a
  design swaps content between families (foreign examples by fixed 2-cycles), the cluster is the pair of families.
- **Estimand** of a contrast: the mean over its units of d_u = solved(treatment) − solved(control). Designs are
  balanced (the same number of units per cluster), so this equals the mean of cluster means.

## 2. Primary inference (accounts for dependence within clusters)

- **Test:** two-sided sign-flip randomisation test on cluster-mean differences (exact enumeration when at most 20
  clusters have a non-zero mean, otherwise 200,000 seeded Monte Carlo draws).
- **95% CI:** the union of (a) the cluster bootstrap percentile interval (20,000 seeded draws, resampling clusters)
  and (b) the Student t interval on cluster means (df = clusters − 1). Taking the wider bound on each side protects
  against the bootstrap's anti-conservatism with few discordant pairs.
- Both are computed by one shared, tested module (`analysis/clustered.py`), also used by the power simulation's
  check on synthetic data before any freeze.
- Reported alongside, not used for decisions: unit-level exact McNemar p and exact conditional CI (ignore clustering),
  W/L counts.
- Why: in the frozen runs the paired differences of the two states of one family are weakly correlated (median
  correlation −0.03, maximum 0.49 over 25 contrasts; design effect median 0.86, maximum 1.30). Unit-level tests are
  therefore nearly right on old data, but new designs may be more dependent; the family-level analysis is valid
  either way.

## 3. Multiplicity

- Holm over all primary tests of one experiment: primary contrasts × primary models. The set of primary models is
  fixed before the freeze by calibration (section 7); a model that does not complete cohort A (cost cap, outage) is
  dropped by a rule fixed now: the Holm family is the primary models with a complete cohort A, and the drop is
  reported. No other change of the family after data exist.
- Secondary analyses: Holm within their own set, descriptive, never used for a verdict.
- Across experiments: the programme has about 20 primary tests in four experiments, each with its own Holm family.
  The paper's headline claims are restricted, now, to H14 and H12 (SCOMP-PROBE-NEWSTRUCT P3 and P1); every other
  hypothesis is reported as supporting evidence with its own experiment-level correction, and the total number of
  primary tests in the programme is stated next to every result.

## 4. Decision rules

### 4.1 Per (primary contrast, model), in this order

| Outcome | Rule |
|---|---|
| measurement_problem | a validity check (section 8) or a protocol's manipulation check fails |
| harm | CI upper bound < 0 |
| reject | CI upper bound < +10 pp (the effect is smaller than the smallest effect of interest) |
| ceiling | control arm solves > 90% of units (blocks `support` only) |
| floor | both arms solve < 10% of units (blocks `support` only) |
| support | Holm-adjusted p < 0.05 **and** Δ̂ ≥ +10 pp **and** CI lower bound > 0 |
| inconclusive | otherwise |

`harm` counts as `reject` in the verdicts below and is reported as harm. `reject` and `harm` are evaluated before
`ceiling` and `floor`, so a treatment that clearly hurts is never relabelled. +10 pp is both the minimum effect for
`support` and the margin for `reject`, so there is no dead zone between them other than statistical uncertainty.

### 4.2 Hypothesis verdict over the primary models of cohort A

| Verdict (provisional) | Rule |
|---|---|
| supported | `support` in at least two models and `reject` in none |
| partially supported | `support` in exactly one model and `reject` in none |
| rejected | `reject` in at least two models and `support` in none |
| inconclusive | otherwise (support in one model and reject in another is reported as model-dependent) |

With a single admitted primary model the best possible verdict is `partially supported`, and `rejected` becomes
"rejected for that model only" (reported, verdict `inconclusive`).

### 4.3 Final verdict after replication (cohort B; section 5)

| Cohort-A verdict | Cohort B, per model that had `support` (or `reject`) in A | Final verdict |
|---|---|---|
| supported / partially supported | number of models whose `support` replicates: ≥ 2 and no `reject` in A or B | supported |
| supported / partially supported | exactly 1 replicates, no `reject` in A or B | partially supported |
| supported / partially supported | none replicates | inconclusive (not replicated) |
| rejected | `reject` replicates in ≥ 2 of the models that had it in A | rejected |
| rejected | otherwise | inconclusive (not replicated) |
| inconclusive | any | inconclusive |

A `support` **replicates** in a model if, in B, the same contrast has CI lower bound > 0 (one test per contrast, no
Holm: B tests only what A found). A `reject` replicates if, in B, the CI upper bound < +10 pp. The pooled A+B
estimate is reported for every contrast and is descriptive only: it never changes a verdict.

### 4.4 Words used in reading tables

In every protocol's reading table, for a contrast or stratum: "+" means CI lower bound > 0; "−" means CI upper bound
< 0; "0" means neither; "support" / "reject" / "not support" are the outcomes of 4.1. Nothing else is read into a
table cell.

### 4.5 Note on power

+10 pp is the minimum practical effect: a true effect of exactly +10 pp is declared `support` only about half the
time. The designs are powered for true effects of ≥ +15 pp; verdict-level probabilities (two models, then
replication) are in `PLANNING.md`, section 3.

## 5. Independent replication with new model calls

Every experiment has three measurement layers. All units files (calibration, A, B, stability) are generated, hashed
and frozen together, before any model call.

1. **Cohort A (confirmatory):** the units in the protocol.
2. **Cohort B (replication):** new families from the same frozen generator with a different seed and a disjoint
   partition of the frozen word list, same models, budget rule and analysis script, fresh model calls. It runs the
   arms of the primary contrasts and of the manipulation check (a protocol may run more). Always run, whatever
   cohort A shows, after that model's cohort A is complete; no change of any kind between A and B. Verdicts:
   section 4.3.
3. **Stability re-draw:** a seeded, stratified 25% sample of cohort-A units is re-run for the arms of every primary
   contrast with fresh calls (local: Ollama restarted, cold prompt cache, `keep_alive: 0` between batches; API: new
   requests). Reported: per-arm flip rate and the primary contrasts on the re-drawn sample. For local models at
   temperature 0 with fixed seeds this measures only numerical and server nondeterminism; for Haiku (sampled) it
   measures sampling noise. A flip rate > 10% in a primary arm is reported as a reliability limitation next to every
   result of that model.

## 6. Run order inside an experiment

- Units are processed in a seeded random order; for each unit all arms run back to back, in a seeded random arm
  order (recorded per episode), so model or server drift and prompt-cache reuse affect arms equally.
- Local models run one after another on the single GPU (section 7). The API model runs in parallel with the GPU
  queue, as its own process with its own run directory; neither waits for the other (section 7).
- No interim analysis of memory or SCOMP arms. Only the calibration arms named in a protocol are looked at before
  the freeze.
- Runs stop on a `STOP` file and resume without repeating finished `(unit, arm, seed)` episodes.

## 7. Models, prompt and compute

- **Shared system prompt of the new experiments** (SCOMP-PROBE-NEWSTRUCT, SCOMP-NOTE-CONTROL,
  SCOMP-EXPERIENCE-TRANSFER): the frozen SCOMP-15 `SYSTEM_PROMPT` with (a) the step count set to the unit's budget,
  (b) its last sentence, "An optional retrieved procedure shows steps from an earlier workshop order for the same
  goal that may have had a different stock manifest.", replaced in every arm by "A procedure from an earlier
  workshop order, possibly for a different product, may be shown; it may not fit the current stock.", so that no
  arm is told that a foreign example belongs to its goal, and (c) the syntax block adopted under
  SCOMP-SYNTAX-CONTROL section 4.3. SCOMP-SYNTAX-CONTROL itself uses the frozen prompt (it re-tests frozen designs).
- **Hardware:** one NVIDIA RTX 3060 12 GB; one local model resident at a time (Ollama, Q4_K_M weights,
  `num_ctx` 8192, `num_predict` 1024, temperature 0, seed from (unit, step)). Measured throughput on the old
  workshop template (`PLANNING.md`, section 1): Gemma 4 12B ≈ 400 episodes per GPU hour, Qwen2.5 14B ≈ 250,
  Qwen3.5 9B ≈ 180. Estimates for new structures multiply episode time by 2 (longer chains and budgets, larger
  catalogs, longer histories).
- **Re-planning gate:** throughput is logged during calibration. If it is below 0.67 × the planned rate, the
  experiment is not started; the owner is shown the new estimate and decides. The design is not changed to save
  time.
- **Paid API:** Claude Haiku (`claude-haiku-5-5`), approved by the owner on 2026-12-06 (decision D-012). Request
  settings are those of the frozen SCOMP-16 Haiku runner
  (`code/aamr-alfworld-haiku-20261205/pliki/scripts/scomp16_haiku.py`): `thinking: adaptive`, `effort: medium`,
  `max_tokens` 2048, JSON-schema structured output. No `temperature` and no seed: Haiku 5.5 rejects non-default
  sampling values and the API has no seed, so Haiku outcomes are not reproducible call for call. Spend ledger with
  reserve/settle per call. The cost per episode is re-estimated from the Haiku calibration run, and the experiment's
  cap (config `cost.usd_max`) is checked **before** a unit's arms start, never in the middle of a unit; if the cap
  would be exceeded the Haiku run stops cleanly and section 3's drop rule applies. Earlier cost: about
  0.0022 USD per workshop episode (0.10 / 0.50 USD per million input / output tokens, thinking included) on short
  solved episodes; failed episodes and longer budgets cost more.
- **Two parallel lanes** (owner, 2026-12-06): the *GPU lane* runs the local models strictly one at a time; the
  *API lane* runs Haiku at the same time, independently of the GPU lane. Each (experiment, model) is its own run
  directory with its own `freeze.json`, ledger and `STOP` file, so the two lanes never share state. The API lane may
  run ahead of the GPU lane, including a later experiment; the only ordering rules are section 5 (cohort B of a model
  after its cohort A) and the dependency of the new experiments on SCOMP-SYNTAX-CONTROL section 4.3. Concurrency in
  the API lane: at most 4 requests in flight, with back-off on rate-limit errors (not infrastructure errors). Local
  throughput is measured with the API lane running.
- **Model inclusion by calibration:** a model is a primary model of an experiment only if, on at least 48
  calibration units and using only arms that show no stored procedure (baseline, instruction-only and directive-only
  arms), its baseline arm named in the protocol solves 35–70% at some allowed budget (the band proposed in D-009,
  adopted here as a rule). Otherwise it is excluded before the freeze, and the exclusion is recorded. If fewer than
  two models are admitted, the registered fallback model (`qwen2.5:14b`, if it passes the same test and the syntax
  check) is admitted; section 4.2 covers the single-model case.

## 8. Validity checks (every experiment)

- format or malformed turns ≤ 5% of turns in each arm; difference between the two arms of a primary contrast in the
  share of episodes with a format failure ≤ 5 pp;
- syntax turns ≤ 5% of turns in each arm (except SCOMP-SYNTAX-CONTROL's `frozen` prompt level, which measures them);
- infrastructure errors ≤ 2% of episodes, each rerun once with the same seed; still failing counts as unsolved;
- `verify_design` passed and its output hash recorded in `freeze.json`;
- model digests (local) or model id and API version (Haiku) recorded and unchanged during the run.

## 9. Freeze and deviations

Analysis scripts are written and tested on synthetic outcomes before the freeze, including a check that their
type-I error and power on synthetic data match `PLANNING.md` within Monte Carlo error. The config
(`configs/<id>.yaml`) moves from `draft` to `frozen` with every hash and digest filled, in a commit before the first
measured call. Any deviation after that (crash, changed model build, early stop) is logged in the run's
`errors.jsonl`, reported in `result.json` and recorded in the registry; it never silently changes the analysis.
