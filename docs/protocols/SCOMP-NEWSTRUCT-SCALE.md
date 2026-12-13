# SCOMP-NEWSTRUCT-SCALE: protocol (registered 2026-12-07, before any data of the model)

Status: revision 1 (2026-12-07, after the independent review of section 9, before any data of the model). The
draft was committed as 3a8e306; this revision fixes the freeze path, the labels, the analysis script and the
recorded confounds. Frozen when the config amendment and decision D-040 are committed, before the calibration.

## 1. Question

The NEWSTRUCT runs show three behaviours after the PROBE-FIRST directive's probe has returned `Short stock` for the
note branch's raw item:

- Claude Haiku never commits to the note's branch.
- Gemma 4 12B commits there in about a fifth of the gate episodes.
- Mistral Small 3.2 (24B) commits there in about half.

All of these are exploratory counts (`results/analysis/exploratory-failure-modes-*-2026-12-07`, D-031, D-038).

Haiku also runs with reasoning and the other two without it (D-034), so model, size and reasoning mode are
confounded. This experiment holds the family, the 4-bit quantisation, the prompts and the decoding fixed, with reasoning off,
and varies the model's size. Both models are dense Gemma 4 instruction-tuned checkpoints; they are not otherwise
matched (training data and tuning may differ between sizes), so the contrast is the 31B checkpoint against the 12B
one, not size in isolation.

Does Gemma 4 31B, without reasoning, ignore its own failed probe less often than Gemma 4 12B?

## 2. Accounts and registered predictions

- **Size account.** The larger model traces the alternative branch without deliberation. Prediction: the 31B model's
  post-probe capture rate (M1, section 5) in the gate arm is lower than the 12B model's by at least 0.10.
- **Reasoning account** (D-034). Without deliberation, the salient name supplied by the note wins regardless of size.
  Prediction: the 31B model's rate is not lower than the 12B model's (difference near zero or positive).

Mistral Small (24B, a different family) is captured more than Gemma 12B. Size alone therefore does not order the
existing models. This experiment holds the family fixed.

The equivalence label (`no size effect`, interval within ±0.05) is not reachable at this sample size (section 6).
The reasoning account can therefore be favoured only by a positive difference. A null result reads `inconclusive`,
and section 8 says what follows from it.

## 3. Design

- **Model:** `gemma4:31b-it-q4_K_M`.
  - The full digest is pinned in the config entry before the calibration, as read from the pulled model. It is
    recorded again in `remote-host.json` and in `freeze.json`.
  - Comparison run: the finished `results/raw/scomp-probe-newstruct-gemma4-20261206-v1` (`gemma4:12b-it-q4_K_M`,
    Ollama 0.40.19, local RTX 3060).
- **Everything else as in SCOMP-PROBE-NEWSTRUCT, unchanged:**
  - the frozen generator, units files, arms, arm texts, system prompt and syntax block;
  - decoding: temperature 0, `num_ctx` 8192, `num_predict` 1024, `think: false`, per-step seeds;
  - the runner `scomp.runners.probe_newstruct` and every pinned file.
- **Config amendment** (`configs/SCOMP-PROBE-NEWSTRUCT.yaml`, decision D-040). The entry is written in full before
  the calibration and not edited afterwards, except `budget_s` (the calibration-to-freeze check compares the rest of
  the entry):
  - `role: secondary`, `provider: ollama`, `lane: gpu`, the pinned digest;
  - `params: {temperature: 0, num_ctx: 8192, num_predict: 1024, budget_s: 2}`, with no `planned_episodes_per_hour`
    (it would open the re-planning gate);
  - an outcome-independent `inclusion` text;
  - a header comment citing D-040.
  - The NEWSTRUCT protocol and `docs/protocols/ANALYSIS-STANDARD.md` are not touched.
- **Model match, checked in the Ollama registry before any data (2026-12-07).** Both manifests have the same layer
  kinds (projector, model, draft, template, license, params). The template and params blobs are byte-identical
  (`sha256:b507b9c2f6ca…` and `sha256:2365fbb6d97b…`), so prompts are rendered the same way.
  - The 12B manifest hashes to the digest pinned in the config (`6114515d…`), which validates the method.
  - The 31B digest from the same method is `17ba34c06c801ba22f6047bab21ced9429c6d43e0e42ecf339b0f3e5a61e8d97`.
- **Effect of the amendment on other runs.** The config file is in every NEWSTRUCT run's snapshot, so after the
  amendment two runs can no longer start or resume directly:
  - the Qwen3.5 run (in progress);
  - the Mistral Small run (paused at its cap with 144 stability episodes left, D-027).
  - If either has to resume, the D-026 procedure applies: restore the config bytes recorded in its freeze for the
    start check, then put the current config back, and log a deviation line.
  - The running Qwen3.5 process is not affected, because the runner checks the snapshot only at start
    (`lab.cmd_run`).
  - Analyses of finished runs read each run's own `freeze.json` and are not affected.
- **Step budget: s = 2**, the slack calibrated for Gemma 4 12B. The model is calibrated with the frozen procedure,
  which also measures its speed. The freeze path depends on the calibration outcome:
  - (a) admitted at s = 2: `freeze --role secondary` (the config already holds `budget_s: 2`; no `--decision`);
  - (b) not admitted: `freeze --role secondary --s 2 --decision D-040`. s = 2 is always evaluated first, since the
    search starts there;
  - (c) admitted at s ≠ 2: the runner refuses s = 2. `budget_s` is set to the calibrated s and the run is frozen as
    in (a). The budgets then differ from the 12B run, so the M1 label is withheld (the script's design check). M1 to
    M3 are reported descriptively with the difference disclosed.
  - (d) `measurement_problem`: no run. The cause is diagnosed and recorded.
- **Parts:** frozen as `A,B`; `run --parts A` first.
  - Part B runs only if, after part A and the lane bridge, the measured box spend plus B's projected cost is at most
    17 USD, which leaves at least 13 USD of the D-039 cap for SCOMP-EXPERIENCE-TRANSFER.
  - The M1 label uses cohort A only, even if B runs. B is a replication, reported beside it.
  - The stability layer is not run.
- **Lane:** the rented RTX 5090, reached through the SSH tunnel (D-039).
  - The box's Ollama is pinned to 0.40.19: `OLLAMA_VERSION=0.40.19` explicitly, checked against the 12B freeze.
  - `ollama show --modelfile` of both models (template, stop tokens, parameters) is saved beside the run, and the
    Ollama server's environment (flash attention, KV-cache type, `OLLAMA_NUM_PARALLEL`) is recorded on both lanes.
  - The 31B run is the only workload on the box while it runs (no concurrent model).
- **Lane bridge.** After part A, the 12B model's cohort-A `probe_first_gate` episodes in the note-infeasible units
  (192 episodes) are re-run on the box through the runner's `episodes` form at `--s 2`, into a file outside both run
  directories. This bounds how much of M1 comes from hardware and server rather than the model.

## 4. Units of analysis

- **Primary units:** the 192 note-infeasible units of cohort A (96 families, two infeasible states each), episodes
  without an infrastructure error.
- **Arms:**
  - `probe_first_gate` (primary);
  - `probe_first_cue`, the tracing-error baseline without the note;
  - `generic_check_own_note`, unverified note following.

## 5. Measures

All measures use the first committed branch of `analysis/exploratory_failure_modes.py` (`classify`): the branch whose
step-1 product the agent first crafts validly.

- **M1, post-probe capture (primary):** among episodes where a `Short stock` answer to a draw of r_n came before a
  first commit, the share whose first commit is to `n`.
- **M2:** M1 in `probe_first_cue` (a post-probe commit to the note branch without the note).
- **M3:** the share of first commits to `n` in `generic_check_own_note`.
- **M4:** the commit and execution terms of `analysis/exploratory_decomposition.py` for gate − cue.
- **M5:** the frozen single-model analysis of `analysis/probe_newstruct.py` (manipulation check, P3, P2, P1),
  descriptive only.
- **Descriptives:**
  - the probe-before-commit rate per model;
  - at the gate arm's commit turn, the median output tokens and the share of episodes whose thoughts name the
    alternative's raw item (D-034);
  - validity: errored episodes, `length` endings, maximum prompt + output tokens against `num_ctx`;
  - the lane-bridge difference.

## 6. Analysis

- **Script:** `analysis/newstruct_scale.py` (revision 1, with tests), committed before any data of the 31B model.
- **Estimates:** for M1 to M3, the difference 31B − 12B on cohort A with a 95% family-cluster bootstrap interval
  (2,000 resamples, seed 0; families resampled jointly for both models, paired by family).
  - Draws with an empty denominator are dropped and counted. With more than 1% dropped, M1 is `not estimable`.
- **Design check:** the two runs must match on `budget_s`, design hash, units hashes, decoding, syntax block and seed
  prefix. Otherwise the label is withheld.
- **Labels of M1**, applied in this order:
  1. point ≤ −0.10 and upper bound < 0: `size account favoured`;
  2. upper bound < 0: `smaller drop than predicted`;
  3. lower bound > 0: `larger model captured more (reasoning account favoured)`;
  4. interval within [−0.05, +0.05]: `no size effect`;
  5. otherwise: `inconclusive`.
- M2 to M5 and the descriptives are descriptive.
- One test, no multiplicity correction. The experiment is exploratory and outside the NEWSTRUCT Holm family and
  verdicts.

**Power note.** A dry run of the script on two finished runs (Mistral Small vs Gemma 4 12B; data already seen, used
only to check the code and the interval width) gave an M1 interval half-width of about 0.11.

- A true drop of 0.10 is detected about half the time; a drop to Haiku's level (about −0.2) about 95% of the time.
- The equivalence label is not reachable at this size.
- Conditioning on a probe before the commit selects episodes after treatment. The probe-before-commit rates are
  reported, and they were 1.00 in both arms for the 12B model (cohort A,
  committed episodes).

## 7. Stopping rules and cost

- Stop on the `STOP` file; resume without repeating episodes.
- **Cost is checked by the agent** at every heartbeat (about every 2 hours), from the box's uptime times its hourly
  price plus bandwidth, the model pulls and the calibration included. The vast.ai balance is the hard limit.
- Part A stops if the projected total for the calibration plus part A exceeds 15 USD.
- If the box is lost mid-run, the run waits for the same instance or is recorded as a deviation. It never moves to
  another GPU.

## 8. What would change the plan

- `size account favoured`: SCOMP-REASONING-ABLATION is reframed as the second factor, and NEWSTRUCT-HARD may use a
  larger local model instead of Haiku.
- `smaller drop than predicted`: size helps, but less than the gap to Haiku. Both factors stay open, and
  SCOMP-REASONING-ABLATION keeps its priority.
- `larger model captured more` or `no size effect`: SCOMP-REASONING-ABLATION becomes the priority, and the directive
  is changed rather than the model (branch-explicit directive arm, D-031).
- `inconclusive`: no claim about size. The point estimate and interval are reported. Cohort B runs if the cost rule
  of section 3 allows it, and SCOMP-REASONING-ABLATION goes ahead unchanged.
- Lane bridge different from zero (interval excludes 0): M1 is reported with the bridge difference beside it, and
  the label is read as confounded by the lane if the bridge difference is at least half the M1 difference.

## 9. Review before freeze

- An independent reviewer read the draft (3a8e306) against the frozen NEWSTRUCT protocol, config, runner and
  analysis.
- Findings were reproduced in the code before any change:
  - the freeze path for an admitted model ignores `--s` and refuses `--decision`;
  - `--decision` needs status `approved` and a reference to SCOMP-PROBE-NEWSTRUCT;
  - the old script crashed on an empty denominator, and scored partial ones as 0 (regression test fails on the old
    code).
- Changes: sections 2, 3, 5, 6, 7, 8 and the script's revision 1.
- The reviewer's statement that the Qwen3.5 and Mistral runs "can never resume" after the amendment is corrected:
  they resume under D-026 (section 3).
