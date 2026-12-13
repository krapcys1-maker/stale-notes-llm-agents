# SCOMP-PROBE-NEWSTRUCT: secondary predictions from cognitive science (addendum, 2026-12-07)

Registered by D-032 before any of the analyses below was computed on Gemma 4 or Qwen3.5: both runs were still in progress, and nobody had looked at their memory arms. The predictions come from the paper session's grounding review. The sources were verified through OpenAlex or PubMed; for Luchins 1942 only the metadata was available. X5 was added by the coordinating agent from D-031.

These are **exploratory secondary analyses**. They do not change the frozen primaries, the Holm family of protocol section 7, or any hypothesis verdict. The Git commit that adds this file, pushed to the private origin, is the registration record.

## What was already seen per model before registration

| Prediction | Gemma 4 | Qwen3.5 | Mistral Small |
|---|---|---|---|
| X1 | not seen | not seen | not seen (prospective) |
| X2 | not seen | not seen | **not prospective**: unconditional dead-end rates are in its REPORT.md, and D-031 computed note-branch commits after a failed probe |
| X3, X3b | not seen | not seen | **not prospective**: per-state solve rates by arm were seen in the coordinator's session |
| X4a, X4b | not seen | not seen | not seen (prospective) |
| X5 | not seen | not seen | not seen (prospective; D-031 computed no breakdown by p, k or d) |

The per-state rates seen for Mistral Small give D = gate − cue as follows:

| Cohort | infeasible_unknown | infeasible_visible | Delta_unknown − Delta_visible |
|---|---|---|---|
| A | 0.375 − 0.510 = −0.135 | 0.438 − 0.615 = −0.177 | +0.042 |
| B | 0.438 − 0.573 = −0.135 | 0.438 − 0.594 = −0.156 | +0.021 |

The rates come from `main.jsonl` of `results/raw/scomp-probe-newstruct-mistralsmall-20261206-v1`. X3 for Mistral is therefore known to go against the predicted direction. It is reported as such and does not count as a prospective test.

## Common definitions

- **Rows:** rows of `main.jsonl` with `layer == "main"`. Cohorts A and B are analysed separately.
- **Arms:** gate = `probe_first_gate`, cue = `probe_first_cue`.
- **Note-infeasible units:** units whose `state` is `infeasible_visible` or `infeasible_unknown`.
- **Pairing:** units are paired across arms by `unit`, and clusters are `family_id`.
- **Unit difference:** D(u) = solved(gate) − solved(cue), using the field `solved`.
- **Inference:**
  - family-cluster bootstrap, 10,000 resamples, seed 1, percentile 95% CI;
  - a sign-flip permutation test on family means, 10,000 draws, seed 1, two-sided;
  - Holm over the eight tests below, per model and cohort.
- **Outcome labels:** a prediction is **consistent** when the estimate has the predicted sign and the Holm-adjusted p is below 0.05. It is **contrary** when the sign is opposite and the Holm-adjusted p is below 0.05. Otherwise it is **inconclusive**.
- **Structural fields** k, d and p are the row fields of the same names. They match the frozen units files (`spec`).

## Predictions

### X1: Einstellung, mental set

Sources: Luchins 1942; Bilalic, McLeod & Gobet 2008.

- **Quantity:** Delta_d is the mean D over note-infeasible units whose depth is d.
- **Test:** Delta_5 − Delta_3, compared between families. **Predicted direction: below 0**; the harm grows with depth.
- **Supplementary, not in Holm:** the OLS slope of the family mean of D on d.
- **Caveat:** note length (2d + 2) is collinear with d and with difficulty.

### X2: attention stays on the familiar solution

Source: Bilalic et al. 2008.

- **Units:** note-infeasible units where both arms have `metrics.rn_probe_before_commit == true`.
- **Quantity:** dead_end(gate) − dead_end(cue), using `metrics.dead_end`.
- **Predicted direction: above 0.**

### X3: arbitration by uncertainty vs proactive interference

Sources: Daw, Niv & Dayan 2005; Kliegl & Bäuml 2021.

- **Quantity:** Delta_unknown − Delta_visible, compared within families.
- **Predicted direction: below 0.**

### X3b: visible-state harm

- **Quantity:** Delta_visible.
- **Predicted direction: below 0.**

### X4: feeling of knowing from accessible information

Source: Koriat 1993. Both parts use note-infeasible units.

- **X4a:** mean `metrics.probes`(gate) − `metrics.probes`(cue). **Predicted direction: below 0.**
- **X4b:** among units where both arms committed, so `metrics.first_commit_step` is not null in both: first_commit_step(gate) − first_commit_step(cue). **Predicted direction: below 0.**

### X5: capture error

Sources: Norman 1981 and Reason 1990. The paper session still has to verify both before they are cited.

- **Quantity:** the gate's share of note-branch commits minus the cue's share.
  - A **note-branch commit** is the first valid craft of the note branch's step-1 product, made after a `Short stock` answer to a draw of the note's raw item.
  - Products are rebuilt from the frozen units files, exactly as `analysis/exploratory_failure_modes.py` does.
- **Model:** regressed at family level on the entry step p, with d as a categorical covariate.
- **Test:** the coefficient of p. **Predicted direction: above 0**; a longer shared prefix gives more capture.
- **Caveat:** p ≤ d, so p is only partly separable from d.

## Not NEWSTRUCT: predictions for future protocols

These are recorded here only so that they precede any protocol:

| Id | Prediction | Source | Where it gets tested |
|---|---|---|---|
| F1 | Conditional reveal beats always-show and never-show | — | SCOMP-CONDITIONAL-REVEAL |
| F2 | If-then teacher notes beat plain notes of matched length | Gollwitzer & Sheeran 2006 | SCOMP-EXPERIENCE-TRANSFER, teacher arm |
| F3 | A source tag (when, and under which stock, the note was stored) reduces harm compared with an untagged note of matched length | Johnson, Hashtroudi & Lindsay 1993 | no protocol has this arm yet |
| F4 | Repairing the note after a failed probe beats dropping it | Aamodt & Plaza 1994, the "revise" step | SCOMP-COMPETITORS, LLM-repair arm |

## Dropped

Reconsolidation, and habit vs goal-directed devaluation, were dropped: neither yields a prediction on these data.

## Amendment 1 (2026-12-07, appended; the text above is unchanged)

Recorded after the paper session's literature check and after X1-X5 above had been computed on Mistral Small and Haiku
(results/analysis/newstruct-predictions-{mistralsmall,haiku}-2026-12-07), before any computation on Gemma 4 or Qwen3.5.

- Sources for X5: Norman 1981 (Psychol Rev 88(1):1-15, doi:10.1037/0033-295x.88.1.1) supports capture errors only at
  the abstract level, as faulty schema activation; the "shared first steps" condition is not in the abstract (full text
  unreachable), so the prefix reading is this project's derivation from the schema account, not Norman's claim. Reason
  1990 is not cited.
- Two further predictions, proposed by the paper session; C(u) = 1[gate first commit == n] - 1[cue first commit == n]
  on note-infeasible units (first committed branch exactly as analysis/exploratory_failure_modes.py::classify, no
  condition on a prior Short-stock answer), family means, per cohort:
  - **X5a** (shared-prefix length): OLS of the family mean of C on p with indicator terms for d and k; coefficient on
    p > 0; family bootstrap CI and a permutation of p within (d, k) strata. Companion (same model, D(u) instead of C):
    coefficient on p < 0, reported, not tested.
  - **X5b** (uncertain alternatives): mean C in families with k = 3 and distractor == "third_branch" minus mean C in
    k = 2 families; > 0; families as the unit, bootstrap CI and a label permutation. k = 3 with a decoy distractor is
    descriptive.
  - X5a and X5b form their own Holm family (m = 2) per model and cohort.
- What was seen: X5a is close to the registered X5 (which conditions on a prior Short-stock answer and has only d as
  covariate), already computed on Mistral Small and Haiku, so X5a is **not prospective** for those two models; it is
  prospective for Gemma 4 and Qwen3.5. No breakdown by k or distractor has been computed on any run, so X5b is
  prospective for all four models.
