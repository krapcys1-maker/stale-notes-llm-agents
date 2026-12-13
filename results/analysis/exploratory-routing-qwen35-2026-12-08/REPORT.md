# Exploratory routing analysis: qwen3.5:9b-q4_K_M

Post hoc, not pre-registered (D-030); see the script docstring for the policies and caveats.

## cohort_a (96 families, 288 units)

| Policy | Solved |
|---|---|
| gate | 0.760 |
| cue | 0.566 |
| visible_drop | 0.740 |
| probe_reveal | 0.719 |
| oracle_unit | 0.903 |

| Contrast | Delta | 95% CI (family bootstrap) |
|---|---|---|
| probe_reveal - cue | +0.153 | [+0.118, +0.188] |
| probe_reveal - gate | -0.042 | [-0.108, +0.028] |
| visible_drop - gate | -0.021 | [-0.069, +0.024] |

## cohort_b (96 families, 288 units)

| Policy | Solved |
|---|---|
| gate | 0.688 |
| cue | 0.528 |
| visible_drop | 0.681 |
| probe_reveal | 0.674 |
| oracle_unit | 0.844 |

| Contrast | Delta | 95% CI (family bootstrap) |
|---|---|---|
| probe_reveal - cue | +0.146 | [+0.104, +0.184] |
| probe_reveal - gate | -0.014 | [-0.083, +0.056] |
| visible_drop - gate | -0.007 | [-0.049, +0.038] |

Identity: probe_reveal - cue = manipulation check / 3 and probe_reveal - gate = -(2/3) x P3 (both from the frozen analysis); this table adds no evidence beyond them.

Caveats: probe_reveal uses the gate outcome of a note shown from the start, not after a probe; the policies were formed after seeing this run's arm-level results; one model. A prospective test is needed before any claim.
