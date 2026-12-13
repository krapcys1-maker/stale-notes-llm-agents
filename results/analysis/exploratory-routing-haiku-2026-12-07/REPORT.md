# Exploratory routing analysis: claude-haiku-5-5

Post hoc, not pre-registered (D-030); see the script docstring for the policies and caveats.

## cohort_a (96 families, 288 units)

| Policy | Solved |
|---|---|
| gate | 0.903 |
| cue | 0.840 |
| visible_drop | 0.903 |
| probe_reveal | 0.896 |
| oracle_unit | 0.927 |

| Contrast | Delta | 95% CI (family bootstrap) |
|---|---|---|
| probe_reveal - cue | +0.056 | [+0.028, +0.087] |
| probe_reveal - gate | -0.007 | [-0.028, +0.014] |
| visible_drop - gate | +0.000 | [-0.014, +0.014] |

## cohort_b (96 families, 288 units)

| Policy | Solved |
|---|---|
| gate | 0.934 |
| cue | 0.847 |
| visible_drop | 0.931 |
| probe_reveal | 0.938 |
| oracle_unit | 0.965 |

| Contrast | Delta | 95% CI (family bootstrap) |
|---|---|---|
| probe_reveal - cue | +0.090 | [+0.059, +0.122] |
| probe_reveal - gate | +0.003 | [-0.024, +0.035] |
| visible_drop - gate | -0.003 | [-0.017, +0.010] |

Identity: probe_reveal - cue = manipulation check / 3 and probe_reveal - gate = -(2/3) x P3 (both from the frozen analysis); this table adds no evidence beyond them.

Caveats: probe_reveal uses the gate outcome of a note shown from the start, not after a probe; the policies were formed after seeing this run's arm-level results; one model. A prospective test is needed before any claim.
