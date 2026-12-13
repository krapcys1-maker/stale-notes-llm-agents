# Exploratory routing analysis: gemma4:12b-it-q4_K_M

Post hoc, not pre-registered (D-030); see the script docstring for the policies and caveats.

## cohort_a (96 families, 288 units)

| Policy | Solved |
|---|---|
| gate | 0.740 |
| cue | 0.521 |
| visible_drop | 0.715 |
| probe_reveal | 0.705 |
| oracle_unit | 0.830 |

| Contrast | Delta | 95% CI (family bootstrap) |
|---|---|---|
| probe_reveal - cue | +0.184 | [+0.149, +0.219] |
| probe_reveal - gate | -0.035 | [-0.087, +0.017] |
| visible_drop - gate | -0.024 | [-0.066, +0.017] |

## cohort_b (96 families, 288 units)

| Policy | Solved |
|---|---|
| gate | 0.726 |
| cue | 0.490 |
| visible_drop | 0.698 |
| probe_reveal | 0.681 |
| oracle_unit | 0.833 |

| Contrast | Delta | 95% CI (family bootstrap) |
|---|---|---|
| probe_reveal - cue | +0.191 | [+0.156, +0.222] |
| probe_reveal - gate | -0.045 | [-0.108, +0.021] |
| visible_drop - gate | -0.028 | [-0.069, +0.014] |

Identity: probe_reveal - cue = manipulation check / 3 and probe_reveal - gate = -(2/3) x P3 (both from the frozen analysis); this table adds no evidence beyond them.

Caveats: probe_reveal uses the gate outcome of a note shown from the start, not after a probe; the policies were formed after seeing this run's arm-level results; one model. A prospective test is needed before any claim.
