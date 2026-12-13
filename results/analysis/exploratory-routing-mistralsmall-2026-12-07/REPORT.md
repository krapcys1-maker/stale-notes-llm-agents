# Exploratory routing analysis: mistralai/mistral-small-3.2-24b-instruct

Post hoc, not pre-registered (D-030); see the script docstring for the policies and caveats.

## cohort_a (96 families, 288 units)

| Policy | Solved |
|---|---|
| gate | 0.601 |
| cue | 0.604 |
| visible_drop | 0.660 |
| probe_reveal | 0.705 |
| oracle_unit | 0.774 |

| Contrast | Delta | 95% CI (family bootstrap) |
|---|---|---|
| probe_reveal - cue | +0.101 | [+0.069, +0.132] |
| probe_reveal - gate | +0.104 | [+0.035, +0.174] |
| visible_drop - gate | +0.059 | [+0.021, +0.101] |

## cohort_b (96 families, 288 units)

| Policy | Solved |
|---|---|
| gate | 0.625 |
| cue | 0.635 |
| visible_drop | 0.677 |
| probe_reveal | 0.722 |
| oracle_unit | 0.795 |

| Contrast | Delta | 95% CI (family bootstrap) |
|---|---|---|
| probe_reveal - cue | +0.087 | [+0.059, +0.118] |
| probe_reveal - gate | +0.097 | [+0.031, +0.163] |
| visible_drop - gate | +0.052 | [+0.014, +0.090] |

Identity: probe_reveal - cue = manipulation check / 3 and probe_reveal - gate = -(2/3) x P3 (both from the frozen analysis); this table adds no evidence beyond them.

Caveats: probe_reveal uses the gate outcome of a note shown from the start, not after a probe; the policies were formed after seeing this run's arm-level results; one model. A prospective test is needed before any claim.
