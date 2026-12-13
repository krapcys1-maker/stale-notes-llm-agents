# Exploratory decomposition of P3 (gate - cue), note-infeasible units

Post hoc, not pre-registered (D-038); definitions in the script docstring.

| Model | Cohort | Gate | Cue | Delta [95% CI] | Commit term [95% CI] | Execution term [95% CI] | Commit n gate / cue | Solved given a gate / cue |
|---|---|---|---|---|---|---|---|---|
| gemma4:31b-it-q4_K_M | cohort_a | 0.984 | 0.969 | +0.016 [-0.010, +0.047] | +0.016 [-0.010, +0.047] | +0.000 [+0.000, +0.000] | 0.00 / 0.00 | 1.00 / 1.00 |
| gemma4:12b-it-q4_K_M | cohort_a | 0.620 | 0.568 | +0.052 [-0.026, +0.125] | -0.056 [-0.105, -0.011] | +0.108 [+0.050, +0.165] | 0.21 / 0.12 | 0.88 / 0.72 |
| gemma4:12b-it-q4_K_M | cohort_b | 0.599 | 0.531 | +0.068 [-0.026, +0.161] | -0.052 [-0.113, +0.011] | +0.119 [+0.064, +0.180] | 0.24 / 0.18 | 0.88 / 0.71 |

Commit term < 0: the note pulls the irreversible commit toward its own (infeasible) branch. Execution term > 0: after a commit, the note helps finish the chain (structural step template).
