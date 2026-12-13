# Exploratory decomposition of P3 (gate - cue), note-infeasible units

Post hoc, not pre-registered (D-038); definitions in the script docstring.

| Model | Cohort | Gate | Cue | Delta [95% CI] | Commit term [95% CI] | Execution term [95% CI] | Commit n gate / cue | Solved given a gate / cue |
|---|---|---|---|---|---|---|---|---|
| mistralai/mistral-small-3.2-24b-instruct | cohort_a | 0.406 | 0.562 | -0.156 [-0.255, -0.052] | -0.173 [-0.271, -0.074] | +0.016 [-0.003, +0.037] | 0.49 / 0.26 | 0.99 / 0.95 |
| mistralai/mistral-small-3.2-24b-instruct | cohort_b | 0.438 | 0.583 | -0.146 [-0.245, -0.047] | -0.162 [-0.253, -0.071] | +0.016 [-0.008, +0.040] | 0.42 / 0.25 | 0.98 / 0.94 |
| gemma4:12b-it-q4_K_M | cohort_a | 0.620 | 0.568 | +0.052 [-0.026, +0.125] | -0.056 [-0.105, -0.011] | +0.108 [+0.050, +0.165] | 0.21 / 0.12 | 0.88 / 0.72 |
| gemma4:12b-it-q4_K_M | cohort_b | 0.599 | 0.531 | +0.068 [-0.026, +0.161] | -0.052 [-0.113, +0.011] | +0.119 [+0.064, +0.180] | 0.24 / 0.18 | 0.88 / 0.71 |
| claude-haiku-5-5 | cohort_a | 0.885 | 0.875 | +0.010 [-0.021, +0.042] | -0.005 [-0.014, +0.000] | +0.015 [-0.016, +0.049] | 0.00 / 0.00 | 0.89 / 0.88 |
| claude-haiku-5-5 | cohort_b | 0.906 | 0.911 | -0.005 [-0.047, +0.042] | -0.010 [-0.028, +0.005] | +0.004 [-0.037, +0.050] | 0.00 / 0.00 | 0.92 / 0.92 |

Commit term < 0: the note pulls the irreversible commit toward its own (infeasible) branch. Execution term > 0: after a commit, the note helps finish the chain (structural step template).
