# Exploratory failure modes, note-infeasible units (cohorts A+B): gemma4:12b-it-q4_K_M

Post hoc, not pre-registered (D-031); definitions in the script docstring.

| Arm | Episodes | Commit n | Commit a | Commit x | No commit | Solved given a | n-commits after Short r_n | n-commits stating 'alternative' | Invented recipe |
|---|---|---|---|---|---|---|---|---|---|
| generic_check | 192 | 0.06 | 0.88 | 0.04 | 0.02 | 0.56 | 10/12 | 2/12 | 0.01 |
| generic_check_foreign_example | 384 | 0.05 | 0.88 | 0.03 | 0.05 | 0.51 | 19/20 | 5/20 | 0.00 |
| generic_check_own_note | 384 | 0.43 | 0.52 | 0.03 | 0.02 | 0.70 | 128/164 | 84/164 | 0.03 |
| none | 192 | 0.11 | 0.84 | 0.04 | 0.01 | 0.80 | 14/21 | 2/21 | 0.03 |
| probe_first_cue | 384 | 0.15 | 0.77 | 0.07 | 0.01 | 0.72 | 58/58 | 43/58 | 0.02 |
| probe_first_cue_foreign_example | 192 | 0.09 | 0.81 | 0.08 | 0.02 | 0.62 | 18/18 | 9/18 | 0.03 |
| probe_first_gate | 384 | 0.22 | 0.69 | 0.08 | 0.01 | 0.88 | 86/86 | 79/86 | 0.04 |

Every branch's step 1 uses the same ingredients (the stock-1 core and the first auxiliary item); only the product name differs, and the branch raw item enters at step p >= 2. A commit to `n` after a Short-stock answer for r_n is therefore a choice of the note's step-1 product name.
