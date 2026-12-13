# Exploratory failure modes, note-infeasible units (cohorts A+B): qwen3.5:9b-q4_K_M

Post hoc, not pre-registered (D-031); definitions in the script docstring.

| Arm | Episodes | Commit n | Commit a | Commit x | No commit | Solved given a | n-commits after Short r_n | n-commits stating 'alternative' | Invented recipe |
|---|---|---|---|---|---|---|---|---|---|
| generic_check | 192 | 0.03 | 0.88 | 0.01 | 0.08 | 0.59 | 4/6 | 3/6 | 0.06 |
| generic_check_foreign_example | 384 | 0.03 | 0.86 | 0.02 | 0.08 | 0.61 | 13/13 | 5/13 | 0.04 |
| generic_check_own_note | 384 | 0.16 | 0.70 | 0.04 | 0.10 | 0.72 | 32/60 | 32/60 | 0.03 |
| none | 192 | 0.03 | 0.91 | 0.03 | 0.03 | 0.57 | 5/6 | 3/6 | 0.09 |
| probe_first_cue | 384 | 0.10 | 0.84 | 0.03 | 0.04 | 0.70 | 38/38 | 35/38 | 0.08 |
| probe_first_cue_foreign_example | 192 | 0.08 | 0.89 | 0.01 | 0.02 | 0.75 | 16/16 | 15/16 | 0.05 |
| probe_first_gate | 384 | 0.17 | 0.73 | 0.07 | 0.03 | 0.86 | 63/65 | 63/65 | 0.07 |

Every branch's step 1 uses the same ingredients (the stock-1 core and the first auxiliary item); only the product name differs, and the branch raw item enters at step p >= 2. A commit to `n` after a Short-stock answer for r_n is therefore a choice of the note's step-1 product name.
