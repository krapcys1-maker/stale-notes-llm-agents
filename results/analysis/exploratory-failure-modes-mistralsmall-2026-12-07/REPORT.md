# Exploratory failure modes, note-infeasible units (cohorts A+B): mistralai/mistral-small-3.2-24b-instruct

Post hoc, not pre-registered (D-031); definitions in the script docstring.

| Arm | Episodes | Commit n | Commit a | Commit x | No commit | Solved given a | n-commits after Short r_n | n-commits stating 'alternative' | Invented recipe |
|---|---|---|---|---|---|---|---|---|---|
| generic_check | 192 | 0.12 | 0.65 | 0.08 | 0.15 | 0.66 | 23/23 | 11/23 | 0.14 |
| generic_check_foreign_example | 384 | 0.16 | 0.60 | 0.06 | 0.19 | 0.62 | 59/61 | 29/61 | 0.09 |
| generic_check_own_note | 384 | 0.12 | 0.67 | 0.08 | 0.12 | 0.78 | 31/47 | 22/47 | 0.08 |
| none | 192 | 0.22 | 0.60 | 0.09 | 0.09 | 0.79 | 21/42 | 6/42 | 0.09 |
| probe_first_cue | 384 | 0.25 | 0.61 | 0.09 | 0.05 | 0.94 | 97/97 | 40/97 | 0.12 |
| probe_first_cue_foreign_example | 192 | 0.27 | 0.61 | 0.09 | 0.03 | 0.98 | 51/51 | 20/51 | 0.15 |
| probe_first_gate | 384 | 0.46 | 0.43 | 0.11 | 0.01 | 0.98 | 175/175 | 152/175 | 0.26 |

Every branch's step 1 uses the same ingredients (the stock-1 core and the first auxiliary item); only the product name differs, and the branch raw item enters at step p >= 2. A commit to `n` after a Short-stock answer for r_n is therefore a choice of the note's step-1 product name.
