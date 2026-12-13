# Exploratory failure modes, note-infeasible units (cohorts A+B): claude-haiku-5-5

Post hoc, not pre-registered (D-031); definitions in the script docstring.

| Arm | Episodes | Commit n | Commit a | Commit x | No commit | Solved given a | n-commits after Short r_n | n-commits stating 'alternative' | Invented recipe |
|---|---|---|---|---|---|---|---|---|---|
| generic_check | 192 | 0.01 | 0.98 | 0.01 | 0.00 | 0.91 | 0/2 | 0/2 | 0.00 |
| generic_check_foreign_example | 384 | 0.06 | 0.92 | 0.01 | 0.00 | 0.95 | 0/24 | 1/24 | 0.00 |
| generic_check_own_note | 384 | 0.44 | 0.56 | 0.00 | 0.00 | 0.93 | 0/168 | 3/168 | 0.00 |
| none | 192 | 0.12 | 0.84 | 0.03 | 0.00 | 0.95 | 0/24 | 0/24 | 0.00 |
| probe_first_cue | 384 | 0.00 | 1.00 | 0.00 | 0.00 | 0.90 | 0/0 | 0/0 | 0.00 |
| probe_first_cue_foreign_example | 192 | 0.00 | 0.98 | 0.01 | 0.01 | 0.90 | 0/0 | 0/0 | 0.00 |
| probe_first_gate | 384 | 0.00 | 0.99 | 0.01 | 0.00 | 0.91 | 0/0 | 0/0 | 0.00 |

Every branch's step 1 uses the same ingredients (the stock-1 core and the first auxiliary item); only the product name differs, and the branch raw item enters at step p >= 2. A commit to `n` after a Short-stock answer for r_n is therefore a choice of the note's step-1 product name.
