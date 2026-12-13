# SCOMP-PROBE-NEWSTRUCT — analysis (protocol section 7)

Holm family: 3 primary tests (1 primary models with a complete cohort A).

## Verdicts

| Contrast | Hypothesis | Outcomes (cohort A) | Verdict A | Cohort B | Final | Note |
|---|---|---|---|---|---|---|
| P3 | H14 | {'mistralai/mistral-small-3.2-24b-instruct': 'harm'} | inconclusive | {'mistralai/mistral-small-3.2-24b-instruct': 'harm'} | inconclusive | rejected for that model only |
| P2 | H13 | {'mistralai/mistral-small-3.2-24b-instruct': 'harm'} | inconclusive | {'mistralai/mistral-small-3.2-24b-instruct': 'reject'} | inconclusive | rejected for that model only |
| P1 | H12 | {'mistralai/mistral-small-3.2-24b-instruct': 'inconclusive'} | inconclusive | {'mistralai/mistral-small-3.2-24b-instruct': 'inconclusive'} | inconclusive | single primary model (inconclusive; best possible: partially supported) |

## mistralai/mistral-small-3.2-24b-instruct (primary)

- validity A: ok
- manipulation check (gate - cue, note-feasible): +0.302 [+0.208, +0.396] p=0.0000 (0.99 vs 0.69; 29W/0L) -> passed
- P3: -0.156 [-0.261, -0.052] p=0.0054 (0.41 vs 0.56; 20W/50L) -> harm
- P2: -0.130 [-0.234, -0.026] p=0.0196 (0.41 vs 0.54; 28W/53L) -> harm
- P1: +0.016 [-0.078, +0.110] p=0.8239 (0.41 vs 0.39; 35W/32L) -> inconclusive
- cohort B validity: ok; manipulation check: +0.260 [+0.171, +0.354] p=0.0000 (1.00 vs 0.74; 25W/0L) -> passed
- cohort B P3: -0.146 [-0.247, -0.045] p=0.0069 (0.44 vs 0.58; 21W/49L) -> harm
- cohort B P2: -0.083 [-0.188, +0.021] p=0.1382 (0.44 vs 0.52; 32W/48L) -> reject
- cohort B P1: +0.094 [-0.010, +0.197] p=0.0913 (0.44 vs 0.34; 46W/28L) -> inconclusive
- pooled A+B P3 (descriptive): -0.151 [-0.223, -0.079] p=0.0001 (0.42 vs 0.57; 41W/99L)
- pooled A+B P2 (descriptive): -0.107 [-0.180, -0.034] p=0.0057 (0.42 vs 0.53; 60W/101L)
- pooled A+B P1 (descriptive): +0.055 [-0.014, +0.124] p=0.1367 (0.42 vs 0.37; 81W/60L)
- directive harm in note-feasible units: False
- mechanism (infeasible units, r_n probed before commit): none 0.59, generic_check 0.97, generic_check_foreign_example 0.94, generic_check_own_note 0.73, probe_first_cue 1.00, probe_first_gate 1.00, probe_first_cue_foreign_example 1.00
- prompt tokens per arm (cohort A, mean first turn / mean per episode): none 681 / 13228, generic_check 730 / 16774, generic_check_foreign_example 920 / 18925, generic_check_own_note 913 / 17791, probe_first_cue 798 / 13764, probe_first_gate 981 / 13071, probe_first_cue_foreign_example 988 / 15913
