# SCOMP-PROBE-NEWSTRUCT — analysis (protocol section 7)

Holm family: 0 primary tests (0 primary models with a complete cohort A).

## Verdicts

| Contrast | Hypothesis | Outcomes (cohort A) | Verdict A | Cohort B | Final | Note |
|---|---|---|---|---|---|---|
| P3 | H14 | {} | inconclusive | {} | inconclusive |  |
| P2 | H13 | {} | inconclusive | {} | inconclusive |  |
| P1 | H12 | {} | inconclusive | {} | inconclusive |  |

## gemma4:31b-it-q4_K_M (secondary)

- validity A: ok
- manipulation check (gate - cue, note-feasible): +0.000 [+0.000, +0.000] p=1.0000 (1.00 vs 1.00; 0W/0L) -> FAILED
- P3: +0.016 [-0.015, +0.047] p=0.5312 (0.98 vs 0.97; 5W/2L) -> measurement_problem (secondary model, descriptive)
- P2: +0.849 [+0.786, +0.910] p=0.0000 (0.98 vs 0.14; 163W/0L) -> measurement_problem (secondary model, descriptive)
- P1: +0.010 [-0.026, +0.047] p=0.7812 (0.98 vs 0.97; 5W/3L) -> measurement_problem (secondary model, descriptive)
- cohort B not used: cohort_b: 1152 of 1152 (unit, arm) episodes missing, 0 unexpected
- pooled A+B P3 (descriptive): n/a
- pooled A+B P2 (descriptive): n/a
- pooled A+B P1 (descriptive): n/a
- directive harm in note-feasible units: False
- mechanism (infeasible units, r_n probed before commit): none 0.24, generic_check 0.64, generic_check_foreign_example 0.51, generic_check_own_note 0.12, probe_first_cue 1.00, probe_first_gate 1.00, probe_first_cue_foreign_example 1.00
- prompt tokens per arm (cohort A, mean first turn / mean per episode): none 656 / 10536, generic_check 706 / 13157, generic_check_foreign_example 881 / 14523, generic_check_own_note 875 / 9598, probe_first_cue 770 / 13370, probe_first_gate 940 / 15055, probe_first_cue_foreign_example 946 / 15388
