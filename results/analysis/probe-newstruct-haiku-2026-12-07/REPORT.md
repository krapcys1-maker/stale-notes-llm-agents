# SCOMP-PROBE-NEWSTRUCT — analysis (protocol section 7)

Holm family: 0 primary tests (0 primary models with a complete cohort A).

## Verdicts

| Contrast | Hypothesis | Outcomes (cohort A) | Verdict A | Cohort B | Final | Note |
|---|---|---|---|---|---|---|
| P3 | H14 | {} | inconclusive | {} | inconclusive |  |
| P2 | H13 | {} | inconclusive | {} | inconclusive |  |
| P1 | H12 | {} | inconclusive | {} | inconclusive |  |

## claude-haiku-5-5 (secondary)

- validity A: ok
- manipulation check (gate - cue, note-feasible): +0.167 [+0.080, +0.253] p=0.0004 (0.94 vs 0.77; 18W/2L) -> passed
- P3: +0.010 [-0.022, +0.043] p=0.7539 (0.89 vs 0.88; 7W/5L) -> reject (secondary model, descriptive)
- P2: +0.359 [+0.279, +0.439] p=0.0000 (0.89 vs 0.53; 74W/5L) -> support (secondary model, descriptive)
- P1: +0.005 [-0.064, +0.075] p=1.0000 (0.89 vs 0.88; 17W/16L) -> reject (secondary model, descriptive)
- cohort B validity: ok; manipulation check: +0.271 [+0.176, +0.366] p=0.0000 (0.99 vs 0.72; 27W/1L) -> passed
- cohort B P3: -0.005 [-0.052, +0.042] p=1.0000 (0.91 vs 0.91; 7W/8L) -> reject
- cohort B P2: +0.385 [+0.307, +0.464] p=0.0000 (0.91 vs 0.52; 80W/6L) -> support
- cohort B P1: +0.021 [-0.039, +0.080] p=0.6064 (0.91 vs 0.89; 16W/12L) -> reject
- pooled A+B P3 (descriptive): +0.003 [-0.026, +0.031] p=1.0000 (0.90 vs 0.89; 14W/13L)
- pooled A+B P2 (descriptive): +0.372 [+0.317, +0.428] p=0.0000 (0.90 vs 0.52; 154W/11L)
- pooled A+B P1 (descriptive): +0.013 [-0.032, +0.058] p=0.6492 (0.90 vs 0.88; 33W/28L)
- directive harm in note-feasible units: False
- mechanism (infeasible units, r_n probed before commit): none 0.19, generic_check 0.34, generic_check_foreign_example 0.29, generic_check_own_note 0.35, probe_first_cue 0.99, probe_first_gate 0.99, probe_first_cue_foreign_example 0.98
- prompt tokens per arm (cohort A, mean first turn / mean per episode): none 1239 / 18396, generic_check 1314 / 20968, generic_check_foreign_example 1588 / 22696, generic_check_own_note 1584 / 20265, probe_first_cue 1434 / 23193, probe_first_gate 1704 / 25857, probe_first_cue_foreign_example 1708 / 26102
