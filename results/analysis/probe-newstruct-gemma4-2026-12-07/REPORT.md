# SCOMP-PROBE-NEWSTRUCT — analysis (protocol section 7)

Holm family: 3 primary tests (1 primary models with a complete cohort A).

## Verdicts

| Contrast | Hypothesis | Outcomes (cohort A) | Verdict A | Cohort B | Final | Note |
|---|---|---|---|---|---|---|
| P3 | H14 | {'gemma4:12b-it-q4_K_M': 'inconclusive'} | inconclusive | {'gemma4:12b-it-q4_K_M': 'inconclusive'} | inconclusive | single primary model (inconclusive; best possible: partially supported) |
| P2 | H13 | {'gemma4:12b-it-q4_K_M': 'support'} | partially supported | {'gemma4:12b-it-q4_K_M': 'support'} | partially supported | single primary model (partially supported; best possible: partially supported) |
| P1 | H12 | {'gemma4:12b-it-q4_K_M': 'support'} | partially supported | {'gemma4:12b-it-q4_K_M': 'support'} | partially supported | single primary model (partially supported; best possible: partially supported) |

## gemma4:12b-it-q4_K_M (primary)

- validity A: ok
- manipulation check (gate - cue, note-feasible): +0.552 [+0.447, +0.658] p=0.0000 (0.98 vs 0.43; 54W/1L) -> passed
- P3: +0.052 [-0.025, +0.130] p=0.2301 (0.62 vs 0.57; 35W/25L) -> inconclusive
- P2: +0.240 [+0.146, +0.333] p=0.0000 (0.62 vs 0.38; 65W/19L) -> support
- P1: +0.167 [+0.075, +0.258] p=0.0008 (0.62 vs 0.45; 53W/21L) -> support
- cohort B validity: ok; manipulation check: +0.573 [+0.469, +0.674] p=0.0000 (0.98 vs 0.41; 55W/0L) -> passed
- cohort B P3: +0.068 [-0.031, +0.166] p=0.2093 (0.60 vs 0.53; 44W/31L) -> inconclusive
- cohort B P2: +0.255 [+0.161, +0.349] p=0.0000 (0.60 vs 0.34; 66W/17L) -> support
- cohort B P1: +0.156 [+0.053, +0.260] p=0.0052 (0.60 vs 0.44; 58W/28L) -> support
- pooled A+B P3 (descriptive): +0.060 [-0.002, +0.122] p=0.0682 (0.61 vs 0.55; 79W/56L)
- pooled A+B P2 (descriptive): +0.247 [+0.182, +0.313] p=0.0000 (0.61 vs 0.36; 131W/36L)
- pooled A+B P1 (descriptive): +0.161 [+0.094, +0.229] p=0.0000 (0.61 vs 0.45; 111W/49L)
- directive harm in note-feasible units: False
- mechanism (infeasible units, r_n probed before commit): none 0.71, generic_check 0.87, generic_check_foreign_example 0.89, generic_check_own_note 0.92, probe_first_cue 1.00, probe_first_gate 1.00, probe_first_cue_foreign_example 1.00
- prompt tokens per arm (cohort A, mean first turn / mean per episode): none 656 / 13807, generic_check 706 / 15370, generic_check_foreign_example 881 / 17579, generic_check_own_note 875 / 16070, probe_first_cue 770 / 14816, probe_first_gate 940 / 15071, probe_first_cue_foreign_example 946 / 17350
