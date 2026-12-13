# SCOMP-PROBE-NEWSTRUCT — analysis (protocol section 7)

Holm family: 3 primary tests (1 primary models with a complete cohort A).

## Verdicts

| Contrast | Hypothesis | Outcomes (cohort A) | Verdict A | Cohort B | Final | Note |
|---|---|---|---|---|---|---|
| P3 | H14 | {'qwen3.5:9b-q4_K_M': 'measurement_problem'} | inconclusive | {'qwen3.5:9b-q4_K_M': 'measurement_problem'} | inconclusive | single primary model (inconclusive; best possible: partially supported) |
| P2 | H13 | {'qwen3.5:9b-q4_K_M': 'measurement_problem'} | inconclusive | {'qwen3.5:9b-q4_K_M': 'measurement_problem'} | inconclusive | single primary model (inconclusive; best possible: partially supported) |
| P1 | H12 | {'qwen3.5:9b-q4_K_M': 'measurement_problem'} | inconclusive | {'qwen3.5:9b-q4_K_M': 'measurement_problem'} | inconclusive | single primary model (inconclusive; best possible: partially supported) |

## qwen3.5:9b-q4_K_M (primary)

- validity A: ['format-failure share gap 0.101 in P3 (probe_first_gate vs probe_first_cue)', 'format-failure share gap 0.128 in P1 (probe_first_gate vs generic_check_foreign_example)']
- manipulation check (gate - cue, note-feasible): +0.458 [+0.349, +0.568] p=0.0000 (0.97 vs 0.51; 46W/2L) -> passed
- P3: +0.062 [-0.042, +0.166] p=0.2729 (0.66 vs 0.59; 51W/39L) -> measurement_problem
- P2: +0.182 [+0.079, +0.285] p=0.0011 (0.66 vs 0.47; 61W/26L) -> measurement_problem
- P1: +0.172 [+0.066, +0.278] p=0.0028 (0.66 vs 0.48; 68W/35L) -> measurement_problem
- cohort B validity: ['format-failure share gap 0.080 in P3 (probe_first_gate vs probe_first_cue)', 'format-failure share gap 0.052 in P1 (probe_first_gate vs generic_check_foreign_example)']; manipulation check: +0.438 [+0.312, +0.558] p=0.0000 (0.86 vs 0.43; 47W/5L) -> passed
- cohort B P3: +0.021 [-0.085, +0.127] p=0.7690 (0.60 vs 0.58; 44W/40L) -> measurement_problem
- cohort B P2: +0.068 [-0.042, +0.177] p=0.2600 (0.60 vs 0.53; 53W/40L) -> measurement_problem
- cohort B P1: +0.036 [-0.075, +0.148] p=0.5720 (0.60 vs 0.56; 48W/41L) -> measurement_problem
- pooled A+B P3 (descriptive): +0.042 [-0.032, +0.115] p=0.2926 (0.63 vs 0.59; 95W/79L)
- pooled A+B P2 (descriptive): +0.125 [+0.049, +0.200] p=0.0016 (0.63 vs 0.50; 114W/66L)
- pooled A+B P1 (descriptive): +0.104 [+0.028, +0.181] p=0.0104 (0.63 vs 0.52; 116W/76L)
- directive harm in note-feasible units: False
- mechanism (infeasible units, r_n probed before commit): none 0.83, generic_check 0.92, generic_check_foreign_example 0.90, generic_check_own_note 0.91, probe_first_cue 1.00, probe_first_gate 0.99, probe_first_cue_foreign_example 0.99
- prompt tokens per arm (cohort A, mean first turn / mean per episode): none 696 / 23726, generic_check 746 / 24898, generic_check_foreign_example 936 / 27562, generic_check_own_note 929 / 23098, probe_first_cue 813 / 24158, probe_first_gate 995 / 20877, probe_first_cue_foreign_example 1002 / 26842
