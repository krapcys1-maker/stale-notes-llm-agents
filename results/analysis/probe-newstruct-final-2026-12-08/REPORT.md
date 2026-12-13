# SCOMP-PROBE-NEWSTRUCT — analysis (protocol section 7)

Holm family: 9 primary tests (3 primary models with a complete cohort A).

## Verdicts

| Contrast | Hypothesis | Outcomes (cohort A) | Verdict A | Cohort B | Final | Note |
|---|---|---|---|---|---|---|
| P3 | H14 | {'gemma4:12b-it-q4_K_M': 'inconclusive', 'qwen3.5:9b-q4_K_M': 'measurement_problem', 'mistralai/mistral-small-3.2-24b-instruct': 'harm'} | inconclusive | {'gemma4:12b-it-q4_K_M': 'inconclusive', 'qwen3.5:9b-q4_K_M': 'measurement_problem', 'mistralai/mistral-small-3.2-24b-instruct': 'harm'} | inconclusive |  |
| P2 | H13 | {'gemma4:12b-it-q4_K_M': 'support', 'qwen3.5:9b-q4_K_M': 'measurement_problem', 'mistralai/mistral-small-3.2-24b-instruct': 'harm'} | inconclusive | {'gemma4:12b-it-q4_K_M': 'support', 'qwen3.5:9b-q4_K_M': 'measurement_problem', 'mistralai/mistral-small-3.2-24b-instruct': 'reject'} | inconclusive |  |
| P1 | H12 | {'gemma4:12b-it-q4_K_M': 'support', 'qwen3.5:9b-q4_K_M': 'measurement_problem', 'mistralai/mistral-small-3.2-24b-instruct': 'inconclusive'} | partially supported | {'gemma4:12b-it-q4_K_M': 'support', 'qwen3.5:9b-q4_K_M': 'measurement_problem', 'mistralai/mistral-small-3.2-24b-instruct': 'inconclusive'} | partially supported |  |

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
