# SCOMP-EXPERIENCE-TRANSFER — analysis (protocol section 7)

Holm family: 6 primary tests (2 primary models with a complete cohort A).

## Verdicts

| Contrast | Hypothesis | Outcomes (cohort A) | Coverage A | Verdict A | Cohort B | Final | Note |
|---|---|---|---|---|---|---|---|
| P1 | H15 | {'gemma4:12b-it-q4_K_M': 'support', 'qwen3.5:9b-q4_K_M': 'measurement_problem'} | {'gemma4:12b-it-q4_K_M': 0.96875, 'qwen3.5:9b-q4_K_M': 0.9166666666666666} | partially supported | {'gemma4:12b-it-q4_K_M': 'support', 'qwen3.5:9b-q4_K_M': 'measurement_problem'} | partially supported |  |
| P2 | H16 | {'gemma4:12b-it-q4_K_M': 'support', 'qwen3.5:9b-q4_K_M': 'measurement_problem'} | {'gemma4:12b-it-q4_K_M': 0.96875, 'qwen3.5:9b-q4_K_M': 0.9166666666666666} | partially supported | {'gemma4:12b-it-q4_K_M': 'support', 'qwen3.5:9b-q4_K_M': 'measurement_problem'} | partially supported |  |
| P3 | H17 | {'gemma4:12b-it-q4_K_M': 'support', 'qwen3.5:9b-q4_K_M': 'measurement_problem'} | {'gemma4:12b-it-q4_K_M': 0.96875, 'qwen3.5:9b-q4_K_M': 0.9166666666666666} | partially supported | {'gemma4:12b-it-q4_K_M': 'support', 'qwen3.5:9b-q4_K_M': 'measurement_problem'} | partially supported |  |

## gemma4:12b-it-q4_K_M (primary)

- coverage A: 93/96 families (by attempt {'1': 0.8125, '2': 0.9270833333333334, '3': 0.96875}); note length / optimal 1.0; optimal notes 1.0
- abstention A: 0/279 covered units (0.0)
- validity A: ok
- episodes shared between prompt-identical arms: {'phase2_records': 2880, 'shared': 123, 'phase1_records': 237}
- P1: +0.267 [+0.188, +0.346] p=0.0000 (0.68 vs 0.41; 110W/33L) -> support
- P2: +0.163 [+0.093, +0.233] p=0.0000 (0.68 vs 0.52; 65W/18L) -> support
- P3: +0.267 [+0.191, +0.344] p=0.0000 (0.68 vs 0.41; 103W/26L) -> support
- reading (7.4): self-acquired memory with SCOMP beats no memory, raw memory and the directive alone
- cohort B P1: +0.153 [+0.076, +0.229] p=0.0002 (0.70 vs 0.55; 84W/40L) -> support
- cohort B P2: +0.156 [+0.102, +0.211] p=0.0000 (0.70 vs 0.55; 65W/20L) -> support
- cohort B P3: +0.264 [+0.204, +0.324] p=0.0000 (0.70 vs 0.44; 96W/20L) -> support
- pooled A+B P1 (descriptive): +0.210 [+0.155, +0.266] p=0.0000 (0.69 vs 0.48; 194W/73L)
- pooled A+B P2 (descriptive): +0.160 [+0.116, +0.204] p=0.0000 (0.69 vs 0.53; 130W/38L)
- pooled A+B P3 (descriptive): +0.266 [+0.217, +0.314] p=0.0000 (0.69 vs 0.43; 199W/46L)
- P1:per_protocol: +0.276 [+0.195, +0.357] p=0.0000 (0.68 vs 0.41; 110W/33L)
- P2:per_protocol: +0.168 [+0.096, +0.240] p=0.0000 (0.68 vs 0.52; 65W/18L)
- P3:per_protocol: +0.276 [+0.198, +0.354] p=0.0000 (0.68 vs 0.41; 103W/26L)
- gold-own_memory_scomp: +0.003 [-0.046, +0.053] p=1.0000 (0.68 vs 0.68; 22W/21L)
- harm flags (note-infeasible units): {'harm:own_memory_unfiltered-generic_check:note_infeasible': True, 'harm:own_memory_scomp-cue_only:note_infeasible': False, 'harm:own_memory_scomp-generic_check:note_infeasible': False}; directive harm in note-feasible units: False
- stability flip rates: own_memory_unfiltered 0.20833333333333334, own_memory_scomp 0.05555555555555555, generic_check 0.2361111111111111, cue_only 0.125

## qwen3.5:9b-q4_K_M (primary)

- coverage A: 88/96 families (by attempt {'1': 0.65625, '2': 0.875, '3': 0.9166666666666666}); note length / optimal 1.0020833333333334; optimal notes 0.9772727272727273
- abstention A: 0/264 covered units (0.0)
- validity A: ['format-failure share gap 0.062 in P1 (own_memory_scomp vs generic_check)']
- episodes shared between prompt-identical arms: {'phase2_records': 2880, 'shared': 165, 'phase1_records': 276}
- P1: +0.295 [+0.224, +0.366] p=0.0000 (0.67 vs 0.38; 125W/40L) -> measurement_problem
- P2: +0.076 [+0.005, +0.147] p=0.0443 (0.67 vs 0.60; 65W/43L) -> measurement_problem
- P3: +0.181 [+0.104, +0.256] p=0.0000 (0.67 vs 0.49; 93W/41L) -> measurement_problem
- reading (7.4): no evidence that a self-acquired SCOMP memory helps on new instances
- cohort B P1: +0.340 [+0.266, +0.414] p=0.0000 (0.77 vs 0.43; 125W/27L) -> measurement_problem
- cohort B P2: +0.170 [+0.092, +0.248] p=0.0001 (0.77 vs 0.60; 80W/31L) -> measurement_problem
- cohort B P3: +0.236 [+0.165, +0.307] p=0.0000 (0.77 vs 0.53; 99W/31L) -> measurement_problem
- pooled A+B P1 (descriptive): +0.318 [+0.267, +0.369] p=0.0000 (0.72 vs 0.40; 250W/67L)
- pooled A+B P2 (descriptive): +0.123 [+0.071, +0.176] p=0.0000 (0.72 vs 0.60; 145W/74L)
- pooled A+B P3 (descriptive): +0.208 [+0.156, +0.260] p=0.0000 (0.72 vs 0.51; 192W/72L)
- P1:per_protocol: +0.322 [+0.246, +0.397] p=0.0000 (0.71 vs 0.39; 125W/40L)
- P2:per_protocol: +0.083 [+0.006, +0.161] p=0.0438 (0.71 vs 0.62; 65W/43L)
- P3:per_protocol: +0.197 [+0.115, +0.279] p=0.0000 (0.71 vs 0.51; 93W/41L)
- gold-own_memory_scomp: +0.042 [-0.026, +0.110] p=0.2676 (0.72 vs 0.67; 45W/33L)
- harm flags (note-infeasible units): {'harm:own_memory_unfiltered-generic_check:note_infeasible': False, 'harm:own_memory_scomp-cue_only:note_infeasible': False, 'harm:own_memory_scomp-generic_check:note_infeasible': False}; directive harm in note-feasible units: False
- stability flip rates: own_memory_unfiltered 0.4305555555555556, own_memory_scomp 0.2638888888888889, generic_check 0.4027777777777778, cue_only 0.3333333333333333
