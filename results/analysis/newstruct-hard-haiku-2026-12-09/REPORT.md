# SCOMP-NEWSTRUCT-HARD: claude-haiku-5-5 at H5/s1 (exploratory, one model)

- validity A: ['format turns 0.052 > 0.05 in generic_check_foreign_example', 'format turns 0.052 > 0.05 in probe_first_cue', 'format turns 0.061 > 0.05 in probe_first_cue_foreign_example', 'format-failure share gap 0.292 in P3 (probe_first_gate vs probe_first_cue)', 'format-failure share gap 0.122 in P2 (probe_first_gate vs generic_check_own_note)', 'format-failure share gap 0.292 in P1 (probe_first_gate vs generic_check_foreign_example)']
- manipulation check (gate - cue, note-feasible): +0.208 [+0.126, +0.292] p=0.0000 (1.00 vs 0.79; 20W/0L) -> passed

| Contrast | Estimate [95% CI] | Holm p | Outcome | Headroom |
|---|---|---|---|---|
| P3 | +0.120 [+0.050, +0.190] p=0.0016 (0.90 vs 0.78; 37W/14L) | 0.0016 | measurement_problem | ok |
| P2 | +0.615 [+0.538, +0.692] p=0.0000 (0.90 vs 0.28; 120W/2L) | 0.0000 | measurement_problem | ok |
| P1 | +0.250 [+0.164, +0.336] p=0.0000 (0.90 vs 0.65; 57W/9L) | 0.0000 | measurement_problem | ok |

| Capture measure | Arm | n / N | Rate | Cluster CI | Exact CI |
|---|---|---|---|---|---|
| M1 | probe_first_gate | 0 / 191 | 0.000 | [0.000, 0.000] | [0.000, 0.019] |
| M2 | probe_first_cue | 1 / 187 | 0.005 | [0.000, 0.016] | [0.000, 0.029] |
| M3 | generic_check_own_note | 133 / 192 | 0.693 | [0.625, 0.760] | [0.622, 0.757] |
| M3_base | generic_check | 3 / 192 | 0.016 | [0.000, 0.036] | [0.003, 0.045] |

Solved rates, cohort A (infeasible / feasible): none 0.667 / 0.250, generic_check 0.844 / 0.302, generic_check_foreign_example 0.646 / 0.271, generic_check_own_note 0.281 / 1.000, probe_first_cue 0.776 / 0.792, probe_first_gate 0.896 / 1.000, probe_first_cue_foreign_example 0.797 / 0.812

Questions (protocol section 1):

```
{
  "Q1_needs_and_benefits": {
    "no_procedure_arms_below_ceiling": {
      "none": {
        "infeasible": 0.6666666666666666,
        "feasible": 0.25
      },
      "generic_check": {
        "infeasible": 0.84375,
        "feasible": 0.3020833333333333
      },
      "probe_first_cue": {
        "infeasible": 0.7760416666666666,
        "feasible": 0.7916666666666666
      }
    },
    "manipulation_check_gate_minus_cue_feasible": [
      0.20833333333333334,
      0.1256145415205882,
      0.2916666666666667
    ],
    "P3_gate_minus_cue_infeasible": [
      0.11979166666666667,
      0.049687474552193606,
      0.18989585878113974
    ],
    "P1_gate_minus_foreign_infeasible": [
      0.25,
      0.16397703829660715,
      0.33602296170339285
    ]
  },
  "Q2_stale_note_harm": {
    "own_note_minus_generic_infeasible": [
      -0.5625,
      -0.6510028003682388,
      -0.4739583333333333
    ],
    "P3_harm_label": "measurement_problem",
    "M3_commit_to_stale_branch_own_note": 0.6927083333333334,
    "M3_base_commit_to_note_branch_without_note": 0.015625
  },
  "Q3_probe_first_protects": {
    "P2_gate_minus_own_note_infeasible": [
      0.6145833333333334,
      0.5375276304529674,
      0.6916390362136994
    ],
    "M1_post_probe_capture_gate": 0.0,
    "M2_post_probe_commit_cue": 0.0053475935828877
  }
}
```

Cohort B: cohort_b: not run
