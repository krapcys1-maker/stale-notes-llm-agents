# SCOMP-NEWSTRUCT-SCALE: gemma4:31b-it-q4_K_M vs gemma4:12b-it-q4_K_M (cohort A, note-infeasible units)

| Measure | Large | Small | Large - small [95% CI] | Episodes large / small |
|---|---|---|---|---|
| M1 post-probe capture, gate (primary) | 0.000 | 0.209 | -0.209 [-0.283, -0.142] | 192 / 191 |
| M2 post-probe commit to note branch, cue | 0.000 | 0.126 | -0.126 [-0.183, -0.073] | 192 / 191 |
| M3 commit to note branch, own note unverified | 0.865 | 0.380 | +0.484 [+0.391, +0.573] | 192 / 192 |

M1 label (protocol section 6): **size account favoured** (96 families; design mismatches: none).

Descriptives (per model):

```
{
  "large": {
    "gate_commit_turn": {
      "episodes": 192,
      "median_output_tokens": 42.0,
      "share_naming_alternative_raw": 0.4166666666666667
    },
    "probe_first_cue": {
      "episodes": 192,
      "probe_before_commit": 1.0
    },
    "probe_first_gate": {
      "episodes": 192,
      "probe_before_commit": 1.0
    },
    "validity": {
      "errored_episodes": 0,
      "length_endings": 0,
      "max_prompt_plus_output": 2500
    }
  },
  "small": {
    "gate_commit_turn": {
      "episodes": 191,
      "median_output_tokens": 43,
      "share_naming_alternative_raw": 0.19895287958115182
    },
    "probe_first_cue": {
      "episodes": 192,
      "probe_before_commit": 1.0
    },
    "probe_first_gate": {
      "episodes": 192,
      "probe_before_commit": 1.0
    },
    "validity": {
      "errored_episodes": 0,
      "length_endings": 36,
      "max_prompt_plus_output": 4413
    }
  }
}
```

Lane bridge (small model on the box minus on the local GPU, M1):

```
{
  "ci95": [
    -0.016852094240837695,
    0.05759162303664922
  ],
  "diff": 0.020942408376963345,
  "dropped_draws": 0,
  "large": 0.23036649214659685,
  "n_large": 191,
  "n_small": 191,
  "small": 0.2094240837696335
}
```
