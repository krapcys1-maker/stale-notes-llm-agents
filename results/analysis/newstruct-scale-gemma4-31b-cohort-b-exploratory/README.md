# SCOMP-NEWSTRUCT-SCALE part B: cohort-B replication (exploratory)

The frozen script `analysis/newstruct_scale.py` reads cohort A only (protocol section 3: "The M1 label uses cohort A only,
even if B runs. B is a replication, reported beside it."). This replication reuses the script's own functions
(`per_family`, `compare`, `load`, `classify`) with one change: `eligible` selects `cohort_b` instead of `cohort_a`.
It is not a registered test.

Large: results/raw/scomp-probe-newstruct-gemma4-31b-20261207-v1 (part B finished 2026-12-11T06:29Z, 3168/3168, 0 errors).
Small: results/raw/scomp-probe-newstruct-gemma4-20261206-v1 (the same small run as the cohort-A analysis).

| Measure | Large | Small | Large - small [95% CI] | n large / small |
|---|---|---|---|---|
| M1 post-probe capture, gate | 0.000 | 0.242 | -0.242 [-0.316, -0.172] | 192 / 190 |
| M2 post-probe commit to note branch, cue | 0.000 | 0.179 | -0.179 [-0.249, -0.112] | 192 / 190 |
| M3 commit to note branch, own note unverified | 0.828 | 0.474 | +0.354 [+0.250, +0.453] | 192 / 192 |

Cohort A (frozen analysis, results/analysis/newstruct-scale-gemma4-31b-2026-12-08): M1 -0.209, M2 -0.126, M3 +0.484.
The replication has the same sign and a similar size on every measure.
