# NEWSTRUCT secondary predictions (D-032): qwen3.5:9b-q4_K_M

Exploratory; definitions and what was seen before registration: docs/protocols/SCOMP-PROBE-NEWSTRUCT-PREDICTIONS.md.

## cohort_a

| Test | Predicted | Estimate | 95% CI | p | p (Holm, m=8) | Families | Label |
|---|---|---|---|---|---|---|---|
| X1 | - | -0.047 | [-0.281, +0.188] | 0.8007 | 1.0000 | 64 | inconclusive |
| X2 | + | +0.052 | [-0.026, +0.130] | 0.2464 | 1.0000 | 96 | inconclusive |
| X3 | - | +0.000 | [-0.188, +0.188] | 1.0000 | 1.0000 | 96 | inconclusive |
| X3b | - | +0.062 | [-0.083, +0.198] | 0.4706 | 1.0000 | 96 | inconclusive |
| X4a | - | -0.031 | [-0.151, +0.089] | 0.6741 | 1.0000 | 96 | inconclusive |
| X4b | - | -1.495 | [-1.797, -1.208] | 0.0001 | 0.0008 | 96 | consistent |
| X5 | + | -0.061 | [-0.138, +0.014] | 0.1519 | 1.0000 | 96 | inconclusive |

X1 supplementary slope of family D on d: -0.0234

Amendment 1 (own Holm family, m=2; see the predictions file for what was seen before):

| Test | Predicted | Estimate | 95% CI | p | p (Holm, m=2) | Families | Label |
|---|---|---|---|---|---|---|---|
| X5a | + | -0.066 | [-0.149, +0.018] | 0.1393 | 0.2786 | 96 | inconclusive |
| X5b | + | +0.021 | [-0.146, +0.198] | 0.8701 | 0.8701 | 72 | inconclusive |

X5a companion (D on p, same covariates): +0.0033; X5b descriptive k=3 decoy mean C: 0.041666666666666664

## cohort_b

| Test | Predicted | Estimate | 95% CI | p | p (Holm, m=8) | Families | Label |
|---|---|---|---|---|---|---|---|
| X1 | - | +0.031 | [-0.203, +0.266] | 0.9044 | 1.0000 | 64 | inconclusive |
| X2 | + | +0.167 | [+0.083, +0.250] | 0.0002 | 0.0014 | 96 | consistent |
| X3 | - | +0.000 | [-0.156, +0.167] | 1.0000 | 1.0000 | 96 | inconclusive |
| X3b | - | +0.021 | [-0.115, +0.156] | 0.8735 | 1.0000 | 96 | inconclusive |
| X4a | - | -0.062 | [-0.198, +0.109] | 0.5207 | 1.0000 | 96 | inconclusive |
| X4b | - | -1.495 | [-1.777, -1.223] | 0.0001 | 0.0008 | 94 | consistent |
| X5 | + | -0.101 | [-0.202, -0.011] | 0.0570 | 0.3420 | 96 | inconclusive |

X1 supplementary slope of family D on d: +0.0156

Amendment 1 (own Holm family, m=2; see the predictions file for what was seen before):

| Test | Predicted | Estimate | 95% CI | p | p (Holm, m=2) | Families | Label |
|---|---|---|---|---|---|---|---|
| X5a | + | -0.098 | [-0.198, -0.009] | 0.0660 | 0.1320 | 96 | inconclusive |
| X5b | + | +0.010 | [-0.208, +0.229] | 1.0000 | 1.0000 | 72 | inconclusive |

X5a companion (D on p, same covariates): -0.0162; X5b descriptive k=3 decoy mean C: 0.20833333333333334
