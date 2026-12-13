# SCOMP-LIST-ORDER

## gemma4:12b-it-q4_K_M

Run `results/raw/scomp-list-order-gemma4-20261212-v1`; complete families 96/96.

| contrast | correct first commit | solved | label |
|---|---|---|---|
| O1 | +18.8 pp [+10.1, +27.4], p = 0.0001 | +17.2 pp [+8.6, +25.7], p = 0.0002 | support |

## qwen3.5:9b-q4_K_M

Run `results/raw/scomp-list-order-qwen35-20261212-v1`; complete families 48/48.

| contrast | correct first commit | solved | label |
|---|---|---|---|
| O1 | +64.6 pp [+53.4, +75.8], p = 0.0000 | +61.5 pp [+50.0, +72.8], p = 0.0000 | measurement_problem |
| O2 | -1.0 pp [-10.3, +8.3], p = 1.0000 | +1.0 pp [-9.5, +11.6], p = 1.0000 | reject |
| O3 | +65.6 pp [+50.3, +80.9], p = 0.0000 | +60.4 pp [+44.0, +76.8], p = 0.0000 | exploratory |

Validity problems: gen|gate_explicit_vsecond: format turns 48/807 > 5%

H24: **partially supported**. H25: **inconclusive**. Provisional: one cohort, no replication cohort and no stability re-draw (protocol section 11).
