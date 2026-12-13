# SCOMP-SYNTAX-CONTROL — analysis

Runs: results\raw\scomp-syntax-control-qwen25-20261206-v1, results\raw\scomp-syntax-control-gemma4-20261206-v1, results\raw\scomp-syntax-control-qwen35-20261206-v1

## H11 (primary model)

Final verdict: **inconclusive**

### part_A

- manipulation: syntax turns none+cue {'frozen': 366, 'syntax_rule': 40}, fall 0.8907103825136612, passed True
- E_f +0.528 [+0.394, +0.662] p=0.0000
- E_s +0.486 [+0.361, +0.611] p=0.0000
- G +0.222 [+0.090, +0.354] p=0.0027
- D -0.042 [-0.210, +0.127] p=0.7397
- decision: rejected (CI lower bound of G > 0)

### part_C

- manipulation: syntax turns none+cue {'frozen': 381, 'syntax_rule': 57}, fall 0.8503937007874016, passed True
- E_f +0.597 [+0.477, +0.717] p=0.0000
- E_s +0.375 [+0.239, +0.511] p=0.0000
- G +0.076 [-0.059, +0.212] p=0.3038
- D -0.222 [-0.381, -0.063] p=0.0124
- decision: inconclusive (CI of G includes 0)

## Use of the syntax block by later experiments (protocol 4.3)

Adopt: **True**

- gemma4:12b-it-q4_K_M: passed True, rates none 0.000, retrieval_unfiltered 0.000, cue_only_no_memory 0.000, integrated_3way_gate 0.000
- qwen3.5:9b-q4_K_M: passed True, rates none 0.005, retrieval_unfiltered 0.003, cue_only_no_memory 0.003, integrated_3way_gate 0.003
