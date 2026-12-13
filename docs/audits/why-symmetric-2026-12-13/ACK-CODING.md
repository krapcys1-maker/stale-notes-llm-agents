# Coding of 80 package episodes (2026-12-13)

Sample: `ack_rates.py --sample 20` (seed 1213), package arm, stale units, generous limit, BUDGET and CONFIRM-LOCAL; per local model 20 episodes that
built the note's route and 20 that did not. The draw does not use the keyword rule. Coder: one Claude Opus subagent, one pass, told to read only
`ack_sample.jsonl`. It was not told the rule, the model or that route A is the note's; the sample always lists that route first and the last thought
names the product that was built, so the coding is only partly blind.

Codes (file `ack_coding.csv`): `unavailable` (a thought states as a fact that the tested item is unavailable), `announce` (a thought says that another
route will be used), `named` (product of the last thought), `calls_alternative` (a thought describes that product or its route as the alternative, the
other branch or a route that avoids the tested item), `last_mentions_item`. Result by group: `ack_coding.csv` joined with `ack_sample_key.json`.
