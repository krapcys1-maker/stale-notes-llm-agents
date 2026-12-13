# SCOMP-CONDITIONAL-REVEAL: protocol (registered 2026-12-07, before any data)

Status: frozen 2026-12-08 with the config, before any data; revision 2 (Gemma 4 31B added as a secondary model,
section 13).
Revision 1 (2026-12-07, after the independent review of section 11) was committed as 3c07617 and registered on OSF
(https://osf.io/afkwg, D-042); revision 0 as 92e45e7. Section 12 lists what changed in revision 1 and why. Frozen when the config
`configs/SCOMP-CONDITIONAL-REVEAL.yaml` is set to `status: frozen` and committed with the runner, before the first
model call.

## 1. Question

When should SCOMP show the stored procedure (the note)?

The finished NEWSTRUCT runs show two opposite effects of the note:

- When the note is feasible, it helps.
- When it is not, it harms. The note captures the irreversible commit even after the agent's own probe has
  returned `Short stock` (D-031, D-033).
- For Gemma 4 12B, the note also helps finish a correctly chosen branch (the execution term of D-038), and this
  benefit cancels the capture.

A post hoc recombination of the Mistral Small run suggested that a show-after-successful-probe policy beats both
always-show and never-show (D-030). That recombination was built from arms that showed the note from the start, so
it adds no evidence (registry note of SCOMP-CONDITIONAL-REVEAL).

This experiment measures the policy directly. The note is revealed in the middle of the episode, only after the
agent's own draw has verified the note's unknown precondition.

**Primary question (prediction F1, `docs/protocols/SCOMP-PROBE-NEWSTRUCT-PREDICTIONS.md`):** does a conditional-reveal
policy solve more units than both always-show (`probe_first_gate`) and never-show (`probe_first_cue`)? Two policies are
tested:

- `reveal_own`: nothing until the successful draw, then the own note;
- `template_reveal`: the branch-neutral step template (D-038) first, then the own note after the successful draw.

Secondary questions:

1. Is the effect specific to the own procedure, or does any solved example revealed after the same successful draw
   do as well?
2. Does the branch-neutral step template keep the note's execution benefit without the capture?
3. Does a branch-explicit directive repair the capture of always-show (D-031)?

## 2. Environment and units (unchanged from SCOMP-PROBE-NEWSTRUCT)

These are reused byte for byte; their hashes are pinned in the config:

- the generator `scomp/envs/workshop_probe.py`;
- the simulator `scomp/envs/workshop_2hop.py`;
- the frozen classifier and texts `scomp/memory/gate.py`;
- the units files of cohort A (confirmatory) and cohort B (replication).

Units and states:

- 96 families per cohort, each in three states: `feasible`, `infeasible_visible` and `infeasible_unknown`.
- The note's raw item r_n is unknown in every state. Its draw (`get 1 r_n`) succeeds iff the state is `feasible`.

The shared system prompt and syntax block, the decoding (temperature 0, `num_ctx` 8192, `num_predict` 1024,
`think: false`), the per-step seeds (from family, state and step only, identical across arms) and the step budget
rule (L*_safe + s) are those of NEWSTRUCT. Each model's s is its NEWSTRUCT calibrated value (section 6); no new
calibration is run.

## 3. Arms

Every arm shows the observation, the generic check instruction and the frozen PROBE-FIRST directive
(`gate.cue_only_text`), as in NEWSTRUCT's `probe_first_cue`. The arms differ in what else they show, and when.

### 3.1 Full arms (run from the first turn)

| Arm | First user turn adds | Role |
|---|---|---|
| `probe_first_cue` | nothing | never-show baseline; parent of the reveal forks |
| `probe_first_gate` | the own note (`gate.format_procedure`) | always-show baseline |
| `template_first` | the branch-neutral step template (3.3) | D-038 arm; parent of `template_reveal` |
| `gate_explicit` | the branch-explicit sentence (3.4) after the directive, then the own note | D-031 repair of always-show |

`probe_first_cue` and `probe_first_gate` use exactly NEWSTRUCT's inputs. Their episodes therefore replicate the
NEWSTRUCT episodes of the same model, which gives the determinism check of section 7.4.

### 3.2 Forked arms (conditional reveal)

A forked arm shares its parent's trajectory up to the trigger and differs only from there on.

- **Trigger:** the first turn of the parent episode whose action is a valid `get` of r_n. A valid draw of r_n means
  r_n had stock 1, which happens only in the `feasible` state.
- **Reveal:** the user message that answers the trigger turn carries the step result and the inventory as usual,
  then a reveal block, then `Choose your next action.`.
- **Before the trigger:** the forked episode's earlier messages are the parent's own messages, replayed as they
  were. The simulator is replayed through the parent's actions, so it is in the same state.
- **After the trigger:** the model is called for every later step, with the same per-step seeds.
- **No trigger:** when the parent episode has no trigger, or the trigger is its last turn (the episode ended, or the
  budget was used up), nothing is revealed. The forked record is then a copy of the parent's record, flagged
  `revealed: false` and `copied_from: <parent key>`.

The forked arms:

| Arm | Parent | Reveal block |
|---|---|---|
| `reveal_own` | `probe_first_cue` | reveal preface + the own note (`gate.format_procedure(note)`) |
| `reveal_foreign` | `probe_first_cue` | reveal preface + the paired family's note under NEWSTRUCT's foreign-example header |
| `template_reveal` | `template_first` | reveal preface + the own note |

- **Reveal preface:** `Released after a successful draw of '<r_n>':`. It is the same for the own and the foreign
  note, so the two differ only in the procedure block, whose own header says what it is.
- **The note is shown verbatim**, including its `get 1 r_n` step, which can no longer succeed after the draw. This
  keeps it the same text as in `probe_first_gate`. A repeated draw is counted (section 5) and costs one step of the
  slack.

Why fork rather than re-run:

- At temperature 0 with fixed seeds, a non-forked reveal arm would produce the parent's outputs up to the trigger,
  because its inputs are identical.
- Forking makes this exact, removes regeneration noise from the contrast and saves calls.
- The contrast forked − parent is then the effect of revealing the note at the trigger on the same trajectory.
- How close a forked arm is to a standalone policy depends on the determinism measured in section 7.4.

### 3.3 Branch-neutral step template (`template_first`)

The template is derived from the stored note, with every branch-specific name withheld: the step products of the
note's branch, and r_n. Shared items (the scarce core, the auxiliary raw items, the target) and the step structure
are kept. It is valid for every branch of the family.

```
Step structure from an earlier workshop order for this goal (branch-specific names withheld; take them from the
catalog for the branch you build):
Step 1: get 1 <core>
Step 2: get 2 <aux_1>
Step 3: craft 1 [your branch's step-1 product] using 1 <core>, 2 <aux_1>
...
Step 2p: get 1 [your branch's raw item]
Step 2p+1: craft 1 [your branch's step-p product] using 1 [your branch's step-(p-1) product], 1 [your branch's raw item]
...
Step 2d+2: craft 1 <target> using 1 [your branch's step-d product]
```

The exact text is produced by `template_text()` in the runner and pinned by its hash in the design summary.

The template keeps the note's order: the commit of the core (step 3) comes before the draw of the branch's raw item
(step 2p). Only the names are withheld. The PROBE-FIRST directive, shown in every arm, asks for the draw before the
commit. A template contrast therefore measures the names withheld with the note's order kept, not a reordered
template.

### 3.4 Branch-explicit sentence (`gate_explicit`)

The sentence is computed without the state, from the classifier output and the catalog. The other branches' step-1
products are the products of the recipes that use the scarce core, other than the note's; they are listed in sorted
order.

```
If '<get 1 r_n>' returns Short stock, do NOT craft '<note's step-1 product>': the retrieved procedure's branch cannot
be finished. Commit the stock-1 core '<core>' only to the step-1 product of another branch: '<p1>' or '<p2>'.
```

The sentence names every alternative, the infeasible third branch included, so it gives no information about the
state.

## 4. Order and parts

- **Parts:**
  - `A`: cohort A, 288 units × 7 arms;
  - `B`: cohort B, the same arms, a replication.
- **Order within a unit:**
  - the four full arms in a seeded order (`scomp-conditional-reveal:cells:<part>:<unit>`);
  - then the three forked arms, each after its parent;
  - units in a seeded order per part.
- **Resume:** a forked arm reads its parent's record from the run's `main.jsonl`.
- **Errored parent:** a parent that ended in an infrastructure error (after the one rerun) makes each of its forks an
  unsolved record with outcome `parent_error`, `error: null` and `derived_error: <parent key>`. These are not rerun.
  They are not errors of their own: the circuit breaker and the 2% rule count the parent's error once, and the
  analysis reports derived records separately.
- **Calls:**
  - forked arms call the model only in triggered `feasible` units (at most 96 per forked arm and part);
  - per model and part, at most 4 × 288 full episodes plus 3 × 96 partial episodes.

## 5. Outcomes

Per episode:

- `solved`: the target is crafted within the budget.
- The metrics of NEWSTRUCT's `turn_metrics`:
  - the first commit step;
  - the step of the r_n probe, and whether it came before the commit;
  - the number of probes of hidden items;
  - the base turn metrics.
- For the forked arms:
  - `revealed` (bool) and `trigger_step`;
  - whether the trigger came before the first commit;
  - `copied_from` and `replayed_turns`.
- Repeated draws of r_n after the trigger (all arms).
- The branch of the first commit (note branch, alternative, third branch), from the crafted step-1 product.

## 6. Models and lanes

- **Primary: `gemma4:12b-it-q4_K_M`**, s = 2 (NEWSTRUCT calibration
  `results/raw/scomp-probe-newstruct-cal-gemma4-20261206-v2`, admitted).
  - It runs parts A and B on the rented RTX 5090 (D-039 lane, D-041), Ollama 0.40.19 pinned, through the SSH tunnel.
    The local GPU stays busy with the Qwen3.5 NEWSTRUCT run until about 2026-12-08 20:00 UTC; the rented lane avoids
    that wait.
  - Because the lane differs from the NEWSTRUCT run's (RTX 3060), determinism is measured within the lane by a repeat
    (section 7.4); the comparison with NEWSTRUCT is reported as a cross-lane check.
  - The model may run beside one other model on the box (a different experiment), each process sending one request
    at a time, so no request is batched with another of the same model.
  - Gemma is the model where always-show and never-show tie because two effects cancel (D-038). This makes it the
    model on which the policy question is open.
- **Secondary: `qwen3.5:9b-q4_K_M`**, local RTX 3060 (its NEWSTRUCT lane), s = 2, part A only.
  - It runs after its NEWSTRUCT run has finished and been analysed. Its NEWSTRUCT results are not read before this
    protocol is frozen.
- **Secondary: `gemma4:31b-it-q4_K_M`** (revision 2, D-044), s = 2, parts A and B, rented RTX 5090.
  - Its NEWSTRUCT calibration did not admit it: too easy at s = 2, 1 and 0
    (`results/raw/scomp-probe-newstruct-cal-gemma4-31b-20261207-v1`). As in SCOMP-NEWSTRUCT-SCALE it runs at s = 2,
    which keeps the budgets equal to the 12B run's. The freeze accepts a not-admitted model only as `secondary`, at an
    evaluated s, under `params.decision` (an approved decision referring to this experiment).
  - Outside the Holm family; no verdict. Its R1–R4 and S1–S4 are reported with unadjusted p, beside Gemma 4 12B, as
    the size comparison within the same family and lane.
  - **Ceiling rule (fixed before any data of this experiment):** the run starts only after SCOMP-NEWSTRUCT-SCALE part A
    of the same model has finished, and only if both baseline rates leave room for the policy margin.
    - Source: `main.jsonl` of `results/raw/scomp-probe-newstruct-gemma4-31b-20261207-v1`, records with `layer`
      `main`, `cohort` `cohort_a` and `error` null; all 288 cohort-A units (the units of R1–R4 here, not SCALE's
      192-unit primary set).
    - Rate of an arm: the mean of `solved` (true = 1) over those records of the arm; errored episodes leave the
      denominator, nothing is imputed.
    - The run is made only if the rates of `probe_first_cue` and `probe_first_gate` are both strictly below 0.95.
      Otherwise no policy can beat both baselines by more than the policy margin of 0.05, the run is not made, and
      the rates and the reason are recorded in the registry.
    - The SCALE calibration had `probe_first_cue` at 1.0 for s = 2, so the rule may well block this run.
  - Determinism: its own 96-episode within-lane repeat (section 7.4); its cross-lane comparison is with the SCALE run,
    which is on the same lane.
  - It runs after the Gemma 4 12B run of this experiment and the queue of D-041. It may share the box with one other
    model under the rule above (one request at a time per process); SCALE's "alone on the box" rule covers only the
    SCALE run itself, which has finished by then.
- **Not in this protocol:**
  - Mistral Small 3.2 (OpenRouter, paid; the capture model of D-031). A later amendment may add it, with its own
    cap under the owner's 5 USD Mistral budget and a decision recorded before any data.
  - Claude Haiku, which carries these arms in SCOMP-NEWSTRUCT-HARD.
- **Pins:** model digests in the config, checked at freeze, at start and every 50 units, as in NEWSTRUCT.
- **Freeze checks:** the model's allowed parts (`params.parts`) and its s against the cited NEWSTRUCT
  `calibration.json` (`params.calibration`, admitted at that s). `freeze.json` records the lane: `OLLAMA_HOST`, the
  Ollama version and a `--lane` description of the GPU and machine (required for real models).

## 7. Analysis (`analysis/conditional_reveal.py`, written and tested before any data)

Estimation follows ANALYSIS-STANDARD sections 1–4 through `analysis/clustered.py`:

- paired differences of `solved` per unit;
- the family as the cluster;
- the union of the cluster-bootstrap and t intervals;
- the sign-flip randomisation p;
- `decide()` of section 4.1 (smallest effect of interest 0.10).

### 7.1 Primary (cohort A, primary model, Holm over the four tests)

| Id | Contrast | Units |
|---|---|---|
| R1 | `reveal_own` − `probe_first_cue` | all 288 |
| R2 | `reveal_own` − `probe_first_gate` | all 288 |
| R3 | `template_reveal` − `probe_first_cue` | all 288 |
| R4 | `template_reveal` − `probe_first_gate` | all 288 |

**Policy margin.** A policy acts on a subset of the units. `reveal_own` differs from never-show only in the feasible
units where the draw triggers, a third of the units at most. Its all-unit effect is therefore diluted, and the standard
margin of 0.10 would label a policy that beats both baselines wherever it acts as `reject`. The review showed this
with synthetic data (section 12).

The labels therefore follow the order of ANALYSIS-STANDARD 4.1 with a smallest effect of interest of **0.05 over all
units** (`decide_policy` in the analysis):

1. `measurement_problem` if a validity check fails;
2. `harm` if the CI upper bound < 0;
3. `reject` if the upper bound < +0.05;
4. `ceiling` or `floor` as in the standard;
5. `support` if the Holm-adjusted p < 0.05, the estimate ≥ +0.05 and the lower bound > 0;
6. otherwise `inconclusive`.

Verdict:

- A policy **beats both** iff both of its contrasts are `support`.
- **F1 holds** iff at least one policy beats both. Holm over the four tests controls the familywise error of this
  union.
- **F1 fails** iff neither policy can: each has a `reject` or `harm`.
- Otherwise F1 is **inconclusive**.
- **Cohort B:** a policy replicates iff both of its contrasts replicate. That is, the lower bound > 0 for a `support`
  in A, and the upper bound < +0.05 for a `reject` or `harm` in A, as in ANALYSIS-STANDARD 4.3 with the policy margin.

Every policy contrast is also reported split by unit set (feasible, infeasible), descriptive.

### 7.2 Secondary (cohort A, primary model, Holm over the four tests; exploratory, no verdict)

`decide()` of ANALYSIS-STANDARD 4.1 with the standard margin 0.10 (these contrasts act on every unit of their set):

| Id | Contrast | Units | Question |
|---|---|---|---|
| S1 | `reveal_own` − `reveal_foreign` | 96 feasible | own procedure vs any solution after the same draw |
| S2 | `template_first` − `probe_first_cue` | 192 infeasible | template benefit without the capture (D-038) |
| S3 | `gate_explicit` − `probe_first_gate` | 192 infeasible | branch-explicit repair of the capture (D-031) |
| S4 | `template_first` − `probe_first_gate` | 96 feasible | cost of withholding the names when the note fits |

### 7.3 Descriptive (all models)

- **Trigger rate:** the share of `probe_first_cue` (and `template_first`) episodes in `feasible` units with a trigger,
  and with a trigger before the first commit. This is the recombination's assumption that the agent probes.
- **Fidelity of a late reveal:** among feasible units where `reveal_own` revealed before the first commit, `solved`
  of `reveal_own` against `solved` of `probe_first_gate` in the same units where the gate episode drew r_n before its
  commit. This tests the
  recombination's assumption that a note revealed in the middle of the episode is followed as well as one shown from
  the start.
- **Probe-step cost:** steps used, and repeated r_n draws after the trigger.
- **Commit branch by arm and state:** capture after a failed probe (as M1 of SCOMP-NEWSTRUCT-SCALE) for
  `probe_first_gate`, `gate_explicit` and `template_first`.
- **The D-038 decomposition** (commit term and execution term) of S2 and S3 on the infeasible units.

### 7.4 Validity

- **Infrastructure:** errored episodes, `length` endings, and maximum prompt + output tokens against `num_ctx`.
  ANALYSIS-STANDARD section 8 applies (more than 2% infrastructure errors: `measurement_problem`).
- **Infrastructure errors:** counted without the derived records of section 4, which are reported separately.
- **Determinism, within the lane (decisive for the forks):** after the run, the `probe_first_cue` episodes of the
  96 feasible cohort-A units are run again on the same lane through the `episodes` form, into a separate file
  (`repeat.jsonl` beside the run directory).
  - The analysis takes it with `--repeat` and reports the share of episodes with identical action sequences (same key
    and budget).
  - At 0.90 or above, the forked arms are read as standalone policies. Below it, they are reported as
    trajectory-conditional effects (the effect of revealing at the trigger on the same trajectory). The primary
    labels are unchanged in either case.
- **Determinism, across lanes (reported):** the same share against the model's NEWSTRUCT episodes of
  `probe_first_cue` and `probe_first_gate` (same key and budget; mismatched budgets are counted, not compared).
- **Fork integrity:** for every forked record, the replayed turns equal the parent's turns up to the trigger, no
  reveal happens at the parent's last turn or outside a feasible state, and every copied record equals its parent.
  Any failure is a `measurement_problem`.

## 8. Readings registered before the data

**Gemma 4 12B, expected pattern (exploratory, written before any data).** D-038 measured, in the NEWSTRUCT infeasible
units:

- gate − cue ≈ +0.05;
- a commit term of −0.056, the capture;
- an execution term of +0.108, the template benefit.

From that:

- **R2 is expected near or below zero.**
  - On the infeasible units, `reveal_own` copies never-show, so it loses the gate's net advantage there (about
    −0.05 × 2/3 over all units).
  - On the feasible units it can at most match the gate, unless a late reveal is followed better than an early one.
  - So `reveal_own` is expected **not** to beat both baselines on Gemma.
- **R4 depends on S2.**
  - If the template brings the execution benefit without the capture (S2 > 0 by about the execution term), then
    `template_reveal` keeps the benefit on the infeasible units and the note on the feasible ones.
  - It can then beat always-show, and the policy that F1 is expected to hold for on Gemma is `template_reveal`.
- **If S2 ≈ 0,** the template's benefit needs the names, and neither policy is expected to beat both.

Other readings:

- **S1 ≈ 0:** the reveal works as any solution shown after verification, not as the own procedure.
- **A low trigger rate:** the policy cannot act, and the bottleneck is the probe itself, not the note.

## 9. Execution and stopping

CLI as in NEWSTRUCT:

- `verify`
- `freeze --root <run-dir> --model <tag> --parts A[,B] --lane "<GPU and machine>"`
- `run --root <run-dir> [--parts A]`
- `episodes --batch <batch.jsonl> --out <out.jsonl> --model <tag>`, the lab form

Execution rules:

- In the `episodes` form, a forked line needs its parent's record earlier in the same `--out` file (or earlier in
  the same batch). Otherwise the batch is refused before any episode (exit 2).
- The run stops on a `STOP` file and resumes without repeating finished `(unit, arm)` keys.
- The circuit breaker and digest re-checks are those of `scomp.runners.lab`.
- The runner is a new module, `scomp/runners/conditional_reveal.py`.
  - It imports NEWSTRUCT's runner, the shared layer and the frozen texts without changing them.
  - It has its own episode loop, because the shared loop cannot inject a message in the middle of an episode. The
    loop's per-step messages and records are the shared loop's, except for the reveal block.
- No paid calls.

## 10. Cost and schedule

- **Gemma 4 12B, rented RTX 5090** (D-039 cap of 30 USD at 0.573 USD/h, D-041).
  - About 2,300 full and up to 576 partial episodes for parts A and B, plus 96 repeat episodes.
  - Expected to take some hours, at a cost of about 2 to 4 USD.
  - Runs after the SCOMP-NEWSTRUCT-SCALE part A and its lane bridge. SCALE's protocol keeps the 31B run alone on the
    box.
- **Qwen3.5, local RTX 3060,** after its NEWSTRUCT run.
- **Gemma 4 31B, rented RTX 5090** (revision 2, D-044), only if the ceiling rule of section 6 leaves room.
  - About 2,300 full and up to 576 partial episodes for parts A and B together (about half each), plus 96 repeat
    episodes, at the throughput measured in its SCALE run (about 160 episodes per hour): part A with the repeat about
    9 to 10 hours, part B about 8 hours, about 0.59 USD per hour.
  - Part A runs first. Part B runs only if the box balance after part A still covers B's projected cost plus the
    end-of-queue reserve of D-041 (about 5.4 USD), with the owner's added funds (D-044).
- No paid model calls.

## 11. Review and freeze

An independent read-only review of this protocol, the runner, the analysis script and their tests comes before the
freeze. Its findings are reproduced before any fix, as in CLAUDE.md. The protocol revision, the config with every
hash, and the code are then committed, and the config is set to `status: frozen`.

## 13. Revision 2 (2026-12-08, before any data of this experiment)

The owner added funds for this experiment on the rented lane (D-044). Gemma 4 31B is added as a secondary model
(section 6), with a ceiling rule, its own repeat and a cost rule for part B (section 10). The runner's freeze now
accepts a model that its calibration did not admit only as `secondary`, at an evaluated s, under an approved decision
named in the config (`params.decision`); the decision is recorded in `freeze.json`. A regression test fails on the
revision-1 code. Nothing else changes; the primary analysis and the Holm family are unchanged.

The ceiling rule uses SCALE outcomes of the same model and was written before that run's part A had finished and
before any of its outcomes were read (commit ef5d366 and its wording fix in the freeze commit; the SCALE part A end
is in that run's status.json). A read-only review of the revision found no code bug; it made the ceiling rule
mechanical (source file, units, rate, strict threshold) and clarified the box-sharing and cost wording. The SCALE calibration rates (all at or near 1.0 at s = 2) were known when it
was written.

## 12. Revision 1 (2026-12-07, after the review, before any data)

The independent read-only review found no correctness bug in the fork mechanism (replay, reveal message, copies,
trigger, retries, resume, equality with the shared loop). Each confirmed finding was reproduced. Each fix has a
regression test that fails on the revision-0 code.

1. **Primary rule diluted a dominating policy (design).**
   - The rule was R1 and R2 over all units with the standard 0.10 margin. A synthetic policy that beat both
     baselines wherever it acted was labelled `fails` (20 of 20 seeds at a feasible-unit effect of 0.15).
   - The registered Gemma data also pointed to R2 ≤ 0 before any data.
   - Now: two policies, four contrasts, Holm over four, the policy margin 0.05 (section 7.1), and the expected pattern
     written in section 8.
2. **An errored parent was counted up to three times.**
   - Its forks were error records, so two real errors could trip the 5-in-a-row circuit breaker, and the 2% rule
     counted them again.
   - Now: derived records (section 4).
3. **Length endings of copies were counted again.** Now copies are skipped.
4. **Missing checks.** The determinism check did not match budgets, and fork integrity did not catch a reveal at the
   parent's last turn. Both are added.
5. **The `episodes` form crashed** on a fork listed before its parent. It is now refused before any episode.

Suggestions adopted:

- a neutral reveal preface;
- the lane recorded at freeze, with the model's allowed parts and calibrated s checked;
- the template's kept order stated (section 3.3);
- fidelity restricted to reveals before the commit;
- a policy-level replication rule.

New since revision 0, not from the review:

- the primary model moves to the rented RTX 5090 (D-041), with the within-lane repeat as the decisive determinism
  check.
