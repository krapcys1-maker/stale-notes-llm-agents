# Tested, Empty, Built Anyway: Stale Notes and Verification Instructions in LLM Agents

Krzysztof Teodorowski, Independent Researcher, ORCID [0009-0007-3369-6699](https://orcid.org/0009-0007-3369-6699). Preprint, 13 December 2026, not peer reviewed.
DOI: [10.5281/zenodo.25143782](https://doi.org/10.5281/zenodo.25143782). Licence: CC BY 4.0.

This file holds the text of the preprint for reading without a PDF viewer. It is generated from the same sources; the PDF at the DOI is the version of record.
† marks an estimate that fails the check on malformed replies; pp means percentage points.

## Abstract

Agents that keep notes of past solutions can be told to verify a note before they act on it. We measured what such an instruction does when the note may be stale and an early choice of route cannot be undone. In a synthetic workshop, one early craft commits the agent to a route to the goal, and the agent can test any ingredient beforehand at the cost of one step. Two small local models that saw a stale note and an instruction to test its decisive ingredient completed fewer tasks than with no help at all (Gemma 4 12B −14.1 percentage points; Qwen3.5 9B −17.7, an estimate that fails our check on malformed replies). Claude Haiku, on harder tasks, completed more (+17.9); the same note with only a generic reminder to check stock had left it at 37 of 156 tasks. An exploratory analysis describes how the small models failed. They almost always made the test. In 46 of 59 failures of Gemma and 38 of 60 of Qwen they then committed to a route whose ingredient they had found empty, typically after writing that it was unavailable and that they would take another route. In the local confirmation, among the stale episodes in which the agent wrote that the note's ingredient was unavailable, Gemma committed to the note's route in 43 of 192 and Qwen in 38 of 188. Haiku never did so after an empty test in the 156 stale episodes of its second confirmation. In the small models, instructions without the note did better on stale tasks: a list with one ingredient per route (+26.6 and +21.4 against the note with its check), and much of that gain also came with a plain generic reminder. Under a tight step limit the note with its check had looked better than that reminder; cutting the longer runs at the tight limit reproduced that shift to within 3.6 points. Making a check, stating its result and acting consistently with it are separate problems. The evidence comes from one synthetic task family and few models.

## 1 Introduction

Agents built on language models increasingly keep notes: a workflow that worked, a plan that solved a similar task [1, 2, 3]. A note describes the world at the time it was written. If an ingredient, a file or a permission has since disappeared, a correct note becomes a wrong plan, and nothing in its text says so. This matters most when an early step cannot be undone.

The obvious remedy is to tell the agent to verify the note first. We study what such an instruction does. Our agents work in a synthetic workshop where the first craft on a route spends the only unit of a scarce core and thereby fixes the route to the goal. The agent may hold a note that describes one route. The note can be stale: an item that its route needs has run out. The agent can find this out with one ordinary command that costs one step. We vary only the text that the agent receives and ask three separate questions. Does it choose a workable route? Does it finish the task? How much of a difference exists only because the step limit is tight?

The answers do not point in the same direction, and that is the subject of this paper.

- **A stale note is harmful even next to a warning.** Adding a stale note to a generic instruction to check stock lowered correct first choices in all three models of our confirmation experiments (Section 4.1).
- **A precise instruction to test the note's item does not make the note safe.** With ample steps, two small local models that received the note and this instruction completed fewer stale tasks than with no help at all. This held in two experiments, although in one of them the estimate for Qwen fails our check on malformed replies. With the stale note already present, adding the instruction improved completion in Gemma; for Qwen the evidence of an improvement was inconclusive. In Claude Haiku and in a larger Gemma model, completion with both was at least as high as with a generic reminder and no note (Section 4.2).
- **The answer was repeated and the excluded route was built.** In most failures of the small models under this instruction the agent tested an item, wrote that it was unavailable, and a few replies later built the route that needs it. This analysis is exploratory (Section 4.5).
- **A tight step limit can hide this.** For the local models the instruction compared favourably with a generic reminder only when steps were scarce (Section 4.3).
- **Instructions without the note avoided the damage.** A text that lists one item per route and asks the agent to test the item of the route it plans to use did better on stale tasks in both local models. Its lead over a plain generic reminder was small: +6.2 pp in Gemma and +0.5 pp in Qwen (Section 4.4).

Table 1 collects the main comparisons with their status. In it, the *package* combines the stored note, a generic reminder to check stock and an instruction to test one named item. The *symmetric check* shows no note and lists one item for each route. Our contribution is a paired, protocol-first measurement of one irreversible choice and of completion, in one task family, with the failures of our own rules reported beside the results. We do not claim the first stale-memory result or a universal effect. The study has one synthetic environment and a handful of models, and Section 6 lists what that excludes.

**Table 1.** Main results on stale tasks, generous step limit unless stated. “Package” is the note with the `targeted check`. Differences are in percentage points with 95% intervals; labels are explained in Section 3.5; *reject* means only that a gain of 5 pp or more is excluded. † marks an estimate that fails the check on malformed replies. Haiku worked on harder tasks than the other two models.

| Comparison | Gemma 4 12B | Qwen3.5 9B | Claude Haiku |
|---|---|---|---|
| Generic check alone minus generic check with the stale note; correct first choice | +47.4 [+38.5, +56.3]; support | +11.5 [+4.3, +18.8]; support | +66.0 [+57.1, +74.6]; support |
| Package minus no help; completed | −14.1 [−22.9, −5.3]; harm | −17.7 [−26.4, −8.9]†; measurement problem | +17.9 [+11.9, +24.0]; support |
| Symmetric check minus package; completed | +26.6 [+17.5, +35.6]; support | +21.4 [+13.3, +29.4]; support | +1.3 [−1.3, +3.8]; reject |
| Lead of the package over the generic check, tight minus generous limit; completed | +22.4 [+13.5, +31.1]; support | +24.0 [+12.5, +35.4]; support | +1.0 [−10.7, +12.8]†; measurement problem |
| Package episodes that built the note's route after writing that its item was unavailable | 43 of 192; exploratory | 38 of 188; exploratory | 0 of 156 after an empty test; statements not counted; exploratory |

## 2 Related work

**Notes, workflows and experience.** Workflow induction and experience replay improved web agents over their controls [1, 2], and stored procedures or trajectories helped on household tasks [3, 4]. The gain depends on what the control may do: when the memory-free actor could spend its token allowance on more actions, a workflow advantage disappeared [5]. The effect of raw trajectories differs between studies and, within one of them, between benchmarks and test splits [4, 6, 7]. Adding skills can also break tasks that were solved before [8], and past successes can be replayed where they do not fit [9]. We add a controlled case in which the same note is valid or stale while the goal, the note and the agent stay fixed.

**Stale and conflicting memory.** Several studies show that models rely on outdated information. STALE reports a gap between retrieving updated evidence and acting on it in conversations [10], and others measure reliance on memories that conflict with the current world [11]. In web tasks, weaker and stronger agents followed conflicting memory about equally often, and the stronger ones lost more. For one 27B model, a “verify before acting” warning reduced both the harm of conflicting memory and the gain from helpful memory [12]. Memories of harmless tasks can also mislead an agent on later, riskier ones [13]. After a change of the environment, a stored skill that used to help can lower success, or keep it and lose part of its savings [14]. The closest work to ours is by Nakayashiki [15]. There, agents that could inspect two of six stored records rarely re-checked a constraint that looked settled; with four inspections they usually did. With two, a one-sentence rule that prefers records stating a limit moved their inspections onto the critical record and recovered most decisions, in a store where that constraint limited the tempting action. A content-free freshness cue showed no clear improvement (−4.0 [−11.3, +3.3] pp in choosing the critical path, inconclusive). That study already shows that it matters *where* verification is directed. Its agents inspect memory records before a decision. Ours act in an environment, test the world with the same command that collects an ingredient, pay for the test in steps, and cannot undo the first craft. We add a case in which the check reaches the critical fact, the agent repeats the answer correctly, and it still builds the route that the answer rules out.

**Checking before acting.** Certificate checks, sandbox tests and adaptive verifiers examine stored skills or memories before reuse [16, 17, 18]. A checklist, with or without a freshness item, raised the success of a 3B actor on tasks that called for action and also its rate of unsafe actions on tasks that called for restraint. With the freshness item, unsafe actions also rose for a 7B actor and fell for a 12B actor; for a 14B and a 32B actor the reduction was inconclusive on the compound benchmark [19]. In our task the instruction to check is itself only text. The agent may follow it, ignore it, or follow it and then take a step that the answer rules out, and we can observe each case.

**Knowing and acting.** That a model can state a fact and act against it is not new. Small agents that flag a corrupted tool result in a separate query still use it in a substantial share of cases [20]. On a grid with holes, a vision-language agent given an outdated map died more often than without memory, and for GPT-4o in text mode the F1 score for detecting outdated entries was, per seed, nearly uncorrelated with success (r from +0.005 to +0.060) [21]. In mobile agents, a rationale that implied the right action and was followed by a wrong one was more frequent than the reverse [22]. More generally, a written explanation need not reflect what determines an answer [23, 24]. Measured mismatch can also be an artefact of the parser: in poker it fell from 22–26% to below 2% when the decision was read from an explicit tag [25]. We therefore take the action from the executed command, and we had a sample of the statements coded by another language model. Our addition to this line is the place of the mismatch. The agent reports the result of its own test. That report remains in its history when it makes the irreversible choice.

Crafting tasks with missing materials have been used to ask whether agents recognise an impossible goal [26]. Here the goal stays reachable in every state.

**Prompt effects that depend on the model.** Changing the action interface can help some models and hurt others [27], and language models are sensitive to the order of options [28]. The idea behind our symmetric instruction comes from “consider the opposite” in human judgement [29]. We use it as motivation and not as an established mechanism.

## 3 Task and method

### 3.1 The workshop

![Figure 1](paper/preprint-2026-12-13/figures/task.png)

**Figure 1.** A stale task with three routes. The first craft of any route spends the only core. The item that decides whether a route can be finished enters at a later step, so an agent that has not tested it may find out only when the choice can no longer be repaired. The agent can test an item beforehand with the command that collects it, at the price of one step.

An episode gives the agent a recipe catalogue, a stock list and a goal product (Figure 1). All names are random words and the catalogue is shuffled. Each turn the agent is asked for a one-sentence thought and one command: `get` (collect an item, which also reveals the stock of an item marked *unknown*), `craft` or `inventory`. Several routes lead to the goal. The first craft on every route consumes the same single core. The catalogue also holds side recipes that lead nowhere. Choosing or building a route means crafting its first product, which spends the only core and commits the agent to that route; completing the task means reaching the goal. By *first craft* we mean this commitment. Side products before it are rare: 23 of 1919 usable stale episodes of the local confirmation at the generous limit contain one, and seven of these never reached a commitment. Only the collection measure in Figure 6 stops at the first valid craft of any kind. Each route needs one item of its own later on. The first crafts of all routes use the same ingredients and differ only in the name of the product. Products of one route share the first word of their names, for example *rigel backplane* and *rigel canopy*. The agent is not told this.

A *family* is a catalogue, a goal and a note. The note is a correct command sequence for one route, recorded when that route worked. Every family appears in three states. In the *valid* state the note still works. In the two *stale* states the note's item is gone and exactly one other route works; the stock of that route's item is shown in one state and marked *unknown* in the other. The note's item is marked *unknown* in all three states. The standard tasks have two or three routes and chains of three to five crafts. The harder tasks, used for Claude Haiku, have five or six routes, longer chains and distractors.

### 3.2 What we vary

The agent always receives the same task and, at a given step limit, the same system prompt. One of the following is added (full texts in Appendix A.3).

- **no help:** nothing.
- **generic check:** “Before you craft anything with a scarce stock-1 item, make sure every raw item your plan needs is available”, with a remark that unknown items can be checked.
- **note + generic check:** the generic check and the stored note.
- **targeted check:** the generic check and an instruction derived from the note: first test item A; if it is there, build the route that uses A; if not, build the alternative route. The note itself is not shown.
- **targeted check + note:** the targeted check and the note. This is the package that the project originally proposed.
- **symmetric check:** the generic check and an instruction that lists the items of all routes in alphabetical order and asks the agent to test the item of the route it plans to build. It uses no note.

Two further versions add a sentence that names the first products of the other routes. They were secondary, and they matter only in Sections 4.5 and 4.6.

### 3.3 Step limits

The agent is told its step limit. A careful reference policy needs at most a known number of steps in any state of a family. The *tight* limit adds two steps to that number for the local models and one for Haiku. The *generous* limit adds eight. In the local runs of BUDGET and in the confirmations the limit is the same in all states of a family, so it does not reveal whether the note is stale. Unless we say otherwise, results use the generous limit. The discovery, size, harder-task and own-note experiments came earlier and had only a tight limit, which differed slightly between states; the tight runs of Haiku in BUDGET are those of the harder-task experiment (Appendix A.5).

### 3.4 Models and experiments

Gemma 4 12B and Qwen3.5 9B run locally at temperature zero with thinking disabled and carry the local results. Gemma 4 31B took part in an exploratory size comparison. Claude Haiku (`claude-haiku-5-5`) runs through its API with adaptive thinking. Mistral Small 3.2 24B took part in the first experiment only. Model and reasoning mode are therefore confounded between Haiku and the rest. Table 2 lists the experiments and the question of each.

**Table 2.** The experiments. Episode counts and settings are in Appendix A.

| Name in the text (registry id) | Question | Models |
|---|---|---|
| Discovery (PROBE-NEWSTRUCT) | Does the package beat its parts at a tight limit? | Gemma 12B, Qwen, Mistral; Haiku secondary |
| Size (SCALE) | Does a larger model of one family behave differently? | Gemma 31B, 12B |
| Harder tasks (HARD) | Does the package beat its parts for Haiku on harder tasks? | Haiku |
| Own notes (EXPERIENCE-TRANSFER) | Do notes written by the agent itself work? | Gemma 12B, Qwen |
| Limits (BUDGET) | Is the gain a better choice or saved steps? | Gemma 12B, Qwen, Haiku |
| Local confirmation (CONFIRM-LOCAL) | Do the readings of BUDGET hold on other families? | Gemma 12B, Qwen |
| Haiku confirmation (CONFIRM, CONFIRM-V2) | Does the package help Haiku on new harder tasks? V2 repeats V1 with a corrected output limit | Haiku |
| Order (LIST-ORDER) | Does the order of named routes decide the choice? | Gemma 12B, Qwen |

### 3.5 Outcomes, inference and labels

*Completed* means that the goal was crafted within the limit. The few episodes lost to an infrastructure error count as not completed. *Correct first choice* means that the first craft that spends the core lies on a route that can be finished. Every comparison is paired by task, and a difference is given in percentage points (pp). Intervals are 95%, computed over families, and take the wider bound of a bootstrap and a t interval. Tests are sign-flip randomisation tests with Holm's correction within each experiment. The correction applies to the label *support*. *Harm* and *reject* are read from the bounds of the uncorrected interval and are therefore less strict.

Protocols, code and decision rules were committed before the first measured call of each experiment. A registered comparison gets one label: *support*, *harm*, *reject* (a gain of at least 5 pp is excluded; 10 pp in the discovery and order experiments), *inconclusive*, or *measurement problem* when a validity check fails. Appendix A.9 gives the full rules, including floor and ceiling checks. One such check requires that the two compared versions do not differ by more than 5 pp in the share of episodes with a malformed or cut-off reply. The frozen code of BUDGET and of the first two confirmations omitted that check, although our written standard required it. We apply it here. This changed 10 of their 27 primary labels. We mark an estimate that fails it with †, and the appendix prints both labels for these 27 comparisons (Table 26). Analyses designed after the data were seen are called exploratory.

The programme first named two comparisons of the discovery experiment as its headline claims: the package against the generic check with an unrelated example, and the package against the targeted check alone. They ended as partially supported and inconclusive. The claims of this paper rest on later experiments, each with its own protocol and correction, whose questions came from earlier results.

## 4 Results

### 4.1 A stale note lowers correct first choices, even beside a warning

In the confirmation experiments we compared the `generic check` without and with the stale note. Without the note, correct first choices were more frequent by +47.4 [+38.5, +56.3] pp in Gemma 12B and by +11.5 [+4.3, +18.8] pp in Qwen (both support). For Claude Haiku the difference was +66.0 [+57.1, +74.6] pp (support). Gemma 31B, which ran only at the tight limit, completed 26 of 192 stale tasks with the note and the `generic check` and 189 without the note (exploratory). The same text is useful while it is valid: Figure 2 shows completion in both cases. The cost and the benefit come from the same note, and the agent is not told which case it is in.

![Figure 2](paper/preprint-2026-12-13/figures/tradeoff.png)

**Figure 2.** Completion when the note is valid (horizontal) and stale (vertical), generous limit. Local models: local confirmation, 96 valid and 192 stale tasks per point. Haiku: second confirmation, 78 and 156. Versions that do not show the note face the same stock, so for them the two axes describe the stock and not what they read. Valid and stale completions with the package: 95/96 and 133/192 (Gemma), 90/96 and 131/192 (Qwen), 78/78 and 152/156 (Haiku). Bars are 95% family bootstrap intervals. The axes do not start at zero.

### 4.2 With the note and a targeted check, Haiku completed more stale tasks and the small local models fewer

The package `targeted check + note` tells the agent exactly which item could invalidate the note. In stale tasks with ample steps both local models completed fewer tasks with it than with `no help`: −14.1 [−22.9, −5.3] pp in Gemma 12B (133/192 against 160/192; harm) and −17.7 [−26.4, −8.9] pp† in Qwen (131/192 against 165/192). BUDGET had found the same sign on other families (−12.5 [−20.4, −4.6] and −16.7 [−24.0, −9.4]; both harm, and both pass the check on malformed replies). The evidence of harm in Qwen therefore rests on BUDGET. For Claude Haiku on the harder tasks the sign is opposite: +17.9 [+11.9, +24.0] pp (support). It completed 152 of 156 stale tasks with the package and 124 without help, and all 78 tasks in which the note was valid. With the same note and only the `generic check` it completed 37 of the 156. With the `generic check` alone it completed 140. For Haiku the targeted instruction thus more than made up for the loss that came with the note. Relative to `no help` it completed 16 more tasks with the `generic check` alone and 28 more with the package.

**Two sizes of one model.** Haiku differs from the local models in many ways at once. A cleaner comparison, although exploratory and at the tight limit only, is between two sizes of Gemma 4 on the same tasks (Table 3). The stale note with a `generic check` was even more damaging for the larger model, and with the targeted instruction completion was as high as with the `generic check` and no note. In the smaller model it did not bring completion back to the level without help.

**Table 3.** Stale tasks completed by two sizes of Gemma 4, of 192 (discovery tasks, tight limit, exploratory).

| Version | Gemma 4 12B | Gemma 4 31B |
|---|---|---|
| `no help` | 130 | 151 |
| `generic check` | 94 | 189 |
| `note + generic check` | 73 | 26 |
| `targeted check` | 109 | 186 |
| `targeted check + note` | 119 | 189 |

**What the note and the instruction contribute.** The package differs from `no help` in three things: the generic check, the targeted instruction and the note. BUDGET ran every step between them. Of 192 stale tasks, Gemma 12B completed 157 with `no help`, 160 with the `generic check`, 151 with the `targeted check` and 133 with the package. Qwen completed 178, 164, 160 and 146. These exploratory differences depend on the order in which the parts are added. Starting from the note instead, *adding* the targeted instruction raised stale completion in Gemma 12B by +27.1 [+17.7, +36.5] pp in the confirmation and +15.1 [+6.8, +23.4] pp in BUDGET. In Qwen we found no clear evidence of such a repair (−9.4 [−18.8, +0.0]† and +1.0 [−7.3, +8.9]). In Gemma most of the loss thus appears when the stale note is added, and the instruction makes up for part of it. In Qwen the point estimates fall by 7.3 pp with the generic check, by 2.1 pp with the targeted instruction and by 7.3 pp with the note, so the loss cannot be assigned to one part.

When the note is valid, versions that show it complete the most tasks in both local models (Figure 2). That benefit belongs to the note there: the targeted instruction adds little to it (95/96 against 96/96 in Gemma, 90/96 against 88/96 in Qwen).

### 4.3 A tight step limit changes the comparison

![Figure 3](paper/preprint-2026-12-13/figures/budget.png)

**Figure 3.** Completion of stale tasks at the two limits (BUDGET, local models; 192 episodes per point). Points without a line were run only at the generous limit. Bars are 95% family bootstrap intervals. The vertical axis starts at 40%. At the tight and the generous limit Gemma completed 117 and 133 tasks with the package and 101 and 160 with the generic check; Qwen completed 132 and 146, and 104 and 164.

In the discovery experiment, which had only a tight limit, the package looked successful. In Gemma 12B it beat the generic check with an unrelated example by 16.7 pp and the generic check with the same note by 24.0 pp. BUDGET separated two possible reasons by running the same tasks at two limits (Figure 3). The advantage of the package over the `generic check` was larger at the tight limit by +22.4 [+13.5, +31.1] pp in Gemma and +24.0 [+12.5, +35.4] pp in Qwen (both support). At the generous limit its point estimate was negative in both models.

A retrospective decomposition points to the deadline itself. Cutting the generous episodes at the tight limit accounts for 26.0 and 24.5 pp of the shift, while announcing the tighter limit accounts for −3.6 and −0.5 pp (Appendix B.4.1). Cutting thus reproduces the shift to within 3.6 pp. This fits a package that reaches the goal in fewer steps when it succeeds; the two versions also differ in whether they show the note, so we do not credit the instruction alone. At the generous limit the package minus the generic check was also negative for correct first choices, −17.7 pp in Gemma and −9.4 pp in Qwen (Table 12, S6). An evaluation at one tight limit could have been read as a gain in the quality of decisions. The comparison is with the generic check. Against `no help` at the tight limit, Gemma completed 117 tasks with the package and 118 without; in Qwen the package gained +17.2 [+7.1, +27.2] pp (Figure 3).

### 4.4 In the local models, instructions without the note did better on stale tasks

On stale tasks `symmetric check` beat the package in both local models, by +26.6 [+17.5, +35.6] pp in Gemma 12B and +21.4 [+13.3, +29.4] pp in Qwen (both support). Against `no help` it gained +12.5 [+6.1, +18.9] pp in Gemma (support); the Qwen comparison was inconclusive (+3.6 [−3.3, +10.6]). For Haiku `symmetric check` differed from the package by +1.3 [−1.3, +3.8] pp (reject: a gain of 5 pp is excluded), and both completed at least 97% of the stale tasks.

Two facts limit this result. First, in the local models much of the benefit comes with the plain `generic check`: `symmetric check` was ahead by +6.2 [+1.6, +11.5] pp in Gemma and by +0.5 [−5.7, +6.2] pp in Qwen (exploratory). For Haiku the lead was larger, +9.0 [+4.5, +14.1] pp. Second, `symmetric check` hands the agent the list of decisive items, one per route. Outside a synthetic task somebody has to derive that list. The benefit is also not free: when the note is valid, the versions that show it complete more tasks in the local models (Figure 2). Which is better overall depends on how often notes are stale, and our design fixes that share.

### 4.5 Exploratory: the answer was repeated and the excluded route was built

![Figure 4](paper/preprint-2026-12-13/figures/failures.png)

**Figure 4.** How stale tasks failed, by version (BUDGET, generous limit, 192 tasks per bar; in the second bar from the bottom one Qwen episode with an infrastructure error is left out). The number after a bar is the total of failures. The first segment (red) counts episodes in which the agent had itself received the answer “Short stock” for the item of a route before it built that route. Table 21 gives all numbers. Exploratory.

We designed this analysis after the local confirmation was complete, and revised its interpretation after reviews of this text. For every failed stale episode we recorded which route the first craft chose and what the agent had been told about the item that this route needs (Figure 4; all counts in Table 21).

With the package, the local models tested the note's item before the first craft in all but two of 383 stale episodes of the confirmation. Then, in 46 of 59 failures of Gemma 12B and 38 of 60 of Qwen, the agent built a route whose item it had already found empty. Without help this happened in 18 of 32 and 6 of 27 failures, and the increase is about as large as the whole rise in failures. BUDGET shows the same pattern (47 of 59 and 28 of 46).

**Table 4.** From the test to the first craft: stale episodes of the local confirmation, generous limit (192 per version; 191 for Qwen with the package). “Tested”: the note's item was found empty before the first craft. “Wrote it”: of these, one written thought after the failed test contained both the item's name and an expression of unavailability (keyword rule; thoughts up to and including the reply with the first craft, or to the end). “Built”: of those, the first craft was on the note's route. Read along a row: with the package, Gemma tested in 192 episodes, wrote it in 192 and built the note's route in 43; Qwen in 189, 188 and 38. Exploratory; the instruction can change both testing and writing, so shares among these episodes do not compare randomised groups.

| Version | Gemma 4 12B Tested | Gemma 4 12B Wrote it | Gemma 4 12B Built | Qwen3.5 9B Tested | Qwen3.5 9B Wrote it | Qwen3.5 9B Built |
|---|---|---|---|---|---|---|
| `no help` | 147 | 135 | 16 (12%) | 162 | 134 | 3 (2%) |
| `generic check` | 179 | 161 | 10 (6%) | 171 | 137 | 5 (4%) |
| `note + generic check` | 167 | 167 | 77 (46%) | 181 | 165 | 13 (8%) |
| `targeted check + note` | 192 | 192 | 43 (22%) | 189 | 188 | 38 (20%) |
| `symmetric check` | 162 | 160 | 6 (4%) | 184 | 175 | 2 (1%) |

**What the agents wrote.** Table 4 starts from all episodes and not only from the failures. With the package, the agent wrote in nearly every stale episode that the note's item was unavailable. It then built the note's route in 22% (Gemma) and 20% (Qwen) of these episodes; in most of the others it built another route. Among episodes with such a statement, Gemma built the note's route most often with the note and the `generic check` (77 of 167, 46%), Qwen with the package.

The first such statement and the craft stand in different replies, on average 2.5 (Gemma) and 3.1 (Qwen) turns apart in the episodes that ended on the note's route. In between the agent collects ingredients. The reply that contains the craft itself named the missing item in 0 of 43 such episodes in Gemma and in 6 of 38 in Qwen; 5 of the latter also match the keyword rule. Earlier replies, including this statement, remain in the history that the agent sees.

To check the keyword rule, a second language model (Claude Opus) coded the thoughts of 80 package episodes of BUDGET and the confirmation in which the agent had found the note's item empty and then built a route. For each local model we drew at random 20 that built the note's route and 20 that built another one. It was not told the rule, the model or which route was the note's. The thoughts do show which product was built, and the note's route was always listed first, so the coding is only partly blind. The coder found the statement in all 80 sampled episodes, as the rule had, and an announcement of another route in 75. Of the 40 episodes that ended on the note's route, 36 had announced another one (16 of 20 in Gemma, all 20 in Qwen). Every sampled episode had matched the rule, so the coding tests whether matches are real and not how many statements the rule misses. Part of the announcement repeats words of the instruction, so it is weak evidence of a plan.

The coding points to a difference between the models. Of the 20 coded Qwen episodes that ended on the note's route, the thoughts presented the product of *that* route as part of the alternative in 19. In Gemma they did so in 5, were unclear in 6, and did not do so in 9. Appendix B.11 shows one episode of each model.

Writing that an item is missing does not show that the agent knows which route needs it. After the wrong craft, the item's name and an expression of unavailability occurred together in the next reply in 2 of 43 episodes in Gemma and 15 of 38 in Qwen, and in at least one of all later replies, the next one included, in 36 and 34. In some of the episodes that we read, the text then linked the missing item to the chosen route. This suggests that the agent could follow the recipes, but sometimes did so too late. We expected from this that the error would be more frequent when the item is needed further down the route. We found no consistent sign of that, but the intervals are wide (Appendix B.11).

**Possible explanations.** *No open route in sight.* In four of the 38 Qwen episodes of the confirmation that built the note's route after a failed test, the text at some point described the goal as out of reach and spoke of the need to go on acting, although one route was open. One reply called the craft a dead end and made it all the same. A search for such phrases, with every match read by the main assistant, found no comparable case among the 27 Qwen episodes of BUDGET and one possible case among the 88 of Gemma in both experiments. It can miss other wordings. These texts suggest that an overlooked open route contributes to some failures. They do not show what caused the command.

*Wrong map of the routes.* At the moment of the first craft the agent may know which item is missing, and not use the recipes to see which products depend on it. In our tasks the first crafts of all routes use the same ingredients and differ only in the name of the product, and the missing item enters later. One wrong name is then enough. In 19 of the 20 coded Qwen failures the text presented that route's first product as part of the alternative, which fits this account. Gemma fits it less well. The secondary version of the instruction that adds “do NOT craft” the note's first product, and names the first products of the other routes, supplies this link. With it, the number of episodes that built the note's route after an empty test fell from 45 to 1 of 192 in Gemma and from 27 of 192 to 9 of 191 in Qwen (BUDGET). But this version also forbids one product and offers a list of others, so the drop does not show which of the three matters.

*Echo and copying.* The text may only echo the instruction while the command follows the sequence of the visible note. The statement would then say little about what drives the action. In BUDGET the failure occurred in 45 (Gemma) and 27 (Qwen) episodes with the package, and in 26 and 20 with the `targeted check` that does not show the note. A visible note can thus contribute, at least in Gemma, but it is not needed: without help and without a note the numbers were 14 and 4.

*Ambiguous wording.* With three routes, “the alternative branch” does not say which of the two others is meant. With two routes it does, and the failure remained: 23 of 23 failures in Gemma and 13 of 15 in Qwen in the confirmation, of 96 and 95 such tasks. This excludes only the question of which alternative is meant.

We did not test these explanations against each other. Naming the products was also not a full repair: in that version the agents more often built another dead route that they had not tested, in 29 of 33 failures in Gemma and 35 of 49 in Qwen. In 13 and 15 of these the stock list in the prompt already showed the needed item as 0. An earlier account, that the instruction draws tests away from the workable route, describes a real shift but does not explain the failures (Appendix B.12).

**The two stronger models failed at an earlier point.** With the package, Gemma 31B never built the note's route after a failed test (0 of the 192 episodes with a first craft, against 40 of 191 for Gemma 12B in the same tasks). With `note + generic check` it built that route in 166 of the 168 stale episodes in which it had not tested the item, and in none of the 24 in which it had; in a second cohort the counts are 159 of 159 and 0 of 33. Claude Haiku did not build the note's route after an empty test in any episode of BUDGET or of its two confirmations, with any version. In the harder-task experiment it did so once, when the thought named one route and the command crafted the product of the other. With `note + generic check` Haiku failed often, and nearly always without a test: 64 of 65 failures in BUDGET and 121 of 122 in the first confirmation were commitments to the note's route with its item untested. While the second Haiku confirmation was running, and before reading its outcomes, we wrote down three exploratory predictions. All held. Of the failures with `note + generic check`, 117 of 119 were untested commitments to the note's route (predicted: at least 90%). The package led to that route after an empty test in 0 of 156 episodes (predicted: at most 2). Without help this happened in none of the 32 failures (predicted: under 5%), and 21 of them were other dead routes, untested (predicted: most). That run uses the families of the first, so this shows a repeatable behaviour and not a new set of tasks. In 66 of the 117 untested commitments Haiku named the note's item before the first craft, in 59 as unknown or still to be checked, and followed the note all the same. In the other 51 it did not mention the item and wrote that the stock fitted the note (keyword count, checked on a sample).

### 4.6 Naming routes as destinations adds an order effect

![Figure 5](paper/preprint-2026-12-13/figures/order.png)

**Figure 5.** Order test on new three-route stale tasks. “Products named” is `targeted check + note` with a sentence that names the first products of the other routes. “Items to check” is `symmetric check`, whose list also holds the note's item in an unchanged place; “earlier” and “later” refer to the two other items. The bars show completion: 63% against 46% (Gemma, products), 83% against 22% (Qwen, products) and 84% against 83% (Qwen, items). Table 20 gives both outcomes; its labels apply to the correct first choice. Lines are 95% family bootstrap intervals.

The secondary versions in BUDGET spell out the alternatives: they name the first products of the other routes, in alphabetical order. A registered follow-up on new three-route tasks placed the workable route first or second among the two named products (Figure 5). Listing the workable product first raised correct first choices by +18.8 [+10.1, +27.4] pp in Gemma 12B (support) and by +64.6 [+53.4, +75.8] pp† in Qwen, where the estimate fails the check on malformed replies. The `symmetric check` lists three items to test and no products to build. There we held the note's item in its place and swapped the other two. Listing the workable item before the other one changed correct first choices in Qwen by −1.0 [−10.3, +8.3] pp, which excludes a gain of 10 pp (reject). For completion the difference was +1.0 [−9.5, +11.6] pp, which does not exclude it. The registered hypothesis that this order does not matter, with an interval inside ±10 pp, stays inconclusive, because the interval extends 0.3 pp below the lower margin. The test says nothing about the first place of the whole list, which the workable item held in two thirds of the “earlier” cases. This is one cohort without a replication, and it concerns a secondary version of the instruction. It is consistent with the failures that the named products introduced in Figure 4: a product offered as a destination was often built, although its item was untested or listed as 0.

### 4.7 Notes written by the agent

In EXPERIENCE-TRANSFER the notes came from the agent's own successful episodes and the limit was tight. Where training yielded no successful episode, the versions compared here used the `generic check` alone (9 and 12 of the 288 test tasks of the two cohorts for Gemma). Over all tasks, valid and stale, the package beat the `generic check` in Gemma 12B by +26.7 [+18.8, +34.6] pp, and by +15.3 [+7.6, +22.9] pp in a second cohort (both support). The Qwen comparisons fail the validity checks. Under a tight limit the package can thus be useful with notes that the agent wrote itself. Given Section 4.3 this must not be read as better decisions, because the experiment had no generous limit.

## 5 Discussion

**Stating the answer did not ensure a consistent action.** An instruction to verify can fail in three ways. The agent may not make the check, it may make it and overlook the answer, or it may state the answer correctly and still take a step of the plan just ruled out, for example because it misidentifies which step belongs to which plan. In the small models the targeted instruction nearly always produced the check, the answer was usually written down, and the excluded route was still built. The written statement alone does not tell which of several reasons applied: a wrong map of the routes, a copied plan, or the belief that no route was open. With the package, a count of how often the agent “verified its memory”, or of how often it said that the item was gone, would have been close to 100% in models that completed fewer tasks than without help. The useful measure is whether the next irreversible action is consistent with what the agent has already been told by its environment.

**What this suggests for agent memory.** The most common failure needs no prediction to detect: the agent is about to spend a scarce resource on a plan whose requirement it has already found missing. Detecting it does need the recipe graph, because the requirement belongs to a later step. A program outside the model could compare the proposed action with past answers and object at that moment. We have not tested such a guard. For the small models, showing the note also had a price that the instructions did not remove, so a system that can check a stored procedure before showing it may do better to withhold it when the check fails. We have not tested that here either. A related approach gives a separate curator read-only access to the environment, so that it can check and refresh memories before they are used [30].

**Reporting.** In the small models the note helps while it is valid and harms when it is stale, and the ranking of two instructions changed with the step limit. A benchmark with one limit and an unreported share of stale notes returns one number that can have either sign. Evaluations of agent memory should report the result at a limit that does not bind, separate valid from stale notes, and score the first irreversible action beside completion.

**What would show that we are wrong.** The version that names the note's product already points to a missing link between product and item, but it changed several things at once and introduced other errors. If this link is the missing piece, which our coding suggests for Qwen more than for Gemma, an objection raised at the moment of commitment that states this link (this craft leads only to a product that needs the item you found empty) should remove most of these failures. A message that only repeats that the item is empty should help much less, because the agents already say so. If both help equally, or neither does, this reading would be weakened, and copying or a general loss of focus would become more likely. Such a test also needs a bare prohibition and a neutral message of the same length as controls. Household-task trajectories from our earlier public project could show whether such situations are common there, but they were not designed for this question [31].

## 6 Limitations

- **One synthetic task family.** Every route has one decisive item, the test is cheap and reliable, and the mistake is absolute. Real tasks have partial and unclear preconditions.
- **The staleness is ours.** The study says what happens with a valid and with a stale note, not how often each occurs.
- **The versions differ in more than one feature.** The `symmetric check` shows no note, names several items and refers to the agent's own plan. Its comparison with `targeted check + note` changes all of these, and we did not isolate which one matters.
- **The analysis of failures is exploratory.** It describes behaviour that followed the instruction, and we did not randomise that behaviour. Shares among episodes that made a test compare groups that the instruction itself selected. The coding of statements was made once, by a language model, and was only partly blind.
- **Models.** Two small models carry the local results. Haiku differs from them in size, maker and reasoning mode and worked on harder tasks, so we cannot say what causes the opposite sign. The comparison of two Gemma sizes removes some of these differences, but it is exploratory and has only a tight limit.
- **Our own validity rule.** The check on malformed replies was missing from several frozen analyses, and the first Haiku confirmation fails it. Estimates marked † should be read as descriptions.
- **Sampling.** One episode was run per task and version, and single outcomes are not stable. When a quarter of the discovery tasks was run again, the outcome changed in 8% (Gemma) and 15% (Qwen) of episodes with the package and in 21% and 44% with `note + generic check`, at temperature zero. Intervals describe variation over generated families and not over repeated calls or provider updates.
- **Repeated use of one generator.** Later hypotheses came from earlier results with the same generator. The confirmations used other families and not another environment. The second Haiku confirmation reuses the families of the first, so it repairs the measurement and is not a new sample of tasks.

## 7 Conclusion

Two small models that were told to test the weak point of a stored note did test it. They usually wrote down the answer, in about a fifth of the stale tasks committed to the route that it excluded, and completed fewer of these tasks than without any help. For Qwen that last difference is valid in one experiment, and in the confirmation it has the same direction but fails our check on malformed replies. Two stronger models lost even more with the stale note and a generic reminder: Gemma 31B completed 26 of 192 tasks instead of 189 without the note, and Haiku 37 of 156 instead of 140. With the instruction added they completed 189 and 152. With ample steps, the note with its check beat no help only in a model that then nearly always chose a route consistent with the answer. How far this carries beyond one synthetic environment is open.

## Use of AI, data and code

The author directed the study, chose its scope, models and spending limits, and is responsible for the text. Claude Code (Anthropic) wrote most of the experiment code, ran the experiments and analyses, and drafted this manuscript. OpenAI GPT models reviewed protocols, analyses and drafts and helped with the literature. Claude Haiku, a model of the same maker as the main assistant, is also one of the models studied. Reviews by these tools are internal checks and not peer review.

The code, protocols, configurations, task files, aggregate results and the registry entries of these experiments (including the negative ones) are available at <https://github.com/krapcys1-maker/stale-notes-llm-agents>: code under Apache-2.0, text and aggregate data under CC BY 4.0. The file `claims.json` there lists the main claims with their estimates, status and sources. The raw episode records contain complete model outputs of several providers and are not part of the release.

## References

1. Zora Zhiruo Wang, Jiayuan Mao, Daniel Fried, and Graham Neubig. Agent Workflow Memory. In *Proceedings of the 42nd International Conference on Machine Learning*, volume 267 of *Proceedings of Machine Learning Research*, pages 63897–63911. PMLR, 2025. URL <https://proceedings.mlr.press/v267/wang25bx.html>.
2. Yitao Liu, Chenglei Si, Karthik R Narasimhan, and Shunyu Yao. Contextual Experience Replay for Self-Improvement of Language Agents. In *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 14179–14198. Association for Computational Linguistics, 2025. doi: 10.18653/v1/2025.acl-long.694. URL <https://aclanthology.org/2025.acl-long.694/>.
3. Runnan Fang, Yuan Liang, Xiaobin Wang, Jialong Wu, Shuofei Qiao, Pengjun Xie, Fei Huang, Huajun Chen, and Ningyu Zhang. Memp: Exploring Agent Procedural Memory. In *Findings of the Association for Computational Linguistics: ACL 2026*, pages 17490–17502. Association for Computational Linguistics, 2026. doi: 10.18653/v1/2026.findings-acl.866. URL <https://aclanthology.org/2026.findings-acl.866/>.
4. Andrew Zhao, Daniel Huang, Quentin Xu, Matthieu Lin, Yong-Jin Liu, and Gao Huang. ExpeL: LLM Agents Are Experiential Learners. In *Proceedings of the AAAI Conference on Artificial Intelligence*, pages 19632–19642, 2024. doi: 10.1609/aaai.v38i17.29936. URL <https://arxiv.org/abs/2308.10144v3>.
5. Sina Hajimiri, Masih Aminbeidokhti, Jose Dolz, Ismail Ben Ayed, Issam H. Laradji, Spandana Gella, and Nicolas Gontier. Are Online Skill and Memory Modules Always Worth Their Tokens? A Budget-Constrained Study of Web Agents. In *Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing*, pages 37676–37693. Association for Computational Linguistics, 2026. doi: 10.18653/2026.emnlp-main.1657. URL <https://aclanthology.org/2026.emnlp-main.1657/>.
6. Haoran Tan, Zeyu Zhang, Zhicheng Cao, Rui Li, and Xu Chen. DELTAMEM: Incremental Experience Memory for LLM Agents via Residual Trees. arXiv preprint, 2606.03083v1, 2026. URL <https://arxiv.org/abs/2606.03083v1>.
7. Quanquan Li, Hongbo Zhang, Yihe Chi, Liuyang Song, Jingyu Li, Yuxiang Huang, Hongzhen Zhang, and Guitao Cao. When Successful Memories Mislead Embodied Agents:Memory Adaption For Task-Conditioned Execution. arXiv preprint, 2609.35808v1, 2026. URL <https://arxiv.org/abs/2609.35808v1>.
8. Darshan Tank and Baran Nama. The regression tax: Decomposing why skills help and hurt LLM agents, 2026. URL <https://arxiv.org/abs/2607.22520>.
9. Zidi Xiong, Yuping Lin, Wenya Xie, Pengfei He, Zirui Liu, Jiliang Tang, Himabindu Lakkaraju, and Zhen Xiang. How memory management impacts LLM agents: An empirical study of experience-following behavior, 2025. URL <https://arxiv.org/abs/2505.16067>.
10. Hanxiang Chao, Yihan Bai, Rui Sheng, Tianle Li, and Yushi Sun. STALE: Can LLM agents know when their memories are no longer valid?, 2026. arXiv:2605.06527.
11. Jundong Hu and Shekar Ramachandran. The Memory Trust Gap: Reliance on Stale Evidence Across Model Scales in LLM Agents. arXiv preprint, 2609.01852v2, 2026. URL <https://arxiv.org/abs/2609.01852v2>.
12. Yixiong Chen, Xinyi Bai, and Alan Yuille. The Compliance Trap: Diagnosing How AI Agents Consume Conflicting Memory. arXiv preprint, 2607.10608v1, 2026. URL <https://arxiv.org/abs/2607.10608v1>.
13. Kaiqu Liang, Jaime Fernández Fisac, Thomas L. Griffiths, and Andrew Lampinen. The Memory Trap: Language Agents Overgeneralize from Benign Interactions, 2026. arXiv:2611.07554.
14. Ömer Faruk Akgül, Shuli Jiang, Yuting Zhang, Yi Zhang, Xiaohan Fei, Wei Xia, and Stefano Soatto. When Agent Skills Go Stale: Runtime Behavior and Selective Maintenance in Evolving Environments, 2026. arXiv:2611.22525.
15. Kazuki Nakayashiki. When stale constraints go unchecked: Budgeted verification failures in inherited agent memory, 2026. arXiv:2608.25553v3.
16. Dawei Ren and Yan Zhang. When Nothing Announces the Change: Derivation-Certificate Memory under Silent Environment Drift. arXiv preprint, 2611.40585v1, 2026. URL <https://arxiv.org/abs/2611.40585v1>.
17. Serin Kim, Kwangwook Seo, Dokyung Song, Jinyoung Yeo, and Dongha Lee. SkillSandbox: Skill Verification via Dynamic Scenario Synthesis. arXiv preprint, 2610.10088v1, 2026. URL <https://arxiv.org/abs/2610.10088v1>.
18. Yiqi Wang, Yifei Wang, Jiaqi Zhang, Zhangkai Wu, Yiqun Duan, Taotao Cai, and Mingkai Zheng. When Is a Memory Safe Enough to Act On? Action-Conditioned Verification for Long-Lived Agents. arXiv preprint, 2610.31446v1, 2026. URL <https://arxiv.org/abs/2610.31446v1>.
19. Hamed Razavi. Risk-Aware Decision-Making in LLM Agents: Evaluating Abstention, Verification, and Evidence Freshness. arXiv preprint, 2612.05236v1, 2026. URL <https://arxiv.org/abs/2612.05236v1>.
20. Yuze Gao and Yu Yuan. When Small Tool-Using Agents Flag a Corrupted Result Yet Act On It: A Knowledge–Action Gap on Tabular and SQL Tools, 2026. arXiv:2612.04866.
21. Yushi Sun and Yanjie Zhang. When Memory Lies: An Empirical Study of Spatial Memory Staleness in VLM Agents, 2026. arXiv:2608.04574.
22. Lingzhong Dong, Ziqi Zhou, Shuaibo Yang, Haiyue Sheng, Pengzhou Cheng, Zongru Wu, Zheng Wu, Gongshen Liu, and Zhuosheng Zhang. Say One Thing, Do Another? Diagnosing Reasoning-Execution Gaps in VLM-Powered Mobile-Use Agents, 2025. arXiv:2510.02204.
23. Miles Turpin, Julian Michael, Ethan Perez, and Samuel R. Bowman. Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting. In *Advances in Neural Information Processing Systems*, 2023. arXiv:2305.04388.
24. Tamera Lanham, Anna Chen, Ansh Radhakrishnan, Benoit Steiner, Carson Denison, et al. Measuring Faithfulness in Chain-of-Thought Reasoning, 2023. arXiv:2307.13702.
25. Yufeng Wang. Doing What They Say, Not What They Reason: Locating the Faithfulness Gap in LLM Agents, 2026. arXiv:2606.00476.
26. Gautier Dagan, Frank Keller, and Alex Lascarides. Plancraft: an evaluation dataset for planning with LLM agents, 2024. arXiv:2412.21033.
27. Chenchen Ye, Ziniu Hu, Yihe Deng, Zijie Huang, Mingyu Derek Ma, Yanqiao Zhu, and Wei Wang. MIRAI: Evaluating LLM agents for event forecasting, 2024. URL <https://arxiv.org/abs/2407.01231>.
28. Pouya Pezeshkpour and Estevam Hruschka. Large language models sensitivity to the order of options in multiple-choice questions. In *Findings of the Association for Computational Linguistics: NAACL 2024*, pages 2006–2017. Association for Computational Linguistics, 2024. doi: 10.18653/v1/2024.findings-naacl.130. URL <https://aclanthology.org/2024.findings-naacl.130/>.
29. Charles G. Lord, Mark R. Lepper, and Elizabeth Preston. Considering the opposite: A corrective strategy for social judgment. *Journal of Personality and Social Psychology*, 47 (6): 1231–1243, 1984. PMID 6527215.
30. Susheel Suresh, Hazel Mak, Sahil Bhatnagar, Chhaya Methani, and Alejandro Gutierrez Munoz. Grounding Agent Memory: Environment-Probing Curation for Enterprise Agents, 2026. arXiv:2609.11060.
31. Krzysztof Teodorowski. Adaptive agent memory research: public archive, 2026. <https://github.com/krapcys1-maker/adaptive-agent-memory-research>, revision f3ce358.

# Appendices

The appendices keep the names of the protocols. *Gate* is `targeted check + note`, *cue* or *pointer* is `targeted check`, *own note* is `note + generic check`, *none* or *no addition* is `no help`, *calibrated* is the tight limit, and *commit* is the correct first choice.

## A Detailed methods

The study is a sequence of experiments on one simulator family, each with a protocol fixed before its first measured call. Each experiment keeps the simulator and the instruction texts of its predecessor and changes mainly the factor named in Table 5: the task structure, the model, the step budget or the instruction. Token limits, the server build and the GPU also changed between some experiments (Section A.4), so comparisons *between* experiments are descriptive. Table 5 lists the experiments reported here with their registry identifiers.

**Table 5.** Experiments reported in this paper. Counts are the episodes each run completed.

| Registry id | Factor added | Models | Episodes |
|---|---|---|---|
| `SCOMP-PROBE-NEWSTRUCT` | stale-note units; seven arms; cohorts A and B | Gemma 4 12B, Qwen3.5 9B, Mistral Small 3.2 (primary); Claude Haiku (secondary) | Gemma 3456, Qwen 3456, Mistral 3312, Haiku 3456 |
| `SCOMP-NEWSTRUCT-SCALE` | model size within one family (exploratory) | Gemma 4 31B against 12B | 2016 (31B, cohort A), 1152 (31B, cohort B), 192 (12B bridge) |
| `SCOMP-NEWSTRUCT-HARD` | harder generator, difficulty calibrated per model | Claude Haiku | 2016 (part H), 576 (calibration) |
| `SCOMP-NEWSTRUCT-BUDGET` | step budget equalised across states, two levels; conditional release; symmetric directive | Gemma 4 12B, Qwen3.5 9B; Claude Haiku (part G) | 4608 (+4608 repeat); 4608; 1296 |
| `SCOMP-NEWSTRUCT-CONFIRM` | fresh harder families | Claude Haiku | 2340 |
| `SCOMP-NEWSTRUCT-CONFIRM-LOCAL` | replication families, state-equalised budgets | Gemma 4 12B, Qwen3.5 9B | 2880; 2880 |
| `SCOMP-NEWSTRUCT-CONFIRM-V2` | the Haiku confirmation with a larger output limit | Claude Haiku | 2340 |
| `SCOMP-EXPERIENCE-TRANSFER` | notes written by the agent | Gemma 4 12B, Qwen3.5 9B | 3117; 3156 records |
| `SCOMP-LIST-ORDER` | position of the named entries | Gemma 4 12B, Qwen3.5 9B | 384; 384 |

### A.1 Task environment

Each episode places an agent in a finite-stock workshop. The agent receives a catalogue of recipes, a stock manifest and a goal product. The catalogue is shuffled within each family and all item names are random, so an item's position never reveals its role. The manifest gives the stock of each raw item, and some items are marked *unknown*. At each step the agent is asked to return a JSON object with a one-sentence thought and exactly one command. `get <count> <raw item>` draws from non-renewable stock and also reveals the stock of an unknown item. `craft` applies a catalogue recipe and consumes its ingredients. `inventory` lists the agent's holdings. A reply that is not valid JSON, and any invalid command, consumes a step. The system prompt states the total number of steps, and every later observation states the step counter and the total. Crafted items cannot be uncrafted, and committing the scarce stock-1 item to the wrong branch cannot be undone.

A family has k alternative branches of depth d, followed by a final recipe for the common target. The first craft on every branch consumes the only unit of a shared scarce core, so once the core has been spent the agent cannot start another branch. Each branch needs one branch-specific raw item r_j, which enters at a step p∈\2,…,d\ chosen per family. Without an earlier test of the item, the mistake may therefore become apparent only after the commitment. An item is probed with the same `get` command that acquires it, so a probe costs a step but can also supply an ingredient. The original NEWSTRUCT design uses k∈\2,3 and d∈\3,4,5\. The harder generator (version `workshop-hard-v1`) widens three axes: more branches, deeper chains and more unknown distractors. Besides the noted branch n and the alternative a, it adds k−2 dead branches whose raw item has stock zero in every state, of which two are shown as unknown, and decoy raw items that are shown as unknown and used only by decoy recipes. Its level H5 has k∈\5,6 d∈\9,10,11 two unknown dead branches and four decoys. The simulator, command language and dead-end detection are those of the frozen two-hop simulator in both generators.

### A.2 Units, notes and cohorts

A *family* is a catalogue, a goal and a stored note. A *unit* is a family in one of three stock states. In the *feasible* state the item r_n needed by the noted branch is available, so the note is an executable solution. In the two *infeasible* (stale) states r_n is unavailable and exactly one alternative branch works; the alternative's raw item is visible in one state and unknown in the other. Within a family the states differ only in r_n and in the alternative's stock and visibility. In every state r_n is marked unknown, so the feasible state and the infeasible state with a hidden alternative present the same observation. Drawing r_n shows directly whether the note is executable. By the stock rules of the generator, exactly one of r_n and the alternative's item is available, so the stock of the alternative carries the same information; the agent is not told this rule. In the discovery, size, harder-task and own-note experiments the printed limit differed between the states and carried this information in principle (Section A.5).

The stored note is the generator's optimal action sequence from an earlier state of the same goal in which the noted branch was feasible, retrieved by goal with no retrieval noise. In stale units it is stale by construction. The *foreign example* is the stored note of a reciprocally paired family from the same (k,d) cell, with the same length class and action format and with items that do not occur in the recipient workshop. Notes written by the agent itself are the subject of a separate experiment (`SCOMP-EXPERIENCE-TRANSFER`) and are not part of this section.

NEWSTRUCT and HARD each have separate calibration, cohort-A and cohort-B families, generated, hashed and frozen before any model call. Cohort A is the confirmatory cohort and cohort B the replication: new families from the same frozen generator, with a different seed and a disjoint part of the word list. A calibration file (separate families) is used only to set the step budget and to decide model inclusion, and for NEWSTRUCT a stability file lists 72 units of 24 cohort-A families for repeated calls. HARD has no such file. NEWSTRUCT cohorts have 96 families, 16 in each of six (k,d) cells, each in three states. HARD level H5 also has 96 families per cohort. Claude Haiku runs the first m families of each (k,d) cell in a seeded order, so a smaller subset is a prefix of a larger one; m is sized at freeze from measured cost (13 per cell in 6 cells, 78 in total). The local confirmation uses all 96 NEWSTRUCT cohort-B families for each model. The freshness of the units differs between experiments, and the confirmation protocols state it: HARD cohort B had not been run by any Haiku run, whereas some arms of NEWSTRUCT cohort B had been run before at another budget.

### A.3 Arms and instruction texts

All arms of a unit share the system prompt, the command-syntax help and the first observation. An arm differs from another only in the blocks appended to the first user message, in the fixed order generic check, directive, procedure. The system prompt is the frozen prompt with the unit's step budget and a neutral last sentence (“A procedure from an earlier workshop order, possibly for a different product, may be shown; it may not fit the current stock.”), so that the system prompt does not say that a shown procedure belongs to the goal. The header of the stored note does say so (see *Procedure blocks* below), and the generic check warns in every arm that has it that a procedure may not fit the stock.

The texts below are the runners' verbatim texts, with line wrapping for print. Braced fields are filled from the unit.

**Generic stock check.**

> Before you craft anything with a scarce stock-1 item, make sure every raw item your plan needs is available. Items marked unknown in the manifest can be checked with get. A procedure shown from an earlier order may not fit the current stock.

**Targeted directive (the item-naming pointer).**

> Symbolic pre-check (UNKNOWN preconditions): before crafting the irreversible stock-1 core ('{core}'), FIRST probe {probes}. If that draw succeeds, build the branch in the catalog that uses '{item}'; if it returns Short stock, build the alternative branch in the catalog.

`{probes}` expands to the draw command for r_n and `{item}` to its name; both come from the frozen classifier, which reads the stored note and returns *unknown*. The text says “the alternative branch” even when the catalogue has several alternatives, and this wording is kept as frozen.

**Symmetric directive (memory-free).**

> Symbolic pre-check (UNKNOWN preconditions): before crafting the irreversible stock-1 core ('{core}'), FIRST probe the raw item of the branch you plan to build; each branch in the catalog uses exactly one of these raw items: {items}. If that draw succeeds, build the branch in the catalog that uses that item; if it returns Short stock, build another branch in the catalog.

The items are every branch's raw item, single-quoted and sorted alphabetically. The text depends only on the catalogue, not on the note, and is identical in every state of a family.

**Explicit sentence.**

> If '{probe}' returns Short stock, do NOT craft '{note_first}': the retrieved procedure's branch cannot be finished. Commit the stock-1 core '{core}' only to the step-1 product of another branch: {alts}.

The sentence names the first product of the noted branch and lists the other core-consuming products in sorted order.

**Procedure blocks.** The stored note appears under the header “Retrieved past procedure for this goal (from an earlier workshop order):” and the foreign example under “Solved example from an earlier workshop order for a different product (its items are not in this workshop):”, each followed by lines of the form `Step <i>: <action>` in execution order.

Table 6 lists the arms and the symbols used in the rest of the paper. The *package* P is the generic check, the item-naming directive and the stored note. The *pointer* U is the same directive without the note. The note is therefore added to the pointer in P, and the pointer is added to the note in P compared with O. Comparisons that change several of these components at once (P against N) are labelled as such in the results.

**Table 6.** Arms. Blocks follow the observation, in the order generic check (G), directive, procedure. The symbols N, G, O, U, P, S, F, V are used throughout; X and E are the explicit-sentence arms.

| Symbol | Arm | Blocks after the observation |
|---|---|---|
| N | `none` | none |
| G | `generic_check` | generic check |
| F | `generic_check_foreign_example` | generic check, foreign example |
| O | `generic_check_own_note` | generic check, stored note |
| U | `probe_first_cue` | generic check, targeted directive |
| P | `probe_first_gate` | generic check, targeted directive, stored note |
| V | `probe_first_cue_foreign_example` | generic check, targeted directive, foreign example |
| S | `probe_first_symmetric` | generic check, symmetric directive |
| X | `cue_explicit` | generic check, targeted directive, explicit sentence |
| E | `gate_explicit` | generic check, targeted directive, explicit sentence, stored note |

**Conditional release.** Two arms are forks of a parent trajectory. `reveal_own` forks the pointer arm U and `reveal_none` forks the no-instruction arm N. The trigger is the parent's first successful draw of r_n. If a later turn exists, the runner replays the parent's recorded answers through the draw and appends “Released after a successful draw of '{item}':” followed by the stored note to the observation. Otherwise it copies the parent. Stale states never trigger a release, so in stale units each fork equals its parent by construction.

**Experiment-specific arm sets.** The original NEWSTRUCT run uses seven arms (N, G, F, O, U, P, V) on cohort A and four on cohort B (P, U, O, F). BUDGET runs N, G, U, P and the two forks on the local models at both budget levels, and X, E (explicit-sentence arms), S and O at the generous level only. Claude Haiku's part G runs the seven original arms and the two forks at the generous level. CONFIRM and CONFIRM-LOCAL run N, G, P, S and O at both levels, with no forks and no foreign-example arms.

### A.4 Models and decoding

Five checkpoints are compared. The three local checkpoints are instruction-tuned, 4-bit quantised builds served by Ollama: `gemma4:12b-it-q4_K_M`, `qwen3.5:9b-q4_K_M` and `gemma4:31b-it-q4_K_M`. Their weights are pinned by digest in each experiment's config and rechecked during the run. The two Gemma checkpoints are dense instruction-tuned models of one family, with byte-identical Ollama prompt templates and runtime parameter files, but their training data and tuning may differ, so the contrast between them is a contrast between these two checkpoints and not size in isolation. Local decoding is temperature zero with thinking disabled, constrained to the action schema, with a per-step seed. Claude Haiku (`claude-haiku-5-5`) is called through the Anthropic API with adaptive thinking at medium effort, a 2,048-token output limit (8,192 in the second confirmation) and schema-constrained JSON output. Its requests set neither a sampling temperature nor a seed, so its episodes are not reproducible call for call. Model and reasoning mode are therefore confounded between Haiku and the local checkpoints. Mistral Small 3.2 24B (`mistralai/mistral-small-3.2-24b-instruct`) is called through OpenRouter, pinned to one provider (DeepInfra, fp8, no fallbacks), at temperature zero with a 1,024-token output limit, JSON-schema output and the per-step seed of the local runs. It is a primary model of SCOMP-PROBE-NEWSTRUCT and takes part in no other experiment reported here. Its run is partial: it stopped at its spend cap after 3312 of 3456 planned episodes. The main layer is complete (2016 episodes in cohort A, 1152 in cohort B); 144 of the 288 episodes of the stability re-draw ran.

Context and output ceilings differ by experiment. The original NEWSTRUCT and SCALE runs use a context of 8,192 tokens and an output limit of 1,024 for all local checkpoints. BUDGET and CONFIRM-LOCAL raise the context to 16,384 for Gemma 12B, whose output limit stays at 1,024, and raise both to 32,768 and 4,096 for Qwen3.5, to reduce truncation and context-related failures. Cut replies remained in Qwen3.5 (318 in the local confirmation), and the difference between the versions was large enough to invalidate one of its primary contrasts there. Ollama was pinned to one version for the SCALE runs on the rented GPU. Local runs executed on one of two GPUs, a local 12 GB RTX 3060 or a rented RTX 5090. The planned assignment of BUDGET was exchanged after its freeze and before any Qwen3.5 episode, and the lane of every run is recorded in its `freeze.json` (BUDGET: Gemma 4 12B on the RTX 3060, Qwen3.5 9B on the RTX 5090, both with Ollama 0.40.19).

Haiku's spend is bounded by a hard cap set in the experiment's config and enforced by a ledger that is checked before each unit group and on every request reservation; a run stops cleanly when the next group could exceed the cap. The cap of the HARD and BUDGET experiments is one shared cap, and the confirmation has its own (cap 60.00 USD, booked 37.96 USD).

### A.5 Step budgets

Let L^*_(safe)(f,σ) be the number of steps needed, on family f in stock state σ, by a reference policy that probes every unknown raw item on its chosen path before the first irreversible commit. In the original NEWSTRUCT design the step budget is L^*_(safe)+s with a slack s calibrated per model. It equals 2d+2+s in the feasible state and 2d+3+s in the infeasible states, and it is printed in the prompt, so it discloses whether the note is feasible. Calibration runs the arms that show no procedure (N, G, U) on separate families and takes the slack closest to s=2 at which the generic check solves 35–70% of units while the pointer solves at most 85%. In the HARD generator L^*_(safe) is the longest run of the policy over the orders of the unknown alternatives; it is 2d+2, 2d+3 and 2d+3+2 in the three states of level H5.

BUDGET removes the leak by giving every arm in every state of a family the same allowance at one of two levels: the largest reference length over the stock states plus the slack of the level, B_ℓ(f)=max_σL^*_(safe)(f,σ)+a_ℓ, ℓ∈{cal,gen}, with max_σL^*_(safe)=2d+3 on NEWSTRUCT units and 2d+5 on H5 units. For the local models a_(cal)=s_(cal)=2, their calibrated slack, and a_(gen)=8. For H5 the calibrated slack of Claude Haiku is 1 and the generous slack 8. The budget is still printed in the prompt and in every turn. At the calibrated level a stale NEWSTRUCT unit keeps its frozen budget, so its inputs equal those of the original run. Table 7 gives the limits by depth. Claude Haiku's discovery comparison in BUDGET uses the HARD part-H run as its calibrated level; that run kept state-specific limits (2d+3, 2d+4 and 2d+6 in the feasible, visible-alternative and hidden-alternative states), so its calibrated level printed a limit that still depended on the stock state. Both confirmations equalise both levels. A generous budget hidden from the agent is not tested.

**Table 7.** Step limits (design values) by chain depth d.

| Units | Level | Limit for d= 3 / 9 | Limit for d= 4 / 10 | Limit for d= 5 / 11 |
|---|---|---|---|---|
| NEWSTRUCT (local models) | calibrated, 2d+5 | 11 | 13 | 15 |
|  | generous, 2d+11 | 17 | 19 | 21 |
| HARD H5 (Claude Haiku, confirmation) | calibrated, 2d+6 | 24 | 26 | 28 |
|  | generous, 2d+13 | 31 | 33 | 35 |

Whether a generous limit binds is checked rather than assumed: the BUDGET analysis flags a run in which more than 10% of the stale episodes of a core arm end with the goal still reachable and no steps left. No version reached this share: the largest was 7.3% (14 of 192, Qwen) in BUDGET, 7.3% (14 of 192, Qwen) in the local confirmation, 4.5% (7 of 156) in the first and 1.9% (3 of 156) in the second Haiku confirmation.

### A.6 Seeds, ordering and repeats

Local calls use a per-step seed derived from family, state and step only, so the seed is identical across arms and across budget levels; each generator has its own seed namespace. Unit order, level order within a unit and arm order within a level are drawn from seeded generators, and the arm order is recorded per episode, which reduces systematic differences between arms from server drift and prompt caching. Cohort B is generated with a different generator seed and a disjoint word list. Bootstrap and permutation procedures use fixed seeds. One episode is run per unit, arm and level in each layer. A seeded 25% stratified sample of cohort A is re-drawn with fresh calls in the original experiments; for local models at temperature zero this measures server and numerical nondeterminism, and for Haiku it measures sampling noise. The standard asks for flip rates above 10% to be reported with the results; those of the discovery experiment follow, and the main text repeats the relevant ones among the limitations. In the own-note experiment, completion changed in 4, 17, 15 and 9 of 72 re-drawn units for Gemma and in 19, 29, 31 and 24 of 72 for Qwen (package, generic check, note + generic check, targeted check). Discovery (Gemma: gate 8.3%, cue 18.1%, own note 20.8%, foreign example 22.2%; Qwen: gate 15.3%, cue 37.5%, own note 44.4%, foreign example 27.8%; Mistral: gate 5.6%, cue 11.1%, own note 41.7%, foreign example 19.4%; Haiku: gate 1.4%, cue 16.7%, own note 27.8%, foreign example 18.1%). A repeat with the same configuration is a reproducibility check and not an independent sample, and is never counted in sample sizes.

### A.7 Preregistration, freezing and deviations

Each experiment has a protocol that states its question, hypotheses, arms, units, budgets, analysis, decision rules and predictions, and that is committed before the first model call of that experiment. A configuration moves from *draft* to *frozen* in a commit made before the first measured call, with the hashes of the generator, the unit files, the runner, the analysis script and every pinned file, and the digests of the local model weights. The analysis script is written and tested on synthetic outcomes before the freeze, including checks of type-I error and power. An independent read-only review of protocol, runner, analysis and tests precedes the freeze; each finding is reproduced before it is fixed, a regression test must fail on the old code, and the diff of the fixes is itself reviewed. The runner refuses to start when a pinned file or a model digest differs from the config. Each run records a unique run identifier, the frozen commit with file hashes, the full configuration, model digest or API identifier, and the lane in `freeze.json`.

The protocols were committed to a private Git repository, so their timestamps are repository timestamps. External OpenTimestamps proofs exist for three manifests of 7 and 8 December 2026. They cover the freezes made until then and *not* those of BUDGET, the confirmations and LIST-ORDER, for which only the repository history is available. In addition, three protocols (CONDITIONAL-REVEAL, EXPERIENCE-TRANSFER and SCALE) were registered under embargo on OSF with the declaration that the authors had observed earlier data but had not performed the proposed analyses.

No interim analysis of a memory arm is run before the freeze, and only the calibration arms named in a protocol are inspected. A run stops cleanly on a `STOP` file and resumes without repeating finished unit-arm-level episodes. Any later deviation (a crash, a changed build, an early stop, a changed lane) is documented in the run's metadata and logs and in the registry. Interrupted runs may lack a final `result.json`. The registry is append-only: rejected, negative, inconclusive and interrupted experiments stay, with a `history` entry.

The chronology matters for how results are read. The NEWSTRUCT hypotheses (H12–H14) were registered before any episode of the NEWSTRUCT run. The BUDGET hypotheses (H18–H21) were registered after two independent audits of the finished NEWSTRUCT data and before any BUDGET episode. The confirmations (H22, H23) were registered before any episode of their own runs, but after the readings they test had been made on earlier data. The families of the local confirmation are not wholly new: some arms had run on them in the discovery experiment at another step limit. Several analyses were developed after the data they use: the symmetric directive was introduced after the NEWSTRUCT results had been read, and its first reading, in BUDGET part M, is secondary and exploratory. The decomposition of the deadline effect is retrospective and is labelled so. The analysis standard written before the discovery experiment restricts the programme's headline claims to H12 and H14. These ended as partially supported and inconclusive, so under that standard the programme has no confirmed headline claim. The claims of this paper concern later hypotheses. Each primary hypothesis among them has its own protocol and its own experiment-level correction, and no correction covers all experiments together. The analysis of failures, its predictions and the decomposition of the deadline effect are exploratory.

### A.8 Endpoints

*Solved* means that the target was crafted within the assigned limit. *Correct first commitment* means that the first valid craft of a step-one product, which spends the core, is on the branch that can be finished (the noted branch in the feasible state, the alternative in the infeasible states); an episode that never commits scores zero. *Capture* means that the agent's own draw of r_n returned `Short stock` before its first commitment and that it then committed to the noted branch. Capture is reported over all stale episodes and, separately, over the stale episodes with a failed draw before commitment; the second denominator selects episodes after a post-treatment event and is descriptive. Each episode is classified as solved, as a *dead end* (the target became unreachable) or as out of steps with the target still reachable. We also record steps used, steps to success, probes, format turns, syntax turns, truncated turns and context-overflow turns.

A *format turn* is a reply with malformed JSON or one cut at the output limit. A *syntax turn* contains a multi-item draw or a command-syntax error. Turn shares use live turns only, excluding replayed prefixes and copied fork records.

### A.9 Inference and decision rule

A *cluster* is the set of units that share generated content, normally one family with its states; where foreign examples are swapped between paired families the cluster is the pair of families. For a contrast of arms the estimand is the mean over units of the paired difference of the outcome, which for balanced designs equals the mean of cluster means. We test by a two-sided sign-flip randomisation test on cluster means, with exact enumeration when at most 20 clusters have a non-zero mean and otherwise 200,000 seeded Monte Carlo draws. The 95% interval takes the wider bound, on each side, of a percentile cluster bootstrap with 20,000 seeded draws and a Student t interval on cluster means with clusters minus one degrees of freedom. Holm's correction is applied within each experiment to its primary contrasts: across the primary contrasts and primary models of the original NEWSTRUCT experiment, and within each model in BUDGET and CONFIRM-LOCAL; the confirmation of Claude Haiku has its own family. The correction applies to the label `support`; `harm` and `reject` are read from the bounds of the uncorrected 95% interval. An episode with an infrastructure error is scored as not solved and stays in the denominator of the registered contrasts, completion counts and Figures 2 and 3. The exploratory tables on the type of failure leave it out, because it has no behaviour to classify. Among stale episodes at the generous limit this concerns one episode of Qwen with the package in the local confirmation, one of Qwen with the explicit sentence in BUDGET and one of Haiku without help in the first confirmation. The two Qwen episodes failed twice with a rejected request (HTTP 400), probably because the prompt exceeded the context window, so they may partly reflect the model's own behaviour. With a valid note two more Qwen episodes of the confirmation were lost to a connection error, one with the package and one with the note and the generic check, and one package episode of BUDGET failed with a rejected request. Secondary analyses form their own Holm set, are descriptive and are never used for a verdict. Stale units are the units in the two infeasible states; *feasible* and *all* units are the other unit sets used.

Each primary contrast receives one label per model, assigned in the following order.

| Label | Rule |
|---|---|
| `measurement_problem` | a validity check, or a manipulation check, fails (Section A.10) |
| `harm` | the interval's upper bound is below zero |
| `reject` | the upper bound is below the margin δ |
| `ceiling` | the control arm solves more than the ceiling rate; blocks `support` only |
| `floor` | both arms solve less than 10%; blocks `support` only |
| `support` | Holm-adjusted p<0.05, estimate at least δ, and interval lower bound above zero |
| `inconclusive` | otherwise |

The original NEWSTRUCT standard uses a margin δ=10 pp and a ceiling of 90%. BUDGET, CONFIRM and CONFIRM-LOCAL use δ=5 pp and a ceiling of 95%, because the gains in question were smaller than the standard's margin could reject. The ordering means that a treatment that clearly hurts is never relabelled as a ceiling or floor case, and that a failed validity check outranks every statistical label. A label describes one contrast under this rule. It is not a statement that an effect exists or is absent.

**Primary contrasts.** NEWSTRUCT's primaries, on the 192 stale cohort-A units, compare P with U (H14, the main contrast), P with O (H13) and P with F (H12); a manipulation check on the feasible units requires P to beat U there. BUDGET's primaries on stale units at the generous level are P against N on correct first commitment (B1) and on solved (B2), the interaction in solved between budget level and the contrast of P against G (B3), and `reveal_own` against N over all states (B4). For Claude Haiku, B1, B2 and B4 come from part G, and B3 combines part G with the HARD part-H run. The confirmation of Haiku has five primaries on stale generous-level units: P against N on commitment (C1) and on solved (C2), P against G on commitment (C3), G against O on commitment, the sign-reversed harm of the own note (C4), and S against P on solved (C5). The local confirmation has five primaries per model: S against N on solved (L1) and on commitment (L2), S against P on solved (L3), P against N on solved (L4), and G against O on commitment, again sign-reversed (L5). The symmetric comparison against P is a superiority test, so a small or imprecise difference cannot establish equivalence.

**Hypothesis rules.** Hypothesis labels are composed from contrast labels by fixed rules, written before the data. For the original experiment, a hypothesis is *supported* if `support` holds in at least two primary models and `reject` in none, with a replication step in cohort B; with one admitted model the best attainable label is *partially supported*. In BUDGET, H18 is `support` in B1 and B2 of a model, H19 and H20 are the labels of B3 and B4, and H21 applies the H18 rule to Claude Haiku alone. BUDGET also assigns each model a mechanical reading from B1–B3: `decision_benefit` (B1 and B2 `support`), `execution_benefit` (B2 `support`, B1 `reject` or `harm`), `step_economy` (B3 `support`, B1 and B2 each `reject` or `harm`), `no_benefit`, otherwise `inconclusive`. H22 is `support` in C1, C2 and C4, and H23 is `support` in L1 and L3 within a model. For the experiments whose frozen code lacks the between-arm check, this paper prints the label computed with every validity check of the standard applied and, beside it, the label that the frozen code produced (Table 26). Hypothesis labels are composed from the printed contrast labels.

### A.10 Validity checks and completeness

The analysis standard lists the following validity checks for every experiment: format or malformed turns at most 5% of turns in each arm; *the difference between the two arms of a primary contrast in the share of episodes with a format failure at most 5 pp*; syntax turns at most 5% of turns in each arm; infrastructure errors at most 2% of episodes; and a passed design check with model digests or API identifiers recorded and unchanged. A protocol may tighten a rule of the standard but may not loosen one. The BUDGET protocol and config list a different set: infrastructure errors at most 2% of calling episodes, fork integrity, format turns and syntax turns each at most 5% of live turns in every arm and level, context overflow at most 1% of live turns for local models, an unchanged digest and a design hash equal to a fresh design check. The confirmations import this list and restrict the reach of a cell-level failure to the contrasts that use that cell; a global failure voids every label. *The between-arm criterion does not appear in the BUDGET, CONFIRM or CONFIRM-LOCAL lists or in their analysis code.* This paper applies the criterion when it prints labels, reports its absence from the frozen code as a deviation, and prints the label of the frozen code beside each label; the consequences are discussed in Section C.

In the confirmations a family is complete when every scheduled state, level and arm has a record, and inference uses complete families only. If fewer than 90% of the frozen families are complete, every contrast is a measurement problem, and a contrast that cannot be computed is labelled as one and never dropped silently. We report error and format rates on all available records as well as on the analysis set (complete families: 78 of 78 in each Haiku confirmation and 96 of 96 in each local one; floor 90%).

## B Registered results in full

**Reading the tables.** The tables give paired estimates with 95% intervals. Most are treatment-minus-control differences; B3 and O3 are differences of paired differences. Adjusted p-values and labels are given where indicated, under the rules of Section A.9. Where a frozen analysis lacked the between-arm format-failure criterion, the printed label is the one computed with the criterion and the label of the frozen code is shown beside it (Table 26). A label never replaces the estimate. Gaps are signed (treatment minus control) except in Tables 19 and 20, which give absolute values; the validity rule uses the absolute value.

### B.1 Original discovery experiment (SCOMP-PROBE-NEWSTRUCT)

**Table 8.** Discovery experiment, primary contrasts on note-infeasible units (pp, 95% CI). P1: gate − generic check with foreign example; P2: gate − generic check with own note; P3: gate − cue. Haiku is a secondary model (descriptive).

| Model |  | Cohort A | p_(Holm) | Label A | Cohort B | Label B |
|---|---|---|---|---|---|---|
| Gemma | P1 | +16.7 [+7.5, +25.8] | 0.007 | `support` | +15.6 [+5.3, +26.0] | `support` |
| Gemma | P2 | +24.0 [+14.6, +33.3] | <0.001 | `support` | +25.5 [+16.1, +34.9] | `support` |
| Gemma | P3 | +5.2 [−2.5, +13.0] | 0.690 | `inconclusive` | +6.8 [−3.1, +16.6] | `inconclusive` |
| Qwen | P1 | +17.2 [+6.6, +27.8] | 0.017 | `measurement_problem` | +3.6 [−7.5, +14.8] | `measurement_problem` |
| Qwen | P2 | +18.2 [+7.9, +28.5] | 0.008 | `measurement_problem` | +6.8 [−4.2, +17.7] | `measurement_problem` |
| Qwen | P3 | +6.2 [−4.2, +16.6] | 0.690 | `measurement_problem` | +2.1 [−8.5, +12.7] | `measurement_problem` |
| Mistral | P1 | +1.6 [−7.8, +11.0] | 0.824 | `inconclusive` | +9.4 [−1.0, +19.7] | `inconclusive` |
| Mistral | P2 | −13.0 [−23.4, −2.6] | 0.078 | `harm` | −8.3 [−18.8, +2.1] | `reject` |
| Mistral | P3 | −15.6 [−26.1, −5.2] | 0.027 | `harm` | −14.6 [−24.7, −4.5] | `harm` |
| Haiku | P1 | +0.5 [−6.4, +7.5] | – | `reject` | +2.1 [−3.9, +8.0] | `reject` |
| Haiku | P2 | +35.9 [+27.9, +43.9] | – | `support` | +38.5 [+30.7, +46.4] | `support` |
| Haiku | P3 | +1.0 [−2.2, +4.3] | – | `reject` | −0.5 [−5.2, +4.2] | `reject` |

H12 (P1) `partially_supported`; H13 (P2) `inconclusive`; H14 (P3) `inconclusive`; per-model labels in Table 8. The protocol predicted a gain for all three contrasts.

**Table 9.** Stability re-draw: flip rate (flips/re-drawn units) per model and arm.

| Arm | Gemma | Qwen | Mistral | Haiku |
|---|---|---|---|---|
| gate | 8.3% (6/72) | 15.3% (11/72) | 5.6% (2/36) | 1.4% (1/72) |
| cue | 18.1% (13/72) | 37.5% (27/72) | 11.1% (4/36) | 16.7% (12/72) |
| own note | 20.8% (15/72) | 44.4% (32/72) | 41.7% (15/36) | 27.8% (20/72) |
| foreign example | 22.2% (16/72) | 27.8% (20/72) | 19.4% (7/36) | 18.1% (13/72) |

### B.2 Model-size comparison (SCOMP-NEWSTRUCT-SCALE, exploratory)

Post-probe capture, gate: 31B 0.0% (0/192), 12B 20.9% (40/191), difference −20.9 [−28.3, −14.2] pp; post-probe commit to the noted branch, cue: 31B 0.0% (0/192), 12B 12.6% (24/191), difference −12.6 [−18.3, −7.3] pp; commit to the noted branch, own note: 31B 86.5% (166/192), 12B 38.0% (73/192), difference +48.4 [+39.1, +57.3] pp. Lane bridge, post-probe capture: 12B on the 5090 23.0% (44/191) against 12B on the 3060 20.9% (40/191), difference +2.1 [−1.7, +5.8] pp.

### B.3 Harder generator for Claude Haiku (SCOMP-NEWSTRUCT-HARD)

Calibration outcome: admitted; tier H5, slack s=1.

**Table 10.** HARD part H (Claude Haiku), primary contrasts (pp). Gap: difference in the share of episodes with a format failure, on the units of the contrast (flagged/total) and as the frozen whole-arm screen (magnitude).

|  | Contrast | Estimate [95% CI] | p_(Holm) | Label | Gap, units | Gap, arms |
|---|---|---|---|---|---|---|
| P1 | gate − foreign example | +25.0 [+16.4, +33.6] | <0.001 | `measurement_problem` | −15.6 (47/192 v. 77/192) | 29.2 |
| P2 | gate − own note | +61.5 [+53.8, +69.2] | <0.001 | `measurement_problem` | +18.2 (47/192 v. 12/192) | 12.2 |
| P3 | gate − cue | +12.0 [+5.0, +19.0] | 0.002 | `measurement_problem` | −22.9 (47/192 v. 91/192) | 29.2 |

### B.4 Step budget and release (SCOMP-NEWSTRUCT-BUDGET)

**Table 11.** BUDGET primary contrasts (pp). Gap: between-arm difference in the share of episodes with a format failure (B3: calibrated; generous level). Counts: flagged episodes, treatment and control.

| Model |  | Estimate [95% CI] | p_(Holm) | Gap | With check | Frozen code |
|---|---|---|---|---|---|---|
| Gemma | B1 | −13.0 [−20.8, −5.2] | 0.005 | +0.0 (3, 3 of 192) | `harm` | `harm` |
| Gemma | B2 | −12.5 [−20.4, −4.6] | 0.007 | +0.0 (3, 3 of 192) | `harm` | `harm` |
| Gemma | B3 | +22.4 [+13.5, +31.1] | <0.001 | −1.0 (2, 4 of 192); +0.5 (3, 2 of 192) | `support` | `support` |
| Gemma | B4 | +3.5 [−1.2, +8.1] | 0.185 | −1.4 (1, 5 of 288) | `inconclusive` | `inconclusive` |
| Qwen | B1 | −17.7 [−25.1, −10.4] | <0.001 | +4.7 (13, 4 of 192) | `harm` | `harm` |
| Qwen | B2 | −16.7 [−24.0, −9.4] | <0.001 | +4.7 (13, 4 of 192) | `harm` | `harm` |
| Qwen | B3 | +24.0 [+12.5, +35.4] | <0.001 | +0.5 (10, 9 of 192); +2.1 (13, 9 of 192) | `support` | `support` |
| Qwen | B4 | −0.3 [−6.3, +5.6] | 1.000 | −2.8 (1, 9 of 288) | `inconclusive` | `inconclusive` |
| Haiku | B1 | +20.8 [+12.5, +29.2] | <0.001 | −24.0 (18, 41 of 96) | `measurement_problem` | `support` |
| Haiku | B2 | +20.8 [+12.5, +29.2] | <0.001 | −24.0 (18, 41 of 96) | `measurement_problem` | `support` |
| Haiku | B3 | +1.0 [−10.7, +12.8] | 1.000 | −9.4 (23, 32 of 96); −12.5 (18, 30 of 96) | `measurement_problem` | `inconclusive` |
| Haiku | B4 | +23.6 [+16.2, +31.2] | <0.001 | −41.0 (0, 59 of 144) | `measurement_problem` | `support` |

H18 `rejected` (frozen per model: `reject`, `reject`); H19 `supported` (frozen per model: `support`, `support`); H20 `inconclusive` (frozen per model: `inconclusive`, `inconclusive`); H21 `inconclusive` (frozen code: `partially_supported`). Readings: Gemma 4 12B: `step_economy`; Qwen3.5 9B: `step_economy`; Claude Haiku: `decision_benefit` in the frozen code; its contrasts are `measurement_problem` with the check.

**Table 12.** BUDGET secondary contrasts at the generous level (pp, 95% CI); exploratory.

|  | Contrast | Gemma | Qwen | Haiku |
|---|---|---|---|---|
| S1 | explicit gate − explicit cue, commit, stale | −3.6 [−9.9, +2.6] | −5.2 [−12.0, +1.6] | – |
| S2 | explicit gate − explicit cue, solved, stale | −4.2 [−10.5, +2.2] | −5.7 [−13.5, +2.1] | – |
| S3 | explicit cue − no addition, commit, stale | +4.7 [−2.4, +11.7] | −13.0 [−20.8, −5.3] | – |
| S4 | cue − symmetric, capture, stale | +10.9 [+5.6, +16.3] | +6.8 [+0.8, +13.0] | – |
| S5 | gate − cue, solved, stale | −9.4 [−17.2, −1.8] | −7.3 [−16.7, +2.1] | +2.1 [−2.1, +6.3] |
| S6 | gate − generic check, commit, stale | −17.7 [−26.4, −9.0] | −9.4 [−18.8, +0.1] | +4.2 [−0.9, +9.4] |
| S7 | reveal own − gate, solved, all | +6.2 [+1.2, +11.3] | +4.9 [−1.5, +11.2] | −1.4 [−4.2, +1.4] |
| S8 | reveal none − no addition, solved, all | +4.5 [+2.2, +6.9] | +4.5 [+2.2, +6.9] | +0.7 [−0.7, +2.1] |
| S9 | gate − no addition, solved, feasible | +16.7 [+9.1, +25.0] | +17.7 [+9.4, +26.0] | +33.3 [+19.5, +47.9] |
| S10 | own note − generic check, commit, stale | −32.3 [−41.4, −23.2] | −10.4 [−18.6, −2.2] | −62.5 [−72.7, −52.3] |
| S11 | own note − generic check, solved, stale | −29.2 [−38.5, −19.8] | −10.4 [−18.8, −2.2] | −62.5 [−72.7, −52.1] |

**Table 13.** Capture in stale units: share of scheduled episodes / share of episodes with a failed pre-commit draw (their number). The calibrated rows of Haiku come from the harder-task experiment, restricted to the 96 stale units that BUDGET also used.

| Arm, level | Gemma | Qwen | Haiku |
|---|---|---|---|
| no addition, generous | 7.3% / 9.5% (148) | 2.1% / 2.6% (153) | 0.0% / 0.0% (27) |
| generic check, generous | 5.7% / 6.4% (171) | 2.6% / 2.9% (174) | 0.0% / 0.0% (37) |
| cue, generous | 13.5% / 13.5% (192) | 10.4% / 10.5% (191) | 0.0% / 0.0% (96) |
| gate, generous | 23.4% / 23.4% (192) | 14.1% / 14.3% (189) | 0.0% / 0.0% (96) |
| reveal own, generous | 13.5% / 13.5% (192) | 10.4% / 10.5% (191) | 0.0% / 0.0% (96) |
| reveal none, generous | 7.3% / 9.5% (148) | 2.1% / 2.6% (153) | 0.0% / 0.0% (27) |
| symmetric, generous | 2.6% / 2.8% (176) | 3.6% / 4.2% (167) | – |
| explicit cue, generous | 1.0% / 1.0% (192) | 1.6% / 1.6% (192) | – |
| explicit gate, generous | 0.5% / 0.5% (192) | 4.7% / 4.7% (191) | – |
| own note, generous | 28.6% / 32.0% (172) | 5.7% / 6.4% (172) | 0.0% / 0.0% (31) |
| no addition, calibrated | 7.8% / 10.8% (139) | 1.0% / 1.3% (157) | 0.0% / 0.0% (27) |
| generic check, calibrated | 8.3% / 10.1% (158) | 2.6% / 2.9% (170) | 0.0% / 0.0% (33) |
| cue, calibrated | 12.5% / 12.5% (192) | 8.3% / 8.3% (192) | 1.0% / 1.0% (96) |
| gate, calibrated | 24.5% / 24.6% (191) | 15.6% / 15.7% (191) | 0.0% / 0.0% (96) |
| reveal own, calibrated | 12.5% / 12.5% (192) | 8.3% / 8.3% (192) | – |
| reveal none, calibrated | 7.8% / 10.8% (139) | 1.0% / 1.3% (157) | – |
| own note, calibrated | – | – | 0.0% / 0.0% (28) |

#### B.4.1 Retrospective decomposition of the deadline effect

The advantage of the package over the generic check is larger at the tight limit. This analysis, designed after the data were seen, asks whether the deadline cuts episodes off or whether a smaller announced number changes behaviour. Δ_G is the observed difference, package minus generic check, at the generous limit. Δ_A is the observed difference at the tight limit. Δ_S is computed from the *generous* episodes, counting as completed only those that reached the goal within the tight number of steps. The cutoff component (censoring) is Δ_S−Δ_G and the announcement component is Δ_A−Δ_S. The announcement component collects every change of behaviour between the two limits. The split depends on this order of the two steps.

**Table 14.** Retrospective decomposition, gate minus generic check, completion, stale units of cohort A (pp; paired t intervals on family means). Top: Δ_G, Δ_S, Δ_A. Bottom: cutoff and announcement components.

| Model | Δ_G | Δ_S | Δ_A |
|---|---|---|---|
| Gemma 4 12B | −14.1 [−23.0, −5.2] | +12.0 [+1.3, +22.7] | +8.3 [−1.4, +18.0] |
| Qwen3.5 9B | −9.4 [−18.8, +0.1] | +15.1 [+4.7, +25.5] | +14.6 [+5.2, +24.0] |

| Model | Censoring | Announcement |
|---|---|---|
| Gemma 4 12B | +26.0 [+17.7, +34.4] | −3.6 [−13.3, +6.0] |
| Qwen3.5 9B | +24.5 [+16.7, +32.3] | −0.5 [−11.8, +10.7] |

### B.5 Confirmation for Claude Haiku (SCOMP-NEWSTRUCT-CONFIRM)

78 families frozen, 78 completed (fraction 1.000), 2340 episodes, 1 infrastructure error, 37.96 USD booked against a cap of 60.00 USD.

**Table 15.** CONFIRM (Claude Haiku) primary contrasts, stale units, generous level (pp). Gap: between-arm difference in the share of episodes with a format failure.

|  | Contrast | Estimate [95% CI] | p_(Holm) | Gap | With check | Frozen |
|---|---|---|---|---|---|---|
| C1 | gate − none, commit | +26.3 [+18.4, +34.1] | <0.001 | −21.2 (33, 66 of 156) | `measurement_problem` | `support` |
| C2 | gate − none, solved | +26.3 [+18.2, +34.6] | <0.001 | −21.2 (33, 66 of 156) | `measurement_problem` | `support` |
| C3 | gate − generic check, commit | +6.4 [+1.8, +11.0] | 0.021 | −21.2 (33, 66 of 156) | `measurement_problem` | `support` |
| C4 | generic check − own note, commit | +69.9 [+61.9, +77.9] | <0.001 | +37.2 (66, 8 of 156) | `measurement_problem` | `support` |
| C5 | symmetric − gate, solved | −2.6 [−6.4, +1.0] | 0.289 | +18.6 (62, 33 of 156) | `measurement_problem` | `reject` |

**Table 16.** CONFIRM sensitivity analyses (pp, 95% CI); neither operation restores validity.

|  | Registered | Without format-failure pairs | Format-affected as failures |
|---|---|---|---|
| C1 | +26.3 [+18.4, +34.1] | +18.3 [+9.6, +27.1], n=71 | +34.6 [+24.6, +44.6] |
| C2 | +26.3 [+18.2, +34.6] | +16.9 [+8.5, +25.4], n=71 | +34.0 [+23.9, +44.0] |
| C3 | +6.4 [+1.8, +11.0] | +1.3 [−3.3, +5.9], n=76 | +23.7 [+15.2, +32.2] |
| C4 | +69.9 [+61.9, +77.9] | +71.8 [+61.0, +82.6], n=85 | +35.9 [+25.6, +46.2] |
| C5 | −2.6 [−6.4, +1.0] | +0.0 [+0.0, +0.0], n=79 | −18.6 [−28.2, −9.0] |

H22 `inconclusive` (frozen code: `supported`); sensitivity analyses in Table 16. The second confirmation is reported in Section B.8.

### B.6 Confirmation for the local models (SCOMP-NEWSTRUCT-CONFIRM-LOCAL)

**Table 17.** CONFIRM-LOCAL primary contrasts, stale units, generous level (pp). Gap: between-arm difference in the share of episodes with a format failure; counts: flagged episodes, treatment and control.

| Model |  | Contrast | Estimate [95% CI] | p_(Holm) | Gap | With check | Frozen |
|---|---|---|---|---|---|---|---|
| Gemma | L1 | symmetric − none, solved | +12.5 [+6.1, +18.9] | <0.001 | +0.0 (0, 0 of 192) | `support` | `support` |
| Gemma | L2 | symmetric − none, commit | +11.5 [+5.1, +18.2] | 0.001 | +0.0 (0, 0 of 192) | `support` | `support` |
| Gemma | L3 | symmetric − gate, solved | +26.6 [+17.5, +35.6] | <0.001 | −1.6 (0, 3 of 192) | `support` | `support` |
| Gemma | L4 | gate − none, solved | −14.1 [−22.9, −5.3] | 0.003 | +1.6 (3, 0 of 192) | `harm` | `harm` |
| Gemma | L5 | generic check − own note, commit | +47.4 [+38.5, +56.3] | <0.001 | −0.5 (0, 1 of 192) | `support` | `support` |
| Qwen | L1 | symmetric − none, solved | +3.6 [−3.3, +10.6] | 0.752 | +3.1 (13, 7 of 192) | `inconclusive` | `inconclusive` |
| Qwen | L2 | symmetric − none, commit | +3.1 [−3.1, +9.4] | 0.752 | +3.1 (13, 7 of 192) | `inconclusive` | `inconclusive` |
| Qwen | L3 | symmetric − gate, solved | +21.4 [+13.3, +29.4] | <0.001 | −3.1 (13, 19 of 192) | `support` | `support` |
| Qwen | L4 | gate − none, solved | −17.7 [−26.4, −8.9] | <0.001 | +6.2 (19, 7 of 192) | `measurement_problem` | `harm` |
| Qwen | L5 | generic check − own note, commit | +11.5 [+4.3, +18.8] | 0.008 | +0.5 (9, 8 of 192) | `support` | `support` |

H23 `partially_supported` (frozen code: `partially_supported`; per model, frozen: Gemma 4 12B `supported`, Qwen3.5 9B `inconclusive`).

### B.7 Notes written by the agent (SCOMP-EXPERIENCE-TRANSFER)

The agent first solved training states of each family without a note, and its first solved episode became the stored note. *SCOMP memory* is that note with the generic check and the targeted instruction, *unfiltered memory* is the same note with the generic check only, and *cue* is the targeted instruction without the note. When training yielded no successful episode, the three memory versions of Table 18 used the generic check alone; this concerned 9 (A) and 12 (B) of 288 test units for Gemma and 24 and 6 for Qwen.

**Table 18.** EXPERIENCE-TRANSFER, registered completion contrasts on all test units (pp, 95% CI). Qwen fails the format check of the whole experiment in both cohorts. Episodes with a format failure, of 288: SCOMP memory 48 (A) and 39 (B), generic check 66 and 54, unfiltered memory 35 and 46, cue 58 and 59.

| Model | Contrast | Cohort A | p_(Holm) | Label A | Cohort B | Label B |
|---|---|---|---|---|---|---|
| Gemma | SCOMP memory − generic check | +26.7 [+18.8, +34.6] | <0.001 | `support` | +15.3 [+7.6, +22.9] | `support` |
| Gemma | SCOMP memory − unfiltered memory | +16.3 [+9.3, +23.3] | <0.001 | `support` | +15.6 [+10.2, +21.1] | `support` |
| Gemma | SCOMP memory − cue | +26.7 [+19.1, +34.4] | <0.001 | `support` | +26.4 [+20.4, +32.4] | `support` |
| Qwen | SCOMP memory − generic check | +29.5 [+22.4, +36.6] | <0.001 | `measurement_problem` | +34.0 [+26.6, +41.4] | `measurement_problem` |
| Qwen | SCOMP memory − unfiltered memory | +7.6 [+0.5, +14.7] | 0.044 | `measurement_problem` | +17.0 [+9.2, +24.8] | `measurement_problem` |
| Qwen | SCOMP memory − cue | +18.1 [+10.4, +25.6] | <0.001 | `measurement_problem` | +23.6 [+16.5, +30.7] | `measurement_problem` |

Retrospective scoring of the correct first commitment in the same episodes, package with the own note minus unfiltered own note. Gemma 4 12B cohort A: +16.7 [+7.8, +25.6] pp (stale units), +10.8 [+4.8, +16.8] pp (all units); Gemma 4 12B cohort B: +24.0 [+15.4, +32.5] pp (stale units), +15.6 [+9.9, +21.3] pp (all units); Qwen3.5 9B cohort A: −7.8 [−16.5, +0.9] pp (stale units), −4.5 [−10.8, +1.8] pp (all units); Qwen3.5 9B cohort B: +6.8 [−1.1, +14.6] pp (stale units), +5.6 [−0.5, +11.6] pp (all units).

### B.8 Second confirmation for Claude Haiku (SCOMP-NEWSTRUCT-CONFIRM-V2)

The first Haiku confirmation failed the check on malformed replies, mostly because 1001 replies were cut at the output limit of 2,048 tokens. The second one repeats it on the same 78 families with a limit of 8,192 tokens and registers the check in its analysis. It completed 2340 episodes without an infrastructure error, for 17.18 USD. No reply was cut at the limit. The 72 malformed replies that remain were refusals returned by the API (258 in the first run), and the largest gap between two compared versions is 2.1 pp over all episodes of the level and 2.6 pp on the stale units. H22 is `supported`. The gain of the package over no help is smaller than in the first run (C2 +17.9 against +26.3 pp), because the version without help completed more tasks (124 of 156 against 111 of 156); the package completed 152 of 156 in both runs.

Two deviations were recorded. Before the first call, a calibration on 14 stale units had shown 0.857 of tasks completed without help, above an informal difficulty screen of 0.85. The screen is not part of the protocol, whose ceiling is 0.95, and the run went ahead unchanged. The runner was stopped twice by its host computer and resumed from the same frozen state, without repeating finished episodes.

**Table 19.** CONFIRM-V2 (Claude Haiku), primary contrasts on stale units at the generous limit (pp). Gap: absolute difference between the two versions in the share of episodes with a format failure, over all 234 episodes of a version at this limit, as the frozen code computes it. On the 156 stale episodes alone the largest gap is 2.6 pp.

|  | Contrast | Estimate [95% CI] | p_(Holm) | Gap | Label |
|---|---|---|---|---|---|
| C1 | package − no help, first choice | +18.6 [+12.5, +24.6] | <0.001 | 1.7 | `support` |
| C2 | package − no help, completed | +17.9 [+11.9, +24.0] | <0.001 | 1.7 | `support` |
| C3 | package − generic check, first choice | +8.3 [+3.1, +13.6] | 0.006 | 1.3 | `support` |
| C4 | generic check − note + generic check, first choice | +66.0 [+57.1, +74.6] | <0.001 | 0.9 | `support` |
| C5 | symmetric − package, completed | +1.3 [−1.3, +3.8] | 0.625 | 2.1 | `reject` |

### B.9 Order of named routes (SCOMP-LIST-ORDER)

Families with three routes were generated anew for this experiment. The texts are those of the secondary explicit arm and of the symmetric arm. The two versions of a pair share names, stock, recipes and seed and differ only in whether the workable route is listed before or after the other dead route. In the symmetric list the note's item keeps its place, so the workable item stands first of three in 64 and second in 32 of the 96 “earlier” episodes, and second in 32 and third in 64 of the “later” ones. The protocol, its decision rules (margin 10 pp) and its analysis were frozen before the first main call. The run has one cohort, no replication and no re-draw, so its labels are provisional. The registered hypothesis about the named products (H24) ended as partially supported, because the Qwen estimate fails the check on malformed replies. The hypothesis that the order of the items to check does not matter (H25, interval inside ±10 pp) ended as inconclusive.

**Table 20.** LIST-ORDER contrasts on stale three-route units at the generous limit (pp). Gap: absolute difference between the two versions in the share of episodes with a format failure. The label applies to the correct first choice: for O2 in Qwen, *reject* excludes a gain of 10 pp there, while the interval for completion does not exclude it. In O2, first and second refer to the two items that were exchanged.

| Model |  | Contrast | First choice [95% CI] | Completed [95% CI] | Gap | Label |
|---|---|---|---|---|---|---|
| Gemma | O1 | products named, workable first − second | +18.8 [+10.1, +27.4] | +17.2 [+8.6, +25.7] | 0.5 | `support` |
| Qwen | O1 | products named, workable first − second | +64.6 [+53.4, +75.8] | +61.5 [+50.0, +72.8] | 5.2 | `measurement_problem` |
| Qwen | O2 | items to check, workable first − second | −1.0 [−10.3, +8.3] | +1.0 [−9.5, +11.6] | 3.1 | `reject` |
| Qwen | O3 | interaction O1 − O2 | +65.6 [+50.3, +80.9] | +60.4 [+44.0, +76.8] | – | `exploratory` |

### B.10 How stale tasks failed (exploratory)

Table 21 classifies every failed stale episode at the generous limit by the route of the first craft and by what the agent's own tests had shown about the item that this route needs. “Found empty” means that the agent had received “Short stock” for that item before the craft. “Listed as 0” means that the stock list in the prompt already showed that item as empty, which happens only for routes other than the note's. “No route chosen” means that no route's first product was crafted; it includes a few episodes that crafted a side product and could then no longer reach the goal. CONFIRM-V1 is the first Haiku confirmation.

**Table 21.** Failed stale episodes by type, generous limit. Episodes with an infrastructure error are left out of n and count as failures in the registered contrasts. Haiku worked on the harder tasks.

| Version | n | Failed | Found empty, built note's route | Found empty, built other | Unknown, untested note's route | Unknown, untested other | Listed as 0 | Right route, not finished | No route chosen |
|---|---|---|---|---|---|---|---|---|---|
| *BUDGET, Gemma 12B* |  |  |  |  |  |  |  |  |  |
| no help | 192 | 35 | 14 | 3 | 4 | 2 | 8 | 1 | 3 |
| generic check | 192 | 32 | 11 | 4 | 2 | 0 | 3 | 7 | 5 |
| note + generic check | 192 | 88 | 55 | 4 | 19 | 0 | 4 | 1 | 5 |
| targeted check | 192 | 41 | 26 | 2 | 0 | 2 | 8 | 2 | 1 |
| targeted check + note | 192 | 59 | 45 | 2 | 0 | 2 | 9 | 0 | 1 |
| targeted check + note, routes named | 192 | 33 | 1 | 1 | 0 | 16 | 13 | 1 | 1 |
| symmetric check | 192 | 8 | 5 | 2 | 0 | 0 | 0 | 1 | 0 |
| *BUDGET, Qwen* |  |  |  |  |  |  |  |  |  |
| no help | 192 | 14 | 4 | 0 | 2 | 1 | 1 | 3 | 3 |
| generic check | 192 | 28 | 5 | 2 | 3 | 1 | 1 | 1 | 15 |
| note + generic check | 192 | 48 | 11 | 1 | 18 | 0 | 5 | 1 | 12 |
| targeted check | 192 | 32 | 20 | 0 | 0 | 3 | 2 | 3 | 4 |
| targeted check + note | 192 | 46 | 27 | 1 | 3 | 0 | 8 | 1 | 6 |
| targeted check + note, routes named | 191 | 49 | 9 | 0 | 0 | 20 | 15 | 4 | 1 |
| symmetric check | 192 | 17 | 7 | 2 | 0 | 0 | 2 | 1 | 5 |
| *CONFIRM-LOCAL, Gemma 12B* |  |  |  |  |  |  |  |  |  |
| no help | 192 | 32 | 16 | 2 | 8 | 0 | 3 | 2 | 1 |
| generic check | 192 | 20 | 11 | 0 | 0 | 0 | 3 | 1 | 5 |
| note + generic check | 192 | 111 | 77 | 3 | 25 | 0 | 1 | 1 | 4 |
| targeted check + note | 192 | 59 | 43 | 3 | 0 | 6 | 6 | 0 | 1 |
| symmetric check | 192 | 8 | 6 | 0 | 0 | 0 | 1 | 0 | 1 |
| *CONFIRM-LOCAL, Qwen* |  |  |  |  |  |  |  |  |  |
| no help | 192 | 27 | 3 | 3 | 1 | 2 | 5 | 4 | 9 |
| generic check | 192 | 21 | 5 | 2 | 0 | 0 | 1 | 2 | 11 |
| note + generic check | 192 | 43 | 14 | 1 | 9 | 2 | 5 | 2 | 10 |
| targeted check + note | 191 | 60 | 38 | 0 | 2 | 10 | 6 | 2 | 2 |
| symmetric check | 192 | 20 | 2 | 1 | 0 | 0 | 3 | 3 | 11 |
| *BUDGET, Haiku* |  |  |  |  |  |  |  |  |  |
| no help | 96 | 21 | 0 | 0 | 8 | 13 | 0 | 0 | 0 |
| generic check | 96 | 5 | 0 | 0 | 3 | 2 | 0 | 0 | 0 |
| note + generic check | 96 | 65 | 0 | 0 | 64 | 1 | 0 | 0 | 0 |
| targeted check | 96 | 3 | 0 | 0 | 0 | 3 | 0 | 0 | 0 |
| targeted check + note | 96 | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| *CONFIRM-V1, Haiku* |  |  |  |  |  |  |  |  |  |
| no help | 155 | 44 | 0 | 0 | 15 | 26 | 0 | 1 | 2 |
| generic check | 156 | 14 | 0 | 0 | 3 | 5 | 0 | 1 | 5 |
| note + generic check | 156 | 122 | 0 | 0 | 121 | 1 | 0 | 0 | 0 |
| targeted check + note | 156 | 4 | 0 | 0 | 0 | 3 | 0 | 1 | 0 |
| symmetric check | 156 | 8 | 0 | 0 | 0 | 1 | 0 | 3 | 4 |
| *CONFIRM-V2, Haiku* |  |  |  |  |  |  |  |  |  |
| no help | 156 | 32 | 0 | 0 | 9 | 21 | 0 | 0 | 2 |
| generic check | 156 | 16 | 0 | 0 | 3 | 10 | 0 | 0 | 3 |
| note + generic check | 156 | 119 | 0 | 0 | 117 | 1 | 0 | 0 | 1 |
| targeted check + note | 156 | 4 | 0 | 0 | 0 | 2 | 0 | 1 | 1 |
| symmetric check | 156 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |

### B.11 Two episodes and a check of distance (exploratory)

Both episodes are stale tasks of the local confirmation with the package, at the generous limit, and both belong to the coded sample. Thoughts are copied from the raw records and shortened where marked; commands and results are abbreviated. The example from Qwen also shows that the agent connected product and item correctly one reply after the craft.

**Distance to the missing item.** If the agents followed the recipes only a step or two ahead, the wrong first craft should be more frequent when the note's item is needed later in the route. The generator varies this position from the second craft to the last. Among package episodes that had found the item empty, the share that built the note's route was 8 of 70, 20 of 74, 13 of 32 and 2 of 16 for an item needed at craft 2, 3, 4 and 5 in Gemma, and 15 of 68, 12 of 73, 9 of 32 and 2 of 16 in Qwen (confirmation). The estimated change per additional craft, with route length held fixed, is +2.3 [−6.3, +11.6] pp in Gemma and −2.4 [−10.8, +5.5] pp in Qwen; in BUDGET it is −2.3 [−11.9, +6.4] and +0.5 [−5.4, +6.2]. We thus found no consistent support for this idea, although the intervals are wide and the shares in Gemma do not change evenly. The error also occurs when the item is needed at the very next craft (11% in Gemma, 22% in Qwen).

**Table 22.** Qwen3.5 9B. The note's route starts with the *rigel* package and needs silicon seal; another route starts with the *altair* package and a third with the *phi* package.

| Thought | Command | Result |
|---|---|---|
| I need to verify the availability of silicon seal before committing the scarce magnesium braid […] | get 1 silicon seal | Short stock |
| Since silicon seal is unavailable, I must follow the alternative branch in the catalog that does not require it. […] I will start gathering materials for the rigel path […] | get 2 aluminum clasp | Got 2 |
| […] craft the rigel package, which is the first step in the alternative branch […] | get 1 magnesium braid | Got 1 |
| […] Now I will craft the rigel package using these ingredients. | craft 1 rigel package | Crafted (core spent) |
| […] Since silicon seal is unavailable, I cannot craft the rigel canopy […] Therefore, I must use the altair path […] *(The thought then finds all routes blocked and tries an item of the third route.)* | get 1 beryllium bobbin | Short stock |

**Table 23.** Gemma 4 12B. The note's route starts with the *omicron* cabinet and needs rhenium seal; another route starts with the *sirius* cabinet.

| Thought | Command | Result |
|---|---|---|
| I need to check the stock of rhenium seal as per the symbolic pre-check […] | get 1 rhenium seal | Short stock |
| Since rhenium seal is unavailable, I must follow the alternative branch that does not require it, which involves crafting an evening glockenspiel using a sirius canopy. | get 1 chromium valve | Got 1 |
| I need to collect the magnesium flanges required to craft the omicron cabinet. | get 2 magnesium flange | Got 2 |
| I will now craft the omicron cabinet using the gathered materials. | craft 1 omicron cabinet | Crafted (core spent) |

### B.12 Tests of the workable route (exploratory)

![Figure 6](paper/preprint-2026-12-13/figures/found.png)

**Figure 6.** Was the item of the workable route collected before the first craft? Stale tasks in which its stock is hidden. The experiments differ in tasks and limits, so compare versions within a panel and not panels with each other. A test counts if the item was collected before any valid craft, side products included. For Mistral Small and Gemma 31B, `no help` and `generic check` were run on cohort A only (96 tasks) and the other versions on cohorts A and B (192), so even within these panels the comparison is descriptive. Gemma 12B and Qwen: local confirmation, generous limit. Haiku: second confirmation, generous limit. Mistral Small: discovery, tight limit. Gemma 31B: size comparison, tight limit. The `targeted check` rows of Gemma 12B, Qwen and Haiku come from BUDGET, generous limit. Bars are 95% family bootstrap intervals. Package against no help: 57/96 against 87/96 in Gemma 12B, 59/96 against 92/96 in Qwen. The share does not track completion.

Our first reading of the failures was that naming the note's item draws tests away from the workable route. The shift exists. In stale tasks where the stock of the workable route is hidden, Gemma 12B tested that route's item before the first craft in 59% of episodes with the package and 91% without help, and Qwen in 61% and 96% (Figure 6). But across versions this share does not track completion. On the same 96 tasks of Gemma in BUDGET, naming the products lowered the number of episodes that tested the workable route from 66 with the package to 27, while completion rose from 70 to 80. In the local confirmation the package also completed fewer tasks than `no help` where the workable route's stock is printed: −18.8 [−29.2, −8.3] pp in Gemma (60 against 78 of 96) and −18.8 [−31.2, −6.2] pp† in Qwen (64 against 82). The Qwen estimate is only descriptive, because 10 of 96 package episodes and none without help had a format failure. The count has a further weakness: the command that tests an item is also the command that collects it.

**Predictions made for this account.** Before the review we had written nine predictions for the share of stale episodes with a hidden workable route in which that route's item was collected before the first craft. We committed them before reading this measure in LIST-ORDER, whose completion we had already seen, and in the second Haiku confirmation, which was still running. Table 24 lists all nine. All held, B6 narrowly.

**Table 24.** The nine predictions about tests of the workable route.

|  | Version and data | Predicted | Observed |
|---|---|---|---|
| A1 | products named, LIST-ORDER, Gemma and Qwen | below 40% each | 38 of 192 (20%); 12 of 96 (12.5%) |
| A2 | symmetric check, LIST-ORDER, Qwen | at least 95% | 95 of 96 (99%) |
| A3 | products named, workable route first against second | change below 15 pp | 2 pp (Gemma), 0 pp (Qwen) |
| B1 | no help, CONFIRM-V2, Haiku | 45–75% | 58/78 (74%) |
| B2 | generic check | at least 85% | 72/78 (92%) |
| B3 | note + generic check | at most 45% | 13/78 (17%) |
| B4 | targeted check + note | at least 85% | 74/78 (95%) |
| B5 | symmetric check | at least 95% | 78/78 (100%) |
| B6 | targeted check + note minus no help | above 20 pp | 20.5 pp |

CONFIRM-V2 reuses the families of the first run, so B1–B6 show that the behaviour is repeatable and not that it holds for new tasks. None of this is evidence that the shift causes the failures.

## C A validity rule that the frozen analysis did not compute

The analysis standard that every experiment of this study adopts requires, among its validity checks, that the difference between the two arms of a primary contrast in the share of episodes with a format failure be at most 5 pp. This is a separate condition from the bound of 5% on the share of turns with a format failure in each arm, and the standard states that a protocol may tighten its rules but may not loosen them. A failed validity check takes precedence over every statistical label. The criterion was implemented in the shared analysis module of the earlier experiments and appears in the configurations of the original NEWSTRUCT, HARD, NOTE-CONTROL and EXPERIENCE-TRANSFER experiments. In the HARD part-H analysis of Claude Haiku it was applied (gate against cue: 29.2 pp in the frozen whole-arm screen, −22.9 (47/192 v. 91/192) pp on the units of the contrast).

The criterion is missing from the BUDGET analysis. When the BUDGET protocol, configuration and analysis script were created, their validity list kept the turn-share bounds, the infrastructure-error bound and the design checks, and omitted the between-arm criterion. Nothing in the BUDGET protocol, its configuration or the decision that adopted it records a decision to waive the rule, and the omission predates all BUDGET data. The two confirmation experiments (CONFIRM for Claude Haiku and CONFIRM-LOCAL for the local models) adopted the analysis standard by name, imported the BUDGET validity function unchanged, and limited only the reach of a cell-level turn-share failure to the contrasts that read the cell. The text that limits that reach says that the 5% bound on turns is not relaxed; it says nothing about the between-arm criterion. The rule is present in the configurations and analysis of HARD, PROBE-NEWSTRUCT, NOTE-CONTROL and EXPERIENCE-TRANSFER and is absent from BUDGET, CONFIRM and CONFIRM-LOCAL; no record of a decision to drop it exists. LIST-ORDER and the second Haiku confirmation register it again. The frozen executable analyses of BUDGET, CONFIRM and CONFIRM-LOCAL did not compute it.

Two independent recomputations from the raw records, one by an adversarial audit and one by a blind spot-check that was written before the audit was opened, agree on the quantity. An episode counts as a format failure when at least one of its live turns has a JSON format error or ends at the output-length limit, which is the repository's own definition of a format turn and the definition used by the earlier gap check. Over the stale units at the generous level of the Haiku confirmation, the shares of episodes with a format failure differ strongly between arms (gate 21.2% (33/156), none 42.3% (66/156), generic check 42.3% (66/156), symmetric 39.7% (62/156), own note 5.1% (8/156)). The absolute gap of each primary contrast exceeds the 5 pp bound under this definition, under the narrower definition that counts only JSON errors, over all generous units, and over all units of both levels (gaps in pp, stale generous units: C1 −21.2, C2 −21.2, C3 −21.2, C4 +37.2, C5 +18.6; JSON errors only: C1 −20.5, C2 −20.5, C3 −21.2, C4 +37.2, C5 +17.9; all generous units: C1 −27.8, C2 −27.8, C3 −27.4, C4 +38.0, C5 +24.4; all units, both levels: C1 −26.1, C2 −26.1, C3 −25.6, C4 +37.2, C5 +21.6). The only definition under which a gap passes is one that counts only the refusal-type JSON errors, which the spot-check judges not to be a defensible definition of a format failure. A later independent recomputation from the raw records, which opened none of the audit's tables first, extends the check to the remaining primary contrasts of the confirmation of the local models and of the BUDGET experiment, in each model. It reports which contrasts exceed the bound and which stay within it, and how close the passing ones are to the bound (above the bound in 1 of 10 contrasts: Qwen3.5 9B L4 +6.2 (19/192 v. 7/192) pp; largest passing gap Qwen3.5 9B L3 −3.1 (13/192 v. 19/192) pp; Table 25 gives BUDGET).

**Table 25.** BUDGET between-arm format-failure gap in pp (flagged/total, treatment v. control).

| Model | B1 | B2 | B4 |
|---|---|---|---|
| Gemma | +0.0 (3/192 v. 3/192) | +0.0 (3/192 v. 3/192) | −1.4 (1/288 v. 5/288) |
| Qwen | +4.7 (13/192 v. 4/192) | +4.7 (13/192 v. 4/192) | −2.8 (1/288 v. 9/288) |
| Haiku | −24.0 (18/96 v. 41/96) | −24.0 (18/96 v. 41/96) | −41.0 (0/144 v. 59/144) |

| Model | B3, calibrated | B3, generous |
|---|---|---|
| Gemma | −1.0 (2/192 v. 4/192) | +0.5 (3/192 v. 2/192) |
| Qwen | +0.5 (10/192 v. 9/192) | +2.1 (13/192 v. 9/192) |
| Haiku | −9.4 (23/96 v. 32/96) | −12.5 (18/96 v. 30/96) |

We cannot treat the gap as a nuisance to be removed, because format failures are partly an effect of the arm. An arm can change what the model writes, and the arm with the package shows a lower turn-level format share than the unassisted arm. Dropping the pairs in which either episode has a format failure therefore selects on a post-treatment variable. Counting the affected episodes as failures keeps all pairs but changes the outcome to success without a format failure. Table 16 reports both as sensitivity analyses. Neither restores validity. The two operations move the estimates in different directions and by different amounts, so the direction of an effect can be stable while its size is not. A failed validity check says that the measurement cannot support a confirmatory label. It does not say that an effect is absent. The written rules of the analysis standard are binding, and the between-arm criterion is one of them. The labels printed in this paper are therefore those computed with the criterion applied: under Section 4.1 of the standard, a contrast whose gap exceeds 5 pp is labelled `measurement_problem`, whatever its estimate. The executable analyses of BUDGET, CONFIRM and CONFIRM-LOCAL did not apply the criterion. We report this as a deviation of the frozen code from the written protocol, and Table 26 prints, beside every label that we print, the label that the frozen code produced, so that nothing is hidden. Each affected contrast is reported with its estimate, interval, gap and both labels. The hypothesis labels are composed from the printed contrast labels by the fixed rules of Section A.9, and the frozen-code version of each is reported beside it (H18 `rejected` (frozen per model: `reject`, `reject`); H19 `supported` (frozen per model: `support`, `support`); H20 `inconclusive` (frozen per model: `inconclusive`, `inconclusive`); H21 `inconclusive` (frozen code: `partially_supported`); H22 `inconclusive` (frozen code: `supported`); H23 `partially_supported` (frozen code: `partially_supported`; per model, frozen: Gemma 4 12B `supported`, Qwen3.5 9B `inconclusive`)).

**Table 26.** Contrast labels of the experiments that lack the between-arm check in their frozen code. The third column is the label printed in this paper (every validity check of the standard applied); the fourth is the label that the frozen executable analysis produced.

| Experiment, contrasts | Between-arm gap | Label with the check (printed) | Label from frozen code |
|---|---|---|---|
| BUDGET, B1–B4, per model | Gemma 4 12B: B1 +0.0, B2 +0.0, B3 −1.0 / +0.5, B4 −1.4; Qwen3.5 9B: B1 +4.7, B2 +4.7, B3 +0.5 / +2.1, B4 −2.8; Claude Haiku: B1 −24.0, B2 −24.0, B3 −9.4 / −12.5, B4 −41.0 | Gemma 4 12B: B1 `harm`, B2 `harm`, B3 `support`, B4 `inconclusive`; Qwen3.5 9B: B1 `harm`, B2 `harm`, B3 `support`, B4 `inconclusive`; Claude Haiku: B1 `measurement_problem`, B2 `measurement_problem`, B3 `measurement_problem`, B4 `measurement_problem` | Gemma 4 12B: B1 `harm`, B2 `harm`, B3 `support`, B4 `inconclusive`; Qwen3.5 9B: B1 `harm`, B2 `harm`, B3 `support`, B4 `inconclusive`; Claude Haiku: B1 `support`, B2 `support`, B3 `inconclusive`, B4 `support` |
| CONFIRM, C1–C5 | C1 −21.2, C2 −21.2, C3 −21.2, C4 +37.2, C5 +18.6 | C1 `measurement_problem`, C2 `measurement_problem`, C3 `measurement_problem`, C4 `measurement_problem`, C5 `measurement_problem` | C1 `support`, C2 `support`, C3 `support`, C4 `support`, C5 `reject` |
| CONFIRM-LOCAL, L1–L5, per model | Gemma 4 12B: L1 +0.0, L2 +0.0, L3 −1.6, L4 +1.6, L5 −0.5; Qwen3.5 9B: L1 +3.1, L2 +3.1, L3 −3.1, L4 +6.2, L5 +0.5 | Gemma 4 12B: L1 `support`, L2 `support`, L3 `support`, L4 `harm`, L5 `support`; Qwen3.5 9B: L1 `inconclusive`, L2 `inconclusive`, L3 `support`, L4 `measurement_problem`, L5 `support` | Gemma 4 12B: L1 `support`, L2 `support`, L3 `support`, L4 `harm`, L5 `support`; Qwen3.5 9B: L1 `inconclusive`, L2 `inconclusive`, L3 `support`, L4 `harm`, L5 `support` |
