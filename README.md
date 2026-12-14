# Stale notes and verification instructions in LLM agents

Code, frozen protocols, task files, analysis scripts and aggregate results of the preprint
**Tested, Empty, Built Anyway: Stale Notes and Verification Instructions in LLM Agents** (Krzysztof Teodorowski, 2026; not peer reviewed).

Preprint: [doi:10.5281/zenodo.25143782](https://doi.org/10.5281/zenodo.25143782) · [PDF](paper/preprint-2026-12-13/preprint.pdf) · [text in Markdown](PAPER.md)

Related project: [Adaptive Agent Memory Research](https://github.com/krapcys1-maker/adaptive-agent-memory-research), controlled experiments on
when past examples help LLM agents, with a [plain summary of this study](https://github.com/krapcys1-maker/adaptive-agent-memory-research/blob/main/data/lab/stale-notes-v1/README.md).

## The question

An agent keeps a note with a solution that worked before. The world has changed since then, and one early action cannot be undone. Does it help to
tell the agent to verify the note first? We test this in a synthetic workshop. The first product that the agent crafts spends the only unit of a
scarce core and fixes the route to the goal. The agent can test any ingredient beforehand at the price of one step.

## What we found, in short

- A stale note lowered correct first choices even next to a generic reminder to check stock.
- With enough steps, two small local models (Gemma 4 12B, Qwen3.5 9B) completed fewer stale tasks with the note and a precise instruction to test its
  weak point than with no help. For Qwen one of the two measurements fails our check on malformed replies. Claude Haiku, on harder tasks, completed more.
- In most of these failures the small models made the test, wrote that the ingredient was missing, and then built the route that needs it.

The evidence comes from one synthetic task family and a handful of models.

## Contents

| Path | Contents |
|---|---|
| `paper/preprint-2026-12-13/` | the preprint: PDF, LaTeX sources, figures and their data |
| `PAPER.md` | the text of the preprint in Markdown, generated from the same sources |
| `scomp/envs/` | generators and simulator of the workshop |
| `scomp/memory/` | the note and instruction mechanism (standard library only) |
| `scomp/runners/` | one runner per experiment (`verify`, `freeze`, `run`, `episodes`) |
| `configs/`, `configs/units/` | one configuration per experiment and the frozen task files |
| `docs/protocols/` | the protocols and the analysis standard |
| `analysis/` | analysis scripts |
| `results/analysis/` | aggregate results: contrasts, intervals, counts |
| `docs/audits/why-symmetric-2026-12-13/` | exploratory analysis of the failures: scripts and counts |
| `registry/` | hypotheses, experiments and evidence behind the preprint, including rejected and inconclusive ones |
| `tests/` | offline tests; those that need unreleased files are skipped and listed in `tests/conftest.py` |
| `check_units.py` | compares the task files with the checksums frozen in the configurations |
| `claims.json` | the main claims with estimates, status and sources, for programs and language models |
| `llms.txt` | a short guide to this repository for language models |

`REPRODUCE.md` gives the commands.

## Names of the instruction versions

| In the preprint | In code and data |
|---|---|
| no help | `none` |
| generic check | `generic_check` |
| note + generic check | `generic_check_own_note` |
| targeted check | `probe_first_cue` (also "cue") |
| targeted check + note, "the package" | `probe_first_gate` (also "gate", "SCOMP") |
| symmetric check | `probe_first_symmetric` |

`infeasible_visible` and `infeasible_unknown` are the two stale states, `feasible` is the valid one; `cal` is the tight step limit, `gen` the generous one.

## What is not here, and what was changed

- **Raw episode records** are not included. They contain complete outputs of several providers' models. Without them the analysis scripts cannot be rerun
  on our data; they work on records that you produce with the runners.
- **The code of earlier experiments** is not included. The task generators read it to avoid names that had been used before. Regenerating tasks from this copy
  alone therefore gives other names for some experiments. The frozen task files are here, and `check_units.py` confirms that they are the original ones.
- **The private development history** is not included. `frozen_commit` values and identifiers such as `D-056` refer to it. `D-056` is the decision
  to apply every validity check of the analysis standard when a label is printed; "frozen" labels are those that the original analysis code produced.
- Protocols and configurations are unchanged records, so they mention budgets, dates and internal names.
- Two result files had the identifiers of a rented machine replaced by a note (`results/analysis/conditional-reveal-final-2026-12-09/conditional-reveal.json`,
  `results/analysis/newstruct-scale-gemma4-31b-2026-12-08/newstruct-scale.json`).
- The registry is an export: only the experiments around this preprint, without operational notes, run directories and costs.
- `SCOMP-NOTE-CONTROL` was designed but not run. `SCOMP-SYNTAX-CONTROL` and `SCOMP-CONDITIONAL-REVEAL` are related experiments that the preprint does not report.

## Licences

Code: Apache-2.0 (`LICENSE`). Text, protocols, registry, task files and aggregate results: CC BY 4.0 (`LICENSE-TEXT`). The models keep their own terms.

## Use of AI

The author directed the study and is responsible for it. Claude Code (Anthropic) wrote most of the code, ran the experiments and analyses and drafted text.
OpenAI GPT models reviewed protocols, analyses and drafts. Claude Haiku is also one of the models studied.
