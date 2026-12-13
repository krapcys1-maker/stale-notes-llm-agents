# Reproduce

Every command below is taken from the frozen protocols in `docs/protocols/` (section named in each block) or from the runners'
argument parsers (`scomp/runners/*.py`, `main`). Placeholders: `<date>` is the date of a run directory name, `<run-dir>` is
`results/raw/<experiment>-<model>-<date>-v1`. Run everything from the repository root. New runs must use new directory names; a run never overwrites a finished one.

## 0. What you need

| Need | For | Notes |
|---|---|---|
| Python 3.12 and `pip install -r requirements-dev.txt` | everything | `pyyaml`, `jsonschema`, `pytest`; optional `opentimestamps` |
| Ollama with the pinned model tags | local runs | `gemma4:12b-it-q4_K_M`, `qwen3.5:9b-q4_K_M`; a 31B checkpoint `gemma4:31b-it-q4_K_M` for the model-size comparison. The exact digests are in `configs/*.yaml`; a run refuses to start when a digest differs. Ollama 0.40.19 was pinned on the rented GPU box. |
| An Anthropic API key (`ANTHROPIC_API_KEY`) and a spending cap you accept | Claude Haiku runs (`claude-haiku-5-5`) | **Paid.** Never run a Haiku command without reading the cost section of its protocol. |
| `OLLAMA_HOST` (default `http://127.0.0.1:11434`) | local runs | the protocols use `http://127.0.0.1:11435` for a second GPU lane via an SSH tunnel |
| `SCOMP_RUNS_DIR` | optional | where new runs write; default `results/raw` (see `.env.example`) |

GPU time, from the protocols (RTX 3060 local, RTX 5090 rented): `docs/protocols/SCOMP-NEWSTRUCT-BUDGET.md` section 10 and
`SCOMP-NEWSTRUCT-CONFIRM-LOCAL.md` section 10.

## 1. Check the installation and the designs (no model call, no cost)

```powershell
python -m pytest -q
```

The suite takes several minutes. Tests that need unreleased files are skipped; `tests/conftest.py` lists them.

```powershell
python check_units.py
```

This compares all task files with the SHA-256 values frozen in `configs/*.yaml`.

```powershell
python -m scomp.runners.probe_newstruct verify
python -m scomp.runners.newstruct_hard verify
python -m scomp.runners.newstruct_budget verify
python -m scomp.runners.newstruct_confirm verify
python -m scomp.runners.newstruct_confirm_local verify
python -m scomp.runners.newstruct_confirm_v2 verify
python -m scomp.runners.list_order verify
python -m scomp.runners.conditional_reveal verify
python -m scomp.runners.experience_transfer verify
```

The runners also have `units --check`, which regenerates the task files from their seeds. For several experiments it reports DIFFERS in this copy,
because the generators avoid names from earlier code that is not released. `verify` replays the reference
plans, checks note feasibility and compares prompt construction across arms (`docs/protocols/SCOMP-NEWSTRUCT-HARD.md` section 11
gives about 90 s for the HARD design).

## 2. The experiments

All runners share the same commands: `freeze` writes `freeze.json` (frozen commit, file hashes, configuration, model digest),
`run` is resumable (a `STOP` file in the run directory pauses it before the next unit; the same command resumes without repeating
finished `(unit, arm, level)` episodes), `episodes --batch <batch.jsonl> --out <out.jsonl> --model <tag>` is the batch form for an
external scheduler. Exit codes: 0 done or paused, 2 failed (resume with the same command), 3 a Claude Haiku cap would be passed.

### 2.1 SCOMP-PROBE-NEWSTRUCT (original discovery experiment)

Protocol `docs/protocols/SCOMP-PROBE-NEWSTRUCT.md`; analysis `analysis/probe_newstruct.py`. The runner's commands:

```powershell
python -m scomp.runners.probe_newstruct calibrate --root <calibration-dir> --model gemma4:12b-it-q4_K_M
python -m scomp.runners.probe_newstruct freeze --root <run-dir> --model gemma4:12b-it-q4_K_M --parts A --calibration <calibration-dir>
python -m scomp.runners.probe_newstruct run --root <run-dir>
```

Parts A (cohort A) and B (cohort B), the `stability` layer and the calibration rules are in section 3.4 and 9 of the protocol.
The exact flag set per model (`--role`, `--decision`, `--s`) depends on whether the calibration admitted the model; follow
section 9 and the registry entry of the run you want to repeat.

### 2.2 SCOMP-NEWSTRUCT-SCALE (31B against 12B, exploratory)

Protocol `docs/protocols/SCOMP-NEWSTRUCT-SCALE.md` (sections 3 and 5 give the freeze path); it runs the PROBE runner with the 31B
checkpoint, `freeze --role secondary` (config already holds `budget_s: 2`) or `freeze --role secondary --s 2 --decision D-040`,
parts `A,B`, `run --parts A` first; the registered analysis is `analysis/newstruct_scale.py`. Needs the 31B weights (a rented 5090 in our run).

### 2.3 SCOMP-NEWSTRUCT-HARD (harder generator for Claude Haiku)

Protocol `docs/protocols/SCOMP-NEWSTRUCT-HARD.md`; analysis `analysis/newstruct_hard.py`.

```powershell
python -m scomp.runners.newstruct_hard calibrate --root <calibration-dir> --model claude-haiku-5-5
python -m scomp.runners.newstruct_hard freeze --root <run-dir> --model claude-haiku-5-5 --parts H --calibration <calibration-dir> --spend-dir <calibration-dir>
python -m scomp.runners.newstruct_hard run --root <run-dir>
```

(The part names, the grid point and the cap rules are in sections 5.2, 6 and 11 of the protocol; **paid**.)

### 2.4 SCOMP-NEWSTRUCT-BUDGET (step budget, conditional release, symmetric directive)

Protocol `docs/protocols/SCOMP-NEWSTRUCT-BUDGET.md`, section 9 (verbatim commands):

```powershell
python -m scomp.runners.newstruct_budget verify
python -m scomp.runners.newstruct_budget calibrate --root <dir> --model <tag>
python -m scomp.runners.newstruct_budget freeze --root <run-dir> --model gemma4:12b-it-q4_K_M --parts C,M --lane "<GPU, machine>"
python -m scomp.runners.newstruct_budget run --root <run-dir>
python -m scomp.runners.newstruct_budget freeze --root <run-dir> --model claude-haiku-5-5 --parts G --hard-run <finished HARD part-H run> --spend-dir <earlier Haiku dir>
python -m scomp.runners.newstruct_budget run --root <run-dir> --parts G
python analysis/newstruct_budget.py --runs <dirs> --out <dir> --newstruct <model>=<frozen NEWSTRUCT run> --haiku-cal claude-haiku-5-5=<HARD part-H run>
```

The Haiku part G command is **paid** (protocol section 6.2: about 14 USD in our run).

### 2.5 SCOMP-NEWSTRUCT-CONFIRM (confirmation for Claude Haiku)

Protocol `docs/protocols/SCOMP-NEWSTRUCT-CONFIRM.md`, section 9:

```powershell
python -m scomp.runners.newstruct_confirm verify
python -m scomp.runners.newstruct_confirm freeze --root results/raw/scomp-newstruct-confirm-haiku-<date>-v1 --model claude-haiku-5-5
python -m scomp.runners.newstruct_confirm run --root results/raw/scomp-newstruct-confirm-haiku-<date>-v1
python analysis/newstruct_confirm.py --run results/raw/scomp-newstruct-confirm-haiku-<date>-v1 --out results/analysis/newstruct-confirm-haiku-<date>
```

**Paid**; the family count is sized at freeze to the cap (protocol sections 2 and 6).

### 2.6 SCOMP-NEWSTRUCT-CONFIRM-LOCAL (replication for the local models)

Protocol `docs/protocols/SCOMP-NEWSTRUCT-CONFIRM-LOCAL.md`, section 9:

```powershell
python -m scomp.runners.newstruct_confirm_local verify
$env:OLLAMA_HOST = "http://127.0.0.1:11434"
python -m scomp.runners.newstruct_confirm_local freeze --root results/raw/scomp-newstruct-confirm-local-gemma4-<date>-v1 --model gemma4:12b-it-q4_K_M --lane "RTX 3060, local"
python -m scomp.runners.newstruct_confirm_local run --root results/raw/scomp-newstruct-confirm-local-gemma4-<date>-v1
$env:OLLAMA_HOST = "http://127.0.0.1:11435"
python -m scomp.runners.newstruct_confirm_local freeze --root results/raw/scomp-newstruct-confirm-local-qwen35-<date>-v1 --model qwen3.5:9b-q4_K_M --lane "RTX 5090, rented box via tunnel 127.0.0.1:11435"
python -m scomp.runners.newstruct_confirm_local run --root results/raw/scomp-newstruct-confirm-local-qwen35-<date>-v1
python analysis/newstruct_confirm_local.py --runs <gemma run> <qwen run> --out results/analysis/newstruct-confirm-local-<date>
```

### 2.7 SCOMP-NEWSTRUCT-CONFIRM-V2 and SCOMP-LIST-ORDER

The second Haiku confirmation (**paid**) and the order test for the local models. Commands are in their protocols
(`docs/protocols/SCOMP-NEWSTRUCT-CONFIRM-V2.md`, `docs/protocols/SCOMP-LIST-ORDER.md`); runners `newstruct_confirm_v2` and `list_order`, analyses
`analysis/newstruct_confirm_v2.py` and `analysis/list_order.py`.

### 2.8 Earlier experiments referenced by the paper

`SCOMP-CONDITIONAL-REVEAL` (protocol section 11: `freeze --root <run-dir> --model <tag> --parts A[,B] --lane "<GPU and machine>"`,
`run --root <run-dir> [--parts A]`; analysis `analysis/conditional_reveal.py`) and `SCOMP-EXPERIENCE-TRANSFER`
(`docs/protocols/SCOMP-EXPERIENCE-TRANSFER.md` section 12.7; commands `verify`, `calibrate --root <dir> --model <tag>`, then
`freeze --root <run-dir> --model <tag> --parts A,B,stability --calibration <cal-dir>` and `run --root <run-dir>`; analysis
`analysis/experience_transfer.py`).

## 3. From records to results

The analysis scripts read run directories (`main.jsonl`, `freeze.json`) and write JSON and Markdown reports. Our own outputs are in `results/analysis/`;
the registry cites them with the keys inside each file. `SHA256SUMS.txt` lists the hashes of all files (`sha256sum -c SHA256SUMS.txt`).

## 4. Notes on exactness

- Local-model runs at temperature 0 are reproducible within one setup (the registry records a repeat of the same Gemma
  configuration that reproduced every action sequence that was checked) and were **not** reproducible across setups (different
  context window, GPU or server version gave different action sequences for many units). Expect to reproduce the design and the
  direction of the contrasts, not the episodes.
- Claude Haiku has neither a temperature nor a seed in our requests; its runs cannot be repeated call for call.
- Do not edit a frozen configuration, a protocol or an analysis script to make a re-run pass; add a new configuration with a new name.
