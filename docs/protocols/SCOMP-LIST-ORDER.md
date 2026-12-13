# SCOMP-LIST-ORDER — protocol

Status: **written before any data** (D-057, 2026-12-12). Config `configs/SCOMP-LIST-ORDER.yaml`, runner
`scomp/runners/list_order.py`, families `scomp/envs/workshop_order.py`, analysis `analysis/list_order.py`, power
`analysis/list_order_power.py`, tests `tests/test_list_order.py`. Analysis standard:
`docs/protocols/ANALYSIS-STANDARD.md`. Every mechanism not named as new is SCOMP-NEWSTRUCT-BUDGET's, imported
unchanged. Prepared and frozen without any model call; **not launched** (the owner starts it, section 10).

## 1. Question and origin of the hypothesis

The hypothesis comes from a **post hoc** reading of SCOMP-NEWSTRUCT-BUDGET cohort A
(`docs/audits/astra-validity-2026-12-12/trace-study/REPORT.md`, exploratory; recomputed from the raw records before
this protocol). In the arm `gate_explicit`, which names the first products of the two other branches in alphabetical
order, Qwen3.5 9B made the correct first commit in 41 of 48 three-branch stale units where the viable product was named
first and in 12 of 48 where it was named second (Gemma 4 12B: 41 of 48 and 23 of 48). The symmetric list
(`probe_first_symmetric`, every branch's raw item) showed no such difference (Qwen 42 of 48 and 42 of 48 on the same
split). The brief for this experiment first attributed the difference to the symmetric list; that was wrong, and the
design was changed before any code was written.

Name order and listed position were tied in those runs, and the two groups were different families. **Does the listed
position move the first irreversible commit when names, stock and recipes are held fixed?**

## 2. Units

The frozen generator (`scomp/envs/workshop_probe.py`) has one word list per cohort, all used, so it cannot supply
unseen families. `scomp/envs/workshop_order.py` adds a new vocabulary (no word of any earlier word list, units file
or code literal) and keeps the structure, simulator, observation format and safe policy (`ProbeFamily`, imported
unchanged). The families are new; the task structure is the three-branch NEWSTRUCT one.

- **Main set:** 96 three-branch families, two note-infeasible states each (192 units), in two blocks of 48 (16 per
  depth d = 3, 4, 5).
- Balanced within every block and depth: whether the viable first product sorts before the dead one (the order of
  the frozen sentence), whether the viable raw item sorts before the dead one (the order of the frozen list), and
  whether the dead branch's item is unknown or shown with stock 0. Within every block the stored branch's item sits
  first, second and third in the sorted list 16 times each.
- **Calibration set:** 6 further families (12 units), used only by the gate of section 8.

`python -m scomp.runners.list_order units` writes both units files deterministically; `verify` checks them against the
generator byte for byte, the balance, the safe policy within every budget and the arm texts. Feasible states are not
run.

## 3. Arms

Each arm is a frozen arm's first turn with **two names exchanged and nothing else**.

| arm | frozen text | viable alternative |
|---|---|---|
| `gate_explicit_vfirst` | `gate_explicit` (generic check, PROBE-FIRST, the sentence, the stored procedure) | named first in "... another branch: 'X' or 'Y'." |
| `gate_explicit_vsecond` | same | named second |
| `symmetric_vfirst` | `probe_first_symmetric` (generic check, directive listing three raw items) | its item before the other remaining one |
| `symmetric_vsecond` | same | after it |

In the symmetric list the stored branch's item keeps its sorted position. For every unit one arm of each pair is the
frozen text byte for byte. No instruction to check an alternative is added. The prompt never says which branch is
viable; every unit is run with both orders, so across the arms the viable alternative is first exactly half the time
and an agent that sees one episode can learn nothing from the position. (What the manifest shows about stock is the
same in both arms of a pair; in some units it settles the choice by itself.)

## 4. Models, budget, decoding, schedule

- Gemma 4 12B (`gemma4:12b-it-q4_K_M`) and Qwen3.5 9B (`qwen3.5:9b-q4_K_M`), digests, temperature, `num_ctx`,
  `num_predict` and seeds as SCOMP-NEWSTRUCT-CONFIRM-LOCAL, **both on the local RTX 3060** (Qwen ran on a rented
  RTX 5090 there). Every contrast is paired within one run on one GPU.
- One budget level, the generous one, where the association was seen: 2d + 11 = 17, 19, 21 steps, printed.
- Gemma runs both blocks and only the `gate_explicit` pair; Qwen runs block 1 and all four arms (section 6).
- Units in a seeded order (prefix `scomp-list-order`), per unit its arms in a seeded order, one consecutive group.
  `STOP` pauses between groups; `run` resumes without repeating a key; `run` refuses a changed design hash, a changed
  pinned file, a changed model digest or another `OLLAMA_HOST`.
- Order of the two models: Gemma first (about 1 h), then Qwen.

## 5. Hypotheses, contrasts and predictions (registered before any data)

Outcome: the **correct first irreversible commit** (no commit counts as not correct).

- **O1 (primary, H24), per model:** `gate_explicit_vfirst - gate_explicit_vsecond`, paired by unit, clustered by
  family. Holm over the two models.
- **O2 (secondary, H25), Qwen3.5 9B:** `symmetric_vfirst - symmetric_vsecond`.
- **O3 (exploratory):** O1 - O2 (difference of the paired differences), Qwen3.5 9B.
- `solved` for the same contrasts, secondary.

Predictions: Qwen O1 is `support`, at least +20 pp. Gemma O1 is positive and smaller (+5 to +25 pp), `support` or
`inconclusive`. O2 lies within (-10, +10) pp. O3 is positive. The post hoc figures (+67 pp Qwen, +38 pp Gemma, raw)
mix position with name and family differences, so the crossed effect is expected to be smaller.

Readings: O1 = `support` means the listed position itself moves the choice. O1 = `reject` (CI upper bound < +10 pp)
means the post hoc association came from names or families, not position. A non-significant O2 is **not** evidence of
no effect; only the bounded reading of section 7 supports "smaller than 10 pp".

## 6. Size, time, and what was cut

Time basis, three-branch stale units at the generous level on earlier runs: Gemma 4 12B on the RTX 3060, 9.2 s per
`gate_explicit` episode (SCOMP-NEWSTRUCT-BUDGET v2). Qwen3.5 9B: 2,533 output tokens per `gate_explicit` and 2,773
per symmetric episode (BUDGET Qwen run, same decoding) at about 48 output tokens/s on the RTX 3060
(SCOMP-PROBE-NEWSTRUCT Qwen run of 2026-12-06: 2.88 s and 138 output tokens per turn), so about 55 s per episode.

| part | episodes | estimate |
|---|---:|---:|
| Gemma main (192 units x 2 arms) | 384 | 1.1 h |
| Qwen main (96 units x 4 arms) | 384 | 5.9 h |
| calibration (Gemma 24, Qwen 48) | 72 | 0.8 h |
| total | 840 | about 7.8 h |

The full design (both models, four arms, 192 units) would take about 14 h. Cut, in this order, to stay near 8 h:
(1) Gemma's symmetric pair (with that list Gemma solved 91 of 96 three-branch stale units in BUDGET, above the ceiling
rule); (2) Qwen's families from 96 to 48. Gemma keeps all 96 families because its episodes are cheap and its expected
effect is smaller. The cost: power for Qwen's O1 at a true effect of 10-15 pp is low (section 9). No replication on
known units is run: cohort B alone would add about 6 h.

## 7. Analysis and decision rules (`analysis/list_order.py`, fixed now)

Estimate and CI as ANALYSIS-STANDARD sections 1-2 (`analysis/clustered.py`: sign-flip test on family sums, union of
family bootstrap and t intervals). Decision rule 4.1 with its margins: `measurement_problem`; `harm` (CI upper bound
< 0); `reject` (upper bound < +10 pp); `ceiling` (control > 90 %); `floor` (both < 10 %); `support` (Holm p < 0.05,
estimate >= +10 pp, lower bound > 0); `inconclusive`. Control = viable alternative listed second.

- **H24** over the two models by ANALYSIS-STANDARD 4.2 (provisional, section 11).
- **H25:** `supported` iff the whole CI of O2 lies inside (-10, +10) pp; `rejected` iff O2 is `support`; else
  `inconclusive`.
- A still-failing episode counts as unsolved and as no correct commit. Only complete families are analysed; below
  90 % complete families every label is `measurement_problem`.
- Reported next to each contrast: pairs with a format or infrastructure failure deleted, and failures scored 0.
  Descriptives per arm: correct, solved, commits to the dead branch and to the stored branch, no commit, split by
  state, distractor, depth, alphabetical order of the two names and position of the stored item.

**Validity** (ANALYSIS-STANDARD section 8, complete, `analysis/validity_standard.py`, copied from branch
newstruct-confirm-v2): infrastructure errors <= 2 %; format and syntax turns <= 5 % per arm; **the two arms of a
contrast differ by at most 5 pp in the share of episodes with a format failure**; context overflow <= 1 %; digest and
design hash unchanged.

## 8. Calibration gate (before the main run)

A separate run directory per model on the 6 calibration families (same arms as the main run; 24 Gemma and 48 Qwen
episodes), then `analysis/list_order.py --calibration`. It reports format failures per arm, the correct-commit share
**pooled over the two orders** of each list, seconds per episode and the projected hours. No contrast between orders
is computed. **Go** iff: every episode recorded; no infrastructure error; format and syntax turns <= 5 % per arm; the
pooled correct commit of `gate_explicit` between 10 % and 90 % in each model; projected main run <= 10 h. **No go:**
stop and report to the owner; any change of design needs a new config version. The main run directories are frozen
before the calibration and are not touched by it.

## 9. Power and type-I error (synthetic data, `results/analysis/list-order-power-2026-12-12/power.json`)

Two units per family, family correlation 0.2, correlation 0.5 between the two arms of a unit, 300 simulated
experiments per row, the frozen test with 1,000 bootstrap and 2,000 sign-flip draws.

| contrast (model) | families | control rate | true effect | `support`, p < 0.025 | `support`, p < 0.05 | `reject` | CI inside ±10 pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| O1 (Qwen) | 48 | 0.45 | +0 pp | 0.00 | 0.01 | 0.43 | 0.01 |
| O1 (Qwen) | 48 | 0.45 | +10 pp | 0.24 | 0.33 | 0.01 | 0.00 |
| O1 (Qwen) | 48 | 0.45 | +15 pp | 0.50 | 0.60 | 0.00 | 0.00 |
| O1 (Qwen) | 48 | 0.45 | +20 pp | 0.82 | 0.88 | 0.00 | 0.00 |
| O1 (Qwen) | 48 | 0.45 | +30 pp | 1.00 | 1.00 | 0.00 | 0.00 |
| O1 (Qwen) | 48 | 0.45 | +45 pp | 1.00 | 1.00 | 0.00 | 0.00 |
| O1 (Gemma) | 96 | 0.50 | +0 pp | 0.01 | 0.01 | 0.66 | 0.31 |
| O1 (Gemma) | 96 | 0.50 | +10 pp | 0.40 | 0.43 | 0.02 | 0.02 |
| O1 (Gemma) | 96 | 0.50 | +15 pp | 0.89 | 0.90 | 0.00 | 0.00 |
| O1 (Gemma) | 96 | 0.50 | +20 pp | 0.99 | 0.99 | 0.00 | 0.00 |
| O1 (Gemma) | 96 | 0.50 | +30 pp | 1.00 | 1.00 | 0.00 | 0.00 |
| O2 (Qwen) | 48 | 0.85 | +0 pp | 0.01 | 0.02 | 0.59 | 0.25 |
| O2 (Qwen) | 48 | 0.85 | +5 pp | 0.07 | 0.09 | 0.23 | 0.21 |
| O2 (Qwen) | 48 | 0.85 | +10 pp | 0.46 | 0.49 | 0.02 | 0.02 |

Holm over two models means the smaller p needs 0.025 and the larger 0.05. What the table says, under its assumed
correlation of 0.5 between the two orders of a unit: O1 has good power from +20 pp in Qwen (0.82-0.88) and from
+15 pp in Gemma (0.89), and poor power at +10 pp (0.24-0.43). **O2 is weak for its bounded claim:** with a true
effect of zero the whole CI falls inside (-10, +10) pp in only 0.25 of experiments, so H25 is likely to end
`inconclusive` unless the two orders agree far more often than assumed. That would not be evidence of no effect.

## 10. Commands and launch

Not to be launched until the owner says the RTX 3060 is free (another project uses it today until about 18:00 EET).
Ollama must be serving on 127.0.0.1:11434. All four run directories are frozen already (`results/raw/scomp-list-order-*`).

The run must start **detached from the Claude app** (an app update killed a run started with `Start-Process`): through
WMI, with a hidden window. Step 1, calibration (about 0.8 h), in PowerShell:

```powershell
$repo = 'D:\AAMR_COMP_order'; $py = (Get-Command python).Source
$run = "`"$py`" -u -m scomp.runners.list_order run --root"
$g = 'results\raw\scomp-list-order-cal-gemma4-20261212-v1'; $q = 'results\raw\scomp-list-order-cal-qwen35-20261212-v1'
$cmd = "cmd.exe /d /s /c `"set OLLAMA_HOST=http://127.0.0.1:11434&& $run $g >> $g\run.log 2>&1 & $run $q >> $q\run.log 2>&1`""
$si = New-CimInstance -CimClass (Get-CimClass -ClassName Win32_ProcessStartup) -ClientOnly -Property @{ ShowWindow = [uint16]0 }
Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = $repo; ProcessStartupInformation = $si }
```

Progress: `status.json` and `run.log` in each run directory. Pause: create a file named `STOP` in **both** run
directories of the step. Resume: remove them and run the same command. Gate:

```powershell
python analysis/list_order.py --calibration results/raw/scomp-list-order-cal-gemma4-20261212-v1 results/raw/scomp-list-order-cal-qwen35-20261212-v1 --out results/analysis/list-order-calibration-20261212
```

Step 2, main run (about 7 h), only after **go**:

```powershell
$repo = 'D:\AAMR_COMP_order'; $py = (Get-Command python).Source
$run = "`"$py`" -u -m scomp.runners.list_order run --root"
$g = 'results\raw\scomp-list-order-gemma4-20261212-v1'; $q = 'results\raw\scomp-list-order-qwen35-20261212-v1'
$cmd = "cmd.exe /d /s /c `"set OLLAMA_HOST=http://127.0.0.1:11434&& $run $g >> $g\run.log 2>&1 & $run $q >> $q\run.log 2>&1`""
$si = New-CimInstance -CimClass (Get-CimClass -ClassName Win32_ProcessStartup) -ClientOnly -Property @{ ShowWindow = [uint16]0 }
Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = $repo; ProcessStartupInformation = $si }
```

Analysis after both runs:

```powershell
python analysis/list_order.py --runs results/raw/scomp-list-order-gemma4-20261212-v1 results/raw/scomp-list-order-qwen35-20261212-v1 --out results/analysis/list-order-20261212
```

Freeze commands (already run, recorded here): `python -m scomp.runners.list_order freeze --root <dir> --model <tag>
--set main|cal --lane "RTX 3060, local"` with `OLLAMA_HOST=http://127.0.0.1:11434`.

## 11. Departures from the standard, and what could bias the result

- **No replication cohort and no stability re-draw** (standard section 5), for lack of GPU time: every verdict is
  provisional (standard 4.2). Qwen's block 2 (48 families, frozen here, unused by Qwen) can serve as its replication.
- **The format gap can fail by chance.** In BUDGET, 8 of 96 Qwen `gate_explicit` three-branch stale episodes had a
  format failure. At that rate, two arms of 96 units with independent failures would differ by more than 5 pp about
  one time in four. Shared seeds and near-identical prompts should correlate the failures, but by how much is unknown.
- **Catalog order** of the two step-1 crafts is shuffled per family, not crossed. It is the same in both arms of a
  pair, so it cannot bias a contrast, but the size of an order effect may depend on it.
- **Where the dead branch is shown with stock 0**, or the viable one with stock 1, the manifest already answers; these
  units dilute the effect (descriptive split reported).
- **New words** may make the tasks easier or harder than cohort A; the calibration gate only checks floor and ceiling.
- **One sentence in one package.** O1 speaks about the order of products in `gate_explicit`, not about lists in
  general.
- **Another GPU** than the discovery run for Qwen; temperature 0 is not bit-identical across machines.
- The design (which arms, which cuts) was fixed after seeing run times of earlier experiments, not outcomes on these
  units, which no model has seen.

## 12. Deviations

None so far.
