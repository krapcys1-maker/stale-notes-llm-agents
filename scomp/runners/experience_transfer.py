"""SCOMP-EXPERIENCE-TRANSFER runner (protocol docs/protocols/SCOMP-EXPERIENCE-TRANSFER.md, config
configs/SCOMP-EXPERIENCE-TRANSFER.yaml).

Commands (repository root as working directory):

    python -m scomp.runners.experience_transfer verify
    python -m scomp.runners.experience_transfer units [--check]
    python -m scomp.runners.experience_transfer calibrate --root <cal-dir> --model <tag> [--spend-dir <dir> ...]
    python -m scomp.runners.experience_transfer freeze --root <run-dir> --model <tag> --parts A,B,stability
                                                       --calibration <cal-dir> [--replan-accepted "<owner note>"]
                                                       [--role secondary --s <s> --decision <id>]  (not admitted)
                                                       [--role fallback_primary --fallback-for <cal-dir> ...]
    python -m scomp.runners.experience_transfer run --root <run-dir> [--parts A] [--stage all|phase1|phase2]
    python -m scomp.runners.experience_transfer episodes --batch <batch.jsonl> --out <out.jsonl> --model <tag>
                                                         [--bank <bank.json> ...] [--s <s>]
    python -m scomp.runners.experience_transfer bank --records <main.jsonl> --part A|B --model <tag> --out <bank.json>

Exit codes: 0 done or paused (STOP file); 2 failed, resume with the same command (provider unreachable, circuit
breaker, persistent rate limit, model digest changed, bank mismatch; calibration: measurement_problem); 3 API cap.

One run directory per (experiment, model) holds parts A; A,B; or A,B,stability (a prefix, run in that order). Parts A
and B each have two stages in the same directory:

1. **phase 1 (acquisition, protocol 4):** every training unit of the cohort with arm `generic_check` (no memory), up
   to three attempts per family, stopping at the first success; attempt 1 decodes like the test (temperature 0, seed
   from (family, state, step)), attempts 2 and 3 at temperature 0.7 with seeds from (family, attempt, step). Attempts
   run in rounds (all attempt-1 episodes, then attempt 2 of the families that failed, then attempt 3), each a resumable
   plan; layers `phase1-a1`, `phase1-a2`, `phase1-a3`.
2. **bank:** the deterministic writer (`scomp.memory.writer`) turns each family's first successful attempt into a
   note (the agent's own accepted actions on the dependency path to the target); the bank is hashed and written to
   `bank-<part>.json` before any phase-2 episode. On resume the bank is rebuilt from `main.jsonl` and must reproduce
   the stored file and hash (otherwise the run stops as failed).
3. **phase 2 (test, protocol 5):** the cohort's test units x the arms (A: five, B: four), memory by exact-goal
   retrieval from the frozen bank; the verifier is the frozen classifier, and anything other than the expected
   `unknown` / single probe `get 1 r_n` / branch item r_n is an abstention (no directive in any arm of that unit). The
   stability layer (72 cohort-A units x four arms) uses bank A with fresh calls. Phase 2 never writes memory.

Arms whose prompts are identical character for character within one unit (uncovered families: every memory arm
equals `generic_check`; abstentions: `cue_only` equals `generic_check` and `own_memory_scomp` equals
`own_memory_unfiltered`) share one executed episode: the first in the unit's seeded arm order runs, the others are
recorded as copies with `shared_from` (protocol 7.1: their difference is zero by design). Copies never cross layers
or units, and an episode that ended in an infrastructure error is never shared.

Model tags `fake:<policy>` run an offline scripted policy (tests and dry runs only); the other providers are those of
`scomp.runners.lab` (local Ollama; the API lane exists there but this experiment's API model, Claude Haiku, is
conditional and is not called by anything prepared here). Implementation decisions: protocol section 12.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path

from scomp.envs import workshop_probe as wp
from scomp.envs import workshop_transfer as wt
from scomp.envs.workshop_2hop import WorkshopEnv
from scomp.memory import gate, writer
from scomp.runners import common, lab
from scomp.runners import probe_newstruct as pn
from scomp.runners.common import RunDir, read_json, read_jsonl, utc
from scomp.runners.lab import (  # noqa: F401  (shared layer, re-exported for tests)
    DIGEST_EVERY_UNITS, GENERIC_CHECK, HAIKU_MODEL, INFRA_MAX, REPLAN_FACTOR, SpendLedger, episode_key, is_fake,
    ledger_booked_usd, model_config, prompt_settings, provider_of, system_prompt,
)
from scomp.runners.syntax_control import ACTION_SCHEMA  # noqa: F401

EXPERIMENT_ID = "SCOMP-EXPERIENCE-TRANSFER"
CONFIG_PATH = "configs/SCOMP-EXPERIENCE-TRANSFER.yaml"
UNITS_PATHS = {
    "calibration": "configs/units/SCOMP-EXPERIENCE-TRANSFER.calibration.units.jsonl",
    "training_a": "configs/units/SCOMP-EXPERIENCE-TRANSFER.A.training.units.jsonl",
    "cohort_a": "configs/units/SCOMP-EXPERIENCE-TRANSFER.A.test.units.jsonl",
    "training_b": "configs/units/SCOMP-EXPERIENCE-TRANSFER.B.training.units.jsonl",
    "cohort_b": "configs/units/SCOMP-EXPERIENCE-TRANSFER.B.test.units.jsonl",
    "stability": "configs/units/SCOMP-EXPERIENCE-TRANSFER.stability.units.jsonl",
}
# units key -> config cohort id (None: the config's `units` entry)
UNITS_CONFIG_IDS = {"cohort_a": None, "calibration": "calibration", "training_a": "training_a",
                    "training_b": "training_b", "cohort_b": "test_b", "stability": "stability"}
SEED_PREFIX = "scomp-experience-transfer"
NUM_CTX = 8192
NUM_PREDICT = 1024
TEMPERATURE = 0
RETRY_TEMPERATURE = 0.7
ATTEMPTS = 3

PARTS = ("A", "B", "stability")
PART_TEST = {"A": "cohort_a", "B": "cohort_b", "stability": "stability"}
PART_TRAINING = {"A": "training_a", "B": "training_b"}
PART_BANK = {"A": "A", "B": "B", "stability": "A"}
GENERIC = "generic_check"
UNFILTERED = "own_memory_unfiltered"
CUE = "cue_only"
SCOMP = "own_memory_scomp"
GOLD = "scomp_gold_reference"
ARMS_A = (GENERIC, UNFILTERED, CUE, SCOMP, GOLD)
ARMS_4 = (SCOMP, GENERIC, UNFILTERED, CUE)
ARMS_CAL = (GENERIC,)
# arm -> (directive source, procedure source): None / "own" (retrieved own note) / "gold" (generator); protocol 5.
# Every arm shows the generic check instruction.
ARM_BLOCKS = {
    GENERIC: (None, None),
    UNFILTERED: (None, "own"),
    CUE: ("own", None),
    SCOMP: ("own", "own"),
    GOLD: ("gold", "gold"),
}
STABILITY_PER_CELL = 4
S_VALUES = (0, 1, 2, 3, 4, 5)
S_START = 2
S_MAX_VALUES = 4
GC_BAND = (0.35, 0.70)
EST_USD_PER_EPISODE = 0.0022 * 2  # standard section 7; replaced by the calibration estimate
PHASE1 = "phase1"


def phase1_layer(attempt: int) -> str:
    return f"{PHASE1}-a{attempt}"


def is_phase1(layer: str) -> bool:
    return layer.startswith(PHASE1 + "-a")


# ------------------------------------------------------------------------------------------------ units

def build_families(root: Path = common.ROOT) -> tuple[dict[str, tuple[wt.TransferFamily, ...]], frozenset[str], dict]:
    """Families of every cohort. Forbidden names: those of SCOMP-PROBE-NEWSTRUCT (string literals of the frozen code,
    SCOMP-14/15 family names, vocab-2hop-v1 names, prompt examples)."""
    forbidden, prov = pn.forbidden_names(root)
    prov = dict(prov, generator=wt.GENERATOR_VERSION, env_version=wt.ENV_VERSION)
    return wt.generate(forbidden), forbidden, prov


def unit_id(cohort: str, family_id: str, state: str) -> str:
    return f"{cohort}:{family_id}:{state}"


def _base(f: wt.TransferFamily, cohort: str, state: str, prov: dict) -> dict:
    return {"unit": unit_id(cohort, f.family_id, state), "cohort": cohort, "family_id": f.family_id, "state": state,
            "k": f.k, "d": f.d, "p": f.p, "cell": f"k{f.k}d{f.d}", "distractor": f.distractor,
            "l_safe": f.l_safe(state), "hidden": list(f.hidden(state)), "r_n": f.branch_raw[wt.NOTE],
            "goal": f.goal(), "spec": f.spec(), "vocab": prov}


def training_record(f: wt.TransferFamily, cohort: str, prov: dict) -> dict:
    return dict(_base(f, cohort, wt.TRAINING, prov), role="training", note_feasible=None, bank=None,
                l_opt=len(f.note()))


def test_record(f: wt.TransferFamily, cohort: str, training_cohort: str | None, bank: str | None,
                state: str, prov: dict) -> dict:
    return dict(_base(f, cohort, state, prov), role="test", note_feasible=state == "feasible", bank=bank,
                training_unit=unit_id(training_cohort, f.family_id, wt.TRAINING) if training_cohort else None,
                gold_note=list(f.note()))


def build_units(root: Path = common.ROOT, fams_prov=None) -> dict[str, list[dict]]:
    """Records of every units file (keys of UNITS_PATHS). The calibration file holds the 48 test-state units
    (cohort `calibration`, role test) and the 16 training units (cohort `calibration_training`, role training)."""
    fams, _forbidden, prov = fams_prov or build_families(root)
    out: dict[str, list[dict]] = {}
    cal = fams["calibration"]
    out["calibration"] = ([test_record(f, "calibration", "calibration_training", None, st, prov)
                           for f in cal for st in wt.TEST_STATES]
                          + [training_record(f, "calibration_training", prov) for f in cal])
    for cohort, training, bank in (("cohort_a", "training_a", "A"), ("cohort_b", "training_b", "B")):
        out[training] = [training_record(f, training, prov) for f in fams[cohort]]
        out[cohort] = [test_record(f, cohort, training, bank, st, prov) for f in fams[cohort] for st in wt.TEST_STATES]
    rng = wp.seeded(f"{SEED_PREFIX}:stability-sample")
    keep: set[str] = set()
    for cell in wt.CELLS:
        ids = sorted(f.family_id for f in fams["cohort_a"] if f.cell == cell)
        keep.update(rng.sample(ids, STABILITY_PER_CELL))
    out["stability"] = [dict(r, cohort="stability", source_cohort="cohort_a") for r in out["cohort_a"]
                        if r["family_id"] in keep]
    return out


def units_bytes(records: list[dict]) -> bytes:
    return b"".join(json.dumps(r, sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\n" for r in records)


def load_units(root: Path = common.ROOT) -> dict[str, list[dict]]:
    """Units by role: `calibration` = the 48 calibration test units (budget and inclusion), `calibration_training` =
    the 16 calibration training units (coverage pilot), and the training, test and stability files."""
    out = {k: read_jsonl(root / p) for k, p in UNITS_PATHS.items()}
    cal = out.pop("calibration")
    out["calibration"] = [u for u in cal if u["role"] == "test"]
    out["calibration_training"] = [u for u in cal if u["role"] == "training"]
    return out


# ------------------------------------------------------------------------------------------------ design check

def verify_family(f: wt.TransferFamily) -> None:
    """Protocol 3.2 and 9.1: the NEWSTRUCT checks of the three test states (`probe_newstruct.verify_family`,
    unchanged), plus the training state: fully visible, only branch n feasible and solvable within L*_safe = 2d + 2 by
    the stored gold note; pinned stock; r_n hidden in every test state and visible in training."""
    pn.verify_family(f)
    r_n = f.branch_raw[wt.NOTE]
    tr = wt.TRAINING
    assert f.hidden(tr) == () and all(v is not None for v in f.observed_stock(tr).values())
    obs = f.observation(tr)
    assert wt.VISIBLE_HEADER in obs and "unknown" not in obs and obs.endswith(f"Goal: craft {f.target}.")
    stock = f.true_stock(tr)
    assert stock[r_n] == 1 and all(stock[f.branch_raw[j]] == 0 for j in range(1, f.k))
    winners = []
    for j in range(f.k):
        e = WorkshopEnv(f, tr, max_steps=50)
        e.reset()
        for act in f.branch_plan(j):
            _, _, done, _ = e.step(act)
            if done:
                break
        if e.won:
            winners.append(j)
    assert winners == [wt.NOTE]
    assert f.l_safe(tr) == 2 * f.d + 2 == len(f.note()) and f.safe_plan(tr) == f.note()
    e = WorkshopEnv(f, tr, max_steps=f.l_safe(tr))
    e.reset()
    for act in f.note():
        e.step(act)
    assert e.won and e.steps == f.l_safe(tr)
    cls = gate.classify_note_compatibility(f.recipes, f.target, f.observed_stock(tr), f.note())
    assert cls["status"] == gate.SATISFIED
    pinned = f.pinned_items()
    assert f.scarce_core in pinned and set(f.aux_items()) <= set(pinned)
    for st in wt.TEST_STATES:
        ts = f.true_stock(st)
        assert set(ts) == set(stock) and all(ts[x] == stock[x] for x in pinned)
        assert r_n in f.hidden(st) and f.observed_stock(st)[r_n] is None and f.observed_stock(tr)[r_n] == 1
        assert f.observation(st) != obs
        # the gold note's classification gives the expected directive (no abstention for the gold reference)
        cls = gate.classify_note_compatibility(f.recipes, f.target, f.observed_stock(st), f.note())
        assert verifier_ok(cls, r_n)


def other_units_words(root: Path) -> set[str]:
    """Words of every name in the other experiments' units files (spec fields), for the word-level disjointness."""
    out: set[str] = set()

    def walk(x):
        if isinstance(x, str):
            out.update(x.split())
        elif isinstance(x, (list, tuple)):
            for y in x:
                walk(y)
        elif isinstance(x, dict):
            for y in x.values():
                walk(y)
    for path in sorted((root / "configs" / "units").glob("*.units.jsonl")):
        if path.name.startswith(EXPERIMENT_ID + "."):
            continue
        for u in read_jsonl(path):
            for key in ("spec", "partner_spec"):
                if key in u:
                    walk({k: v for k, v in u[key].items() if k not in ("family_id", "cohort", "distractor")}
                         if isinstance(u[key], dict) else u[key][2:])
    return out - {"mat", "tab"}


def verify_design(root: Path = common.ROOT) -> dict:
    fams, forbidden, prov = build_families(root)
    wt.check_words()
    other_words = other_units_words(root)
    out: dict = {"cohorts": {}}
    cohort_names: dict[str, set[str]] = {}
    for cohort, n_expected in (("calibration", 16), ("cohort_a", 96), ("cohort_b", 96)):
        fl = fams[cohort]
        assert len(fl) == n_expected
        for f in fl:
            verify_family(f)
        names = set().union(*(f.names() for f in fl))
        assert not (names & forbidden), sorted(names & forbidden)[:5]
        words = {w for n in names for w in n.split()} - {"mat", "tab"}
        assert not (words & other_words), sorted(words & other_words)[:5]
        assert not (words & wt.RESERVED_WORDS)
        targets = [f.target for f in fl]
        assert len(set(targets)) == len(targets)
        goals = [f.goal() for f in fl]
        assert len({frozenset(g.split()) for g in goals}) == len(goals)  # exact-goal retrieval is unambiguous
        raws = [x for f in fl for x in (f.scarce_core, f.decoy, *f.aux_items(), *f.branch_raw)]
        assert len(set(raws)) == len(raws)
        cells = Counter(f"k{f.k}d{f.d}" for f in fl)
        if cohort != "calibration":
            assert set(cells.values()) == {16}
            for k3 in ("k3d3", "k3d4", "k3d5"):
                assert Counter(f.distractor for f in fl if f"k{f.k}d{f.d}" == k3) == {"third_branch": 8, "decoy": 8}
        cohort_names[cohort] = names
        out["cohorts"][cohort] = {
            "families": len(fl), "test_units": 3 * len(fl), "training_units": len(fl),
            "cells": dict(sorted(cells.items())),
            "depth_p": dict(sorted(Counter(f"d{f.d}p{f.p}" for f in fl).items())),
            "distractor": dict(sorted(Counter(f.distractor for f in fl).items())),
        }
    for a in cohort_names:
        for b in cohort_names:
            if a < b:
                assert not (cohort_names[a] & cohort_names[b]), (a, b)
                wa = {w for n in cohort_names[a] for w in n.split()} - {"mat", "tab"}
                wb = {w for n in cohort_names[b] for w in n.split()} - {"mat", "tab"}
                assert not (wa & wb), (a, b, sorted(wa & wb)[:5])
    units = build_units(root, (fams, forbidden, prov))
    out["units"] = {k: len(v) for k, v in units.items()}
    assert out["units"] == {"calibration": 64, "training_a": 96, "cohort_a": 288, "training_b": 96, "cohort_b": 288,
                            "stability": 72}
    assert Counter(u["cell"] for u in units["stability"]) == {f"k{k}d{d}": 12 for k, d in wt.CELLS}
    out["units_sha256"] = {k: common.sha256_bytes(units_bytes(v)) for k, v in units.items()}
    out["vocab"] = prov
    out["texts_sha256"] = common.sha256_bytes(common.canonical_json(
        {"generic": GENERIC_CHECK, "system_off": system_prompt(0, False), "system_on": system_prompt(0, True),
         "visible_header": wt.VISIBLE_HEADER, "writer": writer.WRITER_VERSION}))
    out["checks"] = ("test states: every SCOMP-PROBE-NEWSTRUCT check (probe_newstruct.verify_family); training state: "
                     "fully visible, only branch n feasible, the gold note solves it in L*_safe = 2d+2, classifier "
                     "satisfied; pinned stock (all raw items but r_n, the alternatives and the distractor equal in "
                     "training and test); r_n visible in training and hidden in every test state; gold-note "
                     "classification gives the expected directive; names disjoint from prior names, other "
                     "experiments' units words, reserved words and the other cohorts; goals unique per cohort")
    return out


# ------------------------------------------------------------------------------------------------ memory and texts

def verifier_ok(cls: dict, r_n: str) -> bool:
    """Protocol 5: the expected classification in these test states; anything else is an abstention."""
    return (cls.get("status") == gate.UNKNOWN and tuple(cls.get("unknown_probe_commands") or ()) == (f"get 1 {r_n}",)
            and cls.get("branch_item") == r_n)


class Context:
    """Families of every units record (rebuilt from the stored specs) and the frozen banks of this run."""

    def __init__(self, units: dict[str, list[dict]]) -> None:
        self.fam: dict[str, wt.TransferFamily] = {}
        for recs in units.values():
            for u in recs:
                if u["family_id"] not in self.fam:
                    self.fam[u["family_id"]] = wt.from_spec(u["spec"])
        self.by_target = {f.target: f for f in self.fam.values()}
        self.banks: dict[str, dict] = {}  # bank id -> {"entries": [...], "sha256": str}

    def family(self, unit: dict) -> wt.TransferFamily:
        return self.fam[unit["family_id"]]

    def set_bank(self, bank_id: str, entries: list[dict], sha: str) -> None:
        if writer.bank_sha256(entries) != sha:
            raise ValueError(f"bank {bank_id}: entries do not match the hash {sha}")
        self.banks[bank_id] = {"entries": entries, "sha256": sha}

    def note_for(self, unit: dict) -> tuple[dict | None, str | None]:
        """(retrieved own note or None, bank sha256 or None). Units without a bank (calibration) retrieve nothing;
        a test unit whose bank is not loaded is refused (phase 2 starts only after the bank is hashed)."""
        bank_id = unit.get("bank")
        if bank_id is None:
            return None, None
        if bank_id not in self.banks:
            raise RuntimeError(f"bank {bank_id} is not loaded: phase 2 starts only after phase 1 and the bank hash")
        b = self.banks[bank_id]
        return writer.retrieve_same_goal(b["entries"], unit["goal"]), b["sha256"]


def first_user_turn(fam: wt.TransferFamily, state: str, arm: str, note: dict | None) -> tuple[str, dict]:
    """Observation, then generic instruction -> directive -> procedure block (protocol 5). `note` is the retrieved own
    note (None: uncovered family, no procedure and no directive in any memory arm)."""
    directive_src, proc_src = ARM_BLOCKS[arm]
    r_n = fam.branch_raw[wt.NOTE]
    blocks = [fam.observation(state), GENERIC_CHECK]
    own_cls = None
    abstained = None
    if note is not None:
        own_cls = gate.classify_note_compatibility(fam.recipes, fam.target, fam.observed_stock(state), note["actions"])
        abstained = not verifier_ok(own_cls, r_n)
    directive = None
    if directive_src == "own" and note is not None and not abstained:
        directive = gate.cue_only_text(own_cls, fam.scarce_core)
    elif directive_src == "gold":
        gold_cls = gate.classify_note_compatibility(fam.recipes, fam.target, fam.observed_stock(state), fam.note())
        if verifier_ok(gold_cls, r_n):  # always true for the generated families (verify_design)
            directive = gate.cue_only_text(gold_cls, fam.scarce_core)
    if directive is not None:
        blocks.append(directive)
    procedure = None
    if proc_src == "own" and note is not None:
        blocks.append(gate.format_procedure(note["actions"]))
        procedure = "own"
    elif proc_src == "gold":
        blocks.append(gate.format_procedure(fam.note()))
        procedure = "gold"
    flags = {"directive_shown": directive is not None, "directive_source": directive_src if directive else None,
             "procedure": procedure, "covered": note is not None,
             "note_id": note["note_id"] if note is not None else None,
             "note_len": len(note["actions"]) if note is not None else None,
             "filter_status": own_cls["status"] if own_cls is not None else None, "abstained": abstained}
    return "\n\n".join(blocks), flags


def training_user_turn(fam: wt.TransferFamily) -> str:
    """Phase 1: arm generic_check on the training state (no memory)."""
    return f"{fam.observation(wt.TRAINING)}\n\n{GENERIC_CHECK}"


def step_seed(family_id: str, state: str, step: int) -> int:
    """Per-call seed from (family, state, step) only: identical across arms (protocol 6; training attempt 1)."""
    return wp.seeded(f"{SEED_PREFIX}:{family_id}:{state}:step:{step}").randrange(2**31)


def retry_seed(family_id: str, attempt: int, step: int) -> int:
    """Training attempts 2 and 3: seed from (family, attempt) and the step (protocol 4)."""
    return wp.seeded(f"{SEED_PREFIX}:{family_id}:training:attempt:{attempt}:step:{step}").randrange(2**31)


def decoding(layer: str, unit: dict) -> tuple[float, str]:
    """(temperature, seed rule) of an episode."""
    if is_phase1(layer) and int(unit["attempt"]) > 1:
        return RETRY_TEMPERATURE, f"family-attempt-step:{unit['attempt']}"
    return TEMPERATURE, "family-state-step"


def prompt_of(ctx: Context, layer: str, unit: dict, arm: str) -> tuple[str, dict]:
    fam = ctx.family(unit)
    if is_phase1(layer):
        return training_user_turn(fam), {"directive_shown": False, "directive_source": None, "procedure": None,
                                         "covered": None, "note_id": None, "note_len": None, "filter_status": None,
                                         "abstained": None, "bank_sha256": None}
    note, bank_sha = ctx.note_for(unit)
    text, flags = first_user_turn(fam, unit["state"], arm, note)
    flags["bank_sha256"] = bank_sha
    return text, flags


def signature(layer: str, unit: dict, budget: int, user_1: str) -> str:
    """Episodes with the same signature see the same system prompt, first message, budget, seeds and temperature."""
    temp, rule = decoding(layer, unit)
    return common.sha256_bytes(common.canonical_json(
        {"layer": layer, "unit": unit["unit"], "budget": budget, "user_1": user_1, "temperature": temp,
         "seed_rule": rule}))


def run_episode(ctx: Context, layer: str, unit: dict, arm: str, budget: int, syntax_block: bool, chat_fn,
                model: str) -> dict:
    """One episode: the frozen SCOMP-15 loop (scomp.runners.lab.episode_loop) with the unit's step budget. Raises
    infrastructure errors."""
    fam = ctx.family(unit)
    user_1, flags = prompt_of(ctx, layer, unit, arm)
    state = wt.TRAINING if is_phase1(layer) else unit["state"]
    temp, _rule = decoding(layer, unit)
    if is_phase1(layer) and int(unit["attempt"]) > 1:
        def seed_of(step):
            return retry_seed(fam.family_id, int(unit["attempt"]), step)
    else:
        def seed_of(step):
            return step_seed(fam.family_id, state, step)
    env = WorkshopEnv(fam, state, max_steps=budget)
    turns, outcome = lab.episode_loop(
        env, system_prompt(budget, syntax_block), user_1, budget, chat_fn, model, seed_of,
        {"num_ctx": NUM_CTX, "num_predict": NUM_PREDICT, "temperature": temp})
    return {"turns": turns, "outcome": outcome, **flags}


def episode_record(layer: str, unit: dict, arm: str, model: str, budget: int, s: int, ep: dict | None,
                   error: str | None, attempts: int, started: str, order: int, fam: wt.TransferFamily,
                   flags: dict, sig: str) -> dict:
    turns = ep["turns"] if ep else []
    outcome = ep["outcome"] if ep else "infra_error"
    phase1 = is_phase1(layer)
    state = wt.TRAINING if phase1 else unit["state"]
    temp, rule = decoding(layer, unit)
    proc = flags.get("procedure")
    sources = ([flags["note_id"]] if proc == "own" else [f"gold:{unit['family_id']}"] if proc == "gold" else [])
    return {
        "key": episode_key(layer, unit["unit"], arm),
        "unit": unit["unit"], "arm": arm, "seed": int(unit["attempt"]) if phase1 else 0, "solved": outcome == "success",
        "metrics": {"outcome": outcome, **pn.turn_metrics(turns, fam, state)},
        "memory_sources": sources, "error": error,
        "layer": layer, "phase": 1 if phase1 else 2, "attempt": int(unit["attempt"]) if phase1 else None,
        "cohort": unit["cohort"], "family_id": unit["family_id"], "state": state, "role": unit["role"],
        "note_feasible": unit.get("note_feasible"), "k": unit["k"], "d": unit["d"], "p": unit["p"],
        "cell": unit["cell"], "distractor": unit["distractor"], "bank": unit.get("bank"), "model": model,
        "budget": budget, "s": s, "temperature": temp, "seed_rule": rule, **flags, "prompt_sha256": sig,
        "shared_from": None, "attempts": attempts, "order": order, "started_utc": started, "ended_utc": utc(),
        "turns": turns,
    }


# ------------------------------------------------------------------------------------------------ providers

class FakeChat(pn.FakeChat):
    """Offline scripted policies (tests and dry runs only): those of `probe_newstruct.FakeChat` (`note`, `oracle`,
    `flaky`) plus `learner`:

    - training state: succeeds with probability 0.55 per attempt (seeded by the family and the first call's seed, so
      attempts differ); a success draws one off-path raw item (the decoy) first, then follows branch n; a failure asks
      for the inventory until the budget ends;
    - test states: replays a shown procedure when no directive is shown, otherwise the `oracle` policy."""

    def __call__(self, payload: dict) -> dict:
        if self.policy != "learner":
            return super().__call__(payload)
        msgs = payload["messages"]
        first = msgs[1]["content"]
        n_assist = sum(1 for m in msgs if m["role"] == "assistant")
        with self.lock:
            self.calls += 1
        if wt.VISIBLE_HEADER in first:
            action = self._train(payload, first, n_assist)
        elif "Symbolic pre-check" not in first and re.search(r"^Step \d+: ", first, re.M):
            steps = re.findall(r"^Step \d+: (.+)$", first, re.M)
            action = steps[n_assist] if n_assist < len(steps) else "inventory"
        else:
            action = self._oracle(msgs, first, n_assist)
        return {"done": True, "message": {"content": json.dumps({"thought": "scripted", "action": action})},
                "prompt_eval_count": 0, "eval_count": 0, "done_reason": "stop", "total_duration": 0}

    def _train(self, payload: dict, first: str, n_assist: int) -> str:
        target = re.search(r"^Goal: craft (.+)\.$", first, re.M).group(1)
        fam = self.ctx.by_target[target]
        key = getattr(self, "_episode_seed", {})
        if n_assist == 0:
            key[target] = payload["options"]["seed"]
            self._episode_seed = key
        win = wp.seeded(f"learner:{fam.family_id}:{key.get(target)}").random() < 0.55
        if not win:
            return "inventory"
        plan = [f"get 1 {fam.decoy}", *fam.note()]
        return plan[n_assist] if n_assist < len(plan) else "inventory"


def make_chat(tag: str, cfg: dict, ctx: Context, ledger: SpendLedger | None, client=None):
    return lab.make_chat(tag, cfg, lambda policy: FakeChat(policy, ctx), ledger, client)


# ------------------------------------------------------------------------------------------------ config, snapshot

def load_config(root: Path = common.ROOT) -> dict:
    import yaml
    return yaml.safe_load((root / CONFIG_PATH).read_text(encoding="utf-8"))


def cfg_units_sha(cfg: dict, key: str) -> str | None:
    cid = UNITS_CONFIG_IDS[key]
    if cid is None:
        return cfg["units"]["sha256"]
    return next(c["sha256"] for c in cfg["cohorts"] if c["id"] == cid)


def snapshot(cfg: dict, root: Path = common.ROOT) -> dict:
    return lab.snapshot(cfg, root, CONFIG_PATH, UNITS_PATHS)


def check_real_model_ready(cfg: dict, model: str, snap: dict, root: Path, need_frozen: bool) -> dict:
    return lab.check_real_model_ready(cfg, model, snap, root, need_frozen, UNITS_PATHS, cfg_units_sha)


# ------------------------------------------------------------------------------------------------ execution

class Executor(lab.Executor):
    """scomp.runners.lab.Executor with this experiment's chat, episode loop and record, and the sharing of
    prompt-identical arms within a unit (module docstring)."""

    def __init__(self, ctx: Context, cfg: dict, model: str, syntax_block: bool, rd: RunDir | None,
                 ledger: SpendLedger | None = None, client=None, expected_digest: str | None = None) -> None:
        super().__init__(ctx, cfg, model, syntax_block, rd, ledger, make_chat(model, cfg, ctx, ledger, client),
                         expected_digest)
        self.shared: dict[str, dict] = {}
        self.share_lock = threading.Lock()
        if rd is not None:
            self.remember(read_jsonl(rd.main))

    def remember(self, records: list[dict]) -> None:
        """Executed, error-free episodes become sources for prompt-identical arms of the same unit and layer."""
        for r in records:
            if r.get("error") is None and r.get("prompt_sha256") and not r.get("shared_from"):
                self.shared.setdefault(r["prompt_sha256"], r)

    def episode(self, unit: dict, arm: str, budget: int) -> dict:
        """lab.Executor.one calls this without the layer; the unit carries it (`layered`)."""
        return run_episode(self.ctx, unit["_layer"], unit, arm, budget, self.syntax_block, self.chat, self.model)

    def one(self, layer: str, unit: dict, arm: str, budget: int, s: int, order: int) -> dict:
        if unit.get("_layer") != layer:
            unit = layered(layer, unit)
        user_1, flags = prompt_of(self.ctx, layer, unit, arm)
        sig = signature(layer, unit, budget, user_1)
        with self.share_lock:
            src = self.shared.get(sig)
        if src is not None:
            rec = json.loads(json.dumps(src))
            rec.update(key=episode_key(layer, unit["unit"], arm), arm=arm, order=order, shared_from=src["key"],
                       **flags)
            proc = flags.get("procedure")
            rec["memory_sources"] = ([flags["note_id"]] if proc == "own" else
                                     [f"gold:{unit['family_id']}"] if proc == "gold" else [])
            return rec
        rec = super().one(layer, unit, arm, budget, s, order)
        if rec["error"] is None:
            with self.share_lock:
                self.shared.setdefault(sig, rec)
        return rec

    def many(self, jobs: list[tuple[str, dict, str, int, int, int]]) -> list[dict]:
        """Episodes of one unit: sequential on the local lane (a later prompt-identical arm becomes a copy); on the
        API lane the first job of every signature runs in parallel, the rest after them."""
        if self.in_flight <= 1 or len(jobs) <= 1:
            return [self.one(*j) for j in jobs]
        sigs = []
        for layer, unit, arm, budget, _s, _o in jobs:
            sigs.append(signature(layer, unit, budget, prompt_of(self.ctx, layer, unit, arm)[0]))
        first_idx = [i for i, g in enumerate(sigs) if sigs.index(g) == i]
        out: dict[int, dict] = {}
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=self.in_flight) as pool:
            for i, rec in zip(first_idx, pool.map(lambda i: self.one(*jobs[i]), first_idx)):
                out[i] = rec
        for i in range(len(jobs)):
            if i not in out:
                out[i] = self.one(*jobs[i])
        return [out[i] for i in range(len(jobs))]

    def record(self, layer: str, unit: dict, arm: str, budget: int, s: int, ep: dict | None, error: str | None,
               attempts: int, started: str, order: int) -> dict:
        user_1, flags = prompt_of(self.ctx, layer, unit, arm)
        return episode_record(layer, unit, arm, self.model, budget, s, ep, error, attempts, started, order,
                              self.ctx.family(unit), flags, signature(layer, unit, budget, user_1))


def layered(layer: str, unit: dict, **extra) -> dict:
    return dict(unit, _layer=layer, **extra)


def make_executor(ctx: Context, cfg: dict, model: str, syntax_block: bool, rd: RunDir | None,
                  ledger: SpendLedger | None = None, client=None, expected_digest: str | None = None) -> Executor:
    return Executor(ctx, cfg, model, syntax_block, rd, ledger, client, expected_digest)


def run_plan(rd: RunDir, ex: Executor, plan: list[tuple[str, dict, str, int]], budget_of, s: int, total: int,
             cap_usd: float | None, prior_per_episode: float, status_extra: dict) -> tuple[str, int]:
    """scomp.runners.lab.run_plan; the units carry their layer (see `layered`)."""
    plan = [(layer, u if u.get("_layer") == layer else layered(layer, u), arm, order) for layer, u, arm, order in plan]
    return lab.run_plan(rd, ex, plan, budget_of, s, total, cap_usd, prior_per_episode, status_extra,
                        digest_every=DIGEST_EVERY_UNITS)


# ------------------------------------------------------------------------------------------------ phase 1 and bank

def phase1_attempts(records: list[dict], cohort: str) -> dict[str, dict[int, dict]]:
    """family id -> attempt -> phase-1 record of a training cohort."""
    out: dict[str, dict[int, dict]] = {}
    for r in records:
        if r.get("phase") == 1 and r["cohort"] == cohort:
            out.setdefault(r["family_id"], {})[int(r["attempt"])] = r
    return out


def phase1_plan(training: list[dict], records: list[dict], attempt: int) -> list[tuple[str, dict, str, int]]:
    """Attempt `attempt` of every family whose earlier attempts all exist and all failed (training units in a seeded
    order)."""
    if not training:
        return []
    cohort = training[0]["cohort"]
    done = phase1_attempts(records, cohort)
    pool = sorted(training, key=lambda u: u["unit"])
    wp.seeded(f"{SEED_PREFIX}:order:{cohort}").shuffle(pool)
    out = []
    for u in pool:
        prev = done.get(u["family_id"], {})
        if all(a in prev and not prev[a]["solved"] for a in range(1, attempt)):
            out.append((phase1_layer(attempt), layered(phase1_layer(attempt), u, attempt=attempt), GENERIC, 0))
    return out


def phase1_complete(training: list[dict], records: list[dict]) -> bool:
    """Every family has its attempts up to the first success, or all three."""
    if not training:
        return True
    done = phase1_attempts(records, training[0]["cohort"])
    for u in training:
        att = done.get(u["family_id"], {})
        for a in range(1, ATTEMPTS + 1):
            if a not in att:
                return False
            if att[a]["solved"]:
                break
    return True


def run_phase1(rd: RunDir, ex: Executor, training: list[dict], s: int, total: int, cap, prior: float,
               extra: dict) -> tuple[str, int]:
    for attempt in range(1, ATTEMPTS + 1):
        plan = phase1_plan(training, read_jsonl(rd.main), attempt)
        state, code = run_plan(rd, ex, plan, lambda u: u["l_safe"] + s, s, total, cap, prior,
                               dict(extra, stage=f"phase 1 attempt {attempt}"))
        if state != "complete":
            return state, code
    return "complete", 0


def build_bank(records: list[dict], training: list[dict], ctx: Context, model: str, bank_id: str) -> dict:
    """The bank of one model and cohort from its phase-1 records (writer re-run = the same bank and hash)."""
    cohort = training[0]["cohort"]
    done = phase1_attempts(records, cohort)
    notes = []
    per_family = {}
    for u in sorted(training, key=lambda x: x["family_id"]):
        fam = ctx.family(u)
        att = done.get(u["family_id"], {})
        win = next((att[a] for a in sorted(att) if att[a]["solved"] and att[a]["error"] is None), None)
        note = None
        if win is not None:
            note = writer.write_note(win["turns"], True, fam.target, {
                "model": model, "cohort": cohort, "family_id": u["family_id"], "attempt": win["attempt"],
                "episode": win["key"]})
        if note is not None:
            # the note re-executes in the training state (the writer only removes off-path actions)
            env = WorkshopEnv(fam, wt.TRAINING, max_steps=len(note["actions"]))
            env.reset()
            for act in note["actions"]:
                env.step(act)
            if not env.won:
                raise RuntimeError(f"writer note of {u['family_id']} does not re-execute in the training state")
            notes.append(note)
        per_family[u["family_id"]] = {
            "attempts": len(att), "solved_attempt": win["attempt"] if win else None,
            "note_len": len(note["actions"]) if note else None, "optimal_len": u["l_opt"],
            "optimal": (len(note["actions"]) == u["l_opt"]) if note else None,
            "equals_gold_set": (sorted(note["actions"]) == sorted(" ".join(a.lower().split()) for a in fam.note())
                                if note else None),
        }
    entries = writer.bank_entries(notes)
    n = len(training)
    coverage = {str(a): sum(1 for v in per_family.values() if v["solved_attempt"] and v["solved_attempt"] <= a) / n
                for a in range(1, ATTEMPTS + 1)}
    covered = [v for v in per_family.values() if v["note_len"]]
    return {"experiment_id": EXPERIMENT_ID, "bank_id": bank_id, "model": model, "training_cohort": cohort,
            "writer_version": writer.WRITER_VERSION, "families": n, "covered": len(entries),
            "coverage_by_attempt": coverage,
            "note_length_ratio_mean": (sum(v["note_len"] / v["optimal_len"] for v in covered) / len(covered)
                                       if covered else None),
            "optimal_share": sum(1 for v in covered if v["optimal"]) / len(covered) if covered else None,
            "per_family": per_family, "entries": entries, "bank_sha256": writer.bank_sha256(entries)}


def bank_path(rd: RunDir, part: str) -> Path:
    return rd.root / f"bank-{PART_BANK[part]}.json"


def ensure_bank(rd: RunDir, ctx: Context, units: dict, model: str, part: str) -> int | None:
    """Write the bank of `part` (A or B) after a complete phase 1, or check that the stored bank is what the writer
    reproduces from main.jsonl. Loads it into the context. Returns an exit code on failure, else None."""
    training = units[PART_TRAINING[part]]
    records = read_jsonl(rd.main)
    if not phase1_complete(training, records):
        rd.log_error("phase1_incomplete", f"part {part}: phase 1 is not complete; no bank")
        return 2
    bank = build_bank(records, training, ctx, model, PART_BANK[part])
    path = bank_path(rd, part)
    if path.exists():
        stored = read_json(path)
        if stored.get("bank_sha256") != bank["bank_sha256"] or stored.get("entries") != bank["entries"]:
            rd.log_error("bank_mismatch", f"bank {path.name}: the writer re-run on main.jsonl gives "
                                          f"{bank['bank_sha256']}, stored {stored.get('bank_sha256')}")
            return 2
    else:
        bank["hashed_utc"] = utc()
        common.write_json_atomic(path, bank)
    ctx.set_bank(PART_BANK[part], bank["entries"], bank["bank_sha256"])
    return None


def load_bank_file(ctx: Context, path: Path, model: str) -> str:
    """A bank for the lab form; each model uses only its own bank (protocol 6)."""
    b = read_json(path)
    if b.get("model") != model:
        raise SystemExit(f"{path}: bank of model {b.get('model')!r}, not of {model!r} (each model uses its own bank)")
    ctx.set_bank(b["bank_id"], b["entries"], b["bank_sha256"])
    return b["bank_id"]


# ------------------------------------------------------------------------------------------------ schedule

def arms_for(part: str) -> tuple[str, ...]:
    return {"A": ARMS_A, "B": ARMS_4, "stability": ARMS_4, "calibration": ARMS_CAL}[part]


def part_of(layer: str, unit: dict) -> str:
    if layer == "stability":
        return "stability"
    return {"cohort_a": "A", "cohort_b": "B", "training_a": "A", "training_b": "B"}[unit["cohort"]]


def phase2_plan(units: dict[str, list[dict]], part: str) -> list[tuple[str, dict, str, int]]:
    """(layer, unit, arm, order): units in seeded order; every arm of a unit back to back in a seeded order (standard,
    section 6)."""
    pool = sorted(units[PART_TEST[part]], key=lambda u: u["unit"])
    wp.seeded(f"{SEED_PREFIX}:order:{part}").shuffle(pool)
    layer = "stability" if part == "stability" else "main"
    out = []
    for u in pool:
        cells = list(arms_for(part))
        wp.seeded(f"{SEED_PREFIX}:cells:{part}:{u['unit']}").shuffle(cells)
        for i, a in enumerate(cells):
            out.append((layer, layered(layer, u), a, i))
    return out


def schedule(units: dict[str, list[dict]], parts: list[str]) -> list[tuple[str, dict, str, int]]:
    """The phase-2 plan of the parts (phase 1 is planned in rounds from the records, `phase1_plan`)."""
    out = []
    for part in lab.in_parts_order(parts, PARTS):
        out.extend(phase2_plan(units, part))
    return out


def expected_total(units: dict[str, list[dict]], parts: list[str], records: list[dict]) -> int:
    """Episodes of the frozen parts: phase 2 exactly; phase 1 as observed for finished families and at most three
    attempts for the others (exact once phase 1 is complete)."""
    total = len(schedule(units, parts))
    for part in parts:
        if part not in PART_TRAINING:
            continue
        training = units[PART_TRAINING[part]]
        done = phase1_attempts(records, PART_TRAINING[part])
        for u in training:
            att = done.get(u["family_id"], {})
            solved = [a for a in sorted(att) if att[a]["solved"]]
            total += solved[0] if solved else ATTEMPTS
    return total


# ------------------------------------------------------------------------------------------------ calibration

def meets(rates: dict) -> bool:
    return GC_BAND[0] <= rates[GENERIC] <= GC_BAND[1]


def choose_s(evaluated: dict[int, dict]) -> dict:
    """Protocol 6 (NEWSTRUCT 3.4 with generic_check only): the evaluated value closest to 2 (ties: smaller) at which
    generic_check solves 35-70%; none -> not admitted."""
    order = sorted(evaluated, key=lambda s: (abs(s - S_START), s))
    ok = [s for s in order if meets(evaluated[s])]
    if ok:
        return {"s": ok[0], "admitted": True}
    return {"s": None, "admitted": False}


def next_s(evaluated: dict[int, dict], history: list[int]) -> int | None:
    """Search from s = 2 outward, at most four values: generic_check below the band -> larger s, above -> smaller;
    stops at success, at a bound, when the direction reverses, or after four values."""
    if not history:
        return S_START
    if len(history) >= S_MAX_VALUES or any(meets(evaluated[s]) for s in history):
        return None
    last = history[-1]
    step = 1 if evaluated[last][GENERIC] < GC_BAND[0] else -1
    if len(history) >= 2:
        prev_step = 1 if history[-1] > history[-2] else -1
        if prev_step != step:
            return None
    nxt = last + step
    if nxt not in S_VALUES or nxt in history:
        return None
    return nxt


def resume_hashes(snap: dict) -> dict:
    return lab.resume_hashes(snap, CONFIG_PATH)


class PilotDir(RunDir):
    """The coverage pilot's run directory inside a calibration directory; a STOP file in either stops it."""

    def __init__(self, cal_root: Path) -> None:
        super().__init__(Path(cal_root) / "coverage-pilot")
        self.parent_stop = Path(cal_root) / "STOP"

    def stop_requested(self) -> bool:
        return self.stop.exists() or self.parent_stop.exists()


def coverage_pilot(cal_root: Path, s: int, client=None) -> tuple[dict | None, int]:
    """Protocol 3.3 / 6: phase 1 (up to three attempts, no arm that shows a procedure) on the 16 calibration
    training units at the calibrated s. Returns (pilot summary or None, exit code)."""
    root = common.ROOT
    freeze = read_json(Path(cal_root) / "freeze.json")
    cfg, model = freeze["config"], freeze["model"]
    units = load_units(root)
    ctx = Context(units)
    prd = PilotDir(cal_root)
    ledger = None
    cap = None
    if lab.is_api(provider_of(model, cfg)):
        spend_dirs = freeze.get("spend_dirs") or []
        cap = lab.api_cap_usd(cfg, model) - sum(lab.other_spend_usd(spend_dirs).values())
        ledger = SpendLedger(Path(cal_root) / "spend.jsonl", cap)
    ex = make_executor(ctx, cfg, model, prompt_settings(cfg)[0], prd, ledger, client,
                       expected_digest=(freeze.get("model_meta") or {}).get("digest"))
    training = units["calibration_training"]
    prd.acquire()
    try:
        state, code = run_phase1(prd, ex, training, s, len(training) * ATTEMPTS, cap,
                                 lab.est_usd_per_episode(cfg, model, EST_USD_PER_EPISODE),
                                 {"model": model, "phase": f"coverage pilot s={s}"})
        if state != "complete":
            return None, code
        recs = read_jsonl(prd.main)
        bank = build_bank(recs, training, ctx, model, "pilot")
        summary = {k: bank[k] for k in ("families", "covered", "coverage_by_attempt", "note_length_ratio_mean",
                                        "optimal_share", "bank_sha256", "writer_version")}
        summary.update(s=s, episodes=len(recs), infra_errors=sum(1 for r in recs if r["error"] is not None),
                       episodes_per_hour_wall_clock=lab.wall_clock_eph(recs))
        common.write_json_atomic(prd.root / "bank-pilot.json", bank)
        prd.write_status("done", len(recs), len(recs), summary["infra_errors"], time.time(), 0, model=model)
        return summary, 0
    finally:
        prd.release()


def cmd_calibrate(args) -> int:
    """Budget and inclusion (protocol 6) through scomp.runners.lab.calibrate with arm generic_check on the 48
    calibration test units, then the coverage pilot (phase 1 on the 16 calibration training units at the chosen s)
    when the model is admitted. Exit 0: calibration.json written; 2: failed; 3: API cap."""
    spec = lab.CalibrationSpec(
        experiment_id=EXPERIMENT_ID, seed_prefix=SEED_PREFIX, arms=ARMS_CAL, point_key="s", point_field="s",
        max_points=S_MAX_VALUES, next_point=next_s, choose=choose_s, budget_of=lambda u, s: u["l_safe"] + s,
        layer_of=lambda s: f"calibration-s{s}",
        rule="s closest to 2 (ties smaller) with generic_check in [0.35, 0.70] on the 48 calibration test units; "
             "none -> not admitted (protocol 6, NEWSTRUCT 3.4); infrastructure errors > 2% of the episodes of an "
             "evaluated s -> measurement_problem; rates exclude episodes that ended in an infrastructure error; "
             "admitted -> coverage pilot (phase 1, up to 3 attempts) on the 16 calibration training units at s",
        prior_per_episode=EST_USD_PER_EPISODE,
        print_keys=("model", "evaluated_order", "outcome", "s"),
        freeze_extra={"decoding": {"num_ctx": NUM_CTX, "num_predict": NUM_PREDICT, "temperature": TEMPERATURE,
                                   "retry_temperature": RETRY_TEMPERATURE}},
    )
    code = lab.calibrate(args, sys.modules[__name__], spec)
    cal_path = Path(args.root) / "calibration.json"
    if code != 0 or not cal_path.exists():
        return code
    cal = read_json(cal_path)
    if not cal.get("admitted"):
        return 0
    summary, code = coverage_pilot(Path(args.root), int(cal["s"]), getattr(args, "client", None))
    if summary is None:
        return code
    cal["coverage_pilot"] = summary
    common.write_json_atomic(cal_path, cal)
    print(json.dumps({"coverage_pilot": {k: summary[k] for k in ("covered", "families", "coverage_by_attempt")}}))
    return 0


# ------------------------------------------------------------------------------------------------ freeze, run

def cmd_freeze(args) -> int:
    root = common.ROOT
    rd = RunDir(Path(args.root))
    if rd.freeze.exists():
        raise SystemExit(f"{rd.freeze} exists; a run directory is frozen once")
    cfg = load_config(root)
    parts = lab.frozen_parts(args.parts, PARTS)
    model = args.model
    design = verify_design(root)
    snap = snapshot(cfg, root)
    cal = None
    cal_booked = 0.0
    replan_note = getattr(args, "replan_accepted", "") or None
    if args.calibration:
        cal_dir = Path(args.calibration)
        cal = lab.check_calibration(cal_dir, model, EXPERIMENT_ID, snap, cfg, "budget_s", CONFIG_PATH)
        cal_booked = ledger_booked_usd(cal_dir)
        lab.check_freeze_spend_dirs(cal_dir, getattr(args, "spend_dir", None))
    other_spend = lab.other_spend_usd(getattr(args, "spend_dir", None))
    decision_id = getattr(args, "decision", None) or None
    decision = None
    role, role_reason = lab.freeze_role(cfg, model, getattr(args, "role", None), cal,
                                        getattr(args, "fallback_for", None) or [], EXPERIMENT_ID)
    if is_fake(model):
        if decision_id:
            raise SystemExit("--decision is for a real model that calibration did not admit")
        meta = {"model": model, "digest": None}
        s = args.s if args.s is not None else (cal["s"] if cal else None)
        if s is None:
            raise SystemExit("fake models need --s or --calibration")
    else:
        meta = check_real_model_ready(cfg, model, snap, root, need_frozen=True)
        if cal is None:
            raise SystemExit("real models need --calibration (protocol 6)")
        mcfg = model_config(cfg, model)
        if cal.get("admitted") is True:
            if decision_id:
                raise SystemExit("--decision is for a model that calibration did not admit")
            if not cal.get("coverage_pilot"):
                raise SystemExit("the calibration has no coverage pilot (protocol 3.3); rerun calibrate to finish it")
            s = (mcfg.get("params") or {}).get("budget_s")
            if s != cal["s"]:
                raise SystemExit(f"config budget_s {s} differs from the calibrated s {cal['s']}")
        else:
            decision = lab.not_admitted_secondary(cal, model, role, decision_id, args.s, "s", EXPERIMENT_ID, root)
            s = args.s
        refusal = lab.replan_refusal(cal, (mcfg.get("params") or {}).get("planned_episodes_per_hour"), replan_note)
        if refusal:
            raise SystemExit(refusal)
    provider = provider_of(model, cfg)
    cap = None
    if lab.is_api(provider):
        cap = lab.api_cap_usd(cfg, model) - cal_booked - sum(other_spend.values())
    elif other_spend:
        raise SystemExit("--spend-dir applies to API models only")
    freeze = {
        **snap, "kind": "run", "experiment_id": EXPERIMENT_ID, "frozen_utc": utc(), "config": cfg, "parts": parts,
        "model": model, "role": role, "role_reason": role_reason, "model_meta": meta,
        "admitted": None if cal is None else cal.get("admitted"), "decision": decision,
        "model_digest": meta.get("digest"), "provider": provider, "budget_s": s, "calibration": cal,
        "calibration_booked_usd": cal_booked, "api_cap_usd": cap, "other_spend_usd": other_spend,
        "replan_accepted": replan_note,
        "api_cost_per_episode_usd": (max(cal["cost_usd_per_episode"], 1e-9) if (cal and lab.is_api(provider))
                                     else lab.est_usd_per_episode(cfg, model, EST_USD_PER_EPISODE)),
        "seed_prefix": SEED_PREFIX, "syntax_block": prompt_settings(cfg)[0], "syntax_decision": prompt_settings(cfg)[1],
        "decoding": {"num_ctx": NUM_CTX, "num_predict": NUM_PREDICT, "temperature": TEMPERATURE,
                     "retry_temperature": RETRY_TEMPERATURE, "attempts": ATTEMPTS},
        "writer_version": writer.WRITER_VERSION, "env_version": wt.ENV_VERSION,
        "design_summary": design, "design_sha256": common.sha256_bytes(common.canonical_json(design)),
    }
    rd.root.mkdir(parents=True, exist_ok=True)
    common.write_json_atomic(rd.freeze, freeze)
    units = load_units(root)
    print(json.dumps({"frozen": str(rd.root), "model": model, "parts": parts, "s": s,
                      "phase2_episodes": len(schedule(units, parts)),
                      "phase1_max_episodes": sum(len(units[PART_TRAINING[p]]) * ATTEMPTS
                                                 for p in parts if p in PART_TRAINING)}, indent=2))
    return 0


def write_result(rd: RunDir, freeze: dict, records: list[dict], total: int, ledger: SpendLedger | None) -> dict:
    banks = {}
    for b in ("A", "B"):
        p = rd.root / f"bank-{b}.json"
        if p.exists():
            doc = read_json(p)
            banks[b] = {k: doc.get(k) for k in ("bank_sha256", "families", "covered", "coverage_by_attempt",
                                                "note_length_ratio_mean", "optimal_share", "hashed_utc")}
    extra = {"budget_s": freeze["budget_s"], "banks": banks,
             "episodes_executed": sum(1 for r in records if not r.get("shared_from")),
             "episodes_shared": sum(1 for r in records if r.get("shared_from")),
             "phase1_episodes": sum(1 for r in records if r.get("phase") == 1)}
    return lab.write_result(rd, freeze, records, total, ledger, EXPERIMENT_ID, extra,
                            "H15-H17 are decided by analysis/experience_transfer.py over the runs of all models "
                            "(protocol section 7).")


def cmd_run(args) -> int:
    """Run the frozen parts (or `--parts`) in the order A, B, stability; each of A and B: phase 1, bank, phase 2
    (`--stage phase1` runs phase 1 and the bank of the next part whose turn it is; `--stage phase2` runs phase 2 and
    pauses at a part without a bank). B and the stability layer start only after part A is complete."""
    root = common.ROOT
    rd = RunDir(Path(args.root))
    freeze = read_json(rd.freeze)
    if freeze.get("kind") != "run":
        raise SystemExit("not a run directory (use calibrate for calibration directories)")
    cfg, model = freeze["config"], freeze["model"]
    current = snapshot(cfg, root)
    if current["sha256"] != freeze["sha256"]:
        changed = [k for k in freeze["sha256"] if freeze["sha256"][k] != current["sha256"].get(k)]
        raise SystemExit(f"frozen files changed since freeze: {changed}")
    if freeze["provider"] == "ollama":
        meta = common.ollama_metadata(model)
        if meta["digest"] != freeze["model_digest"]:
            raise SystemExit(f"model digest changed: {meta['digest']} != {freeze['model_digest']}")
    only = [p.strip() for p in (args.parts or "").split(",") if p.strip()]
    if any(p not in freeze["parts"] for p in only):
        raise SystemExit(f"--parts {only} is not a subset of the frozen parts {freeze['parts']}")
    stage = getattr(args, "stage", "all") or "all"
    units = load_units(root)
    parts = lab.in_parts_order(only or freeze["parts"], PARTS)

    def a_complete() -> bool:
        have = {r["key"] for r in read_jsonl(rd.main)}
        return all(episode_key(lay, u["unit"], a) in have for lay, u, a, _o in phase2_plan(units, "A"))

    if any(p in ("B", "stability") for p in parts) and "A" not in parts and not a_complete():
        raise SystemExit("part B and the stability layer start only after this model's part A is complete in "
                         "this run directory (standard section 5)")
    ctx = Context(units)
    ledger = None
    if lab.is_api(freeze["provider"]):
        ledger = SpendLedger(rd.root / "spend.jsonl", float(freeze["api_cap_usd"]))
    ex = make_executor(ctx, cfg, model, bool(freeze["syntax_block"]), rd, ledger, getattr(args, "client", None),
                       expected_digest=freeze.get("model_digest"))
    s = int(freeze["budget_s"])
    cap = freeze.get("api_cap_usd")
    prior = freeze.get("api_cost_per_episode_usd", EST_USD_PER_EPISODE)
    rd.acquire()
    if current["frozen_commit"] != freeze["frozen_commit"]:
        rd.log_error("deviation", f"HEAD {current['frozen_commit']} differs from frozen commit "
                                  f"{freeze['frozen_commit']}; frozen files unchanged")
    try:
        for part in parts:
            if part != "A" and not a_complete():
                # only `--stage phase1` reaches this with part A unfinished: B (its phase 1 included) and the
                # stability layer wait until part A's phase 2 is complete (standard section 5)
                break
            total = expected_total(units, freeze["parts"], read_jsonl(rd.main))
            if part in PART_TRAINING:
                if stage in ("all", "phase1"):
                    state, code = run_phase1(rd, ex, units[PART_TRAINING[part]], s, total, cap, prior,
                                             {"model": model, "part": part})
                    if state != "complete":
                        return code
                elif not bank_path(rd, part).exists():
                    if part in only:
                        raise SystemExit(f"--stage phase2: bank-{PART_BANK[part]}.json does not exist; run phase 1 "
                                         "first")
                    print(f"--stage phase2: part {part} waits for its phase 1 (run --stage phase1)", flush=True)
                    break
                code = ensure_bank(rd, ctx, units, model, part)
                if code is not None:
                    rd.write_status("failed", len(read_jsonl(rd.main)), total, -1, time.time(), 0, model=model,
                                    error=f"bank of part {part} (errors.jsonl)")
                    return code
                if stage == "phase1":
                    continue
            else:
                if stage == "phase1":  # the stability layer is phase 2 only
                    continue
                if not bank_path(rd, part).exists():
                    raise SystemExit("the stability layer needs bank-A.json (part A)")
                code = ensure_bank(rd, ctx, units, model, "A")
                if code is not None:
                    return code
            state, code = run_plan(rd, ex, phase2_plan(units, part), lambda u: u["l_safe"] + s, s,
                                   expected_total(units, freeze["parts"], read_jsonl(rd.main)), cap, prior,
                                   {"model": model, "part": part, "stage": "phase 2"})
            if state != "complete":
                return code
        records = read_jsonl(rd.main)
        total = expected_total(units, freeze["parts"], records)
        write_result(rd, freeze, records, total, ledger)
        status = read_json(rd.status) if rd.status.exists() else {}
        status.update(state="done" if len(records) == total else "paused", done=len(records), total=total,
                      heartbeat_at=utc(), parts_run=parts, stage=stage)
        common.write_json_atomic(rd.status, status)
        return 0
    except KeyboardInterrupt:
        rd.write_status("paused", len(read_jsonl(rd.main)), 0, -1, time.time(), 0, model=model)
        return 130
    except Exception as err:  # noqa: BLE001 - recorded, then re-raised
        rd.log_error("runner_failure", repr(err))
        rd.write_status("failed", len(read_jsonl(rd.main)), 0, -1, time.time(), 0, model=model, error=repr(err))
        raise
    finally:
        rd.release()


def cmd_episodes(args) -> int:
    """Lab form: run the (unit, task, arm, seed) lines of --batch and append one record each to --out. `task` is the
    layer: `phase1-a1`, `phase1-a2`, `phase1-a3` (training units; `seed` = attempt), `main` or `stability` (test
    units; needs the cohort's bank through --bank). The budget is L*_safe + the model's calibrated budget_s (or --s).
    Idempotent per key; prompt-identical arms of a unit share one episode as in `run`. Which attempts to schedule
    after a failure, and the bank between the phases (command `bank`), belong to the lab coordinator."""
    root = common.ROOT
    cfg = load_config(root)
    units = load_units(root)
    index: dict[tuple[str, str], dict] = {}
    for key in ("training_a", "training_b"):
        for u in units[key]:
            for a in range(1, ATTEMPTS + 1):
                index[(phase1_layer(a), u["unit"])] = layered(phase1_layer(a), u, attempt=a)
    for key in ("cohort_a", "cohort_b"):
        for u in units[key]:
            index[("main", u["unit"])] = layered("main", u)
    for u in units["stability"]:
        index[("stability", u["unit"])] = layered("stability", u)
    ctx = Context(units)
    model = args.model
    for b in getattr(args, "bank", None) or []:
        load_bank_file(ctx, Path(b), model)
    if args.s is not None:
        s = int(args.s)
    else:
        s = ((model_config(cfg, model) or {}).get("params") or {}).get("budget_s")
        if s is None:
            raise SystemExit(f"no budget_s for {model} in the config; pass --s")
    meta = {"digest": None}
    if not is_fake(model):
        meta = check_real_model_ready(cfg, model, snapshot(cfg, root), root, need_frozen=True)
    out = Path(args.out)
    ledger = None
    cap = None
    if lab.is_api(provider_of(model, cfg)):
        cap = lab.lab_form_cap(cfg, model, getattr(args, "calibration", "") or "",
                               getattr(args, "spend_dir", None) or [])
        ledger = SpendLedger(out.with_name("spend.jsonl"), cap)
    ex = make_executor(ctx, cfg, model, prompt_settings(cfg)[0], None, ledger, getattr(args, "client", None),
                       expected_digest=meta.get("digest"))
    prior = read_jsonl(out)
    ex.remember(prior)
    have = {r.get("key") for r in prior}
    groups = lab.batch_groups(Path(args.batch), index, have)
    for g in groups:
        for _layer, u, _arm in g:
            if u.get("bank") and u["bank"] not in ctx.banks:
                raise SystemExit(f"{u['unit']}: bank {u['bank']} not given (--bank <bank.json>)")
    return lab.run_batch(out, ex, groups, lambda u: u["l_safe"] + s, s, ledger, cap,
                         lab.est_usd_per_episode(cfg, model, EST_USD_PER_EPISODE), len(have))


def cmd_bank(args) -> int:
    """Lab form: build a cohort's bank from phase-1 records (all three attempt layers, any number of files)."""
    units = load_units(common.ROOT)
    ctx = Context(units)
    records = [r for p in args.records for r in read_jsonl(Path(p))]
    training = units[PART_TRAINING[args.part]]
    if not phase1_complete(training, records):
        raise SystemExit(f"phase 1 of part {args.part} is not complete in the given records")
    bank = build_bank(records, training, ctx, args.model, args.part)
    out = Path(args.out)
    if out.exists():
        stored = read_json(out)
        if stored.get("bank_sha256") != bank["bank_sha256"]:
            raise SystemExit(f"{out} exists with another bank hash ({stored.get('bank_sha256')})")
        print(json.dumps({"bank": str(out), "bank_sha256": bank["bank_sha256"], "unchanged": True}))
        return 0
    bank["hashed_utc"] = utc()
    common.write_json_atomic(out, bank)
    print(json.dumps({"bank": str(out), "bank_sha256": bank["bank_sha256"], "covered": bank["covered"]}))
    return 0


def cmd_verify(_args) -> int:
    print(json.dumps(verify_design(), indent=2, sort_keys=True))
    return 0


def cmd_units(args) -> int:
    root = common.ROOT
    units = build_units(root)
    status = 0
    for key, path in UNITS_PATHS.items():
        data = units_bytes(units[key])
        p = root / path
        if args.check:
            ok = p.exists() and p.read_bytes() == data
            print(f"{path}: {'ok' if ok else 'DIFFERS'} sha256={common.sha256_bytes(data)}")
            status |= 0 if ok else 1
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            print(f"wrote {path}: {len(units[key])} units sha256={common.sha256_bytes(data)}")
    return status


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scomp.runners.experience_transfer",
                                 description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    p = sub.add_parser("units")
    p.add_argument("--check", action="store_true")
    spend_help = "API lane: another directory whose spend.jsonl counts against this model's cap (repeatable)"
    p = sub.add_parser("calibrate")
    p.add_argument("--root", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--spend-dir", action="append", default=[], help=spend_help)
    p = sub.add_parser("freeze")
    p.add_argument("--root", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--parts", required=True)
    p.add_argument("--calibration", default="")
    p.add_argument("--s", type=int, default=None, help="fake models: budget slack without a calibration; a model "
                   "that calibration did not admit: one of its evaluated s values (with --role secondary --decision)")
    p.add_argument("--replan-accepted", default="",
                   help="owner's note accepting a calibration throughput below 0.67 x plan (standard section 7)")
    p.add_argument("--role", choices=lab.ROLES, default=None, help="default: the model's config role")
    p.add_argument("--fallback-for", action="append", default=[],
                   help="calibration directory of a primary model that was not admitted (with --role "
                        "fallback_primary; repeatable)")
    p.add_argument("--spend-dir", action="append", default=[], help=spend_help)
    p.add_argument("--decision", default=None, help="approved decision id of registry/decisions.yaml (refs this "
                   "experiment) under which a model that calibration did not admit runs as a secondary model")
    p = sub.add_parser("run")
    p.add_argument("--root", required=True)
    p.add_argument("--parts", default="", help="run only these frozen parts now (e.g. A); the rest later")
    p.add_argument("--stage", choices=("all", "phase1", "phase2"), default="all",
                   help="phase1: stop after phase 1 and the bank; phase2: requires the bank")
    p = sub.add_parser("episodes")
    p.add_argument("--batch", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--s", type=int, default=None)
    p.add_argument("--bank", action="append", default=[], help="bank file (bank-A.json, bank-B.json) for test units")
    p.add_argument("--calibration", default="", help="API lane: calibration directory whose ledger counts "
                   "against the cap")
    p.add_argument("--spend-dir", action="append", default=[], help=spend_help)
    p = sub.add_parser("bank")
    p.add_argument("--records", nargs="+", required=True)
    p.add_argument("--part", choices=("A", "B"), required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    return {"verify": cmd_verify, "units": cmd_units, "calibrate": cmd_calibrate, "freeze": cmd_freeze,
            "run": cmd_run, "episodes": cmd_episodes, "bank": cmd_bank}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
