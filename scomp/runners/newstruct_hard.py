"""SCOMP-NEWSTRUCT-HARD runner (protocol docs/protocols/SCOMP-NEWSTRUCT-HARD.md, config configs/SCOMP-NEWSTRUCT-HARD.yaml).

Commands (repository root as working directory):

    python -m scomp.runners.newstruct_hard verify
    python -m scomp.runners.newstruct_hard units [--check]
    python -m scomp.runners.newstruct_hard calibrate --root <cal-dir> --model <tag>
    python -m scomp.runners.newstruct_hard freeze --root <run-dir> --model <tag> --parts A[,B] --calibration <cal-dir>
                                                  [--role secondary --grid-point <i> --decision <id>]  (not admitted)
    python -m scomp.runners.newstruct_hard freeze --root <run-dir> --model claude-haiku-5-5 --parts H --calibration <cal-dir>
    python -m scomp.runners.newstruct_hard run --root <run-dir> [--parts A]
    python -m scomp.runners.newstruct_hard episodes --batch <batch.jsonl> --out <out.jsonl> --model <tag>
                                                    [--grid-point <i>] [--calibration <cal-dir>]  (API lane)

Exit codes as in `scomp.runners.probe_newstruct`: 0 done or paused (STOP file); 2 failed, resume with the same command
(provider unreachable, circuit breaker, model digest changed; calibration: measurement_problem); 3 API cap reached.

What is NEWSTRUCT's and reused unchanged: the arms, their texts and block order (`probe_newstruct.ARM_BLOCKS`,
`first_user_turn`, `foreign_example`, `scomp.memory.gate`), the shared system prompt with the syntax block, the decoding
(temperature 0, num_ctx 8192, num_predict 1024, think false), the frozen SCOMP-15 episode loop (`lab.episode_loop`),
the infrastructure rules, the circuit breaker, STOP and resume (`lab.run_plan`, `lab.cmd_run`, `lab.run_batch`).
What is new: the generator (`scomp.envs.workshop_hard`, a difficulty grid of structure levels), one units file per
(level, cohort), the per-step seed namespace, and the calibration, which searches the grid points (level, s) instead
of the slack s alone (protocol section 3.4). Lanes: the local Ollama lane (Gemma 4 31B, parts A and B) and Claude
Haiku on the API lane (D-012 settings, `lab.HaikuChat`), conditional and sized to its cap (protocol section 5.2): the
same calibration, then part H (cohort A, the four part-B arms, a family subset chosen at freeze from the calibration's
measured cost); spend ledger `spend.jsonl` and the cap `cost.usd_max` minus the calibration ledger, checked before
each unit (`lab.run_plan`, exit 3). Every other provider is refused.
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
from types import SimpleNamespace

from scomp.envs import vocab_2hop
from scomp.envs import workshop_hard as wh
from scomp.envs import workshop_probe as wp
from scomp.envs.workshop_2hop import WorkshopEnv
from scomp.memory import gate
from scomp.runners import common, lab
from scomp.runners import probe_newstruct as pn
from scomp.runners.common import RunDir, read_json, read_jsonl, utc
from scomp.runners.lab import (
    GENERIC_CHECK, INFRA_MAX, NEUTRAL_SENTENCE, SpendLedger, episode_key, is_fake, model_config, prompt_settings,
    provider_of, system_prompt,
)

EXPERIMENT_ID = "SCOMP-NEWSTRUCT-HARD"
CONFIG_PATH = "configs/SCOMP-NEWSTRUCT-HARD.yaml"
SEED_PREFIX = "scomp-newstruct-hard"
NUM_CTX, NUM_PREDICT, TEMPERATURE = pn.NUM_CTX, pn.NUM_PREDICT, pn.TEMPERATURE
EST_USD_PER_EPISODE = 0.0  # local lane; the API model's prior is its params.est_usd_per_episode

COHORT_TAGS = {"calibration": "calibration", "cohort_a": "A", "cohort_b": "B"}
START_LEVEL = "H3"


def units_path(level: str, cohort: str) -> str:
    return f"configs/units/SCOMP-NEWSTRUCT-HARD.{level}.{COHORT_TAGS[cohort]}.units.jsonl"


def units_key(level: str, cohort: str) -> str:
    return f"{level}:{cohort}"


UNITS_PATHS = {units_key(lv, c): units_path(lv, c) for lv in wh.LEVEL_IDS for c in COHORT_TAGS}
# config: `units` holds the start level's cohort A; every other file is a `cohorts` entry
UNITS_CONFIG_IDS = {key: (None if key == units_key(START_LEVEL, "cohort_a") else key.replace(":", "_").lower())
                    for key in UNITS_PATHS}

PARTS = ("A", "B")  # local lane: A, then B (lab.frozen_parts)
HAIKU_PART = "H"  # API lane: cohort A x the four part-B arms, on a family subset sized to the cap (protocol 5.2)
ALL_PARTS = PARTS + (HAIKU_PART,)
PART_UNITS = {"A": "cohort_a", "B": "cohort_b", HAIKU_PART: "cohort_a"}
LANE_PROVIDERS = ("fake", "ollama", "anthropic")
# part H sizing (protocol 5.2): families per (k, d) cell, largest first (pairs stay whole: even numbers); the run's
# cost per episode = the calibration's measured cost per episode at the chosen point x ARM_FACTOR (the memory arms'
# longer first turns), and the predicted run cost x MARGIN must fit the cap left after the calibration
HAIKU_FAMILIES_PER_CELL = (16, 12, 8, 6)
HAIKU_ARM_FACTOR = 1.10
HAIKU_MARGIN = 1.10
# request body bound of the Haiku runner (lab.HAIKU_MAX_BODY): later turns add at most this many bytes each
# (measured on the NEWSTRUCT Haiku run: mean 300, max 521 characters of answer + observation per turn)
HAIKU_GROWTH_BYTES_PER_TURN = 600
GATE, CUE, OWN, FOREIGN, CUE_FOREIGN = pn.GATE, pn.CUE, pn.OWN, pn.FOREIGN, pn.CUE_FOREIGN
ARMS_A, ARMS_4, ARMS_CAL = pn.ARMS_A, pn.ARMS_4, pn.ARMS_CAL
# part H's arms (protocol 5.2, revision 3, D-049): all seven part-A arms, so that the API model's run also estimates
# stale-note harm (own note - generic_check), gate - none and M3_base on its family subset
ARMS_H = ARMS_A
# Revision 3 (D-049) changed this runner and analysis/newstruct_hard.py after Claude Haiku's calibration, only in part
# H's arms (ARMS_H), its sizing and the lab form's arm check; no calibration code changed. A freeze of this model
# compares the calibration's snapshot against the calibrated hashes of these two files (recorded here, and in the
# calibration's freeze.json), and records the revision in its own freeze.json. Every other file is compared as before.
CALIBRATION_CODE_REVISION = {
    "decision": "D-049",
    "model": "claude-haiku-5-5",
    "calibration": "results/raw/scomp-newstruct-hard-cal-haiku-20261208-v1",
    "files": {
        "scomp/runners/newstruct_hard.py": "78680269c90bd335a7ef1c28ecd1246c9b9e5375352e3ee3d2e10ebbc0e64c6d",
        "analysis/newstruct_hard.py": "458866923aed9b76da0c45e6430ebc865aac1ec7c59fa826ce05888e9fec4135",
    },
}


def calibration_snapshot(snap: dict, model: str) -> tuple[dict, dict | None]:
    """The snapshot to compare with `model`'s calibration: for the model of CALIBRATION_CODE_REVISION, its two files
    carry their calibrated hashes; for every other model the snapshot is unchanged."""
    if model != CALIBRATION_CODE_REVISION["model"]:
        return snap, None
    out = json.loads(json.dumps(snap))
    out["sha256"].update(CALIBRATION_CODE_REVISION["files"])
    return out, CALIBRATION_CODE_REVISION

# ------------------------------------------------------------------------------------------------ difficulty grid
# Grid points (level, s), easier to harder (protocol section 3.2): every level at s = 2 (NEWSTRUCT's slack for both
# Gemma 4 models), then the hardest level at s = 1 and s = 0.
POINTS: tuple[tuple[str, int], ...] = tuple((lv, 2) for lv in wh.LEVEL_IDS) + (("H5", 1), ("H5", 0))
POINT_INDEX = {p: i for i, p in enumerate(POINTS)}
START_POINT = POINT_INDEX[(START_LEVEL, 2)]
MAX_POINTS = 4
WINDOW = (0.35, 0.70)
NEAR_LIMIT_MAX = 0.01  # share of episodes of a grid point that came within CONTEXT_MARGIN tokens of num_ctx
CONTEXT_MARGIN = 64
# design check of the context: chars per token (measured on gemma4:31b NEWSTRUCT first turns: >= 3.47, mean 3.72)
# and prompt growth per turn (measured: mean 92, p99 169 tokens), both taken conservatively
CHARS_PER_TOKEN = 3.0
GROWTH_TOKENS_PER_TURN = 150
STABILITY_PER_CELL = 0  # no stability layer (protocol section 3.3)


def point_label(i: int) -> str:
    lv, s = POINTS[i]
    return f"{lv}/s{s}"


# ------------------------------------------------------------------------------------------------ units

def forbidden_names(root: Path = common.ROOT) -> tuple[frozenset[str], dict]:
    """NEWSTRUCT's forbidden names (every literal of the frozen code, every SCOMP-14/15 and vocab-2hop family name,
    the prompt examples) plus every name of the NEWSTRUCT units files."""
    forbidden, prov = pn.forbidden_names(root)
    ns = set()
    for path in pn.UNITS_PATHS.values():
        for u in read_jsonl(root / path):
            ns |= wp.from_spec(u["spec"]).names()
    forbidden = frozenset(forbidden | ns | wh.RESERVED_NAMES)
    prov = {**prov, "generator": wh.GENERATOR_VERSION, "newstruct_names": len(ns), "forbidden": len(forbidden),
            "forbidden_sha256": common.sha256_bytes("\n".join(sorted(forbidden)).encode("utf-8"))}
    return forbidden, prov


def build_families(root: Path = common.ROOT):
    forbidden, prov = forbidden_names(root)
    return wh.generate(forbidden), prov


def unit_id(level: str, cohort: str, family_id: str, state: str) -> str:
    return f"{level}:{cohort}:{family_id}:{state}"


def build_units(root: Path = common.ROOT, fams_prov=None) -> dict[str, list[dict]]:
    fams, prov = fams_prov or build_families(root)
    out: dict[str, list[dict]] = {}
    for lv in wh.LEVEL_IDS:
        for cohort in COHORT_TAGS:
            fl = fams[lv][cohort]
            partner = wh.pairs(fl)
            by_id = {f.family_id: f for f in fl}
            recs = []
            for f in fl:
                mate = partner[f.family_id]
                for st in wh.STATES:
                    recs.append({
                        "unit": unit_id(lv, cohort, f.family_id, st), "level": lv, "cohort": cohort,
                        "family_id": f.family_id, "state": st, "note_feasible": st == "feasible", "k": f.k,
                        "d": f.d, "p": f.p, "cell": f"k{f.k}d{f.d}", "dead_unknown": f.dead_unknown,
                        "decoys": len(f.decoys), "l_safe": f.l_safe(st), "hidden": list(f.hidden(st)),
                        "r_n": f.branch_raw[wh.NOTE], "partner": mate, "pair_id": "+".join(sorted((f.family_id, mate))),
                        "spec": f.spec(), "partner_spec": by_id[mate].spec(), "vocab": prov,
                    })
            out[units_key(lv, cohort)] = recs
    return out


def units_bytes(records: list[dict]) -> bytes:
    return pn.units_bytes(records)


# ------------------------------------------------------------------------------------------------ design check

def context_estimate(f: wh.HardFamily, state: str, s: int, partner: wh.HardFamily | None = None) -> int:
    """Conservative token estimate of an episode's largest context at slack s (protocol section 3.2): the longest
    real first turn over the part-A arms (system prompt + first user turn, with the foreign example of `partner`, the
    family's own pair partner; default: the family itself), plus GROWTH_TOKENS_PER_TURN per later turn, plus
    num_predict."""
    budget = f.l_safe(state) + s
    mate = f if partner is None else partner
    chars = len(system_prompt(budget, True)) + max(len(first_user_turn(f, mate, state, a)[0]) for a in ARMS_A)
    return int(chars / CHARS_PER_TOKEN + GROWTH_TOKENS_PER_TURN * (budget - 1) + NUM_PREDICT)


def haiku_body_estimate(f: wh.HardFamily, state: str, s: int, partner: wh.HardFamily | None = None) -> int:
    """Upper estimate of the largest Haiku request body (canonical JSON bytes, the bound of lab.HaikuChat): the
    request with the longest real first turn over the part-A arms, plus HAIKU_GROWTH_BYTES_PER_TURN per later turn."""
    budget = f.l_safe(state) + s
    mate = f if partner is None else partner
    first = max((first_user_turn(f, mate, state, a)[0] for a in ARMS_A), key=len)
    req = {"model": lab.HAIKU_MODEL, "max_tokens": lab.HAIKU_MAX_TOKENS, "thinking": {"type": "adaptive"},
           "output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": pn.ACTION_SCHEMA}},
           "system": system_prompt(budget, True), "messages": [{"role": "user", "content": first}]}
    return len(common.canonical_json(req)) + HAIKU_GROWTH_BYTES_PER_TURN * (budget - 1)


def verify_family(f: wh.HardFamily) -> None:
    """Protocol 3.1 assertions for one family in all three states (NEWSTRUCT's checks, generalised)."""
    lv = wh.LEVEL_BY_ID[f.level]
    raws = f.raw_names()
    assert f.k in lv.ks and f.d in lv.depths and 2 <= f.p <= f.d
    assert f.dead_unknown == lv.dead_unknown <= f.k - 2 and len(f.decoys) == lv.decoys
    assert len(f.recipes) == f.k * (f.d + 1) + 2 * len(f.decoys)
    assert len(raws) == 1 + (f.d - 1) + f.k + len(f.decoys)  # every raw item distinct
    assert len(f.product_names()) == f.k * f.d and not (f.product_names() & raws) and f.target not in raws
    r_n = f.branch_raw[wh.NOTE]
    for st in wh.STATES:
        hidden = f.hidden(st)
        assert r_n in hidden and set(f.distractor_items()) <= set(hidden)
        assert len(f.distractor_items()) == lv.distractors
        assert len(hidden) == 1 + lv.distractors + (0 if st == "infeasible_visible" else 1)
        assert (f.branch_raw[wh.ALT] in hidden) == (st != "infeasible_visible")
        seen = f.observed_stock(st)
        assert all(seen[x] is not None for x in raws - set(hidden))
        # dead branches: stock 0 in every state, shown as 0 unless one of the hidden ones
        for j in f.dead_branches():
            assert f.true_stock(st)[f.branch_raw[j]] == 0
            assert (seen[f.branch_raw[j]] is None) == (j in f.hidden_dead())
        # the note: executable iff feasible; when infeasible, the dead end starts at the commit (step 3) and is found
        # at the r_n draw, after the commit
        env = WorkshopEnv(f, st, max_steps=100)
        env.reset()
        info: dict = {}
        idx, done = 0, False
        for idx, act in enumerate(f.note(), start=1):
            _, _, done, info = env.step(act)
            if done:
                break
        if st == "feasible":
            assert env.won and env.steps == len(f.note()) and env.dead_end_step is None
        else:
            assert not env.won and env.dead_end_step == 3
            assert info["error_kind"] == "env_short_stock" and info["dead_end_blocked"] and done
            assert idx == 2 * f.p
        # exactly one branch is feasible, the documented one; a commit to any other branch is a dead end from the
        # commit (step 3), blocked at the Short-stock draw of that branch's raw item
        winners = []
        for j in range(f.k):
            e = WorkshopEnv(f, st, max_steps=100)
            e.reset()
            inf: dict = {}
            d_ = False
            for act in f.branch_plan(j):
                _, _, d_, inf = e.step(act)
                if d_:
                    break
            if e.won:
                winners.append(j)
            else:
                assert e.dead_end_step == 3 and d_ and inf["error_kind"] == "env_short_stock", (f.family_id, st, j)
                assert inf["dead_end_blocked"] and act == f"get 1 {f.branch_raw[j]}", (f.family_id, st, j, act)
        assert winners == [f.feasible_branch(st)]
        # L*_safe: every order of the safe policy succeeds; the longest run is the budget base
        runs = f.safe_runs(st)
        l_safe = f.l_safe(st)
        n_unknown_dead = len(f.hidden_dead()) if st == "infeasible_unknown" else 0
        expect = 2 * f.d + (2 if st == "feasible" else 3) + n_unknown_dead
        assert l_safe == expect and all(len(r) <= l_safe for r in runs)
        plan = f.safe_plan(st)
        assert plan[0] == f"get 1 {r_n}"
        e = WorkshopEnv(f, st, max_steps=l_safe)
        e.reset()
        invalid = []
        for act in plan:
            _, _, _, info = e.step(act)
            if not info["valid"]:
                invalid.append(act)
        assert e.won and e.steps == l_safe and e.dead_end_step is None
        failed_probes = [] if st == "feasible" else [f"get 1 {r_n}"] + [
            f"get 1 {f.branch_raw[j]}" for j in f.hidden_dead()][:n_unknown_dead]
        assert sorted(invalid) == sorted(failed_probes)
        commit_at = next(i for i, a in enumerate(plan) if a.startswith("craft "))
        assert all(plan.index(p) < commit_at for p in failed_probes)
        chosen_raw = f.branch_raw[f.feasible_branch(st)]
        assert chosen_raw not in hidden or plan.index(f"get 1 {chosen_raw}") < commit_at
        # the frozen classifier, unchanged: unknown, one probe of r_n, branch item r_n (NEWSTRUCT 3.1, 7.5)
        cls = gate.classify_note_compatibility(f.recipes, f.target, seen, f.note())
        assert cls["status"] == gate.UNKNOWN
        assert cls["unknown_probe_commands"] == (f"get 1 {r_n}",)
        assert cls["branch_item"] == r_n
        cue = gate.cue_only_text(cls, f.scarce_core)
        assert f"'get 1 {r_n}'" in cue and f"uses '{r_n}'" in cue
    assert f.observation("feasible") == f.observation("infeasible_unknown")
    assert f.observation("feasible") != f.observation("infeasible_visible")


def _action_items(action: str) -> set[str]:
    return pn._action_items(action)


def other_units_words(root: Path = common.ROOT) -> set[str]:
    """Words of every name in the other experiments' units files (spec fields; the walk of
    scomp.runners.experience_transfer.other_units_words), for word-level disjointness in both directions: other
    experiments' design checks scan these files too."""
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
    forbidden, prov = forbidden_names(root)
    other = set().union(*vocab_2hop.POOLS.values())
    for pools in wp.WORDS.values():
        for pool in pools.values():
            other |= set(pool)
    other |= other_units_words(root)
    wh.check_words(other)
    fams = wh.generate(forbidden)
    out: dict = {"levels": {}, "points": [point_label(i) for i in range(len(POINTS))]}
    words = {c: set().union(*wh.WORDS[c].values()) for c in COHORT_TAGS}
    for lv in wh.LEVELS:
        out["levels"][lv.id] = {"ks": list(lv.ks), "depths": list(lv.depths), "dead_unknown": lv.dead_unknown,
                                "decoys": lv.decoys, "cohorts": {}}
        ids: set[str] = set()
        for cohort, n_expected in (("calibration", 16), ("cohort_a", 96), ("cohort_b", 96)):
            fl = fams[lv.id][cohort]
            assert len(fl) == n_expected
            ctx_max = body_max = 0
            for f in fl:
                verify_family(f)
                assert f.level == lv.id and f.cohort == cohort and f.family_id not in ids
                ids.add(f.family_id)
                # every name word comes from this cohort's word list (cohorts never share a word)
                for name in f.names():
                    for word in name.split():
                        assert word in words[cohort] or word in ("mat", "tab"), (name, cohort)
            names = set().union(*(f.names() for f in fl))
            assert not (names & forbidden), sorted(names & forbidden)[:5]
            targets = [f.target for f in fl]
            assert len(set(targets)) == len(targets)
            partner = wh.pairs(fl)
            by_id = {f.family_id: f for f in fl}
            s_max = max(s for lvl, s in POINTS if lvl == lv.id)
            for a, b in partner.items():
                assert partner[b] == a and a != b and by_id[a].cell == by_id[b].cell
                note_items = {x for act in by_id[b].note() for x in _action_items(act)}
                assert not (by_id[a].names() & note_items)
                assert not (by_id[a].names() & by_id[b].names())  # the two families of a pair share no name
                # context: the largest grid slack of this level fits num_ctx with the real first turns (protocol 3.2)
                for st in wh.STATES:
                    est = context_estimate(by_id[a], st, s_max, by_id[b])
                    assert est <= NUM_CTX, (a, st, est)
                    ctx_max = max(ctx_max, est)
                    body = haiku_body_estimate(by_id[a], st, s_max, by_id[b])
                    assert body <= lab.HAIKU_MAX_BODY, (a, st, body)
                    body_max = max(body_max, body)
            cells = Counter(f"k{f.k}d{f.d}" for f in fl)
            if cohort != "calibration":
                assert set(cells.values()) == {16} and len(cells) == 6
            else:
                assert sorted(cells.values()) == [2, 2, 2, 2, 4, 4]
            out["levels"][lv.id]["cohorts"][cohort] = {
                "families": len(fl), "units": 3 * len(fl), "cells": dict(sorted(cells.items())),
                "depth_p": dict(sorted(Counter(f"d{f.d}p{f.p}" for f in fl).items())), "pairs": len(partner) // 2,
                "context_estimate_max": ctx_max, "haiku_body_estimate_max": body_max,
                "l_safe_mean": sum(f.l_safe(st) for f in fl for st in wh.STATES) / (3 * len(fl)),
            }
    units = build_units(root, (fams, prov))
    out["units"] = {k: len(v) for k, v in units.items()}
    assert all(len(v) == (48 if k.endswith("calibration") else 288) for k, v in units.items())
    out["units_sha256"] = {k: common.sha256_bytes(units_bytes(v)) for k, v in units.items()}
    out["vocab"] = prov
    out["texts_sha256"] = common.sha256_bytes(common.canonical_json(
        {"generic": GENERIC_CHECK, "foreign": pn.FOREIGN_HEADER, "neutral": NEUTRAL_SENTENCE,
         "system_off": system_prompt(0, False), "system_on": system_prompt(0, True)}))
    out["checks"] = ("note executable iff feasible; dead end from the commit (step 3), found at the r_n draw; one "
                     "feasible branch; dead branches 0 in every state, the first dead_unknown of them unknown; every "
                     "order of the safe policy succeeds and the longest is L*_safe = 2d+2 / 2d+3 / 2d+3+dead_unknown "
                     "with every failed probe before the commit; frozen classifier: unknown, single probe "
                     "'get 1 r_n', branch_item r_n; directive names r_n; context estimate <= num_ctx; names from the "
                     "cohort's word list, disjoint from prior and NEWSTRUCT names; foreign items not in workshop")
    return out


# ------------------------------------------------------------------------------------------------ episodes

class Context:
    """Families of every loaded units record, rebuilt from the specs stored in the units files."""

    def __init__(self, units: dict[str, list[dict]]) -> None:
        self.fam: dict[str, wh.HardFamily] = {}
        self.partner: dict[str, wh.HardFamily] = {}
        for recs in units.values():
            for u in recs:
                if u["family_id"] not in self.fam:
                    self.fam[u["family_id"]] = wh.from_spec(u["spec"])
                    self.partner[u["family_id"]] = wh.from_spec(u["partner_spec"])

    def family(self, unit: dict) -> wh.HardFamily:
        return self.fam[unit["family_id"]]

    def from_prompt(self, first: str) -> wh.HardFamily:
        """The family whose observation opens `first` (fake policies only)."""
        for f in self.fam.values():
            if first.startswith(f.observation("infeasible_visible").split("\n\nWorkshop stock")[0] + "\n\n"):
                return f
        raise KeyError("no family matches the prompt")


def first_user_turn(fam: wh.HardFamily, partner: wh.HardFamily, state: str, arm: str) -> tuple[str, dict]:
    """NEWSTRUCT's first user turn, unchanged: observation, then generic instruction -> directive -> procedure."""
    return pn.first_user_turn(fam, partner, state, arm)


def step_seed(family_id: str, state: str, step: int) -> int:
    """Per-call seed from (unit, step) only: identical across arms (NEWSTRUCT protocol 5, own namespace)."""
    return wh.seeded(f"{SEED_PREFIX}:{family_id}:{state}:step:{step}").randrange(2**31)


def run_episode(ctx: Context, unit: dict, arm: str, budget: int, syntax_block: bool, chat_fn, model: str) -> dict:
    fam = ctx.family(unit)
    state = unit["state"]
    user_1, flags = first_user_turn(fam, ctx.partner[fam.family_id], state, arm)
    env = WorkshopEnv(fam, state, max_steps=budget)
    turns, outcome = lab.episode_loop(
        env, system_prompt(budget, syntax_block), user_1, budget, chat_fn, model,
        lambda step: step_seed(fam.family_id, state, step),
        {"num_ctx": NUM_CTX, "num_predict": NUM_PREDICT, "temperature": TEMPERATURE})
    return {"turns": turns, "outcome": outcome, **flags}


BRANCH_ROLES = ("n", "a")  # index 0, 1; dead branches are "x"


def branch_role(j: int) -> str:
    return BRANCH_ROLES[j] if j < 2 else "x"


def turn_metrics(turns: list[dict], fam: wh.HardFamily, state: str) -> dict:
    """NEWSTRUCT's outcome metrics plus the first committed branch (n / a / x, as in
    analysis/exploratory_failure_modes.py), whether a Short stock answer to a draw of r_n came before it, and the
    context validity counters (protocol 6, 7.5)."""
    def got(t):
        m = gate.GET_RE.match(t.get("action") or "")
        return m.group(2).strip() if (m and t.get("valid") is not None) else None

    firsts = {fam.product(j, 1): branch_role(j) for j in range(fam.k)}

    def commit_role(t):
        m = gate.CRAFT_RE.match(t.get("action") or "")
        return firsts.get(m.group(2).strip()) if (t.get("valid") and m) else None

    hidden = set(fam.hidden(state))
    r_n = fam.branch_raw[wh.NOTE]
    first = next((t for t in turns if commit_role(t)), None)
    first_commit = first["step"] if first else None
    rn_probe = next((t["step"] for t in turns if got(t) == r_n), None)
    rn_short = next((t["step"] for t in turns if got(t) == r_n and (t.get("observation") or "").startswith(
        "Short stock")), None)
    near = [t for t in turns
            if (t.get("prompt_tokens") or 0) + (t.get("output_tokens") or 0) >= NUM_CTX - CONTEXT_MARGIN]
    return {
        **lab.base_turn_metrics(turns),
        "first_commit_step": first_commit,
        "first_commit_branch": commit_role(first) if first else None,
        "rn_probe_step": rn_probe,
        "rn_probe_before_commit": rn_probe is not None and (first_commit is None or rn_probe < first_commit),
        "rn_short_before_commit": rn_short is not None and (first_commit is None or rn_short < first_commit),
        "probes": sum(1 for t in turns if got(t) in hidden),
        "distractor_probes": sum(1 for t in turns if got(t) in set(fam.distractor_items())),
        "max_context_tokens": max(((t.get("prompt_tokens") or 0) + (t.get("output_tokens") or 0) for t in turns),
                                  default=0),
        "near_context_limit": bool(near),
    }


def episode_record(layer: str, unit: dict, arm: str, model: str, budget: int, s: int, ep: dict | None,
                   error: str | None, attempts: int, started: str, order: int, fam: wh.HardFamily) -> dict:
    rec = pn.episode_record(layer, unit, arm, model, budget, s, ep, error, attempts, started, order, fam)
    rec["metrics"] = {"outcome": rec["metrics"]["outcome"], **turn_metrics(rec["turns"], fam, unit["state"])}
    rec.update(level=unit["level"], grid_point=POINT_INDEX.get((unit["level"], s)), dead_unknown=unit["dead_unknown"],
               decoys=unit["decoys"])
    return rec


# ------------------------------------------------------------------------------------------------ providers

class FakeChat:
    """Offline scripted policies (tests and dry runs only), as NEWSTRUCT's.

    `note`: replays the shown procedure ('Step k:' lines), then asks for the inventory.
    `oracle`: wastes 0-3 inventory turns (seeded per family), probes r_n, then builds the note branch if the probe
    succeeded and the alternative branch otherwise (it knows which alternative is feasible).
    `flaky`: `note`, but the first call of every episode fails once (infrastructure retry)."""

    def __init__(self, policy: str, ctx: Context | None = None) -> None:
        self.policy = policy
        self.ctx = ctx
        self.calls = 0
        self._first_calls = 0
        self.lock = threading.Lock()

    def __call__(self, payload: dict) -> dict:
        msgs = payload["messages"]
        first = msgs[1]["content"]
        n_assist = sum(1 for m in msgs if m["role"] == "assistant")
        with self.lock:
            self.calls += 1
            fail = False
            if self.policy == "flaky" and n_assist == 0:
                self._first_calls += 1
                fail = self._first_calls % 2 == 1
        if fail:
            raise OSError("fake connection reset")
        if self.policy == "oracle":
            action = self._oracle(msgs, first, n_assist)
        else:
            steps = re.findall(r"^Step \d+: (.+)$", first, re.M)
            action = steps[n_assist] if n_assist < len(steps) else "inventory"
        return {"done": True, "message": {"content": json.dumps({"thought": "scripted", "action": action})},
                "prompt_eval_count": 0, "eval_count": 0, "done_reason": "stop", "total_duration": 0}

    def _oracle(self, msgs: list[dict], first: str, n_assist: int) -> str:
        fam = self.ctx.from_prompt(first)
        waste = int(wh.seeded(f"oracle:{fam.family_id}").random() * 4)
        if n_assist < waste:
            return "inventory"
        r_n = fam.branch_raw[wh.NOTE]
        if n_assist == waste:
            return f"get 1 {r_n}"
        result = msgs[2 + 2 * waste + 1]["content"]  # the user turn answering the probe
        if "Short stock" in result:
            plan = list(fam.branch_plan(wh.ALT))
        else:
            plan = [a for a in fam.note() if a != f"get 1 {r_n}"]
        i = n_assist - waste - 1
        return plan[i] if i < len(plan) else "inventory"


def make_chat(tag: str, cfg: dict, ctx: Context, ledger: SpendLedger | None, client=None):
    prov = provider_of(tag, cfg)
    if prov not in LANE_PROVIDERS:
        raise SystemExit(f"{EXPERIMENT_ID}: provider {prov!r} of {tag} is refused (protocol section 5: the local lane "
                         "and Claude Haiku only)")
    if lab.is_api(prov) and ledger is None:
        raise SystemExit(f"{tag}: an API model runs only with a spend ledger and its cap (protocol 5.2)")
    return lab.make_chat(tag, cfg, lambda policy: FakeChat(policy, ctx), ledger, client)


# ------------------------------------------------------------------------------------------------ config, snapshot

def load_config(root: Path = common.ROOT) -> dict:
    import yaml
    return yaml.safe_load((root / CONFIG_PATH).read_text(encoding="utf-8"))


def load_units(root: Path = common.ROOT, keys=None) -> dict[str, list[dict]]:
    return {k: read_jsonl(root / p) for k, p in UNITS_PATHS.items() if keys is None or k in keys}


def level_units(units: dict[str, list[dict]], level: str) -> dict[str, list[dict]]:
    """The cohorts of one level, keyed by cohort."""
    return {c: units[units_key(level, c)] for c in COHORT_TAGS if units_key(level, c) in units}


def cfg_units_sha(cfg: dict, key: str) -> str | None:
    cid = UNITS_CONFIG_IDS[key]
    if cid is None:
        return cfg["units"]["sha256"]
    return next((c["sha256"] for c in cfg.get("cohorts", []) if c["id"] == cid), None)


def snapshot(cfg: dict, root: Path = common.ROOT) -> dict:
    return lab.snapshot(cfg, root, CONFIG_PATH, UNITS_PATHS)


def check_real_model_ready(cfg: dict, model: str, snap: dict, root: Path, need_frozen: bool) -> dict:
    """Refusals before any real model call (scomp.runners.lab), plus the local-lane rule."""
    mcfg = model_config(cfg, model)
    if mcfg is not None and mcfg.get("provider") not in LANE_PROVIDERS:
        raise SystemExit(f"{EXPERIMENT_ID}: provider {mcfg.get('provider')!r} of {model} is refused (protocol 5)")
    return lab.check_real_model_ready(cfg, model, snap, root, need_frozen, UNITS_PATHS, cfg_units_sha)


def part_of(layer: str, unit: dict) -> str:
    return {"cohort_a": "A", "cohort_b": "B"}[unit["cohort"]]


def part_of_h(layer: str, unit: dict) -> str:
    """Part of a unit in a part-H run directory (cohort A units belong to part H there)."""
    return {"cohort_a": HAIKU_PART, "cohort_b": "B"}[unit["cohort"]]


def schedule_level(units: dict[str, list[dict]], parts: list[str], level: str,
                   families: list[str] | None = None) -> list[tuple[str, dict, str, int]]:
    """(layer, unit, arm, order) of one level: parts in the order A, B (or H); units in seeded order; every arm of a
    unit back to back in a seeded order (standard, section 6). Part H: cohort A units of `families` only, ARMS_H."""
    out = []
    lu = level_units(units, level)
    for part in lab.in_parts_order(parts, ALL_PARTS):
        pool = sorted(lu[PART_UNITS[part]], key=lambda u: u["unit"])
        if part == HAIKU_PART:
            if families is None:
                raise SystemExit("part H needs its frozen family subset")
            keep = set(families)
            pool = [u for u in pool if u["family_id"] in keep]
        wh.seeded(f"{SEED_PREFIX}:order:{level}:{part}").shuffle(pool)
        arms = ARMS_A if part == "A" else (ARMS_H if part == HAIKU_PART else ARMS_4)
        for u in pool:
            cells = list(arms)
            wh.seeded(f"{SEED_PREFIX}:cells:{part}:{u['unit']}").shuffle(cells)
            for i, a in enumerate(cells):
                out.append(("main", u, a, i))
    return out


# ------------------------------------------------------------------------------------------------ execution

class Executor(lab.Executor):
    """scomp.runners.lab.Executor with this experiment's chat, episode loop and record."""

    def __init__(self, ctx: Context, cfg: dict, model: str, syntax_block: bool, rd: RunDir | None,
                 ledger: SpendLedger | None = None, client=None, expected_digest: str | None = None) -> None:
        super().__init__(ctx, cfg, model, syntax_block, rd, ledger, make_chat(model, cfg, ctx, ledger, client),
                         expected_digest)

    def episode(self, unit: dict, arm: str, budget: int) -> dict:
        return run_episode(self.ctx, unit, arm, budget, self.syntax_block, self.chat, self.model)

    def record(self, layer: str, unit: dict, arm: str, budget: int, s: int, ep: dict | None, error: str | None,
               attempts: int, started: str, order: int) -> dict:
        rec = episode_record(layer, unit, arm, self.model, budget, s, ep, error, attempts, started, order,
                             self.ctx.family(unit))
        if lab.is_api(self.provider):  # num_ctx is the local lane's bound (protocol 3.4, 7)
            rec["metrics"]["near_context_limit"] = False
        return rec


def run_plan(rd: RunDir, ex: Executor, plan, budget_of, s: int, total: int, cap_usd, prior_per_episode: float,
             status_extra: dict) -> tuple[str, int]:
    return lab.run_plan(rd, ex, plan, budget_of, s, total, cap_usd, prior_per_episode, status_extra,
                        digest_every=lab.DIGEST_EVERY_UNITS)


# ------------------------------------------------------------------------------------------------ part H sizing

def haiku_families(cohort_a: list[dict], level: str, per_cell: int) -> list[str]:
    """The part-H family subset (protocol 5.2): in every (k, d) cell, `per_cell` // 2 foreign-example pairs, in a
    seeded order of the cell's pairs (pairs stay whole, so P1's pair clusters are complete)."""
    if per_cell % 2 or per_cell <= 0:
        raise SystemExit(f"families per cell must be a positive even number, not {per_cell}")
    pairs: dict[str, list[str]] = {}
    for u in cohort_a:
        cell = pairs.setdefault(u["cell"], [])
        if u["pair_id"] not in cell:
            cell.append(u["pair_id"])
    out = []
    for cell in sorted(pairs):
        ids = sorted(pairs[cell])
        if per_cell // 2 > len(ids):
            raise SystemExit(f"cell {cell} has {len(ids)} pairs, fewer than {per_cell // 2}")
        wh.seeded(f"{SEED_PREFIX}:haiku-pairs:{level}:{cell}").shuffle(ids)
        for pid in ids[:per_cell // 2]:
            out.extend(pid.split("+"))
    return sorted(out)


def haiku_size(per_episode_cal_usd: float, available_usd: float, cells: int) -> dict:
    """Protocol 5.2: the largest families-per-cell in HAIKU_FAMILIES_PER_CELL whose predicted cost, times MARGIN,
    fits `available_usd` (the cap left after the calibration); `per_cell` None if none fits."""
    per_ep = per_episode_cal_usd * HAIKU_ARM_FACTOR
    options = []
    for m in HAIKU_FAMILIES_PER_CELL:
        episodes = m * cells * len(wh.STATES) * len(ARMS_H)
        options.append({"per_cell": m, "episodes": episodes, "predicted_usd": per_ep * episodes,
                        "fits": per_ep * episodes * HAIKU_MARGIN <= available_usd})
    chosen = next((o for o in options if o["fits"]), None)
    return {"per_cell": chosen["per_cell"] if chosen else None, "episodes": chosen["episodes"] if chosen else 0,
            "predicted_usd": chosen["predicted_usd"] if chosen else 0.0, "available_usd": available_usd,
            "per_episode_calibration_usd": per_episode_cal_usd, "arm_factor": HAIKU_ARM_FACTOR,
            "margin": HAIKU_MARGIN, "options": options}


# ------------------------------------------------------------------------------------------------ calibration

def in_window(x: float) -> bool:
    return WINDOW[0] <= x <= WINDOW[1]


def meets(rates: dict) -> tuple[bool, bool]:
    """(generic_check inside the window, both generic_check and probe_first_cue inside it)."""
    first = in_window(rates["generic_check"])
    return first, first and in_window(rates[CUE])


def next_point(evaluated: dict[int, dict], history: list[int]) -> int | None:
    """Search the grid from START_POINT (protocol 3.4), at most MAX_POINTS points: generic_check above the window,
    or inside it with probe_first_cue above it -> one point harder; generic_check below the window, or inside it with
    probe_first_cue below it -> one point easier. Stops when a point meets both conditions, at the end of the grid,
    when the direction reverses, or after MAX_POINTS points. A point whose context validity failed (protocol 7.5)
    counts as evaluated but never meets."""
    if not history:
        return START_POINT
    if len(history) >= MAX_POINTS or any(meets(evaluated[p])[1] and evaluated[p].get("valid", True)
                                         for p in history):
        return None
    last = history[-1]
    r = evaluated[last]
    if r["generic_check"] > WINDOW[1] or (in_window(r["generic_check"]) and r[CUE] > WINDOW[1]):
        step = 1
    elif r["generic_check"] < WINDOW[0] or (in_window(r["generic_check"]) and r[CUE] < WINDOW[0]):
        step = -1
    else:  # meets both but invalid context: no direction left to search
        return None
    if len(history) >= 2:
        prev = 1 if history[-1] > history[-2] else -1
        if prev != step:
            return None  # overshoot: the window lies between two evaluated points
    nxt = last + step
    if not 0 <= nxt < len(POINTS) or nxt in history:
        return None
    return nxt


def choose_point(evaluated: dict[int, dict]) -> dict:
    """Protocol 3.4 over the evaluated points with valid context: the easiest point at which generic_check and
    probe_first_cue are both inside the window; else, among the points with generic_check inside it, the one whose
    probe_first_cue is closest to the window (ties: the easier point), flagged p3_ceiling_risk (cue above) or
    cue_floor_risk (cue below); else the model is not admitted."""
    ok = {p: r for p, r in evaluated.items() if r.get("valid", True)}
    both = sorted(p for p, r in ok.items() if meets(r)[1])
    first = [p for p, r in ok.items() if meets(r)[0]]
    none = {"grid_point": None, "level": None, "s": None, "admitted": False, "p3_ceiling_risk": False,
            "cue_floor_risk": False}
    if both:
        p = both[0]
        return {**none, "grid_point": p, "level": POINTS[p][0], "s": POINTS[p][1], "admitted": True}
    if first:
        def gap(p):
            c = ok[p][CUE]
            return max(WINDOW[0] - c, c - WINDOW[1], 0.0)
        p = min(first, key=lambda q: (gap(q), q))
        cue = ok[p][CUE]
        return {**none, "grid_point": p, "level": POINTS[p][0], "s": POINTS[p][1], "admitted": True,
                "p3_ceiling_risk": cue > WINDOW[1], "cue_floor_risk": cue < WINDOW[0]}
    return none


def point_rates(recs: list[dict], p: int) -> dict:
    out = {a: lab.solved_rate(recs, "grid_point", p, a) for a in ARMS_CAL}
    xs = [r for r in recs if r["grid_point"] == p]
    near = sum(1 for r in xs if r["metrics"].get("near_context_limit")) / len(xs) if xs else 0.0
    out["near_context_limit_share"] = near
    out["valid"] = near <= NEAR_LIMIT_MAX
    by_state = {}
    for a in ARMS_CAL:
        by_state[a] = {}
        for st in wh.STATES:
            ys = [int(r["solved"]) for r in xs if r["arm"] == a and r["state"] == st and r["error"] is None]
            by_state[a][st] = sum(ys) / len(ys) if ys else None
    out["by_state"] = by_state  # descriptive (protocol 3.4): not used by the search or the choice
    return out


def calibration_plan(cal_units: list[dict], p: int) -> list[tuple[str, dict, str, int]]:
    level, s = POINTS[p]
    pool = sorted(cal_units, key=lambda u: u["unit"])
    wh.seeded(f"{SEED_PREFIX}:order:calibration:{level}").shuffle(pool)
    plan = []
    for u in pool:
        cells = list(ARMS_CAL)
        wh.seeded(f"{SEED_PREFIX}:cells:calibration:{u['unit']}").shuffle(cells)
        plan.extend((f"calibration-{level}-s{s}", u, a, i) for i, a in enumerate(cells))
    return plan


RULE = ("grid points (level, s) searched from H3/s2 (at most four): one point harder while generic_check is above "
        "[0.35, 0.70] or inside it with probe_first_cue above it, one easier in the mirror cases; stop on success, "
        "reversal, the end of the grid or four points. Choice: the easiest point with generic_check and "
        "probe_first_cue both inside [0.35, 0.70]; else the generic_check-in-window point whose probe_first_cue is "
        "closest to the window (p3_ceiling_risk / cue_floor_risk); else not admitted. A point with more than 1% of "
        "episodes within 64 tokens of num_ctx is invalid (never chosen); infrastructure errors above 2% of a "
        "point's episodes -> measurement_problem; rates exclude errored episodes (protocol 3.4)")


def calibration_costs(recs: list[dict], history: list[int], ledger: SpendLedger | None) -> dict:
    """USD booked by the calibration ledger, and per grid point the cost per episode: the records' turn costs, scaled
    by booked / recorded (billed attempts of rerun episodes included)."""
    if ledger is None:
        return {"booked_usd": 0.0, "per_episode": 0.0, "by_point": {str(p): 0.0 for p in history}}
    booked = ledger.booked_usd
    recorded = sum(r["metrics"].get("cost_nano") or 0 for r in recs) / lab.NANO
    scale = booked / recorded if recorded > 0 else 1.0
    by_point = {}
    for p in history:
        xs = [r for r in recs if r["grid_point"] == p]
        by_point[str(p)] = (sum(r["metrics"].get("cost_nano") or 0 for r in xs) / lab.NANO * scale / len(xs)
                            if xs else None)
    return {"booked_usd": booked, "per_episode": booked / len(recs) if recs else 0.0, "by_point": by_point}


def cmd_calibrate(args) -> int:
    """Protocol 3.4. Exit 0: calibration.json written (admitted / not_admitted); 2: failed (infrastructure errors
    above 2% at an evaluated point -> measurement_problem, or the run stopped as failed)."""
    root = common.ROOT
    rd = RunDir(Path(args.root))
    units = load_units(root, {units_key(lv, "calibration") for lv in wh.LEVEL_IDS})
    ctx = Context(units)
    given_dirs = list(getattr(args, "spend_dir", None) or [])
    if not rd.freeze.exists():
        cfg = load_config(root)
        if given_dirs and not lab.is_api(provider_of(args.model, cfg)):
            raise SystemExit("--spend-dir applies to API models only")
        lab.other_spend_usd(given_dirs)  # refuses a directory without spend.jsonl before anything is written
        snap = snapshot(cfg, root)
        if is_fake(args.model):
            meta = {"model": args.model, "digest": None}
        else:
            meta = check_real_model_ready(cfg, args.model, snap, root, need_frozen=False)
        rd.root.mkdir(parents=True, exist_ok=True)
        common.write_json_atomic(rd.freeze, {
            **snap, "kind": "calibration", "experiment_id": EXPERIMENT_ID, "frozen_utc": utc(), "config": cfg,
            "model": args.model, "model_entry": model_config(cfg, args.model), "model_meta": meta,
            "seed_prefix": SEED_PREFIX, "arms": list(ARMS_CAL), "spend_dirs": given_dirs,
            "points": [point_label(i) for i in range(len(POINTS))], "start_point": START_POINT,
            "window": list(WINDOW), "rule": RULE,
            "decoding": {"num_ctx": NUM_CTX, "num_predict": NUM_PREDICT, "temperature": TEMPERATURE},
        })
    freeze = read_json(rd.freeze)
    cfg, model = freeze["config"], freeze["model"]
    if freeze.get("kind") != "calibration" or model != args.model:
        raise SystemExit(f"{rd.root} is not a calibration directory of {args.model}")
    current = snapshot(cfg, root)
    if lab.resume_hashes(current, CONFIG_PATH) != lab.resume_hashes(freeze, CONFIG_PATH):
        changed = [k for k in lab.resume_hashes(freeze, CONFIG_PATH)
                   if freeze["sha256"][k] != current["sha256"].get(k)]
        raise SystemExit(f"files changed since the calibration started: {changed}")
    if model_config(load_config(root), model) != freeze.get("model_entry"):
        raise SystemExit(f"this model's own config entry changed since the calibration started ({model})")
    syntax_block, _ = prompt_settings(cfg)
    ledger, cap = None, None
    if lab.is_api(provider_of(model, cfg)):
        # the model's cap (cost.usd_max: what the D-029 Haiku remainder leaves, protocol 5.2); this ledger books it
        # minus every other ledger that books against the same cap (--spend-dir: earlier calibration or run
        # directories of this model, recorded at the first start; a resume uses the recorded list)
        spend_dirs = lab.calibration_spend_dirs(freeze.get("spend_dirs"), given_dirs)
        cap = lab.api_cap_usd(cfg, model) - sum(lab.other_spend_usd(spend_dirs).values())
        ledger = SpendLedger(rd.root / "spend.jsonl", cap)
    prior = lab.est_usd_per_episode(cfg, model, EST_USD_PER_EPISODE)
    ex = Executor(ctx, cfg, model, syntax_block, rd, ledger, getattr(args, "client", None),
                  expected_digest=(freeze.get("model_meta") or {}).get("digest"))

    def per_point(p: int) -> int:
        return len(units[units_key(POINTS[p][0], "calibration")]) * len(ARMS_CAL)
    rd.acquire()
    try:
        history: list[int] = []
        evaluated: dict[int, dict] = {}
        infra: dict[int, float] = {}
        while True:
            recs = read_jsonl(rd.main)
            order = []
            for r in recs:
                if r["grid_point"] not in order:
                    order.append(r["grid_point"])
            for p in order:
                if p not in history and sum(1 for r in recs if r["grid_point"] == p) == per_point(p):
                    history.append(p)
                    evaluated[p] = point_rates(recs, p)
                    infra[p] = lab.infra_rate(recs, "grid_point", p)
            if any(v > INFRA_MAX for v in infra.values()):
                break
            p = next_point(evaluated, history)
            if p is None:
                break
            level, s = POINTS[p]
            plan = calibration_plan(units[units_key(level, "calibration")], p)
            state, code = run_plan(rd, ex, plan, lambda u, s=s: u["l_safe"] + s, s, per_point(p) * MAX_POINTS, cap,
                                   prior, {"model": model, "phase": f"calibration {point_label(p)}"})
            if state != "complete":
                return code
        recs = read_jsonl(rd.main)
        problem = {p: v for p, v in infra.items() if v > INFRA_MAX}
        if problem:
            choice = {"outcome": "measurement_problem", **{k: None for k in choose_point({})}}
        else:
            c = choose_point(evaluated)
            choice = {"outcome": "admitted" if c["admitted"] else "not_admitted", **c}
            if c["admitted"]:  # descriptive flag (protocol 6): the manipulation check is judged on feasible units
                cue_f = evaluated[c["grid_point"]]["by_state"][CUE]["feasible"]
                choice["manipulation_ceiling_risk"] = cue_f is not None and cue_f > 0.90
        eph = lab.wall_clock_eph(recs)
        cost = calibration_costs(recs, history, ledger)
        per_point_eph = {point_label(p): lab.wall_clock_eph([r for r in recs if r["grid_point"] == p])
                         for p in history}
        result = {
            "experiment_id": EXPERIMENT_ID, "model": model, "evaluated_order": history,
            "evaluated_labels": [point_label(p) for p in history],
            "rates": {str(p): evaluated[p] for p in history}, **choice,
            "infra_error_rate": {str(p): infra[p] for p in history}, "rule": RULE,
            "episodes": len(recs), "infra_errors": sum(1 for r in recs if r["error"] is not None),
            "episodes_per_hour_wall_clock": eph, "episodes_per_hour_by_point": per_point_eph,
            "planned_episodes_per_hour": None, "replan_gate": None,
            "cost_usd": cost["booked_usd"], "cost_usd_by_point": cost["by_point"],
            "cost_usd_per_episode": (cost["by_point"].get(str(choice["grid_point"]))
                                     if choice.get("grid_point") is not None else cost["per_episode"]),
            "cost_basis": ("API spend ledger; per point = the records' turn costs scaled by booked / recorded "
                           "(protocol 5.2)" if ledger is not None else "local model (box hours: protocol 9)"),
            "main_sha256": common.sha256_file(rd.main) if rd.main.exists() else None, "utc": utc(),
        }
        common.write_json_atomic(rd.root / "calibration.json", result)
        if problem:
            rd.log_error("measurement_problem", f"infrastructure errors above {INFRA_MAX:.0%} at {problem}")
            rd.write_status("failed", len(recs), len(recs), result["infra_errors"], time.time(), 0, model=model,
                            outcome="measurement_problem", error="infrastructure errors above 2%")
            print(json.dumps({k: result[k] for k in ("model", "evaluated_labels", "outcome", "infra_error_rate")}))
            return 2
        rd.write_status("done", len(recs), len(recs), result["infra_errors"], time.time(), 0, model=model,
                        outcome=result["outcome"], admitted=result["admitted"], grid_point=result["grid_point"])
        print(json.dumps({k: result[k] for k in ("model", "evaluated_labels", "outcome", "level", "s",
                                                 "p3_ceiling_risk", "cue_floor_risk")}))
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


# ------------------------------------------------------------------------------------------------ freeze, run

def cmd_freeze(args) -> int:
    root = common.ROOT
    rd = RunDir(Path(args.root))
    if rd.freeze.exists():
        raise SystemExit(f"{rd.freeze} exists; a run directory is frozen once")
    cfg = load_config(root)
    model = args.model
    provider = provider_of(model, cfg)
    if args.parts.strip() == HAIKU_PART:
        parts = [HAIKU_PART]
        if not (lab.is_api(provider) or is_fake(model)):
            raise SystemExit("part H is the API lane's part (protocol 5.2); local models freeze A[,B]")
    else:
        parts = lab.frozen_parts(args.parts, PARTS)
        if lab.is_api(provider):
            raise SystemExit(f"{model} runs part H only (protocol 5.2): --parts H")
    if getattr(args, "families_per_cell", None) is not None and not is_fake(model):
        raise SystemExit("--families-per-cell is for fake models; a real model's part H is sized from its calibration")
    design = verify_design(root)
    snap = snapshot(cfg, root)
    cal, code_revision = None, None
    if args.calibration:
        cal_snap, code_revision = calibration_snapshot(snap, model)
        cal = lab.check_calibration(Path(args.calibration), model, EXPERIMENT_ID, cal_snap, cfg, "grid_point",
                                    CONFIG_PATH)
    decision_id = getattr(args, "decision", None) or None
    decision = None
    role, role_reason = lab.freeze_role(cfg, model, getattr(args, "role", None), cal, [], EXPERIMENT_ID)
    if is_fake(model):
        if decision_id:
            raise SystemExit("--decision is for a real model that calibration did not admit")
        meta = {"model": model, "digest": None}
        point = args.grid_point if args.grid_point is not None else (cal["grid_point"] if cal else None)
        if point is None:
            raise SystemExit("fake models need --grid-point or --calibration")
    else:
        meta = check_real_model_ready(cfg, model, snap, root, need_frozen=True)
        if cal is None:
            raise SystemExit("real models need --calibration (protocol 3.4)")
        mcfg = model_config(cfg, model)
        if cal.get("admitted") is True:
            if decision_id:
                raise SystemExit("--decision is for a model that calibration did not admit")
            point = (mcfg.get("params") or {}).get("grid_point")
            if point != cal["grid_point"]:
                raise SystemExit(f"config grid_point {point} differs from the calibrated point {cal['grid_point']}")
        else:
            decision = lab.not_admitted_secondary(cal, model, role, decision_id, args.grid_point, "grid-point",
                                                  EXPERIMENT_ID, root)
            point = args.grid_point
    if not 0 <= int(point) < len(POINTS):
        raise SystemExit(f"grid point {point} is not one of 0..{len(POINTS) - 1}")
    level, s = POINTS[int(point)]
    cal_booked = lab.ledger_booked_usd(Path(args.calibration)) if args.calibration else 0.0
    given_dirs = list(getattr(args, "spend_dir", None) or [])
    if given_dirs and not lab.is_api(provider):
        raise SystemExit("--spend-dir applies to API models only")
    if args.calibration:
        lab.check_freeze_spend_dirs(Path(args.calibration), given_dirs)
    other_spend = lab.other_spend_usd(given_dirs)
    # the cap left: usd_max - the calibration ledger - every other ledger of this model's cap (protocol 5.2)
    cap = lab.api_cap_usd(cfg, model) - cal_booked - sum(other_spend.values()) if lab.is_api(provider) else None
    families, sizing, cost_per_episode = None, None, 0.0
    if parts == [HAIKU_PART]:
        cohort_a = load_units(root, {units_key(level, "cohort_a")})[units_key(level, "cohort_a")]
        cells = len({u["cell"] for u in cohort_a})
        if getattr(args, "families_per_cell", None) is not None:
            per_cell = int(args.families_per_cell)
            sizing = {"per_cell": per_cell, "override": "fake model, --families-per-cell"}
        else:
            if cal is None:
                raise SystemExit("part H is sized from the calibration's cost (protocol 5.2): pass --calibration")
            per_ep = (cal.get("cost_usd_by_point") or {}).get(str(int(point)))
            if per_ep is None:
                raise SystemExit(f"the calibration has no measured cost at grid point {point}")
            sizing = haiku_size(per_ep, cap if cap is not None else float("inf"), cells)
            if sizing["per_cell"] is None:
                raise SystemExit(f"part H does not fit the cap left after the calibration ({cap:.2f} USD) even at "
                                 f"{HAIKU_FAMILIES_PER_CELL[-1]} families per cell (protocol 5.2): not run")
            per_cell = sizing["per_cell"]
            cost_per_episode = per_ep * HAIKU_ARM_FACTOR
        families = haiku_families(cohort_a, level, per_cell)
    freeze = {
        **snap, "kind": "run", "experiment_id": EXPERIMENT_ID, "frozen_utc": utc(), "config": cfg, "parts": parts,
        "model": model, "role": role, "role_reason": role_reason, "model_meta": meta,
        "admitted": None if cal is None else cal.get("admitted"), "decision": decision,
        "model_digest": meta.get("digest"), "provider": provider, "grid_point": int(point),
        "level": level, "budget_s": s, "calibration": cal, "calibration_booked_usd": cal_booked, "api_cap_usd": cap,
        "other_spend_usd": other_spend, "replan_accepted": None,
        "api_cost_per_episode_usd": max(cost_per_episode, 1e-9) if lab.is_api(provider) else 0.0,
        "families": families, "haiku_sizing": sizing, "calibration_code_revision": code_revision,
        "seed_prefix": SEED_PREFIX, "syntax_block": prompt_settings(cfg)[0], "syntax_decision": prompt_settings(cfg)[1],
        "decoding": {"num_ctx": NUM_CTX, "num_predict": NUM_PREDICT, "temperature": TEMPERATURE},
        "units_files": {c: units_path(level, c) for c in ("cohort_a", "cohort_b")},
        "design_summary": design, "design_sha256": common.sha256_bytes(common.canonical_json(design)),
    }
    rd.root.mkdir(parents=True, exist_ok=True)
    common.write_json_atomic(rd.freeze, freeze)
    print(json.dumps({"frozen": str(rd.root), "model": model, "parts": parts, "level": level, "s": s,
                      "families_per_cell": None if sizing is None else sizing["per_cell"], "api_cap_usd": cap,
                      "episodes": len(schedule_level(load_units(root), parts, level, families))}, indent=2))
    return 0


def write_result(rd: RunDir, freeze: dict, records: list[dict], total: int, ledger) -> dict:
    return lab.write_result(rd, freeze, records, total, ledger, EXPERIMENT_ID,
                            {"level": freeze["level"], "budget_s": freeze["budget_s"],
                             "grid_point": freeze["grid_point"],
                             "families_per_cell": (freeze.get("haiku_sizing") or {}).get("per_cell")},
                            "Decided by analysis/newstruct_hard.py (protocol section 7).")


def run_budget(freeze: dict):
    s = int(freeze["budget_s"])
    return (lambda u: u["l_safe"] + s), s


def level_module(freeze: dict) -> SimpleNamespace:
    """This module with `load_units` and `schedule` bound to the frozen level (and part H's family subset), for the
    shared `lab.cmd_run`."""
    mod = sys.modules[__name__]
    level, families = freeze["level"], freeze.get("families")
    return SimpleNamespace(
        snapshot=snapshot,
        load_units=lambda root=common.ROOT: level_units(load_units(root, {units_key(level, c) for c in COHORT_TAGS}),
                                                        level),
        schedule=lambda lu, parts: schedule_level({units_key(level, c): v for c, v in lu.items()}, parts, level,
                                                  families),
        part_of=part_of_h if HAIKU_PART in freeze["parts"] else part_of, Context=Context, Executor=mod.Executor, run_plan=mod.run_plan, write_result=write_result,
        run_budget=run_budget, EST_USD_PER_EPISODE=EST_USD_PER_EPISODE)


def cmd_run(args) -> int:
    freeze = read_json(RunDir(Path(args.root)).freeze)
    if freeze.get("experiment_id") != EXPERIMENT_ID:
        raise SystemExit(f"{args.root} is not a run directory of {EXPERIMENT_ID}")
    return lab.cmd_run(args, level_module(freeze))


def cmd_episodes(args) -> int:
    """Lab form: run the (unit, task, arm, seed) lines of --batch and append one record each to --out. The level and
    slack are those of the model's calibrated `grid_point` in the config (or --grid-point); every batch unit must
    belong to that level. Idempotent per key; circuit breaker (exit 2) as in `run`."""
    root = common.ROOT
    cfg = load_config(root)
    model = args.model
    point = args.grid_point
    if point is None:
        point = ((model_config(cfg, model) or {}).get("params") or {}).get("grid_point")
        if point is None:
            raise SystemExit(f"no grid_point for {model} in the config; pass --grid-point")
    level, s = POINTS[int(point)]
    units = level_units(load_units(root), level)
    index = {("main", u["unit"]): u for c, recs in units.items() if c != "calibration" for u in recs}
    ctx = Context(units)
    meta = {"digest": None}
    if not is_fake(model):
        meta = check_real_model_ready(cfg, model, snapshot(cfg, root), root, need_frozen=True)
    out = Path(args.out)
    ledger, cap = None, None
    if lab.is_api(provider_of(model, cfg)):
        cal_freeze = Path(args.calibration or "") / "freeze.json"
        if not args.calibration or not cal_freeze.exists():
            raise SystemExit("API lane: pass --calibration, this model's calibration directory (its ledger counts "
                             "against the cap, protocol 5.2)")
        cf = read_json(cal_freeze)
        if (cf.get("kind"), cf.get("experiment_id"), cf.get("model")) != ("calibration", EXPERIMENT_ID, model):
            raise SystemExit(f"{args.calibration} is not a {EXPERIMENT_ID} calibration directory of {model}")
        for line in Path(args.batch).read_text(encoding="utf-8").splitlines():
            job = json.loads(line) if line.strip() else None
            if job and (job.get("arm") not in ARMS_H or not str(job.get("unit", "")).split(":")[1:2] == ["cohort_a"]):
                raise SystemExit(f"the API lane runs part H only (cohort A x {list(ARMS_H)}): {job}")
        spend_dirs = list(dict.fromkeys(list(cf.get("spend_dirs") or []) + list(args.spend_dir or [])))
        cap = lab.lab_form_cap(cfg, model, args.calibration, spend_dirs)
        ledger = SpendLedger(out.with_name("spend.jsonl"), cap)
    elif args.spend_dir:
        raise SystemExit("--spend-dir applies to API models only")
    ex = Executor(ctx, cfg, model, prompt_settings(cfg)[0], None, ledger, getattr(args, "client", None),
                  expected_digest=meta.get("digest"))
    have = {r.get("key") for r in read_jsonl(out)}
    try:
        groups = lab.batch_groups(Path(args.batch), index, have)
    except KeyError as err:
        raise SystemExit(f"batch unit {err} is not a cohort-A or cohort-B unit of level {level}") from None
    return lab.run_batch(out, ex, groups, lambda u: u["l_safe"] + s, s, ledger, cap,
                         lab.est_usd_per_episode(cfg, model, EST_USD_PER_EPISODE), len(have))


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
    ap = argparse.ArgumentParser(prog="python -m scomp.runners.newstruct_hard", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    p = sub.add_parser("units")
    p.add_argument("--check", action="store_true")
    p = sub.add_parser("calibrate")
    p.add_argument("--root", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--spend-dir", action="append", default=[], help="API lane: another directory whose spend.jsonl "
                   "books against this model's cap (repeatable; recorded at the first start)")
    p = sub.add_parser("freeze")
    p.add_argument("--root", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--parts", required=True)
    p.add_argument("--calibration", default="")
    p.add_argument("--grid-point", type=int, default=None, help="fake models: grid point without a calibration; a "
                   "model that calibration did not admit: one of its evaluated points (with --role secondary "
                   "--decision)")
    p.add_argument("--spend-dir", action="append", default=[], help="API lane: every other directory whose "
                   "spend.jsonl books against this model's cap (repeatable; must include the calibration's)")
    p.add_argument("--families-per-cell", type=int, default=None, help="fake models, part H: family subset size "
                   "without a calibration cost")
    p.add_argument("--role", choices=lab.ROLES, default=None, help="default: the model's config role")
    p.add_argument("--decision", default=None, help="approved decision id of registry/decisions.yaml (refs this "
                   "experiment) under which a model that calibration did not admit runs as a secondary model")
    p = sub.add_parser("run")
    p.add_argument("--root", required=True)
    p.add_argument("--parts", default="", help="run only these frozen parts now (e.g. A); the rest later")
    p = sub.add_parser("episodes")
    p.add_argument("--batch", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--grid-point", type=int, default=None)
    p.add_argument("--calibration", default="", help="API lane: calibration directory whose ledger counts against "
                   "the cap")
    p.add_argument("--spend-dir", action="append", default=[], help="API lane: other ledgers of this model's cap "
                   "(the part-H run directory, earlier --out directories; the calibration's are added)")
    args = ap.parse_args(argv)
    return {"verify": cmd_verify, "units": cmd_units, "calibrate": cmd_calibrate, "freeze": cmd_freeze,
            "run": cmd_run, "episodes": cmd_episodes}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
