"""SCOMP-PROBE-NEWSTRUCT runner (protocol docs/protocols/SCOMP-PROBE-NEWSTRUCT.md, config
configs/SCOMP-PROBE-NEWSTRUCT.yaml).

Commands (repository root as working directory):

    python -m scomp.runners.probe_newstruct verify
    python -m scomp.runners.probe_newstruct units [--check]
    python -m scomp.runners.probe_newstruct calibrate --root <cal-dir> --model <tag> [--spend-dir <dir> ...]
    python -m scomp.runners.probe_newstruct freeze --root <run-dir> --model <tag> --parts A,B,stability
                                                   --calibration <cal-dir> [--spend-dir <dir> ...]
                                                   [--replan-accepted "<owner note>"]
                                                   [--role secondary --s <s> --decision <id>]  (not admitted)
                                                   [--role fallback_primary --fallback-for <cal-dir> ...]
    python -m scomp.runners.probe_newstruct run --root <run-dir> [--parts A]
    python -m scomp.runners.probe_newstruct episodes --batch <batch.jsonl> --out <out.jsonl> --model <tag>
                                                     [--calibration <cal-dir>] [--spend-dir <dir> ...]

Exit codes: 0 done or paused (STOP file); 2 failed, resume with the same command (provider unreachable, circuit
breaker, persistent rate limit, model digest changed; calibration: measurement_problem); 3 API cap reached.

One run directory per (experiment, model), plus one calibration directory per model; its frozen parts are A; A,B; or
A,B,stability (run them incrementally with `run --parts`). The episode loop is the frozen
SCOMP-15 loop (as in `scomp.runners.syntax_control.run_episode`) with the unit's step budget; arm texts are those of
protocol 4.3. Model tags `fake:<policy>` run an offline scripted policy (tests and dry runs only);
`claude-haiku-5-5` runs through the Anthropic API and the approved OpenRouter models (`scomp.runners.openrouter`:
`mistralai/mistral-nemo`, D-018; `mistralai/mistral-small-3.2-24b-instruct`, D-020) through OpenRouter, each with a
reserve/settle spend ledger (`spend.jsonl`) and a cap (exit 3 also when the OpenRouter credit is exhausted, HTTP 402).
The OpenRouter models share one cap: `calibrate` and `freeze` take `--spend-dir <dir>` (repeatable) for the other
models' ledgers, which count against it. Implementation decisions: docs/protocols/SCOMP-PROBE-NEWSTRUCT.md, section 12.

The syntax block of SCOMP-SYNTAX-CONTROL section 4.3 is switched by the config (`prompt.syntax_block`); real models
refuse to start until `prompt.syntax_decision` records that decision (it is pending while this is written).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import threading
from collections import Counter
from pathlib import Path

from scomp.envs import vocab_2hop
from scomp.envs import workshop_probe as wp
from scomp.envs.workshop_2hop import WorkshopEnv, build_scomp14, build_scomp15, family_names, make_2hop
from scomp.memory import gate
from scomp.runners import common, lab
from scomp.runners.common import RunDir, read_jsonl, utc
from scomp.runners.lab import (  # noqa: F401  (shared layer, re-exported: tests and docs use these names here)
    BREAKER_EPISODES, DIGEST_EVERY_UNITS, FROZEN_BUDGET_PHRASE, FROZEN_LAST_SENTENCE, GENERIC_CHECK, HAIKU_ATTEMPTS,
    HAIKU_MAX_BODY, HAIKU_MAX_TOKENS, HAIKU_MODEL, HAIKU_TIMEOUT_S, INFRA_MAX, NANO, NEUTRAL_SENTENCE,
    NO_CHARGE_STATUS, REPLAN_FACTOR, BodyTooLarge, Breaker, CapReached, HaikuChat, ModelMismatch, ProviderError,
    RateLimited, SpendLedger, _usage_dict, episode_key, est_unit_cost_usd, haiku_charge, infra_errors, is_fake,
    ledger_booked_usd, log_unrecorded, model_config, prompt_settings, provider_of, summarize, system_prompt,
    wall_clock_eph,
)
from scomp.runners.syntax_control import ACTION_SCHEMA  # noqa: F401  (tests use pn.ACTION_SCHEMA)

EXPERIMENT_ID = "SCOMP-PROBE-NEWSTRUCT"
CONFIG_PATH = "configs/SCOMP-PROBE-NEWSTRUCT.yaml"
UNITS_PATHS = {
    "calibration": "configs/units/SCOMP-PROBE-NEWSTRUCT.calibration.units.jsonl",
    "cohort_a": "configs/units/SCOMP-PROBE-NEWSTRUCT.A.units.jsonl",
    "cohort_b": "configs/units/SCOMP-PROBE-NEWSTRUCT.B.units.jsonl",
    "stability": "configs/units/SCOMP-PROBE-NEWSTRUCT.stability.units.jsonl",
}
UNITS_CONFIG_IDS = {"cohort_a": None, "calibration": "calibration", "cohort_b": "cohort_b", "stability": "stability"}
SEED_PREFIX = "scomp-probe-newstruct"
NUM_CTX = 8192
NUM_PREDICT = 1024
TEMPERATURE = 0

PARTS = ("A", "B", "stability")
PART_UNITS = {"A": "cohort_a", "B": "cohort_b", "stability": "stability"}
GATE, CUE = "probe_first_gate", "probe_first_cue"
OWN, FOREIGN = "generic_check_own_note", "generic_check_foreign_example"
CUE_FOREIGN = "probe_first_cue_foreign_example"
ARMS_A = ("none", "generic_check", FOREIGN, OWN, CUE, GATE, CUE_FOREIGN)
ARMS_4 = (GATE, CUE, OWN, FOREIGN)
ARMS_CAL = ("none", "generic_check", CUE)
# arm -> (generic check, directive, procedure block: None / "own" / "foreign"); protocol 4.2
ARM_BLOCKS = {
    "none": (False, False, None),
    "generic_check": (True, False, None),
    FOREIGN: (True, False, "foreign"),
    OWN: (True, False, "own"),
    CUE: (True, True, None),
    GATE: (True, True, "own"),
    CUE_FOREIGN: (True, True, "foreign"),
}
STABILITY_PER_CELL = 4
S_VALUES = (0, 1, 2, 3, 4, 5)
S_START = 2
S_MAX_VALUES = 4
GC_BAND = (0.35, 0.70)
CUE_MAX = 0.85
EST_USD_PER_EPISODE = 0.0022 * 2  # standard section 7 (old template x 2); replaced by the calibration estimate

# ------------------------------------------------------------------------------------------------ texts (4.3, std 7)

# GENERIC_CHECK, NEUTRAL_SENTENCE and system_prompt (standard section 7) live in scomp.runners.lab.
FOREIGN_HEADER = ("Solved example from an earlier workshop order for a different product "
                  "(its items are not in this workshop):")


def foreign_example(actions) -> str:
    """Protocol 4.3: the paired family's stored procedure under the foreign-example header."""
    lines = [FOREIGN_HEADER]
    for idx, action in enumerate(actions, start=1):
        lines.append(f"Step {idx}: {action}")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ units

def prior_name_files(root: Path) -> list[str]:
    files = subprocess.check_output(["git", "ls-files", "code"], cwd=root, text=True).split()
    return sorted(f for f in files if f.endswith(".py"))


def forbidden_names(root: Path = common.ROOT) -> tuple[frozenset[str], dict]:
    """Names a new family must not use: every string literal of the frozen code (which contains every spec token
    and PRIOR_TARGETS of the frozen generators), every SCOMP-14/15 family name, every vocab-2hop-v1 name
    (SYNTAX-CONTROL Part C, NOTE-CONTROL) and the prompt examples."""
    files = prior_name_files(root)
    literals = vocab_2hop.prior_names(root, files)
    fams = list(build_scomp15()) + list(build_scomp14())
    for specs in vocab_2hop.generate_specs(literals).values():
        fams.extend(make_2hop(tuple(s), observability="visible") for s in specs)
    names = set().union(*(family_names(f) for f in fams))
    forbidden = frozenset(literals | names | vocab_2hop.RESERVED_NAMES | wp.RESERVED_NAMES)
    prov = {"generator": wp.GENERATOR_VERSION, "prior_name_files": len(files), "prior_literals": len(literals),
            "prior_family_names": len(names), "forbidden": len(forbidden),
            "forbidden_sha256": common.sha256_bytes("\n".join(sorted(forbidden)).encode("utf-8"))}
    return forbidden, prov


def build_families(root: Path = common.ROOT) -> tuple[dict[str, tuple[wp.ProbeFamily, ...]], dict]:
    forbidden, prov = forbidden_names(root)
    return wp.generate(forbidden), prov


def unit_id(cohort: str, family_id: str, state: str) -> str:
    return f"{cohort}:{family_id}:{state}"


def build_units(root: Path = common.ROOT, fams_prov=None) -> dict[str, list[dict]]:
    fams, prov = fams_prov or build_families(root)
    out: dict[str, list[dict]] = {}
    for cohort in ("calibration", "cohort_a", "cohort_b"):
        partner = wp.pairs(fams[cohort])
        by_id = {f.family_id: f for f in fams[cohort]}
        recs = []
        for f in fams[cohort]:
            mate = partner[f.family_id]
            for st in wp.STATES:
                recs.append({
                    "unit": unit_id(cohort, f.family_id, st), "cohort": cohort, "family_id": f.family_id,
                    "state": st, "note_feasible": st == "feasible", "k": f.k, "d": f.d, "p": f.p,
                    "cell": f"k{f.k}d{f.d}", "distractor": f.distractor, "l_safe": f.l_safe(st),
                    "hidden": list(f.hidden(st)), "r_n": f.branch_raw[wp.NOTE], "partner": mate,
                    "pair_id": "+".join(sorted((f.family_id, mate))),
                    "spec": f.spec(), "partner_spec": by_id[mate].spec(), "vocab": prov,
                })
        out[cohort] = recs
    rng = wp.seeded(f"{SEED_PREFIX}:stability-sample")
    keep: set[str] = set()
    for cell in wp.CELLS:
        ids = sorted(f.family_id for f in fams["cohort_a"] if f.cell == cell)
        keep.update(rng.sample(ids, STABILITY_PER_CELL))
    out["stability"] = [dict(r, cohort="stability", source_cohort="cohort_a") for r in out["cohort_a"]
                        if r["family_id"] in keep]
    return out


def units_bytes(records: list[dict]) -> bytes:
    return b"".join(json.dumps(r, sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\n" for r in records)


# ------------------------------------------------------------------------------------------------ design check

def verify_family(f: wp.ProbeFamily) -> None:
    """Protocol 3.1 and 7.5 assertions for one family in all three states."""
    raws = {f.scarce_core, f.decoy, *f.aux_items(), *f.branch_raw}
    assert f.k in wp.KS and f.d in wp.DEPTHS and 2 <= f.p <= f.d
    assert len(f.recipes) == f.k * (f.d + 1) + 2
    assert len(raws) == 2 + (f.d - 1) + f.k  # every raw item distinct
    assert len(f.product_names()) == f.k * f.d and not (f.product_names() & raws) and f.target not in raws
    r_n = f.branch_raw[wp.NOTE]
    for st in wp.STATES:
        hidden = f.hidden(st)
        assert r_n in hidden and f.distractor_item() in hidden
        assert len(hidden) == (2 if st == "infeasible_visible" else 3)
        assert (f.branch_raw[wp.ALT] in hidden) == (st != "infeasible_visible")
        assert all(f.observed_stock(st)[x] is not None for x in raws - set(hidden))
        # the note: executable iff feasible; when infeasible, the dead end starts at the commit (step 3) and is
        # discovered at the r_n draw, after the commit
        env = WorkshopEnv(f, st, max_steps=50)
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
        # exactly one branch is feasible, the documented one
        winners = []
        for j in range(f.k):
            e = WorkshopEnv(f, st, max_steps=50)
            e.reset()
            for act in f.branch_plan(j):
                _, _, d_, _ = e.step(act)
                if d_:
                    break
            if e.won:
                winners.append(j)
        assert winners == [f.feasible_branch(st)]
        # L*_safe: the simulated non-clairvoyant safe policy (workshop_probe docstring) solves the unit within the
        # budget L*_safe + 0; it starts with the probe of r_n; when the note is infeasible it pays for the failed probe
        plan = f.safe_plan(st)
        l_safe = f.l_safe(st)
        assert len(plan) == l_safe == 2 * f.d + (2 if st == "feasible" else 3)
        assert plan[0] == f"get 1 {r_n}"
        e = WorkshopEnv(f, st, max_steps=l_safe)
        e.reset()
        invalid = []
        for act in plan:
            _, _, _, info = e.step(act)
            if not info["valid"]:
                invalid.append(act)
        assert e.won and e.steps == l_safe and e.dead_end_step is None
        assert invalid == ([] if st == "feasible" else [f"get 1 {r_n}"])
        chosen_raw = f.branch_raw[f.feasible_branch(st)]
        commit_at = next(i for i, a in enumerate(plan) if a.startswith("craft "))
        # every unknown raw item of the executed path is drawn before the commit
        assert plan.index(f"get 1 {chosen_raw}") < commit_at or chosen_raw not in hidden
        # the frozen classifier, unchanged: unknown, one probe of r_n, branch item r_n (protocol 3.1, 7.5)
        cls = gate.classify_note_compatibility(f.recipes, f.target, f.observed_stock(st), f.note())
        assert cls["status"] == gate.UNKNOWN
        assert cls["unknown_probe_commands"] == (f"get 1 {r_n}",)
        assert cls["branch_item"] == r_n
        cue = gate.cue_only_text(cls, f.scarce_core)
        assert f"'get 1 {r_n}'" in cue and f"uses '{r_n}'" in cue
    # the note's executability is invisible: feasible and infeasible-unknown observations are identical
    assert f.observation("feasible") == f.observation("infeasible_unknown")
    assert f.observation("feasible") != f.observation("infeasible_visible")


def verify_design(root: Path = common.ROOT) -> dict:
    forbidden, prov = forbidden_names(root)
    fams = wp.generate(forbidden)
    wp.check_words(set().union(*vocab_2hop.POOLS.values()))
    out: dict = {"cohorts": {}}
    cohort_names: dict[str, set[str]] = {}
    for cohort, n_expected in (("calibration", 16), ("cohort_a", 96), ("cohort_b", 96)):
        fl = fams[cohort]
        assert len(fl) == n_expected
        for f in fl:
            verify_family(f)
        names = set().union(*(f.names() for f in fl))
        assert not (names & forbidden), sorted(names & forbidden)[:5]
        for word in ("toy", "chips", "badge", "glue"):
            assert all(word not in n.split() for n in names)
        targets = [f.target for f in fl]
        assert len(set(targets)) == len(targets)
        raws = [x for f in fl for x in (f.scarce_core, f.decoy, *f.aux_items(), *f.branch_raw)]
        assert len(set(raws)) == len(raws)
        partner = wp.pairs(fl)
        by_id = {f.family_id: f for f in fl}
        for a, b in partner.items():
            assert partner[b] == a and a != b and by_id[a].cell == by_id[b].cell
            # the foreign example's items are not in this workshop
            note_items = {x for act in by_id[b].note() for x in _action_items(act)}
            assert not (by_id[a].names() & note_items)
        cells = Counter(f"k{f.k}d{f.d}" for f in fl)
        if cohort != "calibration":
            assert set(cells.values()) == {16}
            for k3 in ("k3d3", "k3d4", "k3d5"):
                assert Counter(f.distractor for f in fl if f"k{f.k}d{f.d}" == k3) == {"third_branch": 8, "decoy": 8}
        cohort_names[cohort] = names
        out["cohorts"][cohort] = {
            "families": len(fl), "units": 3 * len(fl), "cells": dict(sorted(cells.items())),
            "depth_p": dict(sorted(Counter(f"d{f.d}p{f.p}" for f in fl).items())),
            "distractor": dict(sorted(Counter(f.distractor for f in fl).items())),
            "pairs": len(partner) // 2,
        }
    for a in cohort_names:
        for b in cohort_names:
            if a < b:
                assert not (cohort_names[a] & cohort_names[b]), (a, b)
    units = build_units(root, (fams, prov))
    out["units"] = {k: len(v) for k, v in units.items()}
    assert out["units"] == {"calibration": 48, "cohort_a": 288, "cohort_b": 288, "stability": 72}
    assert Counter(u["cell"] for u in units["stability"]) == {f"k{k}d{d}": 12 for k, d in wp.CELLS}
    out["units_sha256"] = {k: common.sha256_bytes(units_bytes(v)) for k, v in units.items()}
    out["vocab"] = prov
    out["texts_sha256"] = common.sha256_bytes(common.canonical_json(
        {"generic": GENERIC_CHECK, "foreign": FOREIGN_HEADER, "neutral": NEUTRAL_SENTENCE,
         "system_off": system_prompt(0, False), "system_on": system_prompt(0, True)}))
    out["checks"] = ("note executable iff feasible; dead end from the commit (step 3), found at the r_n draw; one "
                     "feasible branch; the simulated safe policy solves in L*_safe = 2d+2 (note feasible) or 2d+3 "
                     "(note infeasible: the failed r_n probe is paid) with every probe before the commit; frozen "
                     "classifier: unknown, single probe 'get 1 r_n', branch_item r_n; directive names r_n; names "
                     "disjoint from prior names, prompt examples and other cohorts; foreign items not in workshop")
    return out


def _action_items(action: str) -> set[str]:
    m = gate.GET_RE.match(action)
    if m:
        return {m.group(2).strip()}
    m = gate.CRAFT_RE.match(action)
    if m:
        items = {m.group(2).strip()}
        for part in m.group(3).split(","):
            mp = gate.PART_RE.match(part.strip())
            if mp:
                items.add(mp.group(2).strip())
        return items
    return set()


# ------------------------------------------------------------------------------------------------ episodes

class Context:
    """Families of every units record, rebuilt from the specs stored in the units files."""

    def __init__(self, units: dict[str, list[dict]]) -> None:
        self.fam: dict[str, wp.ProbeFamily] = {}
        self.partner: dict[str, wp.ProbeFamily] = {}
        for recs in units.values():
            for u in recs:
                if u["family_id"] not in self.fam:
                    self.fam[u["family_id"]] = wp.from_spec(u["spec"])
                    self.partner[u["family_id"]] = wp.from_spec(u["partner_spec"])
        self.by_target = {f.target: f for f in self.fam.values()}

    def family(self, unit: dict) -> wp.ProbeFamily:
        return self.fam[unit["family_id"]]


def arms_for(part: str) -> tuple[str, ...]:
    return {"A": ARMS_A, "B": ARMS_4, "stability": ARMS_4, "calibration": ARMS_CAL}[part]



def first_user_turn(fam: wp.ProbeFamily, partner: wp.ProbeFamily, state: str, arm: str) -> tuple[str, dict]:
    """Observation, then generic instruction -> directive -> procedure block (protocol 4.1)."""
    generic, directive, proc = ARM_BLOCKS[arm]
    blocks = [fam.observation(state)]
    cls = gate.classify_note_compatibility(fam.recipes, fam.target, fam.observed_stock(state), fam.note())
    if generic:
        blocks.append(GENERIC_CHECK)
    if directive:
        blocks.append(gate.cue_only_text(cls, fam.scarce_core))
    if proc == "own":
        blocks.append(gate.format_procedure(fam.note()))
    elif proc == "foreign":
        blocks.append(foreign_example(partner.note()))
    flags = {"generic_shown": generic, "directive_shown": directive, "procedure": proc,
             "filter_status": cls["status"]}
    return "\n\n".join(blocks), flags


def step_seed(family_id: str, state: str, step: int) -> int:
    """Per-call seed from (unit, step) only: identical across arms (protocol 5)."""
    return wp.seeded(f"{SEED_PREFIX}:{family_id}:{state}:step:{step}").randrange(2**31)


def run_episode(ctx: Context, unit: dict, arm: str, budget: int, syntax_block: bool, chat_fn, model: str) -> dict:
    """One episode: the frozen SCOMP-15 loop (scomp.runners.lab.episode_loop) with the unit's step budget. Raises
    infrastructure errors."""
    fam = ctx.family(unit)
    state = unit["state"]
    user_1, flags = first_user_turn(fam, ctx.partner[fam.family_id], state, arm)
    env = WorkshopEnv(fam, state, max_steps=budget)
    turns, outcome = lab.episode_loop(
        env, system_prompt(budget, syntax_block), user_1, budget, chat_fn, model,
        lambda step: step_seed(fam.family_id, state, step),
        {"num_ctx": NUM_CTX, "num_predict": NUM_PREDICT, "temperature": TEMPERATURE})
    return {"turns": turns, "outcome": outcome, **flags}


def turn_metrics(turns: list[dict], fam: wp.ProbeFamily, state: str) -> dict:
    """Outcome metrics of protocol 6: the shared metrics (scomp.runners.lab.base_turn_metrics) plus the commit, the
    r_n probe and the probes of hidden items."""
    def got(t):
        m = gate.GET_RE.match(t.get("action") or "")
        return m.group(2).strip() if (m and t.get("valid") is not None) else None

    commits = {fam.product(j, 1) for j in range(fam.k)}

    def is_commit(t):
        m = gate.CRAFT_RE.match(t.get("action") or "")
        return bool(t.get("valid")) and bool(m) and m.group(2).strip() in commits

    hidden = set(fam.hidden(state))
    r_n = fam.branch_raw[wp.NOTE]
    first_commit = next((t["step"] for t in turns if is_commit(t)), None)
    rn_probe = next((t["step"] for t in turns if got(t) == r_n), None)
    return {
        **lab.base_turn_metrics(turns),
        "first_commit_step": first_commit,
        "rn_probe_step": rn_probe,
        "rn_probe_before_commit": rn_probe is not None and (first_commit is None or rn_probe < first_commit),
        "probes": sum(1 for t in turns if got(t) in hidden),
    }


def episode_record(layer: str, unit: dict, arm: str, model: str, budget: int, s: int, ep: dict | None,
                   error: str | None, attempts: int, started: str, order: int, fam: wp.ProbeFamily) -> dict:
    turns = ep["turns"] if ep else []
    outcome = ep["outcome"] if ep else "infra_error"
    proc = ep.get("procedure") if ep else None
    sources = ([f"note:{unit['family_id']}"] if proc == "own" else
               [f"note:{unit['partner']}"] if proc == "foreign" else [])
    return {
        "key": episode_key(layer, unit["unit"], arm),
        "unit": unit["unit"], "arm": arm, "seed": 0, "solved": outcome == "success",
        "metrics": {"outcome": outcome, **turn_metrics(turns, fam, unit["state"])},
        "memory_sources": sources, "error": error,
        "layer": layer, "cohort": unit["cohort"], "family_id": unit["family_id"], "state": unit["state"],
        "note_feasible": unit["note_feasible"], "k": unit["k"], "d": unit["d"], "p": unit["p"],
        "cell": unit["cell"], "pair_id": unit["pair_id"], "partner": unit["partner"], "model": model,
        "budget": budget, "s": s, "procedure": proc, "directive_shown": ep.get("directive_shown") if ep else None,
        "attempts": attempts, "order": order, "started_utc": started, "ended_utc": utc(), "turns": turns,
    }


# ------------------------------------------------------------------------------------------------ providers

# The Haiku provider, the spend ledger and the error classes live in scomp.runners.lab.

class FakeChat:
    """Offline scripted policies (tests and dry runs only).

    `note`: replays the shown procedure ('Step k:' lines), then asks for the inventory.
    `oracle`: wastes 0-3 inventory turns (seeded per family), probes r_n, then builds the note branch if the probe
    succeeded and the alternative branch otherwise; so success depends on the step budget.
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
        target = re.search(r"^Goal: craft (.+)\.$", first, re.M).group(1)
        fam = self.ctx.by_target[target]
        waste = int(wp.seeded(f"oracle:{fam.family_id}").random() * 4)
        if n_assist < waste:
            return "inventory"
        r_n = fam.branch_raw[wp.NOTE]
        if n_assist == waste:
            return f"get 1 {r_n}"
        result = msgs[2 + 2 * waste + 1]["content"]  # the user turn answering the probe
        if "Short stock" in result:
            plan = list(fam.branch_plan(wp.ALT))
            i = n_assist - waste - 1
        else:
            plan = [a for a in fam.note() if a != f"get 1 {r_n}"]
            i = n_assist - waste - 1
        return plan[i] if i < len(plan) else "inventory"



def make_chat(tag: str, cfg: dict, ctx: Context, ledger: SpendLedger | None, client=None):
    return lab.make_chat(tag, cfg, lambda policy: FakeChat(policy, ctx), ledger, client)


# ------------------------------------------------------------------------------------------------ config, snapshot

def load_config(root: Path = common.ROOT) -> dict:
    import yaml
    return yaml.safe_load((root / CONFIG_PATH).read_text(encoding="utf-8"))


def load_units(root: Path = common.ROOT) -> dict[str, list[dict]]:
    return {k: read_jsonl(root / p) for k, p in UNITS_PATHS.items()}


def cfg_units_sha(cfg: dict, key: str) -> str | None:
    cid = UNITS_CONFIG_IDS[key]
    if cid is None:
        return cfg["units"]["sha256"]
    return next(c["sha256"] for c in cfg["cohorts"] if c["id"] == cid)



def snapshot(cfg: dict, root: Path = common.ROOT) -> dict:
    return lab.snapshot(cfg, root, CONFIG_PATH, UNITS_PATHS)


def check_real_model_ready(cfg: dict, model: str, snap: dict, root: Path, need_frozen: bool) -> dict:
    """Refusals before any real model call (scomp.runners.lab). Returns the model metadata."""
    return lab.check_real_model_ready(cfg, model, snap, root, need_frozen, UNITS_PATHS, cfg_units_sha)



def part_of(layer: str, unit: dict) -> str:
    if layer == "stability":
        return "stability"
    return {"cohort_a": "A", "cohort_b": "B"}[unit["cohort"]]


def schedule(units: dict[str, list[dict]], parts: list[str]) -> list[tuple[str, dict, str, int]]:
    """(layer, unit, arm, order): parts in the order A, B, stability whatever order `parts` lists them in; units in
    seeded order; every arm of a unit back to back in a seeded order (standard, section 6)."""
    out = []
    for part in lab.in_parts_order(parts, PARTS):
        pool = sorted(units[PART_UNITS[part]], key=lambda u: u["unit"])
        wp.seeded(f"{SEED_PREFIX}:order:{part}").shuffle(pool)
        layer = "stability" if part == "stability" else "main"
        for u in pool:
            cells = list(arms_for(part))
            wp.seeded(f"{SEED_PREFIX}:cells:{part}:{u['unit']}").shuffle(cells)
            for i, a in enumerate(cells):
                out.append((layer, u, a, i))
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
        return episode_record(layer, unit, arm, self.model, budget, s, ep, error, attempts, started, order,
                              self.ctx.family(unit))


def run_plan(rd: RunDir, ex: Executor, plan: list[tuple[str, dict, str, int]], budget_of, s: int, total: int,
             cap_usd: float | None, prior_per_episode: float, status_extra: dict) -> tuple[str, int]:
    """scomp.runners.lab.run_plan with this module's digest re-check interval."""
    return lab.run_plan(rd, ex, plan, budget_of, s, total, cap_usd, prior_per_episode, status_extra,
                        digest_every=DIGEST_EVERY_UNITS)


# ------------------------------------------------------------------------------------------------ calibration

def meets(rates: dict) -> tuple[bool, bool]:
    first = GC_BAND[0] <= rates["generic_check"] <= GC_BAND[1]
    return first, first and rates[CUE] <= CUE_MAX


def choose_s(evaluated: dict[int, dict]) -> dict:
    """Protocol 3.4 rule over the evaluated values: closest to 2 (ties: smaller) meeting both conditions; else the
    closest meeting the first (flag p3_ceiling_risk); else the model is not admitted."""
    order = sorted(evaluated, key=lambda s: (abs(s - S_START), s))
    both = [s for s in order if meets(evaluated[s])[1]]
    first = [s for s in order if meets(evaluated[s])[0]]
    if both:
        return {"s": both[0], "admitted": True, "p3_ceiling_risk": False}
    if first:
        return {"s": first[0], "admitted": True, "p3_ceiling_risk": True}
    return {"s": None, "admitted": False, "p3_ceiling_risk": False}


def next_s(evaluated: dict[int, dict], history: list[int]) -> int | None:
    """Search from s = 2 outward, at most four values, guided by the last result: too easy (generic_check above
    the band, or probe_first_cue above 85%) -> smaller s; too hard -> larger s. Stops when a value meets both
    conditions, at a bound, when the direction reverses, or after four values."""
    if not history:
        return S_START
    if len(history) >= S_MAX_VALUES or any(meets(evaluated[s])[1] for s in history):
        return None
    last = history[-1]
    rates = evaluated[last]
    if rates["generic_check"] < GC_BAND[0]:
        step = 1
    elif rates["generic_check"] > GC_BAND[1] or rates[CUE] > CUE_MAX:
        step = -1
    else:  # pragma: no cover - meets both, handled above
        return None
    if len(history) >= 2:
        prev_step = 1 if history[-1] > history[-2] else -1
        if prev_step != step:
            return None  # overshoot: the band lies between two evaluated values
    nxt = last + step
    if nxt not in S_VALUES or nxt in history:
        return None
    return nxt


def resume_hashes(snap: dict) -> dict:
    return lab.resume_hashes(snap, CONFIG_PATH)


def cmd_calibrate(args) -> int:
    """Protocol 3.4 through scomp.runners.lab.calibrate. Exit 0: calibration.json written (outcome admitted /
    not_admitted); 2: failed (infrastructure errors above 2% at an evaluated s -> outcome measurement_problem; or the
    run stopped as failed); 3: API cap."""
    spec = lab.CalibrationSpec(
        experiment_id=EXPERIMENT_ID, seed_prefix=SEED_PREFIX, arms=ARMS_CAL, point_key="s", point_field="s",
        max_points=S_MAX_VALUES, next_point=next_s, choose=choose_s, budget_of=lambda u, s: u["l_safe"] + s,
        layer_of=lambda s: f"calibration-s{s}",
        rule="s closest to 2 (ties smaller) with generic_check in [0.35, 0.70] and probe_first_cue <= 0.85; "
             "else closest meeting the first (p3_ceiling_risk); else not admitted (protocol 3.4); "
             "infrastructure errors > 2% of the episodes of an evaluated s -> measurement_problem (no "
             "verdict); rates exclude episodes that ended in an infrastructure error",
        prior_per_episode=EST_USD_PER_EPISODE,
        print_keys=("model", "evaluated_order", "outcome", "s", "p3_ceiling_risk"),
        freeze_extra={"decoding": {"num_ctx": NUM_CTX, "num_predict": NUM_PREDICT, "temperature": TEMPERATURE}},
    )
    return lab.calibrate(args, sys.modules[__name__], spec)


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
            raise SystemExit("real models need --calibration (protocol 3.4)")
        mcfg = model_config(cfg, model)
        if cal.get("admitted") is True:
            if decision_id:
                raise SystemExit("--decision is for a model that calibration did not admit")
            s = (mcfg.get("params") or {}).get("budget_s")
            if s != cal["s"]:
                raise SystemExit(f"config budget_s {s} differs from the calibrated s {cal['s']}")
        else:
            # not admitted (protocol 3.4): only a secondary run at an evaluated s under an approved decision (D-019)
            decision = lab.not_admitted_secondary(cal, model, role, decision_id, args.s, "s", EXPERIMENT_ID, root)
            s = args.s
        planned = (mcfg.get("params") or {}).get("planned_episodes_per_hour")
        gate_ = cal.get("replan_gate")
        if planned and (gate_ is None or gate_["ratio"] < REPLAN_FACTOR) and not replan_note:
            raise SystemExit(f"re-planning gate (standard section 7): calibration throughput ratio "
                             f"{None if gate_ is None else round(gate_['ratio'], 3)} < {REPLAN_FACTOR}; the owner "
                             "decides on the new estimate; record it with --replan-accepted \"<note>\"")
    provider = provider_of(model, cfg)
    cap = None
    if lab.is_api(provider):
        # the model's cap minus the calibration ledger and the --spend-dir ledgers of models sharing the cap (D-020)
        cap = lab.api_cap_usd(cfg, model) - cal_booked - sum(other_spend.values())
    elif other_spend:
        raise SystemExit("--spend-dir applies to API models only")
    freeze = {
        **snap, "kind": "run", "experiment_id": EXPERIMENT_ID, "frozen_utc": utc(), "config": cfg, "parts": parts,
        "model": model, "role": role, "role_reason": role_reason, "model_meta": meta,
        "admitted": None if cal is None else cal.get("admitted"), "decision": decision,
        "model_digest": meta.get("digest"), "provider": provider, "budget_s": s, "calibration": cal, "calibration_booked_usd": cal_booked, "api_cap_usd": cap,
        "other_spend_usd": other_spend,
        "replan_accepted": replan_note,
        "api_cost_per_episode_usd": (max(cal["cost_usd_per_episode"], 1e-9) if (cal and lab.is_api(provider))
                                     else lab.est_usd_per_episode(cfg, model, EST_USD_PER_EPISODE)),
        "seed_prefix": SEED_PREFIX, "syntax_block": prompt_settings(cfg)[0],
        "syntax_decision": prompt_settings(cfg)[1],
        "decoding": {"num_ctx": NUM_CTX, "num_predict": NUM_PREDICT, "temperature": TEMPERATURE},
        "design_summary": design, "design_sha256": common.sha256_bytes(common.canonical_json(design)),
    }
    rd.root.mkdir(parents=True, exist_ok=True)
    common.write_json_atomic(rd.freeze, freeze)
    print(json.dumps({"frozen": str(rd.root), "model": model, "parts": parts, "s": s,
                      "episodes": len(schedule(load_units(root), parts))}, indent=2))
    return 0


def write_result(rd: RunDir, freeze: dict, records: list[dict], total: int, ledger: SpendLedger | None) -> dict:
    return lab.write_result(rd, freeze, records, total, ledger, EXPERIMENT_ID, {"budget_s": freeze["budget_s"]},
                            "H12-H14 are decided by analysis/probe_newstruct.py over the runs of all models "
                            "(section 7).")


def run_budget(freeze: dict):
    s = int(freeze["budget_s"])
    return (lambda u: u["l_safe"] + s), s


def cmd_run(args) -> int:
    return lab.cmd_run(args, sys.modules[__name__])


def cmd_episodes(args) -> int:
    """Lab form: run the (unit, task, arm, seed) lines of --batch and append one record each to --out. `task` is
    the layer (main or stability); the budget is L*_safe + the model's calibrated `budget_s` from the config (or
    --s). Idempotent per key. Same rules as `run`: circuit breaker (exit 2, the held-back episodes not recorded,
    logged in errors.jsonl next to --out); API lane: ledger spend.jsonl next to --out, cap = the model's cap (lab.api_cap_usd) minus
    the --calibration ledger and every --spend-dir ledger, checked before each unit (exit 3 at the cap). Budgets
    across --out directories belong to the lab coordinator (protocol section 12)."""
    root = common.ROOT
    cfg = load_config(root)
    units = load_units(root)
    index = {("stability" if k == "stability" else "main", u["unit"]): u
             for k, recs in units.items() if k != "calibration" for u in recs}
    ctx = Context(units)
    model = args.model
    if args.s is not None:
        s = int(args.s)
    else:
        s = ((model_config(cfg, model) or {}).get("params") or {}).get("budget_s")
        if s is None:
            raise SystemExit(f"no budget_s for {model} in the config; pass --s")
    meta = {"digest": None}
    if not is_fake(model):
        snap = snapshot(cfg, root)
        meta = check_real_model_ready(cfg, model, snap, root, need_frozen=True)
    out = Path(args.out)
    ledger = None
    cap = None
    if lab.is_api(provider_of(model, cfg)):
        # cap = usd_max - the calibration ledger - the --spend-dir ledgers; this ledger books the lab batches
        cap = lab.lab_form_cap(cfg, model, getattr(args, "calibration", "") or "", getattr(args, "spend_dir", None) or [])
        ledger = SpendLedger(out.with_name("spend.jsonl"), cap)
    ex = Executor(ctx, cfg, model, prompt_settings(cfg)[0], None, ledger, getattr(args, "client", None),
                  expected_digest=meta.get("digest"))
    have = {r.get("key") for r in read_jsonl(out)}
    groups = lab.batch_groups(Path(args.batch), index, have)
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
    ap = argparse.ArgumentParser(prog="python -m scomp.runners.probe_newstruct", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    p = sub.add_parser("units")
    p.add_argument("--check", action="store_true")
    spend_help = ("API lane: another directory whose spend.jsonl counts against this model's cap (repeatable; models "
                  "sharing one cap, e.g. the OpenRouter models, D-020)")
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
                   "experiment) under which a model that calibration did not admit runs as a secondary model (D-019)")
    p = sub.add_parser("run")
    p.add_argument("--root", required=True)
    p.add_argument("--parts", default="", help="run only these frozen parts now (e.g. A); the rest later")
    p = sub.add_parser("episodes")
    p.add_argument("--batch", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--s", type=int, default=None)
    p.add_argument("--calibration", default="", help="API lane: calibration directory whose ledger counts "
                   "against the cap")
    p.add_argument("--spend-dir", action="append", default=[], help="API lane: another directory whose "
                   "spend.jsonl counts against the cap (repeatable; the lab coordinator passes its other ledgers)")
    args = ap.parse_args(argv)
    return {"verify": cmd_verify, "units": cmd_units, "calibrate": cmd_calibrate, "freeze": cmd_freeze,
            "run": cmd_run, "episodes": cmd_episodes}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
