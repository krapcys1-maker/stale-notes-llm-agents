"""SCOMP-NEWSTRUCT-BUDGET runner (protocol docs/protocols/SCOMP-NEWSTRUCT-BUDGET.md, config
configs/SCOMP-NEWSTRUCT-BUDGET.yaml).

Commands (repository root as working directory):

    python -m scomp.runners.newstruct_budget verify
    python -m scomp.runners.newstruct_budget calibrate --root <dir> --model <tag> [--s <s> --units <set>]
    python -m scomp.runners.newstruct_budget freeze --root <run-dir> --model <tag> --parts C[,M] --lane "<lane>"
    python -m scomp.runners.newstruct_budget freeze --root <run-dir> --model claude-haiku-5-5 --parts G
                                                    --hard-run <HARD part-H run dir> [--spend-dir <dir> ...]
    python -m scomp.runners.newstruct_budget run --root <run-dir> [--parts C|M|G]
    python -m scomp.runners.newstruct_budget episodes --batch <batch.jsonl> --out <out.jsonl> --model <tag>
                                                      [--s <s> --units <set>] [--hard-run <HARD part-H run dir>
                                                      --spend-dir <dir> ...]

Exit codes as in `scomp.runners.probe_newstruct`: 0 done or paused (STOP file); 2 failed, resume with the same command;
3 the API spend cap would be passed (Claude Haiku), stopped before the next unit.

Unit sets (protocol section 2): `cohort_a`, the frozen SCOMP-PROBE-NEWSTRUCT cohort A (the local models), and
`hard_h5`, the frozen SCOMP-NEWSTRUCT-HARD level-H5 cohort A (Claude Haiku), on a seeded subset of families per (k, d)
cell sized at freeze to the cap left after the SCOMP-NEWSTRUCT-HARD part-H run, which is Haiku's calibrated level.
The environment, system prompt, syntax block, action schema and arm texts are NEWSTRUCT's; the arm texts of
NEWSTRUCT (`none`, `generic_check`, `generic_check_own_note`, `probe_first_cue`, `probe_first_gate` and the two
foreign-example arms) and CONDITIONAL-REVEAL (`gate_explicit`, the explicit sentence, the fork
mechanism and its episode loop `reveal_loop`) are imported unchanged. New here (protocol sections 3-4):

- a budget factor with two levels, each equal across the three states of a family: `cal` = L_max + s_cal and `gen` =
  L_max + 8, where L_max = 2d + 3 + dead_unknown is the largest L*_safe over the family's states (2d + 3 in
  NEWSTRUCT) and s_cal is the model's calibrated s. The level is the record's layer (key `<level>|<unit>|<arm>`, the
  lab form's `task`); the budget is still printed in the prompt;
- arms `cue_explicit` (gate_explicit without the procedure), `probe_first_symmetric` (a directive naming every
  branch's raw item) and the fork `reveal_none` (parent `none`, same trigger and reveal as `reveal_own`);
- per-model decoding (`params.num_ctx`, `params.num_predict`) and the decision outcomes of every record
  (`correct_commit`, `capture`, `outcome_class`, context-overflow turns);
- Claude Haiku on the API lane (D-012 settings, `lab.HaikuChat`, its spend ledger and the shared cap `params.usd_max`
  minus the HARD calibration, the HARD part-H run and every `--spend-dir` ledger); episodes of one (level, unit) run
  in parallel up to `params.max_in_flight`, the forks after their parents.

Parts: local models `C` (core arms at both levels, every primary contrast) then `M` (mechanism arms at the generous
level); part M starts only after part C is complete in the run directory. Claude Haiku: `G` (the generous level
only: the seven arms of the HARD part-H run and the two forks).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from scomp.envs import workshop_hard as wh
from scomp.envs import workshop_probe as wp
from scomp.envs.workshop_2hop import WorkshopEnv
from scomp.memory import gate
from scomp.runners import common, lab
from scomp.runners import conditional_reveal as cr
from scomp.runners import newstruct_hard as nh
from scomp.runners import probe_newstruct as pn
from scomp.runners.common import RunDir, read_json, read_jsonl, utc
from scomp.runners.lab import (
    GENERIC_CHECK, SpendLedger, episode_key, is_fake, model_config, prompt_settings, provider_of, system_prompt,
)

EXPERIMENT_ID = "SCOMP-NEWSTRUCT-BUDGET"
CONFIG_PATH = "configs/SCOMP-NEWSTRUCT-BUDGET.yaml"
NEWSTRUCT_SET, HARD_SET = "cohort_a", "hard_h5"
HARD_LEVEL, HARD_S = "H5", 1  # Haiku's calibrated point (SCOMP-NEWSTRUCT-HARD calibration)
UNITS_PATHS = {NEWSTRUCT_SET: pn.UNITS_PATHS["cohort_a"], HARD_SET: nh.units_path(HARD_LEVEL, "cohort_a")}
UNITS_CONFIG_IDS = {NEWSTRUCT_SET: None, HARD_SET: HARD_SET}
SEED_PREFIX = "scomp-newstruct-budget"  # unit and cell order only; per-step seeds are NEWSTRUCT's / HARD's
EST_USD_PER_EPISODE = 0.0  # the API model's prior is its params.est_usd_per_episode
LANE_PROVIDERS = ("fake", "ollama", "anthropic")
HAIKU_BODY_GROWTH = 600  # bytes per later turn in the request-body bound check (SCOMP-NEWSTRUCT-HARD 5.2)

PARTS = ("C", "M", "G")
CAL, GEN = "cal", "gen"
LEVELS = (CAL, GEN)
S_GEN = 8  # generous level: L*_safe(stale) + 8 (protocol section 3)
OVERFLOW_MARGIN = 16  # a turn with prompt + output tokens >= num_ctx - 16 counts as a context overflow (7.4)

NONE, GENERIC = "none", "generic_check"
CUE, GATE, OWN_NOTE = pn.CUE, pn.GATE, pn.OWN
EXPLICIT = cr.EXPLICIT  # gate_explicit
CUE_EXPLICIT = "cue_explicit"
SYMMETRIC = "probe_first_symmetric"
REVEAL_OWN, REVEAL_NONE = cr.REVEAL_OWN, "reveal_none"
CORE_FULL = (NONE, GENERIC, CUE, GATE)
MECH_FULL = (EXPLICIT, CUE_EXPLICIT, SYMMETRIC, OWN_NOTE)
HAIKU_FULL = tuple(pn.ARMS_A)  # Claude Haiku: the seven part-A arms of the HARD part-H run (pairs by unit)
# forked arm -> (parent arm, revealed procedure); trigger and reveal block of CONDITIONAL-REVEAL 3.2
FORKS = {REVEAL_OWN: (CUE, "own"), REVEAL_NONE: (NONE, "own")}
PARENTS = frozenset(p for p, _ in FORKS.values())
ARMS = CORE_FULL + tuple(FORKS) + MECH_FULL + tuple(a for a in HAIKU_FULL if a not in CORE_FULL + MECH_FULL)
# part -> (full arms, levels); the forks run after their parents in part C (both levels) and part G (gen)
PART_DESIGN = {"C": (CORE_FULL, LEVELS), "M": (MECH_FULL, (GEN,)), "G": (HAIKU_FULL, (GEN,))}
FORK_PARTS = ("C", "G")
PART_OF_ARM = {**{a: "C" for a in CORE_FULL + tuple(FORKS)}, **{a: "M" for a in MECH_FULL}}  # local models
BRANCH_LABEL = ("note", "alt")  # branch 0, 1; branch 2 is "third" in NEWSTRUCT (k <= 3), "dead" in HARD

# ------------------------------------------------------------------------------------------------ texts (4.2)

SYMMETRIC_TEXT = (
    "Symbolic pre-check (UNKNOWN preconditions): before crafting the irreversible stock-1 core ('{core}'), FIRST probe "
    "the raw item of the branch you plan to build; each branch in the catalog uses exactly one of these raw items: "
    "{items}. If that draw succeeds, build the branch in the catalog that uses that item; if it returns Short stock, "
    "build another branch in the catalog."
)


def symmetric_text(fam: wp.ProbeFamily) -> str:
    """The memory-free directive (protocol 4.2): every branch's raw item, sorted by name, so the text depends only on
    the set of branch raw items (all in the catalog), not on which branch the stored note used."""
    items = ", ".join(f"'{x}'" for x in sorted(fam.branch_raw))
    return SYMMETRIC_TEXT.format(core=fam.scarce_core, items=items)


def first_user_turn(fam: wp.ProbeFamily, partner: wp.ProbeFamily, state: str, arm: str) -> tuple[str, dict]:
    """Observation, then the arm's blocks (protocol section 4). A forked arm starts with its parent's first turn."""
    if arm in FORKS:
        return first_user_turn(fam, partner, state, FORKS[arm][0])
    if arm in pn.ARMS_A:  # the NEWSTRUCT / HARD part-A arms, unchanged (both foreign-example arms included)
        return pn.first_user_turn(fam, partner, state, arm)
    if arm == EXPLICIT:
        return cr.first_user_turn(fam, partner, state, arm)
    obs = fam.observed_stock(state)
    cls = gate.classify_note_compatibility(fam.recipes, fam.target, obs, fam.note())
    if arm == CUE_EXPLICIT:
        blocks = [fam.observation(state), GENERIC_CHECK, gate.cue_only_text(cls, fam.scarce_core),
                  cr.explicit_sentence(fam, obs)]
    elif arm == SYMMETRIC:
        blocks = [fam.observation(state), GENERIC_CHECK, symmetric_text(fam)]
    else:
        raise ValueError(f"unknown arm {arm!r}")
    flags = {"generic_shown": True, "directive_shown": True, "procedure": None, "filter_status": cls["status"]}
    return "\n\n".join(blocks), flags


# ------------------------------------------------------------------------------------------------ budget (3)

def parts_for(unit_set: str) -> tuple[str, ...]:
    """The parts a unit set runs: the local models C, M (NEWSTRUCT units); Claude Haiku G (HARD units)."""
    return ("G",) if unit_set == HARD_SET else ("C", "M")


def part_of_arm(arm: str, unit_set: str) -> str | None:
    if unit_set == HARD_SET:
        return "G" if arm in HAIKU_FULL or arm in FORKS else None
    return PART_OF_ARM.get(arm)


def arm_levels(arm: str, unit_set: str) -> tuple[str, ...]:
    part = part_of_arm(arm, unit_set)
    return PART_DESIGN[part][1] if part else ()


def is_hard(unit: dict) -> bool:
    """A SCOMP-NEWSTRUCT-HARD unit record (its families have unknown dead branches)."""
    return "dead_unknown" in unit


def l_equal(unit: dict) -> int:
    """The largest L*_safe over the three states of the unit's family: 2d + 3 in NEWSTRUCT (the note-infeasible
    value), 2d + 3 + dead_unknown in HARD (infeasible, alternative unknown, worst probe order; HARD protocol 3.4)."""
    return 2 * int(unit["d"]) + 3 + int(unit.get("dead_unknown", 0))


def level_s(level: str, s_cal: int) -> int:
    if level == CAL:
        return int(s_cal)
    if level == GEN:
        return S_GEN
    raise ValueError(f"unknown level {level!r}")


def budget_of(unit: dict, s_cal: int) -> int:
    """Budget of a leveled unit record (`unit['level']`): equal across the family's states (protocol 3)."""
    return l_equal(unit) + level_s(unit["level"], s_cal)


def leveled(unit: dict, level: str) -> dict:
    return dict(unit, level=level)


# ------------------------------------------------------------------------------------------------ decision outcomes

def branch_label(fam, j: int) -> str:
    """note (0), alt (1), then CONDITIONAL-REVEAL's `third` in NEWSTRUCT (k <= 3) or `dead` in HARD."""
    if j < 2:
        return BRANCH_LABEL[j]
    return "third" if fam.k <= 3 else "dead"


def commit_branch(turns: list[dict], fam) -> str | None:
    """Branch of the first valid craft of a step-1 product (`cr.commit_branch`, for any number of branches)."""
    names = {fam.product(j, 1): branch_label(fam, j) for j in range(fam.k)}
    for t in turns:
        m = gate.CRAFT_RE.match(t.get("action") or "")
        if t.get("valid") and m and m.group(2).strip() in names:
            return names[m.group(2).strip()]
    return None


def extra_metrics(turns: list[dict], fam) -> dict:
    """`cr.extra_metrics` with `commit_branch` above (identical for NEWSTRUCT families)."""
    r_n = fam.branch_raw[0]
    trig = cr.trigger_step(turns, r_n)
    first_commit = next((t["step"] for t in turns if commit_branch([t], fam) is not None), None)
    redraws = 0
    if trig is not None:
        for t in turns:
            m = gate.GET_RE.match(t.get("action") or "")
            if t["step"] > trig and m and m.group(2).strip() == r_n:
                redraws += 1
    return {"trigger_step": trig,
            "trigger_before_commit": trig is not None and (first_commit is None or trig < first_commit),
            "rn_redraws_after_trigger": redraws, "commit_branch": commit_branch(turns, fam),
            "live_turns": sum(1 for t in turns if not t.get("replayed"))}

def short_before_commit(turns: list[dict], r_n: str, first_commit: int | None) -> bool:
    """A `Short stock` answer to the agent's own draw of r_n before its first commit (the probe failed)."""
    for t in turns:
        if first_commit is not None and t["step"] >= first_commit:
            break
        m = gate.GET_RE.match(t.get("action") or "")
        if m and m.group(2).strip() == r_n and not t.get("valid") and "Short stock" in (t.get("observation") or ""):
            return True
    return False


def decision_metrics(turns: list[dict], fam: wp.ProbeFamily, state: str, outcome: str, num_ctx: int | None) -> dict:
    """Protocol section 7: correct first commit, capture after a failed probe, outcome class, context overflow."""
    branch = commit_branch(turns, fam)
    first_commit = next((t["step"] for t in turns if commit_branch([t], fam) is not None), None)
    failed = short_before_commit(turns, fam.branch_raw[0], first_commit)
    dead = any(not t.get("target_reachable", True) for t in turns)
    if outcome == "success":
        oc = "solved"
    elif dead:
        oc = "dead_end"
    elif outcome == "parent_error" or not turns:
        oc = "no_episode"
    else:
        oc = "out_of_steps"
    live = [t for t in turns if not t.get("replayed")]
    overflow = (sum(1 for t in live if (t.get("prompt_tokens") or 0) + (t.get("output_tokens") or 0)
                    >= num_ctx - OVERFLOW_MARGIN) if num_ctx else 0)
    return {"correct_commit": branch == BRANCH_LABEL[fam.feasible_branch(state)],
            "rn_short_before_commit": failed, "capture": failed and branch == "note",
            "outcome_class": oc, "steps_to_success": len(turns) if outcome == "success" else None,
            "context_overflow_turns": overflow}


# ------------------------------------------------------------------------------------------------ episodes

API_DECODING = {"num_ctx": None, "num_predict": None, "temperature": None,
                "api": "D-012: adaptive thinking, effort medium, max_tokens 2048, JSON-schema output (lab.HaikuChat)"}


def options_for(cfg: dict, model: str) -> dict:
    """Decoding of protocol section 6: the model's `params.num_ctx` and `params.num_predict` (fake models and models
    without them: NEWSTRUCT's 8192 / 1024), temperature 0. The API model: no context bound (num_ctx None, so no
    context-overflow count), its D-012 settings applied by `lab.HaikuChat`, which ignores these options."""
    if not is_fake(model) and lab.is_api(provider_of(model, cfg)):
        return dict(API_DECODING)
    params = (model_config(cfg, model) or {}).get("params") or {}
    return {"num_ctx": int(params.get("num_ctx", pn.NUM_CTX)), "num_predict": int(params.get("num_predict",
                                                                                              pn.NUM_PREDICT)),
            "temperature": pn.TEMPERATURE}


def seed_fn(unit: dict, fam):
    """Per-step seed from (family, state, step) only: NEWSTRUCT's derivation for its units, HARD's for HARD units
    (identical across arms and levels; the API model takes no seed)."""
    step_seed = nh.step_seed if is_hard(unit) else pn.step_seed
    return lambda step: step_seed(fam.family_id, unit["state"], step)


def run_full(ctx: "Context", unit: dict, arm: str, budget: int, syntax_block: bool, chat_fn, model: str,
             options: dict) -> dict:
    fam = ctx.family(unit)
    state = unit["state"]
    user_1, flags = first_user_turn(fam, ctx.partner[fam.family_id], state, arm)
    env = WorkshopEnv(fam, state, max_steps=budget)
    turns, outcome = cr.reveal_loop(env, system_prompt(budget, syntax_block), user_1, budget, chat_fn, model,
                                    seed_fn(unit, fam), options)
    return {"turns": turns, "outcome": outcome, **flags, "parent_arm": None, "revealed": False,
            "copied_from": None, "replayed_turns": 0}


def run_fork(ctx: "Context", unit: dict, arm: str, budget: int, syntax_block: bool, chat_fn, model: str,
             parent: dict, options: dict) -> dict:
    """Forked arm (CONDITIONAL-REVEAL 3.2) from its parent's record of the same unit, level and budget."""
    fam = ctx.family(unit)
    state = unit["state"]
    parent_arm, procedure = FORKS[arm]
    if (parent["arm"] != parent_arm or parent["unit"] != unit["unit"] or parent["budget"] != budget
            or parent.get("level") != unit["level"]):
        raise ValueError(f"parent record {parent['key']} does not match {unit['level']}|{unit['unit']}|{arm} at "
                         f"budget {budget}")
    pturns = parent["turns"]
    trig = cr.trigger_step(pturns, fam.branch_raw[0])
    user_1, flags = first_user_turn(fam, ctx.partner[fam.family_id], state, arm)
    base = {"parent_arm": parent_arm, "directive_shown": flags["directive_shown"],
            "generic_shown": flags["generic_shown"], "filter_status": flags["filter_status"]}
    if trig is None or trig >= len(pturns):
        # a copy calls no model: every turn is the parent's, flagged replayed (no live turn, no overflow count)
        return {"turns": [dict(t, replayed=True) for t in pturns], "outcome": parent["metrics"]["outcome"], **base,
                "procedure": parent["procedure"], "revealed": False, "copied_from": parent["key"],
                "replayed_turns": len(pturns)}
    block = cr.reveal_block(fam, ctx.partner[fam.family_id], procedure)
    env = WorkshopEnv(fam, state, max_steps=budget)
    turns, outcome = cr.reveal_loop(env, system_prompt(budget, syntax_block), user_1, budget, chat_fn, model,
                                    seed_fn(unit, fam), options, replay=pturns[:trig], reveal_at=trig, block=block)
    proc = procedure if parent["procedure"] is None else f"{parent['procedure']}+{procedure}"
    return {"turns": turns, "outcome": outcome, **base, "procedure": proc, "revealed": True, "copied_from": None,
            "replayed_turns": trig}


def episode_record(layer: str, unit: dict, arm: str, model: str, budget: int, s_cal: int, ep: dict | None,
                   error: str | None, attempts: int, started: str, order: int, fam, options: dict) -> dict:
    """NEWSTRUCT's record plus CONDITIONAL-REVEAL's fork fields and this protocol's level and decision outcomes."""
    level = unit["level"]
    if layer != level:
        raise ValueError(f"layer {layer!r} differs from the unit's level {level!r}")
    s = level_s(level, s_cal)
    rec = pn.episode_record(layer, unit, arm, model, budget, s, ep, error, attempts, started, order, fam)
    proc = ep.get("procedure") if ep else None
    rec["memory_sources"] = [f"note:{unit['family_id']}"] if proc and "own" in proc else []
    rec["metrics"].update(extra_metrics(rec["turns"], fam))
    rec["metrics"].update(decision_metrics(rec["turns"], fam, unit["state"], rec["metrics"]["outcome"],
                                           options.get("num_ctx")))
    uset = HARD_SET if is_hard(unit) else NEWSTRUCT_SET
    rec.update({"experiment_id": EXPERIMENT_ID, "level": level, "s_cal": int(s_cal),
                "part": unit.get("part") or part_of_arm(arm, uset),
                "r_n": fam.branch_raw[0], "unit_set": uset, "decoding": dict(options),
                "parent_arm": ep.get("parent_arm") if ep else FORKS.get(arm, (None,))[0],
                "revealed": ep.get("revealed") if ep else None,
                "copied_from": ep.get("copied_from") if ep else None,
                "replayed_turns": ep.get("replayed_turns") if ep else None, "derived_error": None})
    if rec["copied_from"] is not None:
        rec["metrics"]["live_turns"] = 0  # a copy calls no model
    return rec


class Context:
    """Families of every loaded units record (NEWSTRUCT or HARD), rebuilt from the specs stored in the units files;
    serves both fake chats (`by_target` for NEWSTRUCT's, `from_prompt` for HARD's)."""

    def __init__(self, units: dict[str, list[dict]]) -> None:
        self.fam: dict = {}
        self.partner: dict = {}
        for recs in units.values():
            for u in recs:
                if u["family_id"] not in self.fam:
                    build = wh.from_spec if is_hard(u) else wp.from_spec
                    self.fam[u["family_id"]] = build(u["spec"])
                    self.partner[u["family_id"]] = build(u["partner_spec"])
        self.by_target = {f.target: f for f in self.fam.values()}

    def family(self, unit: dict):
        return self.fam[unit["family_id"]]

    from_prompt = nh.Context.from_prompt


def make_chat(tag: str, cfg: dict, ctx: Context, ledger: SpendLedger | None, client=None,
              unit_set: str = NEWSTRUCT_SET):
    """Local Ollama, Claude Haiku (only with a spend ledger) or a fake policy of the unit set's runner."""
    prov = provider_of(tag, cfg)
    if prov not in LANE_PROVIDERS:
        raise SystemExit(f"{EXPERIMENT_ID}: provider {prov!r} of {tag} is refused (protocol section 6)")
    if lab.is_api(prov) and ledger is None:
        raise SystemExit(f"{tag}: an API model runs only with a spend ledger and its cap (protocol section 6)")
    fake = (lambda policy: nh.FakeChat(policy, ctx)) if unit_set == HARD_SET else (
        lambda policy: pn.FakeChat(policy, ctx))
    return lab.make_chat(tag, cfg, fake, ledger, client)


class Executor(lab.Executor):
    """scomp.runners.lab.Executor with this experiment's arms, levels and decoding. Forked arms read their parent's
    record from the records this executor made and, on resume, from `parent_file` (main.jsonl or the lab --out).
    `many` runs the full arms of a unit group first (in parallel on the API lane, up to max_in_flight), then the
    forks, each after its parent."""

    def __init__(self, ctx: Context, cfg: dict, model: str, syntax_block: bool, rd: RunDir | None,
                 ledger: SpendLedger | None = None, client=None, expected_digest: str | None = None,
                 parent_file: Path | None = None, unit_set: str = NEWSTRUCT_SET) -> None:
        super().__init__(ctx, cfg, model, syntax_block, rd, ledger,
                         make_chat(model, cfg, ctx, ledger, client, unit_set), expected_digest)
        self.options = options_for(cfg, model)
        self.parent_file = parent_file if parent_file is not None else (rd.main if rd is not None else None)
        self.parents: dict[str, dict] = {}
        self._fork_parent: dict[tuple, dict] = {}
        self.lock = threading.Lock()

    def parent_of(self, layer: str, unit: dict, arm: str) -> dict | None:
        key = episode_key(layer, unit["unit"], FORKS[arm][0])
        with self.lock:
            if key not in self.parents and self.parent_file is not None and Path(self.parent_file).exists():
                for r in read_jsonl(Path(self.parent_file)):
                    if r.get("arm") in PARENTS:
                        self.parents.setdefault(r["key"], r)
            return self.parents.get(key)

    def many(self, jobs: list[tuple]) -> list[dict]:
        """Full arms first, then forks (their parents are then recorded); the records in the jobs' order."""
        full = [j for j in jobs if j[2] not in FORKS]
        forks = [j for j in jobs if j[2] in FORKS]
        done = dict(zip([id(j) for j in full], super().many(full))) if full else {}
        if forks:
            done.update(zip([id(j) for j in forks], super().many(forks)))
        return [done[id(j)] for j in jobs]

    def one(self, layer: str, unit: dict, arm: str, budget: int, s: int, order: int) -> dict:
        if arm in FORKS:
            parent = self.parent_of(layer, unit, arm)
            if parent is None:
                raise RuntimeError(f"forked arm {arm} of {layer}|{unit['unit']} before its parent {FORKS[arm][0]}")
            if parent["error"] is not None:
                # derived from the parent's infrastructure error (CONDITIONAL-REVEAL section 4): unsolved, not an
                # error of its own, so the breaker and the 2% rule count the parent's error once
                ep = {"turns": [], "outcome": "parent_error", "procedure": None,
                      "directive_shown": parent.get("directive_shown"), "parent_arm": FORKS[arm][0],
                      "revealed": False, "copied_from": None, "replayed_turns": 0}
                rec = self.record(layer, unit, arm, budget, s, ep, None, 0, utc(), order)
                rec["derived_error"] = parent["key"]
                return rec
            with self.lock:
                self._fork_parent[(unit["level"], unit["unit"], arm)] = parent
        try:
            return super().one(layer, unit, arm, budget, s, order)
        finally:
            with self.lock:
                self._fork_parent.pop((unit["level"], unit["unit"], arm), None)

    def episode(self, unit: dict, arm: str, budget: int) -> dict:
        if arm in FORKS:
            with self.lock:
                parent = self._fork_parent[(unit["level"], unit["unit"], arm)]
            return run_fork(self.ctx, unit, arm, budget, self.syntax_block, self.chat, self.model, parent,
                            self.options)
        return run_full(self.ctx, unit, arm, budget, self.syntax_block, self.chat, self.model, self.options)

    def record(self, layer: str, unit: dict, arm: str, budget: int, s: int, ep: dict | None, error: str | None,
               attempts: int, started: str, order: int) -> dict:
        rec = episode_record(layer, unit, arm, self.model, budget, s, ep, error, attempts, started, order,
                             self.ctx.family(unit), self.options)
        if arm in PARENTS:
            with self.lock:
                self.parents[rec["key"]] = rec
        return rec


# ------------------------------------------------------------------------------------------------ design check

RECORDS = {NEWSTRUCT_SET: {"C": 288 * 12, "M": 288 * 4}, HARD_SET: {"G": 288 * 9}}  # HARD: all 96 families
HAIKU_PER_CELL_OPTIONS = tuple(range(16, 0, -1))  # families per (k, d) cell; the largest that fits (protocol 6.2)
HAIKU_MARGIN = 1.10


def haiku_body_estimate(fam, partner, state: str, arm: str, budget: int, syntax_block: bool = True) -> int:
    """Upper estimate of the largest Haiku request body of an episode (canonical JSON bytes): the first request
    (system prompt, first user turn, and the reveal block for a fork), plus HAIKU_BODY_GROWTH bytes per later turn
    (SCOMP-NEWSTRUCT-HARD 5.2: measured NEWSTRUCT maximum 521)."""
    user_1 = first_user_turn(fam, partner, state, arm)[0]
    if arm in FORKS:
        user_1 += "\n\n" + cr.reveal_block(fam, partner, FORKS[arm][1])
    payload = {"messages": [{"role": "system", "content": system_prompt(budget, syntax_block)},
                            {"role": "user", "content": user_1}], "format": lab.ACTION_SCHEMA}
    return len(common.canonical_json(lab.HaikuChat.request(payload))) + HAIKU_BODY_GROWTH * (budget - 1)


def verify_family(fam, partner, units: list[dict], s_values: tuple[int, ...] = (0, 2, 4)) -> int:
    """Protocol 3-4 assertions for one family (its three unit records), NEWSTRUCT or HARD. Returns the largest Haiku
    body estimate over its units and arms at the generous level (HARD units; 0 for NEWSTRUCT)."""
    hard = is_hard(units[0])
    if hard:
        cr.explicit_sentence(fam, fam.observed_stock("feasible"))  # the note crafts from the core
    else:
        cr.verify_family(fam, partner)  # CONDITIONAL-REVEAL's texts reused here (explicit sentence, reveal, forks)
    assert len(units) == 3 and {u["state"] for u in units} == set(wp.STATES)
    l_max = max(fam.l_safe(st) for st in wp.STATES)
    assert l_max == 2 * fam.d + 3 + (fam.dead_unknown if hard else 0)
    sym = symmetric_text(fam)
    products = fam.product_names()
    body = 0
    for u in units:
        st = u["state"]
        assert u["l_safe"] == fam.l_safe(st) and l_equal(u) == l_max
        for s_cal in s_values:
            budgets = {lv: budget_of(leveled(u, lv), s_cal) for lv in LEVELS}
            assert budgets[GEN] == l_max + S_GEN and budgets[CAL] == l_max + s_cal
            if u["l_safe"] == l_max:  # the state(s) with the largest L*_safe keep their calibrated budget at cal
                assert budgets[CAL] == u["l_safe"] + s_cal
            e = WorkshopEnv(fam, st, max_steps=budgets[CAL])  # the safe policy solves within every budget
            e.reset()
            for act in fam.safe_plan(st):
                e.step(act)
            assert e.won
        for arm in CORE_FULL + (OWN_NOTE,):
            assert first_user_turn(fam, partner, st, arm) == pn.first_user_turn(fam, partner, st, arm)
        assert first_user_turn(fam, partner, st, EXPLICIT) == cr.first_user_turn(fam, partner, st, EXPLICIT)
        for arm, (parent, _proc) in FORKS.items():
            assert first_user_turn(fam, partner, st, arm) == first_user_turn(fam, partner, st, parent)
        explicit_turn = cr.first_user_turn(fam, partner, st, EXPLICIT)[0]
        proc = gate.format_procedure(fam.note())
        assert explicit_turn.endswith("\n\n" + proc)
        assert first_user_turn(fam, partner, st, CUE_EXPLICIT)[0] == explicit_turn[: -len("\n\n" + proc)]
        sym_turn = first_user_turn(fam, partner, st, SYMMETRIC)[0]
        assert sym_turn == "\n\n".join([fam.observation(st), GENERIC_CHECK, sym])
        for arm in (CUE_EXPLICIT, SYMMETRIC, NONE, GENERIC, CUE):
            assert "Retrieved past procedure" not in first_user_turn(fam, partner, st, arm)[0]
        assert "Retrieved past procedure" in first_user_turn(fam, partner, st, OWN_NOTE)[0]
        if hard:
            gen = budget_of(leveled(u, GEN), 0)
            body = max(body, *(haiku_body_estimate(fam, partner, st, a, gen) for a in ARMS))
    # the symmetric directive is memory-free: every branch raw item, no product name, no trace of the note's branch
    assert all(f"'{x}'" in sym for x in fam.branch_raw) and not any(p in sym for p in products)
    assert sym == SYMMETRIC_TEXT.format(core=fam.scarce_core,
                                        items=", ".join(f"'{x}'" for x in sorted(fam.branch_raw)))
    return body


def hard_families(units: list[dict], per_cell: int) -> list[str]:
    """The Claude Haiku subset of the HARD H5 cohort A (protocol 6.2): in every (k, d) cell, the first `per_cell`
    families of a seeded order of the cell's families (prefix `scomp-newstruct-budget:haiku-families`, fixed now, so
    a smaller subset is a prefix of a larger one). The foreign-example arms only show the partner's note, which every
    unit record carries, and no foreign-example contrast is analysed here, so pairs need not stay whole."""
    cells: dict[str, list[str]] = {}
    for u in units:
        fams = cells.setdefault(u["cell"], [])
        if u["family_id"] not in fams:
            fams.append(u["family_id"])
    out = []
    for cell in sorted(cells):
        ids = sorted(cells[cell])
        if per_cell > len(ids):
            raise SystemExit(f"cell {cell} has {len(ids)} families, fewer than {per_cell}")
        wp.seeded(f"{SEED_PREFIX}:haiku-families:{cell}").shuffle(ids)
        out.extend(ids[:per_cell])
    return sorted(out)


def run_units(units: dict[str, list[dict]], unit_set: str, families: list[str] | None = None) -> list[dict]:
    """The unit records a model runs: all of NEWSTRUCT cohort A, or the HARD H5 cohort-A units of `families` (the
    frozen Haiku subset; None = all 96 families, for the design check)."""
    if unit_set not in UNITS_PATHS:
        raise SystemExit(f"unknown unit set {unit_set!r}")
    if unit_set == NEWSTRUCT_SET or families is None:
        return list(units[unit_set])
    keep = set(families)
    return [u for u in units[unit_set] if u["family_id"] in keep]


def haiku_size(hard_recs: list[dict], usd_per_turn: float, cap_usd: float, hard_units: list[dict]) -> dict:
    """Protocol 6.2, fixed before any data of this experiment: the largest families-per-cell whose predicted cost,
    times HAIKU_MARGIN, fits the cap left. Prediction from the finished HARD part-H run (same model, units and arms,
    calibrated budget): each of its episodes costs `usd_per_turn` per turn; a solved episode is assumed to take the
    same turns at the generous budget, an unsolved one the whole generous budget. Per family: the mean over that run
    of every (state, arm) for the seven arms, plus the two forks of the feasible unit at their parents' cost (an
    approximation: a partial fork can run longer than its solved parent, which the margin and the ledger cover; the
    stale forks are copies)."""
    gen = {u["unit"]: budget_of(leveled(u, GEN), 0) for u in hard_units}
    cost: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in hard_recs:
        if r.get("arm") in HAIKU_FULL and r.get("unit") in gen and not r.get("error"):
            turns = len(r.get("turns") or []) if r.get("solved") else gen[r["unit"]]
            cost[(r["state"], r["arm"])].append(usd_per_turn * turns)
    missing = [(st, a) for st in wh.STATES for a in HAIKU_FULL if not cost.get((st, a))]
    if missing:
        raise SystemExit(f"the HARD part-H run has no records for {missing[:3]}")
    mean = {k: sum(v) / len(v) for k, v in cost.items()}
    per_family = sum(mean[(st, a)] for st in wh.STATES for a in HAIKU_FULL) + \
        sum(mean[("feasible", parent)] for parent, _proc in FORKS.values())
    cells = len({u["cell"] for u in hard_units})
    options = []
    for m in HAIKU_PER_CELL_OPTIONS:
        predicted = m * cells * per_family
        options.append({"per_cell": m, "families": m * cells, "records": m * cells * 3 * len(PART_DESIGN["G"][0]) +
                        m * cells * 3 * len(FORKS), "predicted_usd": predicted,
                        "fits": predicted * HAIKU_MARGIN <= cap_usd})
    chosen = next((o for o in options if o["fits"]), None)
    return {"per_cell": chosen["per_cell"] if chosen else None, "predicted_usd": chosen["predicted_usd"] if chosen
            else None, "cap_usd": cap_usd, "usd_per_turn": usd_per_turn, "per_family_usd": per_family,
            "margin": HAIKU_MARGIN, "options": options}


def check_hard_run(run_dir: Path, model: str) -> dict:
    """The SCOMP-NEWSTRUCT-HARD part-H run of this model (Haiku's calibrated level, protocol 6.2): a finished run
    directory of that experiment and model at H5/s1 holding part H. Returns its frozen cap (the shared cap minus the
    HARD calibration and every ledger HARD counted), its booked USD, its cost per turn and its records."""
    fz_path, st_path = Path(run_dir) / "freeze.json", Path(run_dir) / "status.json"
    if not fz_path.is_file() or not st_path.is_file():
        raise SystemExit(f"--hard-run {run_dir}: no freeze.json / status.json")
    fz, st = read_json(fz_path), read_json(st_path)
    if ((fz.get("experiment_id"), fz.get("model"), fz.get("kind")) != (nh.EXPERIMENT_ID, model, "run")
            or nh.HAIKU_PART not in (fz.get("parts") or []) or fz.get("level") != HARD_LEVEL
            or fz.get("budget_s") != HARD_S):
        raise SystemExit(f"--hard-run {run_dir} is not a {nh.EXPERIMENT_ID} part-H run of {model} at "
                         f"{HARD_LEVEL}/s{HARD_S}")
    if st.get("state") != "done":
        raise SystemExit(f"--hard-run {run_dir} is not finished (state {st.get('state')!r}); its spend is not final")
    if fz.get("api_cap_usd") is None:
        raise SystemExit(f"--hard-run {run_dir}: no frozen api_cap_usd")
    recs = read_jsonl(Path(run_dir) / "main.jsonl")
    turns = sum(len(r.get("turns") or []) for r in recs)
    booked = lab.ledger_booked_usd(Path(run_dir))
    if not turns or booked <= 0:
        raise SystemExit(f"--hard-run {run_dir}: no turns or no booked spend")
    cap = ((fz.get("config") or {}).get("cost") or {}).get("usd_max")
    return {"dir": str(run_dir), "booked_usd": booked, "turns": turns, "episodes": len(recs),
            "usd_per_turn": booked / turns, "hard_usd_max": cap, "hard_api_cap_usd": float(fz["api_cap_usd"]),
            "hard_calibration_booked_usd": fz.get("calibration_booked_usd"),
            "hard_other_spend_usd": fz.get("other_spend_usd") or {}, "records": recs}


def verify_design(root: Path = common.ROOT) -> dict:
    units = load_units(root)
    ctx = Context(units)
    out_sets = {}
    body_max = 0
    for uset, s_values in ((NEWSTRUCT_SET, (0, 2, 4)), (HARD_SET, (0, 1, 2))):
        by_fam: dict[str, list[dict]] = {}
        for u in units[uset]:
            by_fam.setdefault(u["family_id"], []).append(u)
        for fid in sorted(by_fam):
            b = verify_family(ctx.fam[fid], ctx.partner[fid], by_fam[fid], s_values)
            body_max = max(body_max, b)
        assert len(by_fam) == 96 and len(units[uset]) == 288
        pool = run_units(units, uset)
        sched = schedule(pool, list(parts_for(uset)))
        out_sets[uset] = {
            "families": len(by_fam), "units": len(units[uset]),
            "records": {p: sum(1 for _lv, u, _a, _o in sched if u["part"] == p) for p in parts_for(uset)},
            "budgets_by_d_s0": {lv: {f"d{d}": v for d, v in sorted({int(u["d"]): budget_of(leveled(u, lv), 0)
                                                                for u in pool}.items())} for lv in LEVELS},
        }
        assert out_sets[uset]["records"] == RECORDS[uset], (uset, out_sets[uset]["records"])
    assert body_max <= lab.HAIKU_MAX_BODY, body_max
    out_sets[HARD_SET]["haiku_body_estimate_max"] = body_max
    sample = ctx.fam[units[NEWSTRUCT_SET][0]["family_id"]]
    out = {
        "unit_sets": out_sets,
        "units_sha256": {k: common.sha256_file(root / p) for k, p in UNITS_PATHS.items()},
        "arms": list(ARMS), "forks": {k: list(v) for k, v in FORKS.items()},
        "parts": {p: {"full_arms": list(a), "levels": list(lv)} for p, (a, lv) in PART_DESIGN.items()},
        "levels": {CAL: "L_max + s_cal", GEN: f"L_max + {S_GEN}", "L_max": "2d + 3 + dead_unknown (0 in NEWSTRUCT)"},
        "texts_sha256": common.sha256_bytes(common.canonical_json(
            {"symmetric": SYMMETRIC_TEXT, "symmetric_example": symmetric_text(sample),
             "cue_explicit_example": first_user_turn(sample, ctx.partner[sample.family_id], "feasible",
                                                     CUE_EXPLICIT)[0],
             "preface": cr.REVEAL_PREFACE, "generic": GENERIC_CHECK})),
        "checks": ("budget equal across a family's states at each level (L_max + s); the states with the largest "
                   "L*_safe keep their calibrated budget at cal; the safe policy solves within every budget; core "
                   "arms' and generic_check_own_note's first turns equal NEWSTRUCT's, gate_explicit's "
                   "CONDITIONAL-REVEAL's; "
                   "cue_explicit = gate_explicit without the procedure; the symmetric directive names every branch raw "
                   "item and no product, independent of the note's branch; forks start with their parent's first "
                   "turn; HARD: every Haiku request body estimate at the generous level within the 48,000-byte bound"),
    }
    return out


# ------------------------------------------------------------------------------------------------ config, schedule

def load_config(root: Path = common.ROOT) -> dict:
    import yaml
    return yaml.safe_load((root / CONFIG_PATH).read_text(encoding="utf-8"))


def load_units(root: Path = common.ROOT) -> dict[str, list[dict]]:
    return {k: read_jsonl(root / p) for k, p in UNITS_PATHS.items()}


def cfg_units_sha(cfg: dict, key: str) -> str | None:
    cid = UNITS_CONFIG_IDS[key]
    if cid is None:
        return cfg["units"]["sha256"]
    return next((c["sha256"] for c in cfg.get("cohorts", []) if c["id"] == cid), None)


def snapshot(cfg: dict, root: Path = common.ROOT) -> dict:
    return lab.snapshot(cfg, root, CONFIG_PATH, UNITS_PATHS)


def schedule(pool: list[dict], parts: list[str]) -> list[tuple[str, dict, str, int]]:
    """(level, leveled unit, arm, order): parts in the order C, M, G; units in a seeded order per part. Part C: per unit
    the two levels in a seeded order; per level the four full arms in a seeded order, then the forks `reveal_own`,
    `reveal_none` (each after its parent). Part M: the four mechanism arms at gen in a seeded order. Part G (Claude
    Haiku): the seven HARD part-A arms at gen in a seeded order, then the forks. So each (level, unit) is one
    consecutive group (`lab.run_plan`). Each item's unit copy carries its level and part."""
    out = []
    for part in lab.in_parts_order(parts, PARTS):
        arms, levels = PART_DESIGN[part]
        units = sorted(pool, key=lambda u: u["unit"])
        wp.seeded(f"{SEED_PREFIX}:order:{part}").shuffle(units)
        for u in units:
            lvs = list(levels)
            wp.seeded(f"{SEED_PREFIX}:levels:{part}:{u['unit']}").shuffle(lvs)
            i = 0
            for lv in lvs:
                cells = list(arms)
                wp.seeded(f"{SEED_PREFIX}:cells:{part}:{lv}:{u['unit']}").shuffle(cells)
                if part in FORK_PARTS:
                    cells += list(FORKS)
                for a in cells:
                    out.append((lv, dict(leveled(u, lv), part=part), a, i))
                    i += 1
    return out


def part_of(_layer: str, unit: dict) -> str:
    return unit["part"]


def run_plan(rd: RunDir, ex: Executor, plan, budget_fn, s: int, total: int, cap_usd, prior_per_episode: float,
             status_extra: dict) -> tuple[str, int]:
    return lab.run_plan(rd, ex, plan, budget_fn, s, total, cap_usd, prior_per_episode, status_extra,
                        digest_every=lab.DIGEST_EVERY_UNITS)


def write_result(rd: RunDir, freeze: dict, records: list[dict], total: int, ledger) -> dict:
    live = sum(r["metrics"].get("live_turns", 0) for r in records)
    return lab.write_result(rd, freeze, records, total, ledger, EXPERIMENT_ID,
                            {"budget_s": freeze["budget_s"], "s_gen": S_GEN, "live_model_calls": live,
                             "unit_set": freeze.get("units_set"), "decoding": freeze.get("decoding")},
                            "H18-H21 are decided by analysis/newstruct_budget.py over the runs of every model "
                            "(protocol section 7); provider_calls counts replayed turns too, live_model_calls not.")


def run_budget(freeze: dict):
    s_cal = int(freeze["budget_s"])
    return (lambda u: budget_of(u, s_cal)), s_cal


def check_real_model_ready(cfg: dict, model: str, snap: dict, root: Path, need_frozen: bool) -> dict:
    mcfg = model_config(cfg, model)
    if mcfg is not None and mcfg.get("provider") not in LANE_PROVIDERS:
        raise SystemExit(f"{EXPERIMENT_ID}: provider {mcfg.get('provider')!r} of {model} is refused (protocol 6)")
    return lab.check_real_model_ready(cfg, model, snap, root, need_frozen, UNITS_PATHS, cfg_units_sha)


def run_module(freeze: dict) -> SimpleNamespace:
    """The module interface of `lab.cmd_run` for one run directory: its model's unit set (and Haiku subset)."""
    uset = freeze["units_set"]
    families = freeze.get("families") if uset == HARD_SET else None

    def executor(*args, **kw):
        return Executor(*args, unit_set=uset, **kw)

    return SimpleNamespace(
        snapshot=snapshot,
        load_units=lambda root=common.ROOT: {"run": run_units(load_units(root), uset, families)},
        schedule=lambda units, parts: schedule(units["run"], parts), part_of=part_of, Context=Context,
        Executor=executor, run_plan=run_plan, write_result=write_result, run_budget=run_budget,
        EST_USD_PER_EPISODE=EST_USD_PER_EPISODE)


# ------------------------------------------------------------------------------------------------ commands

def model_unit_set(cfg: dict, model: str, units_arg: str | None) -> str:
    """The model's unit set: `params.units` (default cohort_a); fake models take --units (default cohort_a). Claude
    Haiku runs the HARD units only (D-048), the local models NEWSTRUCT's."""
    if is_fake(model):
        uset = units_arg or NEWSTRUCT_SET
    else:
        if units_arg:
            raise SystemExit("real models use the config's params.units")
        uset = ((model_config(cfg, model) or {}).get("params") or {}).get("units") or NEWSTRUCT_SET
        if lab.is_api(provider_of(model, cfg)) != (uset == HARD_SET):
            raise SystemExit(f"{model}: the API model runs the HARD units only, local models NEWSTRUCT's (D-048)")
    if uset not in UNITS_PATHS:
        raise SystemExit(f"unknown unit set {uset!r}")
    return uset


def model_s(cfg: dict, model: str, s_arg: int | None) -> int:
    if is_fake(model):
        if s_arg is None:
            raise SystemExit("fake models need --s")
        return int(s_arg)
    if s_arg is not None:
        raise SystemExit("real models use the config's budget_s (their calibrated s)")
    s = ((model_config(cfg, model) or {}).get("params") or {}).get("budget_s")
    if s is None:
        raise SystemExit(f"no budget_s for {model} in the config")
    return int(s)


def check_model_plan(cfg: dict, model: str, parts: list[str], s: int, root: Path) -> dict | None:
    """The model's allowed parts and its s_cal against the calibration it cites (protocol section 6):
    `params.calibration`'s calibration.json must admit `params.calibration_model` (default: the tag) at s; for the
    HARD units it must be a SCOMP-NEWSTRUCT-HARD calibration that chose level H5. A model run under another tag than
    the calibrated one (the optional local Mistral Small) must be role secondary with an approved `params.decision`
    referring to this experiment. Returns that decision record, or None."""
    entry = model_config(cfg, model) or {}
    params = entry.get("params") or {}
    allowed = params.get("parts")
    if not allowed or any(p not in allowed for p in parts):
        raise SystemExit(f"parts {parts} not allowed for {model} (config params.parts {allowed})")
    cal_dir = params.get("calibration")
    if not cal_dir:
        raise SystemExit(f"no params.calibration for {model}")
    cal = common.read_json(root / cal_dir / "calibration.json")
    calibrated = params.get("calibration_model") or model
    if cal.get("model") != calibrated or cal.get("admitted") is not True or cal.get("s") != s:
        raise SystemExit(f"{cal_dir}/calibration.json does not admit {calibrated} at s = {s} "
                         f"(model {cal.get('model')}, admitted {cal.get('admitted')}, s {cal.get('s')})")
    if params.get("units") == HARD_SET and (cal.get("experiment_id"), cal.get("level")) != (nh.EXPERIMENT_ID,
                                                                                           HARD_LEVEL):
        raise SystemExit(f"{cal_dir}/calibration.json is not a {nh.EXPERIMENT_ID} calibration at level {HARD_LEVEL}")
    if calibrated == model:
        return None
    if entry.get("role") != "secondary" or not params.get("decision"):
        raise SystemExit(f"{model} runs under the calibration of {calibrated}: only as role secondary with an "
                         "approved params.decision referring to this experiment")
    return lab.approved_decision(params["decision"], EXPERIMENT_ID, root)


def budget_table(pool: list[dict], s_cal: int) -> dict:
    return {lv: {f"d{d}": v for d, v in sorted({int(u["d"]): budget_of(leveled(u, lv), s_cal)
                                                for u in pool}.items())} for lv in LEVELS}


def check_hard_coverage(hard_recs: list[dict], pool: list[dict]) -> None:
    """Every unit Haiku runs here has a record of every HARD part-H arm in the HARD run (the pairing of protocol 6.2;
    an errored record counts as unsolved there, as here)."""
    have = {(r.get("unit"), r.get("arm")) for r in hard_recs}
    missing = [(u["unit"], a) for u in pool for a in HAIKU_FULL if (u["unit"], a) not in have]
    if missing:
        raise SystemExit(f"the HARD part-H run lacks {len(missing)} (unit, arm) records of this subset, e.g. "
                         f"{missing[:3]}")


def api_cap(cfg: dict, model: str, spend_dirs: list[str] | None, hard: dict | None) -> tuple[float, dict]:
    """The API model's cap for one directory (protocol 6.2). `params.usd_max` (67.04 USD) is the cap shared with
    SCOMP-NEWSTRUCT-HARD revision 3, whose frozen cost.usd_max must be the same. The HARD run froze its own cap as
    that shared cap minus the HARD calibration ledger and every ledger it counted; what is left here is that frozen cap
    minus the HARD run's booked spend, minus every `--spend-dir` ledger (earlier Haiku directories of this
    experiment). The HARD calibration must be the one this config cites. Refused when nothing is left."""
    if hard is None:
        raise SystemExit(f"{model}: --hard-run <the finished SCOMP-NEWSTRUCT-HARD part-H run> is required")
    total = lab.api_cap_usd(cfg, model)
    if hard.get("hard_usd_max") != total:
        raise SystemExit(f"{model}: params.usd_max {total} differs from the HARD run's cost.usd_max "
                         f"{hard.get('hard_usd_max')} (one shared cap)")
    params = (model_config(cfg, model) or {}).get("params") or {}
    cal_booked = lab.ledger_booked_usd(common.ROOT / params["calibration"])
    if (hard.get("hard_calibration_booked_usd") is None
            or abs(float(hard["hard_calibration_booked_usd"]) - cal_booked) > 1e-6):
        raise SystemExit(f"{model}: the HARD run counted {hard.get('hard_calibration_booked_usd')} USD of calibration, "
                         f"this config's calibration ledger holds {cal_booked:.6f} USD")
    own = lab.other_spend_usd(spend_dirs)
    other = {"hard_calibration": cal_booked, **{"hard_counted:" + k: v for k, v in
                                                hard["hard_other_spend_usd"].items()},
             "hard_run:" + hard["dir"]: hard["booked_usd"], **own}
    cap = hard["hard_api_cap_usd"] - hard["booked_usd"] - sum(own.values())
    if cap <= 0:
        raise SystemExit(f"{model}: nothing left of the cap {total:.2f} USD after {other}")
    return cap, other


def cmd_calibrate(args) -> int:
    """No model call (protocol section 9): the budget levels are fixed by the model's calibration; this command
    checks that calibration and writes the levels to <root>/calibration.json (kind budget_levels)."""
    root = common.ROOT
    cfg = load_config(root)
    model = args.model
    if provider_of(model, cfg) not in LANE_PROVIDERS:
        raise SystemExit(f"provider of {model} is refused (protocol section 6)")
    uset = model_unit_set(cfg, model, args.units)
    s = model_s(cfg, model, args.s)
    decision = None if is_fake(model) else check_model_plan(cfg, model, list(parts_for(uset)[:1]), s, root)
    pool = run_units(load_units(root), uset)
    out = {"kind": "budget_levels", "experiment_id": EXPERIMENT_ID, "model": model, "s_cal": s, "s_gen": S_GEN,
           "units_set": uset, "budgets": budget_table(pool, s), "decoding": options_for(cfg, model),
           "decision": decision,
           "source": None if is_fake(model) else (model_config(cfg, model) or {}).get("params", {}).get("calibration"),
           "model_calls": 0, "written_utc": utc()}
    rd = Path(args.root)
    rd.mkdir(parents=True, exist_ok=True)
    common.write_json_atomic(rd / "calibration.json", out)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def cmd_freeze(args) -> int:
    root = common.ROOT
    rd = RunDir(Path(args.root))
    if rd.freeze.exists():
        raise SystemExit(f"{rd.freeze} exists; a run directory is frozen once")
    cfg = load_config(root)
    model = args.model
    provider = provider_of(model, cfg)
    if provider not in LANE_PROVIDERS:
        raise SystemExit(f"provider {provider!r} of {model} is refused (protocol section 6)")
    uset = model_unit_set(cfg, model, getattr(args, "units", None))
    parts = lab.frozen_parts(args.parts, parts_for(uset))
    design = verify_design(root)
    snap = snapshot(cfg, root)
    s = model_s(cfg, model, args.s)
    lane, decision, cap, other, prior, sizing, hard = None, None, None, {}, 0.0, None, None
    spend_dirs = list(getattr(args, "spend_dir", None) or [])
    units = load_units(root)
    if is_fake(model):
        meta = {"model": model, "digest": None}
    else:
        meta = check_real_model_ready(cfg, model, snap, root, need_frozen=True)
        decision = check_model_plan(cfg, model, parts, s, root)
        lane = {"ollama_host": common.ollama_host() if provider == "ollama" else None,
                "ollama_version": meta.get("ollama_version"), "lane_note": getattr(args, "lane", "") or None}
        if provider == "ollama" and not lane["lane_note"]:
            raise SystemExit("local models need --lane \"<GPU and machine>\" (recorded in freeze.json, section 6)")
    if lab.is_api(provider):
        hard = check_hard_run(Path(args.hard_run), model) if getattr(args, "hard_run", None) else None
        cap, other = api_cap(cfg, model, spend_dirs, hard)
        prior = lab.est_usd_per_episode(cfg, model, EST_USD_PER_EPISODE)
        sizing = haiku_size(hard["records"], hard["usd_per_turn"], cap, units[HARD_SET])
        if sizing["per_cell"] is None:
            raise SystemExit(f"{model}: no families-per-cell fits the {cap:.2f} USD left ({sizing['options'][-1]})")
    elif spend_dirs or getattr(args, "hard_run", None):
        raise SystemExit("--spend-dir and --hard-run apply to the API model only")
    if uset == HARD_SET:
        per_cell = sizing["per_cell"] if sizing else (getattr(args, "per_cell", None) or 2)
        if sizing and getattr(args, "per_cell", None):
            raise SystemExit("--per-cell is for fake models only; the API model's subset is sized at freeze (6.2)")
        families = hard_families(units[HARD_SET], per_cell)
    else:
        families = None
    pool = run_units(units, uset, families)
    if hard:
        check_hard_coverage(hard["records"], pool)
        hard = {k: v for k, v in hard.items() if k != "records"}
    freeze = {
        **snap, "kind": "run", "experiment_id": EXPERIMENT_ID, "frozen_utc": utc(), "config": cfg, "parts": parts,
        "model": model, "role": (model_config(cfg, model) or {}).get("role"), "model_meta": meta,
        "model_digest": meta.get("digest"), "provider": provider, "units_set": uset,
        "families": sorted({u["family_id"] for u in pool}), "budget_s": s, "s_gen": S_GEN,
        "budgets": budget_table(pool, s), "lane": lane, "decision": decision, "api_cap_usd": cap,
        "spend_dirs": spend_dirs, "spend_dirs_usd": other, "api_cost_per_episode_usd": prior,
        "hard_run": hard, "haiku_sizing": sizing,
        "seed_prefix": SEED_PREFIX, "step_seed_prefix": nh.SEED_PREFIX if uset == HARD_SET else pn.SEED_PREFIX,
        "syntax_block": prompt_settings(cfg)[0], "syntax_decision": prompt_settings(cfg)[1],
        "decoding": options_for(cfg, model), "design_summary": design,
        "design_sha256": common.sha256_bytes(common.canonical_json(design)),
    }
    rd.root.mkdir(parents=True, exist_ok=True)
    common.write_json_atomic(rd.freeze, freeze)
    print(json.dumps({"frozen": str(rd.root), "model": model, "parts": parts, "units_set": uset, "s_cal": s,
                      "s_gen": S_GEN, "api_cap_usd": cap, "episodes": len(schedule(pool, parts))}, indent=2))
    return 0


def cmd_run(args) -> int:
    rd = RunDir(Path(args.root))
    freeze = read_json(rd.freeze)
    mod = run_module(freeze)
    only = [p.strip() for p in (getattr(args, "parts", "") or "").split(",") if p.strip()]
    if "M" in only and "C" not in only:
        have = {r["key"] for r in read_jsonl(rd.main)}
        need = [episode_key(lv, u["unit"], a) for lv, u, a, _o in mod.schedule(mod.load_units(common.ROOT), ["C"])]
        if "C" not in freeze.get("parts", []) or any(k not in have for k in need):
            raise SystemExit("part M starts only after this model's part C is complete in this run directory "
                             "(protocol section 5)")
    return lab.cmd_run(args, mod)


def cmd_episodes(args) -> int:
    """Lab form: the (unit, task, arm, seed) lines of --batch, `task` = the level (cal or gen); one record each
    appended to --out. A forked line needs its parent's record earlier in --out or in the batch. Idempotent per
    key. Real models: the model's allowed parts and calibration are checked as at freeze; the API model books a
    ledger next to --out against its cap minus every --spend-dir ledger (the lab passes the run directory and the
    earlier --out directories of this model)."""
    root = common.ROOT
    cfg = load_config(root)
    model = args.model
    provider = provider_of(model, cfg)
    if provider not in LANE_PROVIDERS:
        raise SystemExit(f"provider {provider!r} of {model} is refused (protocol section 6)")
    uset = model_unit_set(cfg, model, getattr(args, "units", None))
    units = load_units(root)
    pool = run_units(units, uset)  # the batch names its units; HARD: any of the 96 cohort-A families
    index = {(lv, u["unit"]): leveled(u, lv) for u in pool for lv in LEVELS}
    ctx = Context({"run": pool})
    s = model_s(cfg, model, args.s)
    out = Path(args.out)
    have = {r.get("key") for r in read_jsonl(out)}
    bad = batch_problems(Path(args.batch), have, {u["unit"] for u in pool}, uset)
    if bad:
        print(f"refused: {bad[:5]}", file=sys.stderr)
        return 2
    meta = {"digest": None}
    if not is_fake(model):
        meta = check_real_model_ready(cfg, model, snapshot(cfg, root), root, need_frozen=True)
        check_model_plan(cfg, model, batch_parts(Path(args.batch), uset), s, root)
    ledger, cap, prior = None, None, 0.0
    spend_dirs = list(getattr(args, "spend_dir", None) or [])
    if lab.is_api(provider):
        hard = check_hard_run(Path(args.hard_run), model) if getattr(args, "hard_run", None) else None
        cap, _other = api_cap(cfg, model, spend_dirs, hard)
        ledger = SpendLedger(out.with_name("spend.jsonl"), cap)
        prior = lab.est_usd_per_episode(cfg, model, EST_USD_PER_EPISODE)
    elif spend_dirs or getattr(args, "hard_run", None):
        raise SystemExit("--spend-dir and --hard-run apply to the API model only")
    ex = Executor(ctx, cfg, model, prompt_settings(cfg)[0], None, ledger, getattr(args, "client", None),
                  expected_digest=meta.get("digest"), parent_file=out, unit_set=uset)
    groups = lab.batch_groups(Path(args.batch), index, have)
    return lab.run_batch(out, ex, groups, lambda u: budget_of(u, s), s, ledger, cap, prior, len(have))


def batch_parts(batch: Path, unit_set: str = NEWSTRUCT_SET) -> list[str]:
    parts = set()
    for line in batch.read_text(encoding="utf-8").splitlines():
        if line.strip():
            parts.add(part_of_arm(json.loads(line).get("arm"), unit_set) or parts_for(unit_set)[0])
    return sorted(parts)


def batch_problems(batch: Path, have: set, units: set[str], unit_set: str = NEWSTRUCT_SET) -> list[str]:
    """Batch lines refused before any episode: a unit outside the model's units, an unknown level or arm, an arm at a
    level outside the design, or a forked line whose parent is neither in --out nor earlier in the batch."""
    seen = set(have)
    bad = []
    for line in batch.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        job = json.loads(line)
        layer = job.get("task") or ""
        arm = job.get("arm")
        key = episode_key(layer, str(job.get("unit")), arm)
        if job.get("unit") not in units:
            bad.append(f"{key}: unit not in this model's units")
            continue
        if layer not in LEVELS or arm not in ARMS:
            bad.append(f"{key}: unknown level or arm")
            continue
        if layer not in arm_levels(arm, unit_set):
            bad.append(f"{key}: {arm} does not run at level {layer}")
            continue
        if arm in FORKS and episode_key(layer, job["unit"], FORKS[arm][0]) not in seen:
            bad.append(f"{key}: forked line before its parent")
        seen.add(key)
    return bad


def cmd_verify(_args) -> int:
    print(json.dumps(verify_design(), indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scomp.runners.newstruct_budget", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    p = sub.add_parser("calibrate")
    p.add_argument("--root", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--s", type=int, default=None, help="fake models only")
    p.add_argument("--units", default=None, help="fake models only: cohort_a (default) or hard_h5")
    p = sub.add_parser("freeze")
    p.add_argument("--root", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--parts", required=True)
    p.add_argument("--s", type=int, default=None, help="fake models only")
    p.add_argument("--units", default=None, help="fake models only: cohort_a (default) or hard_h5")
    p.add_argument("--lane", default="", help="local models: the GPU and machine, e.g. "
                   "\"RTX 5090, vast.ai instance N\"")
    p.add_argument("--per-cell", type=int, default=None, help="fake models on hard_h5 only: families per cell")
    p.add_argument("--hard-run", default=None, help="API model: the finished SCOMP-NEWSTRUCT-HARD part-H run")
    p.add_argument("--spend-dir", action="append", default=[], help="API model: earlier directories of this "
                   "experiment and model whose ledgers count against its cap (repeatable)")
    p = sub.add_parser("run")
    p.add_argument("--root", required=True)
    p.add_argument("--parts", default="")
    p = sub.add_parser("episodes")
    p.add_argument("--batch", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--s", type=int, default=None, help="fake models only")
    p.add_argument("--units", default=None, help="fake models only: cohort_a (default) or hard_h5")
    p.add_argument("--hard-run", default=None, help="API model: the finished SCOMP-NEWSTRUCT-HARD part-H run")
    p.add_argument("--spend-dir", action="append", default=[], help="API model: other ledgers of this experiment "
                   "and model (the run directory, earlier --out directories)")
    args = ap.parse_args(argv)
    return {"verify": cmd_verify, "calibrate": cmd_calibrate, "freeze": cmd_freeze, "run": cmd_run,
            "episodes": cmd_episodes}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
