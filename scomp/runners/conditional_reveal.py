"""SCOMP-CONDITIONAL-REVEAL runner (protocol docs/protocols/SCOMP-CONDITIONAL-REVEAL.md, config
configs/SCOMP-CONDITIONAL-REVEAL.yaml).

Commands (repository root as working directory):

    python -m scomp.runners.conditional_reveal verify
    python -m scomp.runners.conditional_reveal freeze --root <run-dir> --model <tag> --parts A[,B] [--s <s>]
    python -m scomp.runners.conditional_reveal run --root <run-dir> [--parts A]
    python -m scomp.runners.conditional_reveal episodes --batch <batch.jsonl> --out <out.jsonl> --model <tag> [--s <s>]

Exit codes as in `scomp.runners.probe_newstruct`: 0 done or paused (STOP file); 2 failed, resume with the same command.

Environment, units, system prompt, decoding, per-step seeds and the step budget rule are SCOMP-PROBE-NEWSTRUCT's,
imported unchanged (`scomp.runners.probe_newstruct`, `scomp.runners.lab`, `scomp.memory.gate`); each model's slack s is
its NEWSTRUCT calibrated `budget_s`, copied into this experiment's config. Local lane only (protocol section 6).

Arms (protocol section 3): four full arms run from the first turn (`probe_first_cue` and `probe_first_gate` with
NEWSTRUCT's exact inputs, `template_first`, `gate_explicit`) and three forked arms. A forked arm replays its parent's
episode of the same unit up to the trigger (the first valid draw of r_n), reveals a note in the user message that
answers the trigger turn, and calls the model from the next step on; without a trigger (or when the trigger is the
parent's last turn) the forked record is a copy of the parent's. The episode loop `reveal_loop` is the shared loop
`scomp.runners.lab.episode_loop` plus the replay and the reveal block; without them it sends the same messages and
returns the same turns (tested).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from scomp.envs import workshop_probe as wp
from scomp.envs.workshop_2hop import WorkshopEnv
from scomp.memory import gate
from scomp.runners import common, lab
from scomp.runners import probe_newstruct as pn
from scomp.runners.common import RunDir, read_jsonl, utc
from scomp.runners.lab import (
    GENERIC_CHECK, SpendLedger, episode_key, is_fake, model_config, parse_action_json, prompt_settings, provider_of,
    system_prompt,
)

EXPERIMENT_ID = "SCOMP-CONDITIONAL-REVEAL"
CONFIG_PATH = "configs/SCOMP-CONDITIONAL-REVEAL.yaml"
UNITS_PATHS = {"cohort_a": pn.UNITS_PATHS["cohort_a"], "cohort_b": pn.UNITS_PATHS["cohort_b"]}
UNITS_CONFIG_IDS = {"cohort_a": None, "cohort_b": "cohort_b"}
SEED_PREFIX = "scomp-conditional-reveal"  # unit and arm order only; per-step seeds are NEWSTRUCT's (pn.step_seed)
EST_USD_PER_EPISODE = 0.0  # local lane only

PARTS = ("A", "B")
PART_UNITS = {"A": "cohort_a", "B": "cohort_b"}
CUE, GATE = pn.CUE, pn.GATE
TEMPLATE, EXPLICIT = "template_first", "gate_explicit"
REVEAL_OWN, REVEAL_FOREIGN, TEMPLATE_REVEAL = "reveal_own", "reveal_foreign", "template_reveal"
FULL_ARMS = (CUE, GATE, TEMPLATE, EXPLICIT)
# forked arm -> (parent arm, revealed procedure)
FORKS = {REVEAL_OWN: (CUE, "own"), REVEAL_FOREIGN: (CUE, "foreign"), TEMPLATE_REVEAL: (TEMPLATE, "own")}
ARMS = FULL_ARMS + tuple(FORKS)
PARENTS = frozenset(p for p, _ in FORKS.values())

# ------------------------------------------------------------------------------------------------ texts (3.2-3.4)

REVEAL_PREFACE = "Released after a successful draw of '{item}':"
TEMPLATE_HEADER = ("Step structure from an earlier workshop order for this goal (branch-specific names withheld; take "
                   "them from the catalog for the branch you build):")
PRODUCT_SLOT = "[your branch's step-{i} product]"
RAW_SLOT = "[your branch's raw item]"


def template_actions(fam: wp.ProbeFamily) -> tuple[str, ...]:
    """The stored note's steps with every branch-specific name withheld (protocol 3.3): the note branch's products
    and r_n become slots; the core, the auxiliary items and the target stay. The previous product comes first in a
    craft line, so the ingredient order carries no trace of the hidden names."""
    first = next(r for r in fam.recipes if r.output == fam.product(wp.NOTE, 1))
    acts = [f"get 1 {fam.scarce_core}", f"get {wp.AUX_QTY} {fam.aux[0]}",
            first.command().replace(fam.product(wp.NOTE, 1), PRODUCT_SLOT.format(i=1), 1)]
    for i in range(2, fam.d + 1):
        raw, qty = (RAW_SLOT, 1) if i == fam.p else (fam.aux[i - 1], wp.AUX_QTY)
        acts.append(f"get {qty} {raw}")
        acts.append(f"craft 1 {PRODUCT_SLOT.format(i=i)} using 1 {PRODUCT_SLOT.format(i=i - 1)}, {qty} {raw}")
    acts.append(f"craft 1 {fam.target} using 1 {PRODUCT_SLOT.format(i=fam.d)}")
    return tuple(acts)


def template_text(fam: wp.ProbeFamily) -> str:
    lines = [TEMPLATE_HEADER]
    for idx, action in enumerate(template_actions(fam), start=1):
        lines.append(f"Step {idx}: {action}")
    return "\n".join(lines)


def explicit_sentence(fam: wp.ProbeFamily, observed_stock: dict) -> str:
    """Branch-explicit sentence (protocol 3.4), computed from the classifier output and the catalog only: the note's
    step-1 product is the product its procedure crafts from the core; the alternatives are every other product of a
    recipe that uses the core, sorted."""
    cls = gate.classify_note_compatibility(fam.recipes, fam.target, observed_stock, fam.note())
    probe = cls["unknown_probe_commands"][0]
    core = fam.scarce_core
    uses_core = sorted({r.output for r in fam.recipes if any(i == core for i, _n in r.ingredients)})
    note_first = None
    for action in fam.note():
        m = gate.CRAFT_RE.match(action)
        if m and core in {gate.PART_RE.match(p.strip()).group(2).strip() for p in m.group(3).split(",")}:
            note_first = m.group(2).strip()
            break
    if note_first not in uses_core:
        raise AssertionError(f"note of {fam.family_id} does not craft from the core")
    others = [p for p in uses_core if p != note_first]
    alts = " or ".join(f"'{p}'" for p in others)
    return (f"If '{probe}' returns Short stock, do NOT craft '{note_first}': the retrieved procedure's branch cannot be "
            f"finished. Commit the stock-1 core '{core}' only to the step-1 product of another branch: {alts}.")


def reveal_block(fam: wp.ProbeFamily, partner: wp.ProbeFamily, procedure: str) -> str:
    preface = REVEAL_PREFACE.format(item=fam.branch_raw[wp.NOTE])
    body = gate.format_procedure(fam.note()) if procedure == "own" else pn.foreign_example(partner.note())
    return f"{preface}\n{body}"


def first_user_turn(fam: wp.ProbeFamily, partner: wp.ProbeFamily, state: str, arm: str) -> tuple[str, dict]:
    """Observation, generic check, PROBE-FIRST directive, then the arm's block (protocol 3.1). A forked arm starts
    with its parent's first turn."""
    if arm in FORKS:
        return first_user_turn(fam, partner, state, FORKS[arm][0])
    if arm in (CUE, GATE):
        return pn.first_user_turn(fam, partner, state, arm)
    obs = fam.observed_stock(state)
    cls = gate.classify_note_compatibility(fam.recipes, fam.target, obs, fam.note())
    blocks = [fam.observation(state), GENERIC_CHECK, gate.cue_only_text(cls, fam.scarce_core)]
    if arm == TEMPLATE:
        blocks.append(template_text(fam))
        proc = "template"
    elif arm == EXPLICIT:
        blocks.append(explicit_sentence(fam, obs))
        blocks.append(gate.format_procedure(fam.note()))
        proc = "own"
    else:
        raise ValueError(f"unknown arm {arm!r}")
    flags = {"generic_shown": True, "directive_shown": True, "procedure": proc, "filter_status": cls["status"]}
    return "\n\n".join(blocks), flags


# ------------------------------------------------------------------------------------------------ episode loop

def _user_message(steps: int, budget: int, obs: str, inventory: str, block: str | None) -> str:
    if block is None:
        return f"Step {steps}/{budget} result: {obs}\n{inventory}\nChoose your next action."
    return f"Step {steps}/{budget} result: {obs}\n{inventory}\n\n{block}\n\nChoose your next action."


def reveal_loop(env, system: str, user_1: str, budget: int, chat_fn, model: str, seed_of, options: dict,
                replay: list[dict] | tuple = (), reveal_at: int | None = None,
                block: str | None = None) -> tuple[list[dict], str]:
    """`scomp.runners.lab.episode_loop` plus a replay and a reveal: steps 1..len(replay) take the parent's recorded
    answers instead of calling the model (each replayed observation must equal the parent's), and the user message
    that answers step `reveal_at` carries `block` before `Choose your next action.`. With no replay and no reveal it
    is the shared loop, message for message."""
    env.reset()
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user_1}]
    turns: list[dict] = []
    outcome = "step_limit"
    for step in range(1, budget + 1):
        if step <= len(replay):
            parent = replay[step - 1]
            resp = {"done": True, "message": {"content": parent["raw_answer"]},
                    "prompt_eval_count": parent.get("prompt_tokens"),
                    "prompt_eval_cached_count": parent.get("cached_prompt_tokens"),
                    "eval_count": parent.get("output_tokens"), "done_reason": parent.get("done_reason"),
                    "total_duration": parent.get("elapsed_ns"), "cost_nano": parent.get("cost_nano", 0),
                    "response_id": parent.get("response_id")}
        else:
            parent = None
            payload = {
                "model": model, "messages": messages, "format": lab.ACTION_SCHEMA, "stream": False, "think": False,
                "keep_alive": "5m", "options": {**options, "seed": seed_of(step)},
            }
            resp = chat_fn(payload)
        if resp.get("done") is not True:
            raise ValueError("provider returned without done=true")
        raw_answer = resp["message"]["content"]
        action = parse_action_json(raw_answer)
        meta = {"step": step, "raw_answer": raw_answer, "prompt_tokens": resp.get("prompt_eval_count"),
                "cached_prompt_tokens": resp.get("prompt_eval_cached_count"), "output_tokens": resp.get("eval_count"),
                "done_reason": resp.get("done_reason"), "elapsed_ns": resp.get("total_duration"),
                "cost_nano": resp.get("cost_nano", 0), "response_id": resp.get("response_id")}
        extra = block if step == reveal_at else None
        if action is None:
            env.steps += 1
            obs = 'Format error: respond with valid JSON {"thought": "...", "action": "<command>"}.'
            meta.update(action=None, observation=obs, valid=False, error_kind="format_json_error", won=False,
                        target_reachable=(not env.dead_end_reached), dead_end_blocked=False)
            if parent is not None:
                meta["replayed"] = True
                _check_replay(parent, meta)
            turns.append(meta)
            messages.append({"role": "assistant", "content": raw_answer})
            messages.append({"role": "user", "content": _user_message(env.steps, budget, obs, env.inventory_text(),
                                                                      extra)})
            if env.steps >= budget:
                outcome = "dead_end_step_limit" if env.dead_end_reached else "step_limit"
                break
            continue
        obs, _r, done, info = env.step(action)
        meta.update(action=info["normalized_action"], raw_action=action, observation=obs, valid=info["valid"],
                    error_kind=info["error_kind"], won=info["won"], target_reachable=info["target_reachable"],
                    dead_end_blocked=info["dead_end_blocked"])
        if parent is not None:
            meta["replayed"] = True
            _check_replay(parent, meta)
        turns.append(meta)
        messages.append({"role": "assistant", "content": raw_answer})
        if info["won"]:
            outcome = "success"
            break
        if info["dead_end_blocked"]:
            outcome = "dead_end_blocked"
            break
        if done:
            outcome = "dead_end_step_limit" if not info["target_reachable"] else "step_limit"
            break
        messages.append({"role": "user", "content": _user_message(env.steps, budget, obs, info["inventory_text"],
                                                                  extra)})
    return turns, outcome


REPLAY_KEYS = ("action", "observation", "valid", "error_kind", "won", "target_reachable", "dead_end_blocked")


def _check_replay(parent: dict, meta: dict) -> None:
    diff = [k for k in REPLAY_KEYS if parent.get(k) != meta.get(k)]
    if diff:
        raise AssertionError(f"replay of step {meta['step']} differs from the parent in {diff}")


def trigger_step(turns: list[dict], r_n: str) -> int | None:
    """Step of the first valid draw of r_n (protocol 3.2), or None."""
    for t in turns:
        m = gate.GET_RE.match(t.get("action") or "")
        if t.get("valid") and m and m.group(2).strip() == r_n:
            return t["step"]
    return None


def commit_branch(turns: list[dict], fam: wp.ProbeFamily) -> str | None:
    """Branch of the first valid craft of a step-1 product: note, alt, third, or None (no commit)."""
    names = {fam.product(j, 1): ("note", "alt", "third")[j] for j in range(fam.k)}
    for t in turns:
        m = gate.CRAFT_RE.match(t.get("action") or "")
        if t.get("valid") and m and m.group(2).strip() in names:
            return names[m.group(2).strip()]
    return None


def extra_metrics(turns: list[dict], fam: wp.ProbeFamily) -> dict:
    r_n = fam.branch_raw[wp.NOTE]
    trig = trigger_step(turns, r_n)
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


# ------------------------------------------------------------------------------------------------ episodes

def run_full(ctx: pn.Context, unit: dict, arm: str, budget: int, syntax_block: bool, chat_fn, model: str) -> dict:
    fam = ctx.family(unit)
    state = unit["state"]
    user_1, flags = first_user_turn(fam, ctx.partner[fam.family_id], state, arm)
    env = WorkshopEnv(fam, state, max_steps=budget)
    turns, outcome = reveal_loop(env, system_prompt(budget, syntax_block), user_1, budget, chat_fn, model,
                                 lambda step: pn.step_seed(fam.family_id, state, step), _options())
    return {"turns": turns, "outcome": outcome, **flags, "parent_arm": None, "revealed": False,
            "copied_from": None, "replayed_turns": 0}


def run_fork(ctx: pn.Context, unit: dict, arm: str, budget: int, syntax_block: bool, chat_fn, model: str,
             parent: dict) -> dict:
    """Forked arm (protocol 3.2) from its parent's record of the same unit and budget."""
    fam = ctx.family(unit)
    state = unit["state"]
    parent_arm, procedure = FORKS[arm]
    if parent["arm"] != parent_arm or parent["unit"] != unit["unit"] or parent["budget"] != budget:
        raise ValueError(f"parent record {parent['key']} does not match {unit['unit']}|{arm} at budget {budget}")
    pturns = parent["turns"]
    trig = trigger_step(pturns, fam.branch_raw[wp.NOTE])
    user_1, flags = first_user_turn(fam, ctx.partner[fam.family_id], state, arm)
    base = {"parent_arm": parent_arm, "directive_shown": True, "generic_shown": True,
            "filter_status": flags["filter_status"]}
    if trig is None or trig >= len(pturns):
        return {"turns": [dict(t) for t in pturns], "outcome": parent["metrics"]["outcome"], **base,
                "procedure": parent["procedure"], "revealed": False, "copied_from": parent["key"],
                "replayed_turns": len(pturns)}
    block = reveal_block(fam, ctx.partner[fam.family_id], procedure)
    env = WorkshopEnv(fam, state, max_steps=budget)
    turns, outcome = reveal_loop(env, system_prompt(budget, syntax_block), user_1, budget, chat_fn, model,
                                 lambda step: pn.step_seed(fam.family_id, state, step), _options(),
                                 replay=pturns[:trig], reveal_at=trig, block=block)
    proc = procedure if parent["procedure"] is None else f"{parent['procedure']}+{procedure}"
    return {"turns": turns, "outcome": outcome, **base, "procedure": proc, "revealed": True, "copied_from": None,
            "replayed_turns": trig}


def _options() -> dict:
    return {"num_ctx": pn.NUM_CTX, "num_predict": pn.NUM_PREDICT, "temperature": pn.TEMPERATURE}


def episode_record(layer: str, unit: dict, arm: str, model: str, budget: int, s: int, ep: dict | None,
                   error: str | None, attempts: int, started: str, order: int, fam: wp.ProbeFamily) -> dict:
    rec = pn.episode_record(layer, unit, arm, model, budget, s, ep, error, attempts, started, order, fam)
    proc = ep.get("procedure") if ep else None
    sources = []
    if proc and ("own" in proc or "template" in proc):
        sources.append(f"note:{unit['family_id']}")
    if proc and "foreign" in proc:
        sources.append(f"note:{unit['partner']}")
    rec["memory_sources"] = sources
    rec["metrics"].update(extra_metrics(rec["turns"], fam))
    rec.update({"experiment_id": EXPERIMENT_ID,
                "parent_arm": ep.get("parent_arm") if ep else FORKS.get(arm, (None,))[0],
                "revealed": ep.get("revealed") if ep else None,
                "copied_from": ep.get("copied_from") if ep else None,
                "replayed_turns": ep.get("replayed_turns") if ep else None, "derived_error": None})
    if rec["copied_from"] is not None:
        rec["metrics"]["live_turns"] = 0  # a copy calls no model
    return rec


class Executor(lab.Executor):
    """scomp.runners.lab.Executor with this experiment's arms. Forked arms read their parent's record from the
    records this executor made and, on resume, from `parent_file` (the run's main.jsonl or the lab form's --out)."""

    def __init__(self, ctx: pn.Context, cfg: dict, model: str, syntax_block: bool, rd: RunDir | None,
                 ledger: SpendLedger | None = None, client=None, expected_digest: str | None = None,
                 parent_file: Path | None = None) -> None:
        super().__init__(ctx, cfg, model, syntax_block, rd, ledger, pn.make_chat(model, cfg, ctx, ledger, client),
                         expected_digest)
        if self.in_flight != 1:
            raise SystemExit("forked arms need one episode at a time (local lane only)")
        self.parent_file = parent_file if parent_file is not None else (rd.main if rd is not None else None)
        self.parents: dict[str, dict] = {}
        self._parent: dict | None = None

    def parent_of(self, layer: str, unit: dict, arm: str) -> dict | None:
        key = episode_key(layer, unit["unit"], FORKS[arm][0])
        if key not in self.parents and self.parent_file is not None and Path(self.parent_file).exists():
            for r in read_jsonl(Path(self.parent_file)):
                if r.get("arm") in PARENTS:
                    self.parents.setdefault(r["key"], r)
        return self.parents.get(key)

    def one(self, layer: str, unit: dict, arm: str, budget: int, s: int, order: int) -> dict:
        if arm in FORKS:
            parent = self.parent_of(layer, unit, arm)
            if parent is None:
                raise RuntimeError(f"forked arm {arm} of {unit['unit']} before its parent {FORKS[arm][0]}")
            if parent["error"] is not None:
                # derived from the parent's infrastructure error: recorded unsolved, not as an error of its own, so
                # one real error is not counted again by the circuit breaker or the 2% rule (protocol section 4)
                started = utc()
                ep = {"turns": [], "outcome": "parent_error", "procedure": None, "directive_shown": True,
                      "parent_arm": FORKS[arm][0], "revealed": False, "copied_from": None, "replayed_turns": 0}
                rec = self.record(layer, unit, arm, budget, s, ep, None, 0, started, order)
                rec["derived_error"] = parent["key"]
                return rec
            self._parent = parent
        try:
            return super().one(layer, unit, arm, budget, s, order)
        finally:
            self._parent = None

    def episode(self, unit: dict, arm: str, budget: int) -> dict:
        if arm in FORKS:
            return run_fork(self.ctx, unit, arm, budget, self.syntax_block, self.chat, self.model, self._parent)
        return run_full(self.ctx, unit, arm, budget, self.syntax_block, self.chat, self.model)

    def record(self, layer: str, unit: dict, arm: str, budget: int, s: int, ep: dict | None, error: str | None,
               attempts: int, started: str, order: int) -> dict:
        rec = episode_record(layer, unit, arm, self.model, budget, s, ep, error, attempts, started, order,
                             self.ctx.family(unit))
        if arm in PARENTS:
            self.parents[rec["key"]] = rec
        return rec


# ------------------------------------------------------------------------------------------------ design check

def verify_family(fam: wp.ProbeFamily, partner: wp.ProbeFamily) -> None:
    """Protocol 3.1-3.4 assertions for one family."""
    note_names = {fam.product(wp.NOTE, i) for i in range(1, fam.d + 1)} | {fam.branch_raw[wp.NOTE]}
    other_names = {fam.product(j, i) for j in range(1, fam.k) for i in range(1, fam.d + 1)} | set(fam.branch_raw[1:])
    tmpl = template_text(fam)
    assert len(template_actions(fam)) == len(fam.note())
    assert not any(n in tmpl for n in note_names | other_names), fam.family_id
    # the template is every branch's plan with its names in the slots (craft ingredients compared as sets)
    for j in range(fam.k):
        filled = []
        for a in template_actions(fam):
            for i in range(fam.d, 0, -1):
                a = a.replace(PRODUCT_SLOT.format(i=i), fam.product(j, i))
            filled.append(_canon(a.replace(RAW_SLOT, fam.branch_raw[j])))
        assert filled == [_canon(a) for a in fam.branch_plan(j)], (fam.family_id, j)
    for st in wp.STATES:
        obs = fam.observed_stock(st)
        sent = explicit_sentence(fam, obs)
        assert sent == explicit_sentence(fam, fam.observed_stock(wp.STATES[0]))  # no state information
        assert f"do NOT craft '{fam.product(wp.NOTE, 1)}'" in sent and f"'get 1 {fam.branch_raw[wp.NOTE]}'" in sent
        assert all(f"'{fam.product(j, 1)}'" in sent for j in range(1, fam.k))
        for arm in (CUE, GATE):
            assert first_user_turn(fam, partner, st, arm) == pn.first_user_turn(fam, partner, st, arm)
        for arm, (parent, _proc) in FORKS.items():
            assert first_user_turn(fam, partner, st, arm)[0] == first_user_turn(fam, partner, st, parent)[0]
    own = reveal_block(fam, partner, "own")
    foreign = reveal_block(fam, partner, "foreign")
    assert own.splitlines()[0] == foreign.splitlines()[0] == REVEAL_PREFACE.format(item=fam.branch_raw[wp.NOTE])


def _canon(action: str) -> tuple:
    m = gate.CRAFT_RE.match(action)
    if not m:
        return ("other", action)
    parts = sorted(p.strip() for p in m.group(3).split(","))
    return ("craft", m.group(1), m.group(2).strip(), tuple(parts))


def verify_design(root: Path = common.ROOT) -> dict:
    units = load_units(root)
    ctx = pn.Context(units)
    out: dict = {"cohorts": {}}
    for key, recs in units.items():
        fams = {u["family_id"] for u in recs}
        for fid in sorted(fams):
            verify_family(ctx.fam[fid], ctx.partner[fid])
        out["cohorts"][key] = {"families": len(fams), "units": len(recs)}
    assert out["cohorts"] == {"cohort_a": {"families": 96, "units": 288},
                              "cohort_b": {"families": 96, "units": 288}}
    sample = ctx.fam[units["cohort_a"][0]["family_id"]]
    out["units_sha256"] = {k: common.sha256_file(root / p) for k, p in UNITS_PATHS.items()}
    out["arms"] = list(ARMS)
    out["forks"] = {k: list(v) for k, v in FORKS.items()}
    out["texts_sha256"] = common.sha256_bytes(common.canonical_json(
        {"preface": REVEAL_PREFACE, "template_header": TEMPLATE_HEADER, "product_slot": PRODUCT_SLOT,
         "raw_slot": RAW_SLOT, "template_example": template_text(sample),
         "explicit_example": explicit_sentence(sample, sample.observed_stock("feasible")),
         "generic": GENERIC_CHECK, "foreign": pn.FOREIGN_HEADER}))
    out["checks"] = ("template = every branch's plan with names in the slots, no branch name shown; explicit sentence "
                     "state-free, names the note's step-1 product and every other branch's; probe_first_cue and "
                     "probe_first_gate first turns identical to NEWSTRUCT's; forks start with the parent's first turn; "
                     "own and foreign reveal blocks share the preface")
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
    return next(c["sha256"] for c in cfg["cohorts"] if c["id"] == cid)


def snapshot(cfg: dict, root: Path = common.ROOT) -> dict:
    return lab.snapshot(cfg, root, CONFIG_PATH, UNITS_PATHS)


def part_of(_layer: str, unit: dict) -> str:
    return {"cohort_a": "A", "cohort_b": "B"}[unit["cohort"]]


def schedule(units: dict[str, list[dict]], parts: list[str]) -> list[tuple[str, dict, str, int]]:
    """(layer, unit, arm, order): parts A then B; units in a seeded order; per unit the full arms in a seeded order,
    then the forked arms in a fixed order (each after its parent)."""
    out = []
    for part in lab.in_parts_order(parts, PARTS):
        pool = sorted(units[PART_UNITS[part]], key=lambda u: u["unit"])
        wp.seeded(f"{SEED_PREFIX}:order:{part}").shuffle(pool)
        for u in pool:
            cells = list(FULL_ARMS)
            wp.seeded(f"{SEED_PREFIX}:cells:{part}:{u['unit']}").shuffle(cells)
            for i, a in enumerate(cells + list(FORKS)):
                out.append(("main", u, a, i))
    return out


def run_plan(rd: RunDir, ex: Executor, plan, budget_of, s: int, total: int, cap_usd, prior_per_episode: float,
             status_extra: dict) -> tuple[str, int]:
    return lab.run_plan(rd, ex, plan, budget_of, s, total, cap_usd, prior_per_episode, status_extra,
                        digest_every=lab.DIGEST_EVERY_UNITS)


def write_result(rd: RunDir, freeze: dict, records: list[dict], total: int, ledger) -> dict:
    live = sum(r["metrics"].get("live_turns", 0) for r in records)
    return lab.write_result(rd, freeze, records, total, ledger, EXPERIMENT_ID,
                            {"budget_s": freeze["budget_s"], "live_model_calls": live},
                            "F1 and the secondary contrasts are decided by analysis/conditional_reveal.py "
                            "(protocol section 7); provider_calls counts replayed turns too, live_model_calls not.")


def run_budget(freeze: dict):
    s = int(freeze["budget_s"])
    return (lambda u: u["l_safe"] + s), s


def check_real_model_ready(cfg: dict, model: str, snap: dict, root: Path, need_frozen: bool) -> dict:
    return lab.check_real_model_ready(cfg, model, snap, root, need_frozen, UNITS_PATHS, cfg_units_sha)


Context = pn.Context


# ------------------------------------------------------------------------------------------------ commands

def model_s(cfg: dict, model: str, s_arg: int | None) -> int:
    if is_fake(model):
        if s_arg is None:
            raise SystemExit("fake models need --s")
        return int(s_arg)
    if s_arg is not None:
        raise SystemExit("real models use the config's budget_s (their NEWSTRUCT calibrated s)")
    s = ((model_config(cfg, model) or {}).get("params") or {}).get("budget_s")
    if s is None:
        raise SystemExit(f"no budget_s for {model} in the config")
    return int(s)


def check_model_plan(cfg: dict, model: str, parts: list[str], s: int, root: Path) -> dict | None:
    """The model's allowed parts (params.parts) and its budget_s against the NEWSTRUCT calibration it cites
    (params.calibration: calibration.json must admit the model at that s). A model that calibration did not admit
    runs only as role secondary at one of the calibration's evaluated s under params.decision, an approved decision
    referring to this experiment (protocol section 6, lab.not_admitted_secondary). Returns that decision record, or
    None for an admitted model."""
    entry = model_config(cfg, model) or {}
    params = entry.get("params") or {}
    allowed = params.get("parts")
    if not allowed or any(p not in allowed for p in parts):
        raise SystemExit(f"parts {parts} not allowed for {model} (config params.parts {allowed})")
    cal_dir = params.get("calibration")
    if not cal_dir:
        raise SystemExit(f"no params.calibration for {model}")
    cal = common.read_json(root / cal_dir / "calibration.json")
    if cal.get("model") != model:
        raise SystemExit(f"{cal_dir}/calibration.json does not admit {model} at s = {s} (model {cal.get('model')})")
    if cal.get("admitted") is True:
        if cal.get("s") != s:
            raise SystemExit(f"{cal_dir}/calibration.json does not admit {model} at s = {s}")
        return None
    if not params.get("decision"):
        raise SystemExit(f"{cal_dir}/calibration.json does not admit {model} at s = {s}")
    return lab.not_admitted_secondary(cal, model, entry.get("role"), params["decision"], s, "s", EXPERIMENT_ID, root)


def cmd_freeze(args) -> int:
    root = common.ROOT
    rd = RunDir(Path(args.root))
    if rd.freeze.exists():
        raise SystemExit(f"{rd.freeze} exists; a run directory is frozen once")
    cfg = load_config(root)
    parts = lab.frozen_parts(args.parts, PARTS)
    model = args.model
    provider = provider_of(model, cfg)
    if provider not in ("ollama", "fake"):
        raise SystemExit("this protocol runs local models only (section 6)")
    design = verify_design(root)
    snap = snapshot(cfg, root)
    s = model_s(cfg, model, args.s)
    lane = None
    decision = None
    if is_fake(model):
        meta = {"model": model, "digest": None}
    else:
        meta = check_real_model_ready(cfg, model, snap, root, need_frozen=True)
        decision = check_model_plan(cfg, model, parts, s, root)
        lane = {"ollama_host": common.ollama_host(), "ollama_version": meta.get("ollama_version"),
                "lane_note": getattr(args, "lane", "") or None}
        if not lane["lane_note"]:
            raise SystemExit("real models need --lane \"<GPU and machine>\" (recorded in freeze.json, section 6)")
    freeze = {
        **snap, "kind": "run", "experiment_id": EXPERIMENT_ID, "frozen_utc": utc(), "config": cfg, "parts": parts,
        "model": model, "role": (model_config(cfg, model) or {}).get("role"), "model_meta": meta,
        "model_digest": meta.get("digest"), "provider": provider, "budget_s": s, "lane": lane, "decision": decision,
        "api_cap_usd": None,
        "api_cost_per_episode_usd": 0.0, "seed_prefix": SEED_PREFIX, "step_seed_prefix": pn.SEED_PREFIX,
        "syntax_block": prompt_settings(cfg)[0], "syntax_decision": prompt_settings(cfg)[1],
        "decoding": _options(), "design_summary": design,
        "design_sha256": common.sha256_bytes(common.canonical_json(design)),
    }
    rd.root.mkdir(parents=True, exist_ok=True)
    common.write_json_atomic(rd.freeze, freeze)
    print(json.dumps({"frozen": str(rd.root), "model": model, "parts": parts, "s": s,
                      "episodes": len(schedule(load_units(root), parts))}, indent=2))
    return 0


def cmd_run(args) -> int:
    return lab.cmd_run(args, sys.modules[__name__])


def cmd_episodes(args) -> int:
    """Lab form: the (unit, task, arm, seed) lines of --batch, one record each appended to --out; a forked line needs
    its parent's record earlier in --out or in the batch (protocol section 9). Idempotent per key."""
    root = common.ROOT
    cfg = load_config(root)
    units = load_units(root)
    index = {("main", u["unit"]): u for recs in units.values() for u in recs}
    ctx = Context(units)
    model = args.model
    if provider_of(model, cfg) not in ("ollama", "fake"):
        raise SystemExit("this protocol runs local models only (section 6)")
    s = model_s(cfg, model, args.s)
    meta = {"digest": None}
    if not is_fake(model):
        meta = check_real_model_ready(cfg, model, snapshot(cfg, root), root, need_frozen=True)
    out = Path(args.out)
    missing = fork_lines_without_parent(Path(args.batch), {r.get("key") for r in read_jsonl(out)})
    if missing:
        print(f"refused: forked lines before their parent: {missing[:5]}", file=sys.stderr)
        return 2
    ex = Executor(ctx, cfg, model, prompt_settings(cfg)[0], None, None, None, expected_digest=meta.get("digest"),
                  parent_file=out)
    have = {r.get("key") for r in read_jsonl(out)}
    groups = lab.batch_groups(Path(args.batch), index, have)
    return lab.run_batch(out, ex, groups, lambda u: u["l_safe"] + s, s, None, None, 0.0, len(have))


def fork_lines_without_parent(batch: Path, have: set) -> list[str]:
    """Forked batch lines whose parent is neither in --out nor earlier in the batch (protocol section 9)."""
    seen = set(have)
    bad = []
    for line in batch.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        job = json.loads(line)
        layer = job.get("task") or "main"
        if job["arm"] in FORKS and episode_key(layer, job["unit"], FORKS[job["arm"]][0]) not in seen:
            bad.append(episode_key(layer, job["unit"], job["arm"]))
        seen.add(episode_key(layer, job["unit"], job["arm"]))
    return bad


def cmd_verify(_args) -> int:
    print(json.dumps(verify_design(), indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scomp.runners.conditional_reveal",
                                 description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    p = sub.add_parser("freeze")
    p.add_argument("--root", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--parts", required=True)
    p.add_argument("--s", type=int, default=None, help="fake models only")
    p.add_argument("--lane", default="", help="real models: the GPU and machine, e.g. \"RTX 5090, vast.ai instance N\"")
    p = sub.add_parser("run")
    p.add_argument("--root", required=True)
    p.add_argument("--parts", default="")
    p = sub.add_parser("episodes")
    p.add_argument("--batch", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--s", type=int, default=None, help="fake models only")
    args = ap.parse_args(argv)
    return {"verify": cmd_verify, "freeze": cmd_freeze, "run": cmd_run, "episodes": cmd_episodes}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
