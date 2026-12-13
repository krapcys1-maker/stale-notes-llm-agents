"""SCOMP-LIST-ORDER runner (protocol docs/protocols/SCOMP-LIST-ORDER.md, config configs/SCOMP-LIST-ORDER.yaml).

Commands (repository root as working directory):
    python -m scomp.runners.list_order units              # (re)write the two units files; no model call
    python -m scomp.runners.list_order verify
    python -m scomp.runners.list_order freeze --root <run-dir> --model <tag> --set main|cal --lane "<GPU and machine>"
    python -m scomp.runners.list_order freeze --root <run-dir> --model fake:<policy> --set main|cal [--families n]
    python -m scomp.runners.list_order run --root <run-dir>
    python -m scomp.runners.list_order episodes --batch <batch.jsonl> --out <out.jsonl> --model <tag> [--set cal]

Exit codes as in `scomp.runners.newstruct_budget` (0 done or paused by a STOP file; 2 failed, resume with the same
command).

Does the order in which the alternatives are listed move the agent's first irreversible commit, with names, stock and
recipes held fixed? Two lists (`gate_explicit`: the other branches' first products; `probe_first_symmetric`: every
branch's raw item), each with the viable alternative listed first or second, on fresh three-branch stale units
(`scomp.envs.workshop_order`). Each arm's first turn is the frozen arm's text with only those two names exchanged.
Simulator, episode loop, executor, records, budget (generous level, 2d + 11) and decoding are
SCOMP-NEWSTRUCT-BUDGET's, imported unchanged.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from scomp.envs import workshop_hard as wh
from scomp.envs import workshop_order as wo
from scomp.envs import workshop_probe as wp
from scomp.envs import workshop_transfer as wt
from scomp.envs.workshop_2hop import WorkshopEnv
from scomp.runners import common, lab
from scomp.runners import conditional_reveal as cr
from scomp.runners import newstruct_budget as nb
from scomp.runners import probe_newstruct as pn
from scomp.runners.common import RunDir, read_json, read_jsonl, utc
from scomp.runners.lab import episode_key, is_fake, model_config, prompt_settings, provider_of, system_prompt

EXPERIMENT_ID = "SCOMP-LIST-ORDER"
CONFIG_PATH = "configs/SCOMP-LIST-ORDER.yaml"
MAIN, CAL = "main", "cal"
UNIT_SETS = {MAIN: "order_main", CAL: "order_cal"}
UNITS_PATHS = {MAIN: "configs/units/SCOMP-LIST-ORDER.units.jsonl",
               CAL: "configs/units/SCOMP-LIST-ORDER.cal.units.jsonl"}
SEED_PREFIX = "scomp-list-order"  # unit and arm order only; per-step seeds are NEWSTRUCT's
EST_USD_PER_EPISODE = 0.0
PROVIDERS = ("fake", "ollama")  # local models only

PART = "O"
LEVEL = nb.GEN
EF, ES = "gate_explicit_vfirst", "gate_explicit_vsecond"
SF, SS = "symmetric_vfirst", "symmetric_vsecond"
ARMS = (EF, ES, SF, SS)
# arm -> (frozen arm whose text it permutes, is the viable alternative listed first)
ARM_SPEC = {EF: (nb.EXPLICIT, True), ES: (nb.EXPLICIT, False), SF: (nb.SYMMETRIC, True), SS: (nb.SYMMETRIC, False)}


# ------------------------------------------------------------------------------------------------ the arms

def reorder(fam: wp.ProbeFamily, arm: str, text: str) -> str:
    """The frozen arm's first turn with the two remaining alternatives in this arm's order. Nothing else changes: the
    list, which the frozen arm sorts by name, is replaced once."""
    base_arm, viable_first = ARM_SPEC[arm]
    if base_arm == nb.EXPLICIT:
        viable, dead = fam.product(wp.ALT, 1), fam.product(wp.THIRD, 1)
        old = " or ".join(f"'{x}'" for x in sorted((viable, dead)))
        pair = (viable, dead) if viable_first else (dead, viable)
        new = " or ".join(f"'{x}'" for x in pair)
    else:
        note, viable, dead = fam.branch_raw
        items = sorted(fam.branch_raw)
        old = ", ".join(f"'{x}'" for x in items)
        others = iter((viable, dead) if viable_first else (dead, viable))
        # the stored branch's item keeps its sorted position; only the two others are exchanged
        new = ", ".join(f"'{x if x == note else next(others)}'" for x in items)
    if text.count(old) != 1:
        raise AssertionError(f"{fam.family_id}/{arm}: the list {old} occurs {text.count(old)} times")
    return text.replace(old, new)


def first_user_turn(fam: wp.ProbeFamily, partner: wp.ProbeFamily, state: str, arm: str) -> tuple[str, dict]:
    if arm not in ARM_SPEC:
        raise ValueError(f"unknown arm {arm!r}")
    if state not in wo.STATES:
        raise ValueError(f"{EXPERIMENT_ID} runs note-infeasible states only, not {state!r}")
    text, flags = nb.first_user_turn(fam, partner, state, ARM_SPEC[arm][0])
    return reorder(fam, arm, text), flags


def run_episode(ctx, unit: dict, arm: str, budget: int, syntax_block: bool, chat_fn, model: str,
                options: dict) -> dict:
    """`nb.run_full` with this experiment's first turn."""
    fam = ctx.family(unit)
    state = unit["state"]
    user_1, flags = first_user_turn(fam, ctx.partner[fam.family_id], state, arm)
    env = WorkshopEnv(fam, state, max_steps=budget)
    turns, outcome = cr.reveal_loop(env, system_prompt(budget, syntax_block), user_1, budget, chat_fn, model,
                                    nb.seed_fn(unit, fam), options)
    return {"turns": turns, "outcome": outcome, **flags, "parent_arm": None, "revealed": False,
            "copied_from": None, "replayed_turns": 0}


# ------------------------------------------------------------------------------------------------ units, schedule

def build_units() -> dict[str, list[dict]]:
    main, cal = wo.generate()
    return {MAIN: wo.unit_records(main), CAL: wo.unit_records(cal)}


def units_text(records: list[dict]) -> str:
    return "".join(json.dumps(r, sort_keys=True) + "\n" for r in records)


def load_units(which: str, root: Path = common.ROOT) -> list[dict]:
    return read_jsonl(root / UNITS_PATHS[which])


def plan_of(cfg: dict, model: str) -> tuple[list[str], list[int]]:
    """The arms and the blocks of families a model runs on the main set (config params)."""
    mcfg = model_config(cfg, model)
    if mcfg is None:
        if is_fake(model):
            return list(ARMS), list(wo.BLOCKS)
        raise SystemExit(f"model {model} is not in the config")
    params = mcfg.get("params") or {}
    arms, blocks = list(params["arms"]), [int(b) for b in params["blocks"]]
    assert set(arms) <= set(ARMS) and set(blocks) <= set(wo.BLOCKS), (arms, blocks)
    return arms, blocks


def run_units(units: list[dict], which: str, blocks: list[int], families: list[str] | None = None) -> list[dict]:
    pool = [u for u in units if which == CAL or u["block"] in blocks]
    if families is None:
        return pool
    keep = set(families)
    return [u for u in pool if u["family_id"] in keep]


def schedule(pool: list[dict], arms: list[str]) -> list[tuple[str, dict, str, int]]:
    """(level, leveled unit, arm, order): units in a seeded order, per unit the arms in a seeded order, each unit one
    consecutive group (so a pause never splits a pair)."""
    out = []
    units = sorted(pool, key=lambda u: u["unit"])
    wp.seeded(f"{SEED_PREFIX}:order").shuffle(units)
    for u in units:
        order = list(arms)
        wp.seeded(f"{SEED_PREFIX}:arms:{u['unit']}").shuffle(order)
        for i, a in enumerate(order):
            out.append((LEVEL, dict(nb.leveled(u, LEVEL), part=PART), a, i))
    return out


def episode_record(layer: str, unit: dict, arm: str, model: str, budget: int, s: int, ep: dict | None,
                   error: str | None, attempts: int, started: str, order: int, fam, options: dict) -> dict:
    rec = nb.episode_record(layer, unit, arm, model, budget, s, ep, error, attempts, started, order, fam, options)
    base_arm, viable_first = ARM_SPEC[arm]
    rec.update({"experiment_id": EXPERIMENT_ID, "part": PART, "unit_set": unit["cohort"], "block": unit["block"],
                "list": "gate_explicit" if base_arm == nb.EXPLICIT else "symmetric",
                "listed": wo.FIRST if viable_first else wo.SECOND, "product_order": unit["product_order"],
                "item_order": unit["item_order"], "note_pos": unit["note_pos"], "distractor": unit["distractor"]})
    return rec


class Executor(nb.Executor):
    """SCOMP-NEWSTRUCT-BUDGET's executor (Ollama chat or NEWSTRUCT's fake policies) with this experiment's arms."""

    def __init__(self, *args, **kw) -> None:
        super().__init__(*args, unit_set=nb.NEWSTRUCT_SET, **kw)

    def episode(self, unit: dict, arm: str, budget: int) -> dict:
        return run_episode(self.ctx, unit, arm, budget, self.syntax_block, self.chat, self.model, self.options)

    def record(self, layer: str, unit: dict, arm: str, budget: int, s: int, ep: dict | None, error: str | None,
               attempts: int, started: str, order: int) -> dict:
        return episode_record(layer, unit, arm, self.model, budget, s, ep, error, attempts, started, order,
                              self.ctx.family(unit), self.options)


def write_result(rd: RunDir, freeze: dict, records: list[dict], total: int, ledger) -> dict:
    live = sum(r["metrics"].get("live_turns", 0) for r in records)
    return lab.write_result(rd, freeze, records, total, ledger, EXPERIMENT_ID,
                            {"budget_s": freeze["budget_s"], "s_gen": nb.S_GEN, "live_model_calls": live,
                             "unit_set": freeze["units_set"], "set": freeze["set"],
                             "decoding": freeze.get("decoding")},
                            "H24 and H25 are decided by analysis/list_order.py over both models.")


def snapshot(cfg: dict, root: Path = common.ROOT) -> dict:
    return lab.snapshot(cfg, root, CONFIG_PATH, {UNIT_SETS[w]: p for w, p in UNITS_PATHS.items()})


def run_module(freeze: dict) -> SimpleNamespace:
    which, arms = freeze["set"], freeze["arms"]
    return SimpleNamespace(
        snapshot=snapshot,
        load_units=lambda root=common.ROOT: {"run": run_units(load_units(which, root), which, freeze["blocks"],
                                                              freeze["families"])},
        schedule=lambda units, _parts: schedule(units["run"], arms), part_of=lambda _l, u: u["part"],
        Context=nb.Context, Executor=Executor, run_plan=nb.run_plan, write_result=write_result,
        run_budget=nb.run_budget, EST_USD_PER_EPISODE=EST_USD_PER_EPISODE)


# ------------------------------------------------------------------------------------------------ design check

def earlier_words() -> set[str]:
    out: set[str] = set()
    for words in (wp.WORDS, wh.WORDS, wt.WORDS):
        for pools in words.values():
            for pool in pools.values():
                out.update(w for name in pool for w in name.split())
    return out


def factors_of(fam: wp.ProbeFamily) -> dict:
    """The balanced factors read back from the family itself."""
    note, viable, dead = fam.branch_raw
    return {"product_order": wo.FIRST if fam.product(wp.ALT, 1) < fam.product(wp.THIRD, 1) else wo.SECOND,
            "item_order": wo.FIRST if viable < dead else wo.SECOND,
            "note_pos": sorted(fam.branch_raw).index(note), "distractor": fam.distractor}


def check_balance(units: list[dict], ctx) -> None:
    fams = {u["family_id"]: u for u in units}
    cells: dict[tuple, int] = {}
    positions: dict[tuple, int] = {}
    for fid, u in fams.items():
        got = factors_of(ctx.fam[fid])
        assert all(u[k] == v for k, v in got.items()), (fid, got)
        key = (u["block"], u["d"], u["product_order"], u["item_order"], u["distractor"])
        cells[key] = cells.get(key, 0) + 1
        positions[(u["block"], u["note_pos"])] = positions.get((u["block"], u["note_pos"]), 0) + 1
    n = len(wo.BLOCKS) * len(wo.DEPTHS)
    assert len(cells) == n * 8 and set(cells.values()) == {wo.PER_DEPTH // 8}, cells
    assert len(positions) == 3 * len(wo.BLOCKS) and set(positions.values()) == {wo.PER_DEPTH}, positions


def verify_design(root: Path = common.ROOT) -> dict:
    wo.check_words(earlier_words())
    built = build_units()
    prompts: dict[str, str] = {}
    out: dict = {"arms": list(ARMS), "level": LEVEL}
    for which in (MAIN, CAL):
        path = root / UNITS_PATHS[which]
        units = load_units(which, root)
        assert path.read_bytes() == units_text(built[which]).encode("utf-8"), f"{path} differs from the generator"
        ctx = nb.Context({"run": units})
        fams = {u["family_id"] for u in units}
        assert len(units) == 2 * len(fams)
        assert len(fams) == (96 if which == MAIN else 6), len(fams)
        for u in units:
            fam, partner, st = ctx.family(u), ctx.partner[u["family_id"]], u["state"]
            assert fam.k == 3 and st in wo.STATES and fam.feasible_branch(st) == wp.ALT
            assert u["l_safe"] == fam.l_safe(st) == 2 * fam.d + 3
            env = WorkshopEnv(fam, st, max_steps=nb.budget_of(nb.leveled(u, LEVEL), 0))
            env.reset()
            for act in fam.safe_plan(st):
                env.step(act)
            assert env.won
            turns = {a: first_user_turn(fam, partner, st, a)[0] for a in ARMS}
            for first, second in ((EF, ES), (SF, SS)):
                frozen = nb.first_user_turn(fam, partner, st, ARM_SPEC[first][0])[0]
                assert turns[first] != turns[second] and len(turns[first]) == len(turns[second])
                assert [turns[first], turns[second]].count(frozen) == 1  # one arm of each pair is the frozen text
                assert sorted(turns[first]) == sorted(turns[second])
            prompts.update({f"{u['unit']}|{a}": t for a, t in turns.items()})
        if which == MAIN:
            check_balance(units, ctx)
        out[which] = {"units_file": UNITS_PATHS[which], "units_sha256": common.sha256_file(path),
                      "families": len(fams), "units": len(units)}
    out["prompts_sha256"] = common.sha256_bytes(common.canonical_json(prompts))
    out["budgets"] = {f"d{d}": 2 * d + 3 + nb.S_GEN for d in wo.DEPTHS}
    return out


def design_sha256(root: Path = common.ROOT) -> str:
    return common.sha256_bytes(common.canonical_json(verify_design(root)))


def load_config(root: Path = common.ROOT) -> dict:
    import yaml
    return yaml.safe_load((root / CONFIG_PATH).read_text(encoding="utf-8"))


def check_provider(cfg: dict, model: str) -> str:
    prov = provider_of(model, cfg)
    if prov not in PROVIDERS:
        raise SystemExit(f"{EXPERIMENT_ID}: provider {prov!r} of {model} is refused (local models only)")
    return prov


def cfg_units_sha(cfg: dict, unit_set: str) -> str | None:
    if unit_set == UNIT_SETS[MAIN]:
        return cfg["units"]["sha256"]
    return next(c["sha256"] for c in cfg["cohorts"] if c["id"] == unit_set)


def real_model_meta(cfg: dict, model: str, snap: dict, root: Path) -> dict:
    """Frozen config, pins, clean tree, units hashes and the installed digest (no model call, no model load)."""
    return lab.check_real_model_ready(cfg, model, snap, root, True,
                                      {UNIT_SETS[w]: p for w, p in UNITS_PATHS.items()}, cfg_units_sha)


def cmd_freeze(args) -> int:
    root = common.ROOT
    rd = RunDir(Path(args.root))
    if rd.freeze.exists():
        raise SystemExit(f"{rd.freeze} exists; a run directory is frozen once")
    cfg = load_config(root)
    model, which = args.model, args.set
    provider = check_provider(cfg, model)
    design = verify_design(root)
    snap = snapshot(cfg, root)
    arms, blocks = plan_of(cfg, model)
    units = load_units(which, root)
    families = sorted({u["family_id"] for u in run_units(units, which, blocks)})
    if is_fake(model):
        meta, lane = {"model": model, "digest": None}, None
        families = families[: args.families or 2]
    else:
        if args.families:
            raise SystemExit("--families is for fake models only")
        if not args.lane:
            raise SystemExit("local models need --lane \"<GPU and machine>\" (recorded in freeze.json)")
        meta = real_model_meta(cfg, model, snap, root)
        lane = {"ollama_host": common.ollama_host(), "ollama_version": meta.get("ollama_version"),
                "lane_note": args.lane}
    pool = run_units(units, which, blocks, families)
    freeze = {
        **snap, "kind": "run", "experiment_id": EXPERIMENT_ID, "frozen_utc": utc(), "config": cfg, "parts": [PART],
        "set": which, "arms": arms, "blocks": blocks, "model": model,
        "role": (model_config(cfg, model) or {}).get("role"), "model_meta": meta, "model_digest": meta.get("digest"),
        "provider": provider, "units_set": UNIT_SETS[which], "families": families, "budget_s": nb.S_GEN,
        "s_gen": nb.S_GEN, "lane": lane, "api_cap_usd": None, "api_cost_per_episode_usd": 0.0,
        "seed_prefix": SEED_PREFIX, "step_seed_prefix": pn.SEED_PREFIX,
        "syntax_block": prompt_settings(cfg)[0], "syntax_decision": prompt_settings(cfg)[1],
        "decoding": nb.options_for(cfg, model), "design_summary": design,
        "design_sha256": common.sha256_bytes(common.canonical_json(design)),
    }
    rd.root.mkdir(parents=True, exist_ok=True)
    common.write_json_atomic(rd.freeze, freeze)
    print(json.dumps({"frozen": str(rd.root), "model": model, "set": which, "families": len(families),
                      "arms": arms, "episodes": len(schedule(pool, arms))}, indent=2))
    return 0


def cmd_run(args) -> int:
    freeze = read_json(RunDir(Path(args.root)).freeze)
    if freeze.get("experiment_id") != EXPERIMENT_ID:
        raise SystemExit(f"{args.root} is not a {EXPERIMENT_ID} run directory")
    if freeze.get("design_sha256") != design_sha256():
        raise SystemExit("the run's frozen design hash differs from a fresh verify_design(): refused")
    host = (freeze.get("lane") or {}).get("ollama_host")
    if host is not None and host.rstrip("/") != common.ollama_host():
        raise SystemExit(f"frozen lane.ollama_host {host} differs from OLLAMA_HOST {common.ollama_host()}: refused")
    return lab.cmd_run(args, run_module(freeze))


def batch_problems(batch: Path, units: set[str], arms: list[str]) -> list[str]:
    bad, seen = [], set()
    for line in batch.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        job = json.loads(line)
        key = episode_key(job.get("task") or "", str(job.get("unit")), job.get("arm"))
        if job.get("unit") not in units:
            bad.append(f"{key}: unit not in this set")
        elif job.get("task") != LEVEL or job.get("arm") not in arms:
            bad.append(f"{key}: unknown level or arm")
        elif key in seen:
            bad.append(f"{key}: duplicate")
        seen.add(key)
    return bad


def cmd_episodes(args) -> int:
    """Lab form: the (unit, task, arm, seed) lines of --batch, `task` = "gen"; one record each appended to --out,
    idempotent per key."""
    root = common.ROOT
    cfg = load_config(root)
    model, which = args.model, args.set
    check_provider(cfg, model)
    arms, blocks = plan_of(cfg, model)
    pool = run_units(load_units(which, root), which, blocks)
    index = {(LEVEL, u["unit"]): dict(nb.leveled(u, LEVEL), part=PART) for u in pool}
    out = Path(args.out)
    have = {r.get("key") for r in read_jsonl(out)}
    bad = batch_problems(Path(args.batch), {u["unit"] for u in pool}, arms)
    if bad:
        print(f"refused: {bad[:5]}", file=sys.stderr)
        return 2
    meta = {"digest": None} if is_fake(model) else real_model_meta(cfg, model, snapshot(cfg, root), root)
    ex = Executor(nb.Context({"run": pool}), cfg, model, prompt_settings(cfg)[0], None, None, None,
                  expected_digest=meta.get("digest"), parent_file=out)
    groups = lab.batch_groups(Path(args.batch), index, have)
    return lab.run_batch(out, ex, groups, lambda u: nb.budget_of(u, nb.S_GEN), nb.S_GEN, None, None, 0.0, len(have))


def cmd_units(_args) -> int:
    for which, records in build_units().items():
        path = common.ROOT / UNITS_PATHS[which]
        path.write_bytes(units_text(records).encode("utf-8"))
        print(path, len(records), common.sha256_file(path))
    return 0


def cmd_verify(_args) -> int:
    print(json.dumps(verify_design(), indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scomp.runners.list_order", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("units")
    sub.add_parser("verify")
    p = sub.add_parser("freeze")
    p.add_argument("--root", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--set", choices=(MAIN, CAL), required=True)
    p.add_argument("--families", type=int, default=None, help="fake models only: the first n families")
    p.add_argument("--lane", default="", help="local models: the GPU and machine")
    p = sub.add_parser("run")
    p.add_argument("--root", required=True)
    p.add_argument("--parts", default="")
    p = sub.add_parser("episodes")
    p.add_argument("--batch", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--set", choices=(MAIN, CAL), default=MAIN)
    args = ap.parse_args(argv)
    return {"units": cmd_units, "verify": cmd_verify, "freeze": cmd_freeze, "run": cmd_run,
            "episodes": cmd_episodes}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
