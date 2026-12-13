"""SCOMP-NEWSTRUCT-CONFIRM-LOCAL runner (protocol docs/protocols/SCOMP-NEWSTRUCT-CONFIRM-LOCAL.md, config
configs/SCOMP-NEWSTRUCT-CONFIRM-LOCAL.yaml).

Commands (repository root as working directory):
    python -m scomp.runners.newstruct_confirm_local verify
    python -m scomp.runners.newstruct_confirm_local freeze --root <run-dir> --model <tag> --lane "<GPU and machine>"
    python -m scomp.runners.newstruct_confirm_local freeze --root <run-dir> --model fake:<policy> --s <s> [--per-cell m]
    python -m scomp.runners.newstruct_confirm_local run --root <run-dir>
    python -m scomp.runners.newstruct_confirm_local episodes --batch <batch.jsonl> --out <out.jsonl> --model <tag>

Exit codes as in `scomp.runners.newstruct_budget` (0 done or paused by a STOP file; 2 failed, resume with the same
command).

Gemma 4 12B and Qwen3.5 9B on the SCOMP-PROBE-NEWSTRUCT cohort B, the freshest NEWSTRUCT units for these models
(protocol section 2): five arms (none, generic_check, probe_first_gate, probe_first_symmetric,
generic_check_own_note) at both SCOMP-NEWSTRUCT-BUDGET levels, equal across a family's states (cal = 2d + 3 + s_cal,
gen = 2d + 3 + 8). Every mechanism is SCOMP-NEWSTRUCT-BUDGET's, imported unchanged (`first_user_turn`, `budget_of`,
`run_full`, `episode_record`, `decision_metrics`, `verify_family`, `Context`, `Executor`, `options_for`,
`check_model_plan`). New here: the unit set, one part `L`, the schedule, and refusals to run when the run's frozen
design hash differs from a fresh `verify_design()` or its frozen `lane.ollama_host` from the current OLLAMA_HOST.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from scomp.envs import workshop_probe as wp
from scomp.runners import common, lab
from scomp.runners import newstruct_budget as nb
from scomp.runners import probe_newstruct as pn
from scomp.runners.common import RunDir, read_json, read_jsonl, utc
from scomp.runners.lab import episode_key, is_fake, model_config, prompt_settings, provider_of

EXPERIMENT_ID = "SCOMP-NEWSTRUCT-CONFIRM-LOCAL"
CONFIG_PATH = "configs/SCOMP-NEWSTRUCT-CONFIRM-LOCAL.yaml"
UNIT_SET = "newstruct_b"
UNITS_PATH = pn.UNITS_PATHS["cohort_b"]
DISCOVERY_UNITS_PATH = pn.UNITS_PATHS["cohort_a"]  # the BUDGET units on which the symmetric reading was made
SEED_PREFIX = "scomp-newstruct-confirm-local"
EST_USD_PER_EPISODE = 0.0
PROVIDERS = ("fake", "ollama")  # local models only (protocol section 6)

PART = "L"
CAL, GEN = nb.CAL, nb.GEN
LEVELS = (CAL, GEN)
NONE, GENERIC, GATE, SYMMETRIC, OWN_NOTE = nb.NONE, nb.GENERIC, nb.GATE, nb.SYMMETRIC, nb.OWN_NOTE
ARMS = (NONE, GENERIC, GATE, SYMMETRIC, OWN_NOTE)
FAMILIES = 96
RECORDS = FAMILIES * 3 * len(ARMS) * len(LEVELS)  # 2,880 per model


def load_units(root: Path = common.ROOT) -> list[dict]:
    return read_jsonl(root / UNITS_PATH)


def select_families(units: list[dict], per_cell: int | None) -> list[str] | None:
    """Real models run every family (None). Fake runs: the first `per_cell` families of every (k, d) cell in a seeded
    order (prefix `scomp-newstruct-confirm-local:families`)."""
    if per_cell is None:
        return None
    cells: dict[str, list[str]] = {}
    for u in units:
        fams = cells.setdefault(u["cell"], [])
        if u["family_id"] not in fams:
            fams.append(u["family_id"])
    out = []
    for cell in sorted(cells):
        ids = sorted(cells[cell])
        wp.seeded(f"{SEED_PREFIX}:families:{cell}").shuffle(ids)
        out.extend(ids[:per_cell])
    return sorted(out)


def run_units(units: list[dict], families: list[str] | None) -> list[dict]:
    if families is None:
        return list(units)
    keep = set(families)
    return [u for u in units if u["family_id"] in keep]


def schedule(pool: list[dict], parts: list[str]) -> list[tuple[str, dict, str, int]]:
    """(level, leveled unit, arm, order): units in a seeded order, per unit the two levels in a seeded order, per level
    the five arms in a seeded order; each (level, unit) one consecutive group."""
    if list(parts) != [PART]:
        raise SystemExit(f"parts must be {PART}")
    out = []
    units = sorted(pool, key=lambda u: u["unit"])
    wp.seeded(f"{SEED_PREFIX}:order").shuffle(units)
    for u in units:
        lvs = list(LEVELS)
        wp.seeded(f"{SEED_PREFIX}:levels:{u['unit']}").shuffle(lvs)
        i = 0
        for lv in lvs:
            arms = list(ARMS)
            wp.seeded(f"{SEED_PREFIX}:cells:{lv}:{u['unit']}").shuffle(arms)
            for a in arms:
                out.append((lv, dict(nb.leveled(u, lv), part=PART), a, i))
                i += 1
    return out


def episode_record(layer: str, unit: dict, arm: str, model: str, budget: int, s_cal: int, ep: dict | None,
                   error: str | None, attempts: int, started: str, order: int, fam, options: dict) -> dict:
    rec = nb.episode_record(layer, unit, arm, model, budget, s_cal, ep, error, attempts, started, order, fam, options)
    rec.update({"experiment_id": EXPERIMENT_ID, "part": PART, "unit_set": UNIT_SET})
    return rec


class Executor(nb.Executor):
    """SCOMP-NEWSTRUCT-BUDGET's executor on the NEWSTRUCT units (Ollama chat or NEWSTRUCT's fake policies)."""

    def __init__(self, *args, **kw) -> None:
        super().__init__(*args, unit_set=nb.NEWSTRUCT_SET, **kw)

    def record(self, layer: str, unit: dict, arm: str, budget: int, s: int, ep: dict | None, error: str | None,
               attempts: int, started: str, order: int) -> dict:
        if arm not in ARMS:
            raise ValueError(f"arm {arm!r} is not in {EXPERIMENT_ID}")
        return episode_record(layer, unit, arm, self.model, budget, s, ep, error, attempts, started, order,
                              self.ctx.family(unit), self.options)


def write_result(rd: RunDir, freeze: dict, records: list[dict], total: int, ledger) -> dict:
    live = sum(r["metrics"].get("live_turns", 0) for r in records)
    return lab.write_result(rd, freeze, records, total, ledger, EXPERIMENT_ID,
                            {"budget_s": freeze["budget_s"], "s_gen": nb.S_GEN, "live_model_calls": live,
                             "unit_set": UNIT_SET, "decoding": freeze.get("decoding")},
                            "H23 is decided by analysis/newstruct_confirm_local.py over both models (protocol 7).")


def snapshot(cfg: dict, root: Path = common.ROOT) -> dict:
    return lab.snapshot(cfg, root, CONFIG_PATH, {UNIT_SET: UNITS_PATH})


def run_module(freeze: dict) -> SimpleNamespace:
    families = freeze.get("families")
    return SimpleNamespace(
        snapshot=snapshot,
        load_units=lambda root=common.ROOT: {"run": run_units(load_units(root), families)},
        schedule=lambda units, parts: schedule(units["run"], parts), part_of=lambda _l, u: u["part"],
        Context=nb.Context, Executor=Executor, run_plan=nb.run_plan, write_result=write_result,
        run_budget=nb.run_budget, EST_USD_PER_EPISODE=EST_USD_PER_EPISODE)


def verify_design(root: Path = common.ROOT) -> dict:
    units = load_units(root)
    ctx = nb.Context({"run": units})
    by_fam: dict[str, list[dict]] = defaultdict(list)
    for u in units:
        by_fam[u["family_id"]].append(u)
    assert len(by_fam) == FAMILIES and len(units) == 3 * FAMILIES, (len(by_fam), len(units))
    assert all(u["cohort"] == "cohort_b" and not nb.is_hard(u) for u in units)
    disc = read_jsonl(root / DISCOVERY_UNITS_PATH)
    assert not {u["family_id"] for u in disc} & set(by_fam), "cohort B shares families with cohort A"
    assert not ({json.dumps(u["spec"], sort_keys=True) for u in disc}
                & {json.dumps(u["spec"], sort_keys=True) for u in units}), "a cohort-B spec is in cohort A"
    for fid in sorted(by_fam):
        nb.verify_family(ctx.fam[fid], ctx.partner[fid], by_fam[fid], (0, 2, 4))
    sched = schedule(units, [PART])
    assert len(sched) == RECORDS, len(sched)
    sample = ctx.fam[units[0]["family_id"]]
    turns = {a: nb.first_user_turn(sample, ctx.partner[sample.family_id], "infeasible_unknown", a)[0] for a in ARMS}
    return {
        "units_file": UNITS_PATH, "units_sha256": common.sha256_file(root / UNITS_PATH), "families": len(by_fam),
        "units": len(units), "records": len(sched), "arms": list(ARMS), "levels": list(LEVELS),
        "budgets_by_d_s2": {lv: {f"d{d}": v for d, v in sorted({int(u["d"]): nb.budget_of(nb.leveled(u, lv), 2)
                                                                 for u in units}.items())} for lv in LEVELS},
        "texts_sha256": common.sha256_bytes(common.canonical_json(turns)),
        "checks": "96 families x 3 states, none shared with cohort A (ids and specs); SCOMP-NEWSTRUCT-BUDGET's "
                  "verify_family on every family; 30 records per family",
    }


def design_sha256(root: Path = common.ROOT) -> str:
    return common.sha256_bytes(common.canonical_json(verify_design(root)))


def load_config(root: Path = common.ROOT) -> dict:
    import yaml
    return yaml.safe_load((root / CONFIG_PATH).read_text(encoding="utf-8"))


def check_provider(cfg: dict, model: str) -> str:
    prov = provider_of(model, cfg)
    if prov not in PROVIDERS:
        raise SystemExit(f"{EXPERIMENT_ID}: provider {prov!r} of {model} is refused (local models only, protocol 6)")
    return prov


def model_s(cfg: dict, model: str, s_arg: int | None, root: Path) -> int:
    """Fake models: --s. Real models: params.budget_s, checked by SCOMP-NEWSTRUCT-BUDGET's `check_model_plan` against
    the model's cited NEWSTRUCT calibration (params.calibration, params.parts)."""
    if is_fake(model):
        if s_arg is None:
            raise SystemExit("fake models need --s")
        return int(s_arg)
    if s_arg is not None:
        raise SystemExit("real models use the config's params.budget_s")
    s = int(((model_config(cfg, model) or {}).get("params") or {})["budget_s"])
    nb.check_model_plan(cfg, model, [PART], s, root)
    return s


def cfg_units_sha(cfg: dict, _key: str) -> str | None:
    return cfg["units"]["sha256"]


def cmd_freeze(args) -> int:
    root = common.ROOT
    rd = RunDir(Path(args.root))
    if rd.freeze.exists():
        raise SystemExit(f"{rd.freeze} exists; a run directory is frozen once")
    cfg = load_config(root)
    model = args.model
    provider = check_provider(cfg, model)
    design = verify_design(root)
    snap = snapshot(cfg, root)
    s = model_s(cfg, model, args.s, root)
    units = load_units(root)
    if is_fake(model):
        meta, lane = {"model": model, "digest": None}, None
        families = select_families(units, args.per_cell or 1)
    else:
        if args.per_cell:
            raise SystemExit("--per-cell is for fake models only; real models run every family")
        if not args.lane:
            raise SystemExit("local models need --lane \"<GPU and machine>\" (recorded in freeze.json)")
        meta = lab.check_real_model_ready(cfg, model, snap, root, True, {UNIT_SET: UNITS_PATH}, cfg_units_sha)
        lane = {"ollama_host": common.ollama_host(), "ollama_version": meta.get("ollama_version"),
                "lane_note": args.lane}
        families = None
    pool = run_units(units, families)
    freeze = {
        **snap, "kind": "run", "experiment_id": EXPERIMENT_ID, "frozen_utc": utc(), "config": cfg, "parts": [PART],
        "model": model, "role": (model_config(cfg, model) or {}).get("role"), "model_meta": meta,
        "model_digest": meta.get("digest"), "provider": provider, "units_set": UNIT_SET,
        "families": sorted({u["family_id"] for u in pool}), "budget_s": s, "s_gen": nb.S_GEN,
        "budgets": nb.budget_table(pool, s), "lane": lane, "api_cap_usd": None, "api_cost_per_episode_usd": 0.0,
        "seed_prefix": SEED_PREFIX, "step_seed_prefix": pn.SEED_PREFIX,
        "syntax_block": prompt_settings(cfg)[0], "syntax_decision": prompt_settings(cfg)[1],
        "decoding": nb.options_for(cfg, model), "design_summary": design,
        "design_sha256": common.sha256_bytes(common.canonical_json(design)),
    }
    rd.root.mkdir(parents=True, exist_ok=True)
    common.write_json_atomic(rd.freeze, freeze)
    print(json.dumps({"frozen": str(rd.root), "model": model, "families": len(freeze["families"]), "s_cal": s,
                      "episodes": len(schedule(pool, [PART]))}, indent=2))
    return 0


def cmd_run(args) -> int:
    freeze = read_json(RunDir(Path(args.root)).freeze)
    if freeze.get("experiment_id") != EXPERIMENT_ID:
        raise SystemExit(f"{args.root} is not a {EXPERIMENT_ID} run directory")
    if freeze.get("design_sha256") != design_sha256():
        raise SystemExit("the run's frozen design hash differs from a fresh verify_design(): refused (protocol 5)")
    host = (freeze.get("lane") or {}).get("ollama_host")
    if host is not None and host.rstrip("/") != common.ollama_host():
        raise SystemExit(f"frozen lane.ollama_host {host} differs from OLLAMA_HOST {common.ollama_host()}: refused "
                         "(protocol 6; set OLLAMA_HOST to the frozen lane)")
    return lab.cmd_run(args, run_module(freeze))


def batch_problems(batch: Path, units: set[str]) -> list[str]:
    bad, seen = [], set()
    for line in batch.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        job = json.loads(line)
        key = episode_key(job.get("task") or "", str(job.get("unit")), job.get("arm"))
        if job.get("unit") not in units:
            bad.append(f"{key}: unit not in {UNIT_SET}")
        elif job.get("task") not in LEVELS or job.get("arm") not in ARMS:
            bad.append(f"{key}: unknown level or arm")
        elif key in seen:
            bad.append(f"{key}: duplicate")
        seen.add(key)
    return bad


def cmd_episodes(args) -> int:
    """Lab form: the (unit, task, arm, seed) lines of --batch, `task` = the level; one record each appended to --out,
    idempotent per key."""
    root = common.ROOT
    cfg = load_config(root)
    model = args.model
    check_provider(cfg, model)
    pool = load_units(root)
    index = {(lv, u["unit"]): dict(nb.leveled(u, lv), part=PART) for u in pool for lv in LEVELS}
    out = Path(args.out)
    have = {r.get("key") for r in read_jsonl(out)}
    bad = batch_problems(Path(args.batch), {u["unit"] for u in pool})
    if bad:
        print(f"refused: {bad[:5]}", file=sys.stderr)
        return 2
    s = model_s(cfg, model, args.s, root)
    meta = {"digest": None}
    if not is_fake(model):
        meta = lab.check_real_model_ready(cfg, model, snapshot(cfg, root), root, True, {UNIT_SET: UNITS_PATH},
                                          cfg_units_sha)
    ex = Executor(nb.Context({"run": pool}), cfg, model, prompt_settings(cfg)[0], None, None, None,
                  expected_digest=meta.get("digest"), parent_file=out)
    groups = lab.batch_groups(Path(args.batch), index, have)
    return lab.run_batch(out, ex, groups, lambda u: nb.budget_of(u, s), s, None, None, 0.0, len(have))


def cmd_verify(_args) -> int:
    print(json.dumps(verify_design(), indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scomp.runners.newstruct_confirm_local",
                                 description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    p = sub.add_parser("freeze")
    p.add_argument("--root", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--s", type=int, default=None, help="fake models only")
    p.add_argument("--per-cell", type=int, default=None, help="fake models only: families per (k, d) cell")
    p.add_argument("--lane", default="", help="local models: the GPU and machine")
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
