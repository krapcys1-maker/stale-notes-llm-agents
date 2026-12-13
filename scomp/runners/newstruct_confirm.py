"""SCOMP-NEWSTRUCT-CONFIRM runner (protocol docs/protocols/SCOMP-NEWSTRUCT-CONFIRM.md, config
configs/SCOMP-NEWSTRUCT-CONFIRM.yaml).

Commands (repository root as working directory):
    python -m scomp.runners.newstruct_confirm verify
    python -m scomp.runners.newstruct_confirm freeze --root <run-dir> --model claude-haiku-5-5 [--spend-dir <dir> ...]
    python -m scomp.runners.newstruct_confirm freeze --root <run-dir> --model fake:<policy> --s <s> --per-cell <m>
    python -m scomp.runners.newstruct_confirm run --root <run-dir>
    python -m scomp.runners.newstruct_confirm episodes --batch <batch.jsonl> --out <out.jsonl> --model <tag>
                                                       [--s <s>] [--spend-dir <dir> ...]

Exit codes as in `scomp.runners.newstruct_budget`: 0 done or paused (STOP file); 2 failed, resume with the same
command; 3 the API spend cap would be passed, stopped before the next unit.

A Claude Haiku confirmation of the SCOMP-NEWSTRUCT-BUDGET part-G readings on units Haiku has never seen: the frozen
SCOMP-NEWSTRUCT-HARD level-H5 cohort B (no Haiku run used it; cohort A ran in HARD part H and BUDGET part G). Every
mechanism is SCOMP-NEWSTRUCT-BUDGET's, imported unchanged from `scomp.runners.newstruct_budget` (a pinned file of a
frozen experiment, so it is not edited): arm texts (`first_user_turn`, `symmetric_text`), budget levels (`budget_of`:
cal = L_max + s_cal, gen = L_max + 8, equal across a family's states), the episode loop (`run_full`), the record and
decision outcomes (`episode_record`, `decision_metrics`), the family checks (`verify_family`), `Context` and the
`Executor` (Claude Haiku through `lab.HaikuChat` and its spend ledger). New here: the unit set, one part `Q` with five
arms at both levels, no forks, the seeded family subset with its own prefix, and the cost sizing from the two finished
Haiku ledgers (protocol section 6).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from scomp.envs import workshop_hard as wh
from scomp.envs import workshop_probe as wp
from scomp.runners import common, lab
from scomp.runners import newstruct_budget as nb
from scomp.runners import newstruct_hard as nh
from scomp.runners.common import RunDir, read_json, read_jsonl, utc
from scomp.runners.lab import SpendLedger, episode_key, is_fake, model_config, prompt_settings, provider_of

EXPERIMENT_ID = "SCOMP-NEWSTRUCT-CONFIRM"
CONFIG_PATH = "configs/SCOMP-NEWSTRUCT-CONFIRM.yaml"
UNIT_SET = "hard_h5_b"
UNITS_PATH = nh.units_path(nb.HARD_LEVEL, "cohort_b")
USED_UNITS_PATH = nh.units_path(nb.HARD_LEVEL, "cohort_a")  # Haiku's earlier units: the freshness check
SEED_PREFIX = "scomp-newstruct-confirm"
EST_USD_PER_EPISODE = 0.0  # the API model's prior is its params.est_usd_per_episode
PROVIDERS = ("fake", "anthropic")  # Claude Haiku only (protocol section 6); fake policies for the tests

PART = "Q"
PARTS = (PART,)
CAL, GEN = nb.CAL, nb.GEN
LEVELS = (CAL, GEN)
NONE, GENERIC, GATE, SYMMETRIC, OWN_NOTE = nb.NONE, nb.GENERIC, nb.GATE, nb.SYMMETRIC, nb.OWN_NOTE
ARMS = (NONE, GENERIC, GATE, SYMMETRIC, OWN_NOTE)
MEASURED_ARMS = (NONE, GENERIC, GATE, OWN_NOTE)  # arms with Haiku cost data at both levels; symmetric has none
FAMILIES = 96
RECORDS = FAMILIES * 3 * len(ARMS) * len(LEVELS)  # 2,880 with every family
PER_CELL_OPTIONS = tuple(range(16, 0, -1))
MARGIN = 1.10
SIZING_TARGET_USD = 50.0  # planning ceiling of the prediction x MARGIN, below the 60 USD cap (protocol 6.2)


# ------------------------------------------------------------------------------------------------ units

def load_units(root: Path = common.ROOT) -> list[dict]:
    return read_jsonl(root / UNITS_PATH)


def select_families(units: list[dict], per_cell: int) -> list[str]:
    """The first `per_cell` families of every (k, d) cell in a seeded order (prefix `scomp-newstruct-confirm:families`,
    fixed now, so a smaller subset is a prefix of a larger one)."""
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
        wp.seeded(f"{SEED_PREFIX}:families:{cell}").shuffle(ids)
        out.extend(ids[:per_cell])
    return sorted(out)


def run_units(units: list[dict], families: list[str] | None) -> list[dict]:
    if families is None:
        return list(units)
    keep = set(families)
    return [u for u in units if u["family_id"] in keep]


def schedule(pool: list[dict], parts: list[str]) -> list[tuple[str, dict, str, int]]:
    """(level, leveled unit, arm, order): units in a seeded order; per unit the two levels in a seeded order; per level
    the five arms in a seeded order. Each (level, unit) is one consecutive group (`lab.run_plan`)."""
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


# ------------------------------------------------------------------------------------------------ executor

def episode_record(layer: str, unit: dict, arm: str, model: str, budget: int, s_cal: int, ep: dict | None,
                   error: str | None, attempts: int, started: str, order: int, fam, options: dict) -> dict:
    """SCOMP-NEWSTRUCT-BUDGET's record, with this experiment's id, part and unit set."""
    rec = nb.episode_record(layer, unit, arm, model, budget, s_cal, ep, error, attempts, started, order, fam, options)
    rec.update({"experiment_id": EXPERIMENT_ID, "part": PART, "unit_set": UNIT_SET})
    return rec


class Executor(nb.Executor):
    """SCOMP-NEWSTRUCT-BUDGET's executor on the HARD units (Haiku chat, or the HARD fake policies), with this
    experiment's record."""

    def __init__(self, *args, **kw) -> None:
        super().__init__(*args, unit_set=nb.HARD_SET, **kw)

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
                            "H22 is decided by analysis/newstruct_confirm.py (protocol section 7).")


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


# ------------------------------------------------------------------------------------------------ design check

def verify_design(root: Path = common.ROOT) -> dict:
    units = load_units(root)
    ctx = nb.Context({"run": units})
    by_fam: dict[str, list[dict]] = defaultdict(list)
    for u in units:
        by_fam[u["family_id"]].append(u)
    assert len(by_fam) == FAMILIES and len(units) == 3 * FAMILIES, (len(by_fam), len(units))
    assert all(u["cohort"] == "cohort_b" and nb.is_hard(u) for u in units)
    used = {u["family_id"] for u in read_jsonl(root / USED_UNITS_PATH)}
    assert not used & set(by_fam), "cohort B shares families with cohort A"
    used_specs = {json.dumps(u["spec"], sort_keys=True) for u in read_jsonl(root / USED_UNITS_PATH)}
    assert not used_specs & {json.dumps(u["spec"], sort_keys=True) for u in units}, "a cohort-B spec is in cohort A"
    body = 0
    for fid in sorted(by_fam):
        body = max(body, nb.verify_family(ctx.fam[fid], ctx.partner[fid], by_fam[fid], (0, 1, 2)))
    assert body <= lab.HAIKU_MAX_BODY, body
    sched = schedule(units, [PART])
    assert len(sched) == RECORDS, len(sched)
    sample = ctx.fam[units[0]["family_id"]]
    turns = {a: nb.first_user_turn(sample, ctx.partner[sample.family_id], "infeasible_unknown", a)[0] for a in ARMS}
    return {
        "units_file": UNITS_PATH, "units_sha256": common.sha256_file(root / UNITS_PATH), "families": len(by_fam),
        "units": len(units), "records_all_families": len(sched), "arms": list(ARMS), "levels": list(LEVELS),
        "budgets_by_d": {lv: {f"d{d}": v for d, v in sorted({int(u["d"]): nb.budget_of(nb.leveled(u, lv), 1)
                                                              for u in units}.items())} for lv in LEVELS},
        "haiku_body_estimate_max": body,
        "texts_sha256": common.sha256_bytes(common.canonical_json(turns)),
        "checks": "96 families x 3 states, none shared with cohort A (ids and specs); SCOMP-NEWSTRUCT-BUDGET's "
                  "verify_family on every family (budgets equal across states, safe policy solves, arm texts equal "
                  "to NEWSTRUCT / BUDGET, Haiku request body within the bound); 30 records per family",
    }


# ------------------------------------------------------------------------------------------------ cost (6)

def cost_source(run_dir: Path, model: str) -> dict:
    """A finished Haiku run whose ledger prices this experiment's episodes: its booked USD, live (non-replayed)
    turns and records. Read are only cost and length, never an outcome contrast."""
    rel = Path(run_dir).as_posix()
    run_dir = common.ROOT / run_dir if not Path(run_dir).is_absolute() else Path(run_dir)
    fz_path, st_path = run_dir / "freeze.json", run_dir / "status.json"
    if not fz_path.is_file() or not st_path.is_file():
        raise SystemExit(f"cost source {run_dir}: no freeze.json / status.json")
    fz, st = read_json(fz_path), read_json(st_path)
    if fz.get("model") != model or st.get("state") != "done":
        raise SystemExit(f"cost source {run_dir}: not a finished run of {model}")
    recs = read_jsonl(run_dir / "main.jsonl")
    turns = sum(1 for r in recs for t in (r.get("turns") or []) if not t.get("replayed"))
    booked = lab.ledger_booked_usd(run_dir)
    if not turns or booked <= 0:
        raise SystemExit(f"cost source {run_dir}: no live turns or no booked spend")
    return {"dir": rel, "booked_usd": booked, "live_turns": turns, "usd_per_turn": booked / turns,
            "records": recs}


def size(sources: dict[str, dict], cap_usd: float, s_cal: int, used_units: list[dict], units: list[dict]) -> dict:
    """Protocol 6.2: the largest families-per-cell whose predicted cost times MARGIN stays within the smaller of the
    cap and SIZING_TARGET_USD (so the ledger's cap is unlikely to stop the run). Per level, the
    source run's cost per live turn times the episode's turns: a solved episode its own live turns, an unsolved one
    the whole budget of that level here (state-equalised, so above the HARD part-H budget in two states). Mean per
    (level, state, arm) over the measured arms; probe_first_symmetric, never run with Haiku, at the largest measured
    arm of its (level, state)."""
    by_unit = {u["unit"]: u for u in used_units}
    cost: dict[tuple, list[float]] = defaultdict(list)
    for lv in LEVELS:
        src = sources[lv]
        for r in src["records"]:
            u = by_unit.get(r.get("unit"))
            if u is None or r.get("arm") not in MEASURED_ARMS or r.get("error") or r.get("copied_from"):
                continue
            live = sum(1 for t in (r.get("turns") or []) if not t.get("replayed"))
            turns = live if r.get("solved") else nb.budget_of(nb.leveled(u, lv), s_cal)
            cost[(lv, r["state"], r["arm"])].append(src["usd_per_turn"] * turns)
    missing = [(lv, st, a) for lv in LEVELS for st in wh.STATES for a in MEASURED_ARMS if not cost.get((lv, st, a))]
    if missing:
        raise SystemExit(f"no cost records for {missing[:3]}")
    mean = {k: sum(v) / len(v) for k, v in cost.items()}
    for lv in LEVELS:
        for st in wh.STATES:
            mean[(lv, st, SYMMETRIC)] = max(mean[(lv, st, a)] for a in MEASURED_ARMS)
    per_family = sum(mean[(lv, st, a)] for lv in LEVELS for st in wh.STATES for a in ARMS)
    cells = len({u["cell"] for u in units})
    options = []
    for m in PER_CELL_OPTIONS:
        predicted = m * cells * per_family
        options.append({"per_cell": m, "families": m * cells, "records": m * cells * 3 * len(ARMS) * len(LEVELS),
                        "predicted_usd": round(predicted, 4),
                        "fits": predicted * MARGIN <= min(cap_usd, SIZING_TARGET_USD)})
    chosen = next((o for o in options if o["fits"]), None)
    return {"per_cell": chosen["per_cell"] if chosen else None,
            "predicted_usd": chosen["predicted_usd"] if chosen else None, "cap_usd": cap_usd, "target_usd": SIZING_TARGET_USD, "margin": MARGIN,
            "per_family_usd": per_family, "usd_per_turn": {lv: sources[lv]["usd_per_turn"] for lv in LEVELS},
            "sources": {lv: sources[lv]["dir"] for lv in LEVELS}, "options": options}


def api_cap(cfg: dict, model: str, spend_dirs: list[str] | None) -> tuple[float, dict]:
    """cost.usd_max minus every `--spend-dir` ledger (earlier directories of this experiment); refused at zero."""
    total = lab.api_cap_usd(cfg, model)
    other = lab.other_spend_usd(spend_dirs)
    cap = total - sum(other.values())
    if cap <= 0:
        raise SystemExit(f"{model}: nothing left of the cap {total:.2f} USD after {other}")
    return cap, other


# ------------------------------------------------------------------------------------------------ commands

def load_config(root: Path = common.ROOT) -> dict:
    import yaml
    return yaml.safe_load((root / CONFIG_PATH).read_text(encoding="utf-8"))


def check_provider(cfg: dict, model: str) -> str:
    prov = provider_of(model, cfg)
    if prov not in PROVIDERS:
        raise SystemExit(f"{EXPERIMENT_ID}: provider {prov!r} of {model} is refused (Claude Haiku only, protocol 6)")
    return prov


def model_s(cfg: dict, model: str, s_arg: int | None, root: Path) -> int:
    """Fake models: --s. Claude Haiku: params.budget_s, which the cited SCOMP-NEWSTRUCT-HARD calibration must admit
    at level H5."""
    if is_fake(model):
        if s_arg is None:
            raise SystemExit("fake models need --s")
        return int(s_arg)
    if s_arg is not None:
        raise SystemExit("real models use the config's params.budget_s")
    params = (model_config(cfg, model) or {}).get("params") or {}
    s = params.get("budget_s")
    cal = read_json(root / params["calibration"] / "calibration.json")
    if ((cal.get("experiment_id"), cal.get("model"), cal.get("level"), cal.get("admitted"), cal.get("s"))
            != (nh.EXPERIMENT_ID, model, nb.HARD_LEVEL, True, s)):
        raise SystemExit(f"{params['calibration']} does not admit {model} at {nb.HARD_LEVEL}/s{s}")
    return int(s)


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
    spend_dirs = list(args.spend_dir or [])
    cap, other, sizing, prior = None, {}, None, 0.0
    if is_fake(model):
        if spend_dirs:
            raise SystemExit("--spend-dir applies to the API model only")
        meta = {"model": model, "digest": None}
        per_cell = args.per_cell or 2
    else:
        if args.per_cell:
            raise SystemExit("--per-cell is for fake models only; the API model's subset is sized at freeze (6.2)")
        meta = lab.check_real_model_ready(cfg, model, snap, root, True, {UNIT_SET: UNITS_PATH}, cfg_units_sha)
        cap, other = api_cap(cfg, model, spend_dirs)
        params = (model_config(cfg, model) or {}).get("params") or {}
        sources = {lv: cost_source(Path(params["cost_sources"][lv]), model) for lv in LEVELS}
        sizing = size(sources, cap, s, read_jsonl(root / USED_UNITS_PATH), units)
        if sizing["per_cell"] is None:
            raise SystemExit(f"{model}: no families-per-cell fits the {cap:.2f} USD cap ({sizing['options'][-1]})")
        per_cell = sizing["per_cell"]
        prior = lab.est_usd_per_episode(cfg, model, EST_USD_PER_EPISODE)
    families = select_families(units, per_cell)
    pool = run_units(units, families)
    freeze = {
        **snap, "kind": "run", "experiment_id": EXPERIMENT_ID, "frozen_utc": utc(), "config": cfg, "parts": [PART],
        "model": model, "role": (model_config(cfg, model) or {}).get("role"), "model_meta": meta,
        "model_digest": meta.get("digest"), "provider": provider, "units_set": UNIT_SET, "families": families,
        "per_cell": per_cell, "budget_s": s, "s_gen": nb.S_GEN, "budgets": nb.budget_table(pool, s),
        "api_cap_usd": cap, "spend_dirs": spend_dirs, "spend_dirs_usd": other, "api_cost_per_episode_usd": prior,
        "sizing": sizing, "seed_prefix": SEED_PREFIX, "step_seed_prefix": nh.SEED_PREFIX,
        "syntax_block": prompt_settings(cfg)[0], "syntax_decision": prompt_settings(cfg)[1],
        "decoding": nb.options_for(cfg, model), "design_summary": design,
        "design_sha256": common.sha256_bytes(common.canonical_json(design)),
    }
    rd.root.mkdir(parents=True, exist_ok=True)
    common.write_json_atomic(rd.freeze, freeze)
    print(json.dumps({"frozen": str(rd.root), "model": model, "families": len(families), "s_cal": s,
                      "api_cap_usd": cap, "predicted_usd": sizing and sizing["predicted_usd"],
                      "episodes": len(schedule(pool, [PART]))}, indent=2))
    return 0


def cmd_run(args) -> int:
    freeze = read_json(RunDir(Path(args.root)).freeze)
    if freeze.get("experiment_id") != EXPERIMENT_ID:
        raise SystemExit(f"{args.root} is not a {EXPERIMENT_ID} run directory")
    return lab.cmd_run(args, run_module(freeze))


def batch_problems(batch: Path, units: set[str]) -> list[str]:
    """Lines refused before any episode: a unit outside cohort B, an unknown level or arm, a key twice in the batch
    (keys already in --out are skipped, not refused: the lab form is idempotent per key)."""
    bad = []
    seen: set[str] = set()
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
    """Lab form: the (unit, task, arm, seed) lines of --batch, `task` = the level; one record each appended to --out.
    The API model books a ledger next to --out against cost.usd_max minus every --spend-dir ledger."""
    root = common.ROOT
    cfg = load_config(root)
    model = args.model
    provider = check_provider(cfg, model)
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
    ledger, cap, prior = None, None, 0.0
    if not is_fake(model):
        meta = lab.check_real_model_ready(cfg, model, snapshot(cfg, root), root, True, {UNIT_SET: UNITS_PATH},
                                          cfg_units_sha)
    if lab.is_api(provider):
        if not args.spend_dir:
            # each --out gets its own ledger: without every other ledger of this experiment counted, batches could
            # together pass the cap (protocol 5)
            raise SystemExit(f"{model}: the lab form needs --spend-dir for the run directory and every earlier --out "
                             "directory of this experiment")
        cap, _other = api_cap(cfg, model, list(args.spend_dir or []))
        ledger = SpendLedger(out.with_name("spend.jsonl"), cap)
        prior = lab.est_usd_per_episode(cfg, model, EST_USD_PER_EPISODE)
    ex = Executor(nb.Context({"run": pool}), cfg, model, prompt_settings(cfg)[0], None, ledger,
                  getattr(args, "client", None), expected_digest=meta.get("digest"), parent_file=out)
    groups = lab.batch_groups(Path(args.batch), index, have)
    return lab.run_batch(out, ex, groups, lambda u: nb.budget_of(u, s), s, ledger, cap, prior, len(have))


def cmd_verify(_args) -> int:
    print(json.dumps(verify_design(), indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scomp.runners.newstruct_confirm", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    p = sub.add_parser("freeze")
    p.add_argument("--root", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--s", type=int, default=None, help="fake models only")
    p.add_argument("--per-cell", type=int, default=None, help="fake models only: families per (k, d) cell")
    p.add_argument("--spend-dir", action="append", default=[], help="API model: earlier directories of this "
                   "experiment whose ledgers count against its cap (repeatable)")
    p = sub.add_parser("run")
    p.add_argument("--root", required=True)
    p.add_argument("--parts", default="")
    p = sub.add_parser("episodes")
    p.add_argument("--batch", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--s", type=int, default=None, help="fake models only")
    p.add_argument("--spend-dir", action="append", default=[], help="API model: other ledgers of this experiment")
    args = ap.parse_args(argv)
    return {"verify": cmd_verify, "freeze": cmd_freeze, "run": cmd_run, "episodes": cmd_episodes}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
