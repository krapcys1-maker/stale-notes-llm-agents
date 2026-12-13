"""SCOMP-NEWSTRUCT-CONFIRM-V2 runner (protocol docs/protocols/SCOMP-NEWSTRUCT-CONFIRM-V2.md, config
configs/SCOMP-NEWSTRUCT-CONFIRM-V2.yaml).

Commands (repository root as working directory):
    python -m scomp.runners.newstruct_confirm_v2 verify
    python -m scomp.runners.newstruct_confirm_v2 freeze --root <run-dir> --model claude-haiku-5-5 [--spend-dir <dir> ...]
    python -m scomp.runners.newstruct_confirm_v2 freeze --root <run-dir> --model claude-haiku-5-5 --calibration
    python -m scomp.runners.newstruct_confirm_v2 freeze --root <run-dir> --model fake:<policy> --s <s> --per-cell <m>
    python -m scomp.runners.newstruct_confirm_v2 run --root <run-dir>
    python -m scomp.runners.newstruct_confirm_v2 episodes --batch <batch.jsonl> --out <out.jsonl> --model <tag>
                                                          [--s <s>] [--spend-dir <dir> ...]

Exit codes as in `scomp.runners.newstruct_budget`: 0 done or paused (STOP file); 2 failed, resume with the same
command; 3 the API spend cap would be passed, stopped before the next unit.

A fixed repeat of SCOMP-NEWSTRUCT-CONFIRM (run results/raw/scomp-newstruct-confirm-haiku-20261210-v1, which failed the
format-failure validity rule of docs/protocols/ANALYSIS-STANDARD.md section 8). The units, the 78 families, the
schedule, the arms and their texts, the budgets, the episode loop, the records and the decision outcomes are the
v1 runner's (`scomp.runners.newstruct_confirm`, imported unchanged; the frozen files it pins are not edited). Changed:
the Haiku chat (`scomp.runners.haiku_cached.HaikuChatV2`: output limit 8192 instead of 2048 and prompt caching, no
prompt text changes), the experiment id and config, the cap (45 USD), the family subset taken from the v1 run instead
of sized from cost sources, and a calibration freeze (`--calibration`: a separate small run directory).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from scomp.runners import common, lab
from scomp.runners import haiku_cached
from scomp.runners import newstruct_budget as nb
from scomp.runners import newstruct_confirm as nc
from scomp.runners import newstruct_hard as nh
from scomp.runners.common import RunDir, read_json, read_jsonl, utc
from scomp.runners.lab import SpendLedger, episode_key, is_fake, model_config, prompt_settings, provider_of

EXPERIMENT_ID = "SCOMP-NEWSTRUCT-CONFIRM-V2"
CONFIG_PATH = "configs/SCOMP-NEWSTRUCT-CONFIRM-V2.yaml"
V1_ID = nc.EXPERIMENT_ID
V1_RUN = "results/raw/scomp-newstruct-confirm-haiku-20261210-v1"
UNIT_SET, UNITS_PATH, USED_UNITS_PATH = nc.UNIT_SET, nc.UNITS_PATH, nc.USED_UNITS_PATH
SEED_PREFIX = nc.SEED_PREFIX  # unchanged: the same schedule and the same family subset as v1
EST_USD_PER_EPISODE = 0.0
PROVIDERS = nc.PROVIDERS
PART, PARTS, CAL, GEN, LEVELS = nc.PART, nc.PARTS, nc.CAL, nc.GEN, nc.LEVELS
ARMS, NONE, GENERIC, GATE, SYMMETRIC, OWN_NOTE = nc.ARMS, nc.NONE, nc.GENERIC, nc.GATE, nc.SYMMETRIC, nc.OWN_NOTE
PER_CELL = 13  # v1's subset: 78 families, 2,340 episodes
CALIBRATION_PER_CELL = 1  # protocol 7: the first family of every (k, d) cell of the seeded order ...
CALIBRATION_EXTRA = ("hb5-078",)  # ... plus the v1 family with the most refusal turns (chosen on format behaviour only)
CALIBRATION_CAP_USD = 5.0

V2_DECODING = {
    "num_ctx": None, "num_predict": None, "temperature": None, "max_tokens": haiku_cached.V2_MAX_TOKENS,
    "prompt_caching": True, "timeout_s": haiku_cached.V2_TIMEOUT_S,
    "api": "D-012 as lab.HaikuChat (adaptive thinking, effort medium, JSON-schema output, no temperature, no seed) "
           "with max_tokens 8192, prompt caching (cache_control on the system block and the last message) and a "
           "150 s request timeout (haiku_cached.HaikuChatV2)"}


def options_for(cfg: dict, model: str) -> dict:
    """The decoding record: v1's options, with the API model's entry replaced by the v2 one."""
    base = nb.options_for(cfg, model)
    return dict(V2_DECODING) if base.get("api") else base


# ------------------------------------------------------------------------------------------------ executor

def episode_record(layer: str, unit: dict, arm: str, model: str, budget: int, s_cal: int, ep: dict | None,
                   error: str | None, attempts: int, started: str, order: int, fam, options: dict) -> dict:
    rec = nb.episode_record(layer, unit, arm, model, budget, s_cal, ep, error, attempts, started, order, fam, options)
    rec.update({"experiment_id": EXPERIMENT_ID, "part": PART, "unit_set": UNIT_SET})
    return rec


class Executor(nb.Executor):
    """SCOMP-NEWSTRUCT-BUDGET's executor on the HARD units with the v2 Haiku chat and this experiment's record."""

    def __init__(self, ctx, cfg: dict, model: str, syntax_block: bool, rd: RunDir | None,
                 ledger: SpendLedger | None = None, client=None, expected_digest: str | None = None,
                 parent_file: Path | None = None) -> None:
        chat = None
        if not is_fake(model) and provider_of(model, cfg) == "anthropic":
            if ledger is None:
                raise SystemExit(f"{model}: an API model runs only with a spend ledger and its cap")
            chat = haiku_cached.HaikuChatV2(ledger, client)
            client = chat.client
        super().__init__(ctx, cfg, model, syntax_block, rd, ledger, client, expected_digest=expected_digest,
                         parent_file=parent_file, unit_set=nb.HARD_SET)
        if chat is not None:
            self.chat = chat
        self.options = options_for(cfg, model)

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
                             "unit_set": UNIT_SET, "decoding": freeze.get("decoding"),
                             "purpose": freeze.get("purpose")},
                            "H22 is decided by analysis/newstruct_confirm_v2.py (protocol section 8).")


def snapshot(cfg: dict, root: Path = common.ROOT) -> dict:
    return lab.snapshot(cfg, root, CONFIG_PATH, {UNIT_SET: UNITS_PATH})


def run_module(freeze: dict) -> SimpleNamespace:
    families = freeze.get("families")
    return SimpleNamespace(
        snapshot=snapshot,
        load_units=lambda root=common.ROOT: {"run": nc.run_units(nc.load_units(root), families)},
        schedule=lambda units, parts: nc.schedule(units["run"], parts), part_of=lambda _l, u: u["part"],
        Context=nb.Context, Executor=Executor, run_plan=nb.run_plan, write_result=write_result,
        run_budget=nb.run_budget, EST_USD_PER_EPISODE=EST_USD_PER_EPISODE)


# ------------------------------------------------------------------------------------------------ design, cap

def verify_design(root: Path = common.ROOT) -> dict:
    """The design of v1, unchanged (so its hash equals v1's), plus this experiment's output limit."""
    design = nc.verify_design(root)
    assert haiku_cached.V2_MAX_TOKENS > lab.HAIKU_MAX_TOKENS
    return design


def v1_families(root: Path = common.ROOT) -> list[str]:
    fz = read_json(root / V1_RUN / "freeze.json")
    if fz.get("experiment_id") != V1_ID:
        raise SystemExit(f"{V1_RUN} is not a {V1_ID} run")
    return list(fz["families"])


def calibration_families(units: list[dict]) -> list[str]:
    fams = set(nc.select_families(units, CALIBRATION_PER_CELL)) | set(CALIBRATION_EXTRA)
    have = {u["family_id"] for u in units}
    if not set(CALIBRATION_EXTRA) <= have:
        raise SystemExit(f"calibration family {CALIBRATION_EXTRA} is not in cohort B")
    return sorted(fams)


def api_cap(cfg: dict, model: str, spend_dirs: list[str] | None, calibration: bool) -> tuple[float, dict]:
    """cost.usd_max (45 USD) minus every `--spend-dir` ledger (the calibration run); a calibration is capped at
    CALIBRATION_CAP_USD. Refused at zero."""
    total = lab.api_cap_usd(cfg, model)
    other = lab.other_spend_usd(spend_dirs)
    cap = min(total, CALIBRATION_CAP_USD) if calibration else total
    cap -= sum(other.values())
    if cap <= 0:
        raise SystemExit(f"{model}: nothing left of the cap {total:.2f} USD after {other}")
    return cap, other


def load_config(root: Path = common.ROOT) -> dict:
    import yaml
    return yaml.safe_load((root / CONFIG_PATH).read_text(encoding="utf-8"))


def check_provider(cfg: dict, model: str) -> str:
    prov = provider_of(model, cfg)
    if prov not in PROVIDERS:
        raise SystemExit(f"{EXPERIMENT_ID}: provider {prov!r} of {model} is refused (Claude Haiku only, protocol 5)")
    return prov


# ------------------------------------------------------------------------------------------------ commands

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
    s = nc.model_s(cfg, model, args.s, root)
    units = nc.load_units(root)
    spend_dirs = list(args.spend_dir or [])
    calibration = bool(args.calibration)
    cap, other, sizing, prior = None, {}, None, 0.0
    if is_fake(model):
        if spend_dirs or calibration:
            raise SystemExit("--spend-dir and --calibration apply to the API model only")
        meta = {"model": model, "digest": None}
        per_cell = args.per_cell or 2
        families = nc.select_families(units, per_cell)
    else:
        if args.per_cell:
            raise SystemExit("--per-cell is for fake models only; the API model's subset is v1's (protocol 3)")
        meta = lab.check_real_model_ready(cfg, model, snap, root, True, {UNIT_SET: UNITS_PATH}, nc.cfg_units_sha)
        cap, other = api_cap(cfg, model, spend_dirs, calibration)
        per_cell = CALIBRATION_PER_CELL if calibration else PER_CELL
        if calibration:
            families = calibration_families(units)
        else:
            families = nc.select_families(units, PER_CELL)
            if families != v1_families(root):
                raise SystemExit(f"the {PER_CELL}-per-cell subset differs from {V1_RUN}'s family list")
        v1_usd = lab.ledger_booked_usd(root / V1_RUN)
        n_ep = 30 * len(families)
        sizing = {"per_cell": per_cell, "families": len(families), "records": n_ep, "basis": V1_RUN,
                  "v1_booked_usd": v1_usd, "v1_episodes": 2340, "v1_usd_per_episode": v1_usd / 2340,
                  "v1_prices_usd": round(v1_usd / 2340 * n_ep, 4), "cap_usd": cap}
        prior = lab.est_usd_per_episode(cfg, model, EST_USD_PER_EPISODE)
    pool = nc.run_units(units, families)
    freeze = {
        **snap, "kind": "run", "experiment_id": EXPERIMENT_ID, "frozen_utc": utc(), "config": cfg, "parts": [PART],
        "purpose": "calibration" if calibration else "confirmatory", "v1_run": V1_RUN,
        "model": model, "role": (model_config(cfg, model) or {}).get("role"), "model_meta": meta,
        "model_digest": meta.get("digest"), "provider": provider, "units_set": UNIT_SET, "families": families,
        "per_cell": per_cell, "budget_s": s, "s_gen": nb.S_GEN, "budgets": nb.budget_table(pool, s),
        "api_cap_usd": cap, "spend_dirs": spend_dirs, "spend_dirs_usd": other, "api_cost_per_episode_usd": prior,
        "sizing": sizing, "seed_prefix": SEED_PREFIX, "step_seed_prefix": nh.SEED_PREFIX,
        "syntax_block": prompt_settings(cfg)[0], "syntax_decision": prompt_settings(cfg)[1],
        "decoding": options_for(cfg, model), "design_summary": design,
        "design_sha256": common.sha256_bytes(common.canonical_json(design)),
    }
    rd.root.mkdir(parents=True, exist_ok=True)
    common.write_json_atomic(rd.freeze, freeze)
    print(json.dumps({"frozen": str(rd.root), "model": model, "purpose": freeze["purpose"],
                      "families": len(families), "s_cal": s, "api_cap_usd": cap,
                      "episodes": len(nc.schedule(pool, [PART]))}, indent=2))
    return 0


def cmd_run(args) -> int:
    freeze = read_json(RunDir(Path(args.root)).freeze)
    if freeze.get("experiment_id") != EXPERIMENT_ID:
        raise SystemExit(f"{args.root} is not a {EXPERIMENT_ID} run directory")
    return lab.cmd_run(args, run_module(freeze))


def cmd_episodes(args) -> int:
    """Lab form: the (unit, task, arm, seed) lines of --batch, `task` = the level; one record each appended to --out.
    The API model books a ledger next to --out against cost.usd_max minus every --spend-dir ledger."""
    root = common.ROOT
    cfg = load_config(root)
    model = args.model
    provider = check_provider(cfg, model)
    pool = nc.load_units(root)
    index = {(lv, u["unit"]): dict(nb.leveled(u, lv), part=PART) for u in pool for lv in LEVELS}
    out = Path(args.out)
    have = {r.get("key") for r in read_jsonl(out)}
    bad = nc.batch_problems(Path(args.batch), {u["unit"] for u in pool})
    if bad:
        print(f"refused: {bad[:5]}", file=sys.stderr)
        return 2
    s = nc.model_s(cfg, model, args.s, root)
    meta = {"digest": None}
    ledger, cap, prior = None, None, 0.0
    if not is_fake(model):
        meta = lab.check_real_model_ready(cfg, model, snapshot(cfg, root), root, True, {UNIT_SET: UNITS_PATH},
                                          nc.cfg_units_sha)
    if lab.is_api(provider):
        if not args.spend_dir:
            raise SystemExit(f"{model}: the lab form needs --spend-dir for the run directory and every earlier --out "
                             "directory of this experiment")
        cap, _other = api_cap(cfg, model, list(args.spend_dir or []), False)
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
    ap = argparse.ArgumentParser(prog="python -m scomp.runners.newstruct_confirm_v2",
                                 description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    p = sub.add_parser("freeze")
    p.add_argument("--root", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--s", type=int, default=None, help="fake models only")
    p.add_argument("--per-cell", type=int, default=None, help="fake models only: families per (k, d) cell")
    p.add_argument("--calibration", action="store_true",
                   help="API model: a calibration run directory (protocol 7), capped at 5 USD, not analysed")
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
