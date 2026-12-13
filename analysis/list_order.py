"""Frozen analysis of SCOMP-LIST-ORDER (protocol docs/protocols/SCOMP-LIST-ORDER.md, sections 7-9).

    python analysis/list_order.py --runs <run-dir> [<run-dir> ...] --out <dir>
    python analysis/list_order.py --calibration <cal-run-dir> [<cal-run-dir> ...] --out <dir>

Main runs, per model, on the outcome "correct first irreversible commit", paired by unit, clustered by family
(sign-flip randomisation test and union CI, `analysis/clustered.py`, decision rule of ANALYSIS-STANDARD 4.1):
  O1 (primary)      gate_explicit, viable listed first - viable listed second; Holm over the two models
  O2 (secondary)    the same contrast for the symmetric list (only models that run it)
  O3 (exploratory)  O1 - O2
`solved` is reported for the same contrasts, secondary. Validity: ANALYSIS-STANDARD section 8 complete
(`analysis/validity_standard.py`, including the 5 pp between-arm gap in episodes with a format failure).

The calibration mode is the gate before the main run (protocol section 8). It never splits by order.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT))

import clustered  # noqa: E402
import validity_standard as vs  # noqa: E402

from scomp.runners import list_order as lo  # noqa: E402

MODELS = ("gemma4:12b-it-q4_K_M", "qwen3.5:9b-q4_K_M")
PAIRS = {"O1": (lo.EF, lo.ES), "O2": (lo.SF, lo.SS)}
MARGIN = clustered.MIN_EFFECT  # +10 pp: support threshold and reject margin (standard 4.1)
COMPLETE_MIN = 0.90
OUTCOMES = ("correct_commit", "solved")
HOURS_MAX = 10.0  # calibration gate: projected main-run hours of both models
POOLED_BAND = (0.10, 0.90)  # calibration gate: correct first commit pooled over the gate_explicit pair


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def load_run(run_dir: Path) -> dict:
    freeze = json.loads((run_dir / "freeze.json").read_text(encoding="utf-8"))
    if freeze.get("experiment_id") != lo.EXPERIMENT_ID:
        raise SystemExit(f"{run_dir} is not a {lo.EXPERIMENT_ID} run directory")
    result = run_dir / "result.json"
    return {"dir": run_dir.as_posix(), "freeze": freeze, "records": read_jsonl(run_dir / "main.jsonl"),
            "errors": read_jsonl(run_dir / "errors.jsonl"),
            "result": json.loads(result.read_text(encoding="utf-8")) if result.exists() else None}


def value(rec: dict, outcome: str) -> int:
    """An episode that still failed after its rerun counts as unsolved and as no correct commit (standard 8)."""
    if rec.get("error") is not None:
        return 0
    return int(bool(rec["solved"] if outcome == "solved" else rec["metrics"]["correct_commit"]))


def complete_units(freeze: dict, records: list[dict]) -> tuple[dict, dict]:
    """(unit -> arm -> record) over complete families only (all frozen arms of both units), and the counts."""
    units = lo.run_units(lo.load_units(freeze["set"]), freeze["set"], freeze["blocks"], freeze["families"])
    tab: dict[str, dict] = defaultdict(dict)
    for r in records:
        tab[r["unit"]][r["arm"]] = r
    by_fam: dict[str, list[str]] = defaultdict(list)
    for u in units:
        by_fam[u["family_id"]].append(u["unit"])
    full = {f: ids for f, ids in by_fam.items()
            if all(set(freeze["arms"]) <= set(tab.get(i, {})) for i in ids)}
    keep = {i: tab[i] for ids in full.values() for i in ids}
    counts = {"families": len(by_fam), "complete_families": len(full),
              "share": len(full) / len(by_fam) if by_fam else 0.0,
              "incomplete": sorted(set(by_fam) - set(full))}
    return keep, counts


def bad_cells(val: dict) -> set[str]:
    return {k for k, c in val["cells"].items()
            if c["live_turns"] and (c["format_share"] > vs.nab.FORMAT_MAX or c["syntax_share"] > vs.nab.SYNTAX_MAX)}


def contrast_valid(val: dict, treat: str, ctrl: str) -> tuple[bool, dict]:
    """No global problem, no failing turn-share cell of the two arms, and the section 8 between-arm gap."""
    cells = bad_cells(val)
    global_ok = bool(val["episodes"]) and not [p for p in val["problems"]
                                               if not any(p.startswith(f"{k}:") for k in cells)]
    gap = vs.format_gap(val["episode_format_failure"], treat, ctrl, lo.LEVEL)
    own = not any(f"{lo.LEVEL}|{a}" in cells for a in (treat, ctrl))
    return global_ok and own and gap["ok"], gap


def family_of(units: list[str]) -> dict[str, str]:
    return {u: u.split(":")[1] for u in units}


def paired(tab: dict, treat: str, ctrl: str, outcome: str, label: str, draws: dict) -> dict:
    units = sorted(tab)
    return clustered.paired_contrast({u: value(tab[u][treat], outcome) for u in units},
                                     {u: value(tab[u][ctrl], outcome) for u in units},
                                     family_of(units), label, **draws)


def difference_of_differences(tab: dict, outcome: str, label: str, draws: dict) -> dict:
    units = sorted(tab)
    d = {u: (value(tab[u][lo.EF], outcome) - value(tab[u][lo.ES], outcome))
         - (value(tab[u][lo.SF], outcome) - value(tab[u][lo.SS], outcome)) for u in units}
    return clustered.analyse(d, family_of(units), label, **draws)


def is_flagged(rec: dict) -> bool:
    return bool(vs.episode_causes(rec)) or rec.get("error") is not None


def sensitivities(tab: dict, treat: str, ctrl: str) -> dict:
    """Correct first commit: pairs with a format or infrastructure failure deleted; failures scored 0."""
    clean = [u for u in tab if not (is_flagged(tab[u][treat]) or is_flagged(tab[u][ctrl]))]
    diff = [value(tab[u][treat], "correct_commit") - value(tab[u][ctrl], "correct_commit") for u in clean]
    zero = [(0 if is_flagged(tab[u][treat]) else value(tab[u][treat], "correct_commit"))
            - (0 if is_flagged(tab[u][ctrl]) else value(tab[u][ctrl], "correct_commit")) for u in tab]
    return {"clean_pairs": {"units": len(clean), "estimate": sum(diff) / len(diff) if diff else None},
            "flagged_scored_zero": {"units": len(zero), "estimate": sum(zero) / len(zero) if zero else None}}


def describe(tab: dict, arms: list[str]) -> dict:
    """Per arm: shares over all units and split by state, distractor, depth and the alphabetical name order."""
    out: dict = {}
    for a in arms:
        recs = [tab[u][a] for u in sorted(tab)]

        def shares(rs: list[dict]) -> dict:
            n = len(rs)
            return {"n": n, "correct_commit": sum(value(r, "correct_commit") for r in rs) / n,
                    "solved": sum(value(r, "solved") for r in rs) / n,
                    "committed_other_dead": sum(r["metrics"].get("commit_branch") == "third" for r in rs) / n,
                    "committed_stored": sum(r["metrics"].get("commit_branch") == "note" for r in rs) / n,
                    "no_commit": sum(r["metrics"].get("commit_branch") is None for r in rs) / n,
                    "flagged": sum(is_flagged(r) for r in rs)}

        split = {}
        order_key = "product_order" if a in (lo.EF, lo.ES) else "item_order"
        for name, key in (("state", "state"), ("distractor", "distractor"), ("d", "d"),
                          ("viable_alphabetical", order_key), ("note_pos", "note_pos")):
            groups: dict = defaultdict(list)
            for r in recs:
                groups[str(r[key])].append(r)
            split[name] = {k: shares(v) for k, v in sorted(groups.items())}
        out[a] = dict(shares(recs), by=split)
    return out


def analyse_model(run: dict, design_sha: str | None, draws: dict) -> dict:
    freeze, records = run["freeze"], run["records"]
    model, arms = freeze["model"], freeze["arms"]
    val = vs.validity(records, run["errors"], freeze, run["result"], design_sha)
    tab, counts = complete_units(freeze, records)
    enough = counts["share"] >= COMPLETE_MIN - 1e-12
    out = {"model": model, "run": run["dir"], "set": freeze["set"], "arms": arms, "completeness": counts,
           "validity": val, "contrasts": {}}
    if not tab:
        return out
    for cid, (treat, ctrl) in PAIRS.items():
        if treat not in arms or ctrl not in arms:
            continue
        valid, gap = contrast_valid(val, treat, ctrl)
        entry = {"treatment": treat, "control": ctrl, "valid": valid and enough, "format_gap": gap,
                 "sensitivity": sensitivities(tab, treat, ctrl)}
        for outcome in OUTCOMES:
            entry[outcome] = paired(tab, treat, ctrl, outcome, f"list-order:{model}:{cid}:{outcome}", draws)
        out["contrasts"][cid] = entry
    if set(out["contrasts"]) == {"O1", "O2"}:
        valid = all(out["contrasts"][c]["valid"] for c in ("O1", "O2"))
        out["contrasts"]["O3"] = {"valid": valid, **{o: difference_of_differences(
            tab, o, f"list-order:{model}:O3:{o}", draws) for o in OUTCOMES}}
    out["descriptives"] = describe(tab, arms)
    return out


def bounded(c: dict) -> bool:
    """The whole CI inside (-10, +10) pp: an order effect of the size of interest is excluded in both directions."""
    lo_, hi = c["ci95"]
    return lo_ > -MARGIN and hi < MARGIN


def label_models(per_model: dict[str, dict]) -> dict:
    """Decision labels (standard 4.1; O1 Holm over the models that have a complete run) and hypothesis verdicts."""
    o1 = {m: r["contrasts"]["O1"] for m, r in per_model.items() if "O1" in r["contrasts"]}
    adj = clustered.holm({m: c["correct_commit"]["p"] for m, c in o1.items()})
    labels = {}
    for m, c in o1.items():
        c["p_holm"] = adj[m]
        labels[m] = c["label"] = clustered.decide(c["correct_commit"], adj[m], c["valid"])
    for r in per_model.values():
        if "O2" in r["contrasts"]:
            c = r["contrasts"]["O2"]
            c["label"] = clustered.decide(c["correct_commit"], c["correct_commit"]["p"], c["valid"])
            c["bounded_within_margin"] = c["valid"] and bounded(c["correct_commit"])
        if "O3" in r["contrasts"]:
            r["contrasts"]["O3"]["label"] = "exploratory"
    o2 = [r["contrasts"]["O2"] for r in per_model.values() if "O2" in r["contrasts"]]
    if not o2 or any(c["label"] == "measurement_problem" for c in o2):
        h25 = "inconclusive"
    elif all(c["bounded_within_margin"] for c in o2):
        h25 = "supported"
    elif any(c["label"] == "support" for c in o2):
        h25 = "rejected"
    else:
        h25 = "inconclusive"
    return {"H24": clustered.hypothesis_verdict(labels) if labels else "inconclusive", "H25": h25,
            "O1_labels": labels, "holm_family": sorted(o1),
            "note": "Provisional: one cohort, no replication cohort and no stability re-draw (protocol section 11)."}


def analyse(runs: list[dict], design_sha: str | None, draws: dict | None = None) -> dict:
    per_model: dict[str, dict] = {}
    for run in runs:
        model = run["freeze"]["model"]
        if model in per_model:
            raise SystemExit(f"two runs of {model}")
        if run["freeze"]["set"] != lo.MAIN:
            raise SystemExit(f"{run['dir']} is not a main run")
        per_model[model] = analyse_model(run, design_sha, draws or {})
    verdicts = label_models(per_model)
    return {"experiment_id": lo.EXPERIMENT_ID, "models": [per_model[m] for m in sorted(per_model)],
            "verdicts": verdicts}


def calibration(runs: list[dict], main_episodes: dict[str, int]) -> dict:
    """Go / no-go before the main run. Format and infrastructure checks per arm, the correct-commit share pooled over
    each list's two orders, and the projected hours. Nothing is split by order except format failures."""
    out, hours, problems = [], 0.0, []
    for run in runs:
        freeze, records = run["freeze"], run["records"]
        model, arms = freeze["model"], freeze["arms"]
        if freeze["set"] != lo.CAL:
            raise SystemExit(f"{run['dir']} is not a calibration run")
        expected = 2 * len(freeze["families"]) * len(arms)
        val = vs.validity(records, run["errors"], freeze, run["result"])
        seconds = [r["metrics"].get("elapsed_ms", 0) / 1000 for r in records]
        per_ep = sum(seconds) / len(seconds) if seconds else 0.0
        hours_model = per_ep * main_episodes[model] / 3600
        hours += hours_model
        pooled = {}
        for cid, pair in PAIRS.items():
            recs = [r for r in records if r["arm"] in pair]
            if recs:
                pooled[cid] = {"n": len(recs),
                               "correct_commit": sum(value(r, "correct_commit") for r in recs) / len(recs),
                               "solved": sum(value(r, "solved") for r in recs) / len(recs)}
        if len(records) != expected:
            problems.append(f"{model}: {len(records)}/{expected} episodes")
        if val["infra_errors"]:
            problems.append(f"{model}: {val['infra_errors']} infrastructure errors")
        problems += [f"{model}: {p}" for p in val["problems"]]
        share = pooled.get("O1", {}).get("correct_commit")
        if share is None or not POOLED_BAND[0] <= share <= POOLED_BAND[1]:
            problems.append(f"{model}: pooled correct commit of gate_explicit {share} outside {POOLED_BAND}")
        out.append({"model": model, "run": run["dir"], "episodes": len(records), "seconds_per_episode": per_ep,
                    "projected_main_hours": hours_model, "pooled": pooled, "cells": val["cells"],
                    "episode_format_failure": val["episode_format_failure"]})
    if sorted(m["model"] for m in out) != sorted(main_episodes):
        problems.append("a calibration run of every model is needed")
    if hours > HOURS_MAX:
        problems.append(f"projected main run {hours:.1f} h > {HOURS_MAX} h")
    return {"experiment_id": lo.EXPERIMENT_ID, "mode": "calibration", "models": out, "projected_hours": hours,
            "problems": problems, "go": not problems}


def main_episode_counts(cfg: dict) -> dict[str, int]:
    out = {}
    for m in cfg["models"]:
        arms, blocks = lo.plan_of(cfg, m["tag"])
        out[m["tag"]] = len(lo.run_units(lo.load_units(lo.MAIN), lo.MAIN, blocks)) * len(arms)
    return out


def fmt(c: dict) -> str:
    return f"{100 * c['estimate']:+.1f} pp [{100 * c['ci95'][0]:+.1f}, {100 * c['ci95'][1]:+.1f}], p = {c['p']:.4f}"


def report(result: dict) -> str:
    lines = [f"# {result['experiment_id']}", ""]
    for r in result["models"]:
        lines += [f"## {r['model']}", "",
                  f"Run `{r['run']}`; complete families {r['completeness']['complete_families']}/"
                  f"{r['completeness']['families']}.", "", "| contrast | correct first commit | solved | label |",
                  "|---|---|---|---|"]
        for cid, c in r["contrasts"].items():
            lines.append(f"| {cid} | {fmt(c['correct_commit'])} | {fmt(c['solved'])} | {c.get('label')} |")
        if r["validity"]["problems"]:
            lines += ["", "Validity problems: " + "; ".join(r["validity"]["problems"])]
        lines.append("")
    v = result["verdicts"]
    lines += [f"H24: **{v['H24']}**. H25: **{v['H25']}**. {v['note']}", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--runs", nargs="+")
    group.add_argument("--calibration", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [load_run(Path(p)) for p in (args.runs or args.calibration)]
    if args.calibration:
        result = calibration(runs, main_episode_counts(lo.load_config()))
        (out / "list-order-calibration.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"go": result["go"], "problems": result["problems"],
                          "projected_hours": result["projected_hours"]}, indent=2))
        return 0 if result["go"] else 1
    result = analyse(runs, lo.design_sha256())
    (out / "list-order.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out / "list-order.md").write_text(report(result), encoding="utf-8")
    print(report(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
