"""Frozen analysis of SCOMP-NEWSTRUCT-CONFIRM-V2 (protocol docs/protocols/SCOMP-NEWSTRUCT-CONFIRM-V2.md, section 8).

    python analysis/newstruct_confirm_v2.py --run <run-dir> --out <dir>

The contrasts, outcomes, family clusters, tests, Holm families, decision rule, H22 rule and completeness rule are those
of `analysis/newstruct_confirm.py` (SCOMP-NEWSTRUCT-CONFIRM protocol 7), imported from it where they do not depend on
the experiment id and repeated here, with this experiment's id, where they do. Changed: the validity.
`analysis/validity_standard.py` implements ANALYSIS-STANDARD section 8 completely: per (level, arm) cell the
format and syntax turn shares <= 5 %, infrastructure errors <= 2 %, the design hash, the model id and API version,
and, for every contrast, the gap in the share of episodes with a format failure between its two arms <= 5 pp (the
rule the v1 analysis dropped). A failed global check makes every label measurement_problem; a failing cell or gap
makes measurement_problem only the contrasts that use it. A calibration run directory is refused.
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
import newstruct_budget as nab  # noqa: E402
import newstruct_confirm as anc  # noqa: E402
import validity_standard as vs  # noqa: E402
from scomp.runners import newstruct_budget as nb  # noqa: E402
from scomp.runners import newstruct_confirm_v2 as nc2  # noqa: E402

CAL, GEN = nc2.CAL, nc2.GEN
PRIMARY, SECONDARY, H22 = anc.PRIMARY, anc.SECONDARY, anc.H22
Families, bad_cells, global_problems, h22_verdict = anc.Families, anc.bad_cells, anc.global_problems, anc.h22_verdict
COMPLETE_MIN = anc.COMPLETE_MIN


def table(records: list[dict]) -> dict:
    out: dict = defaultdict(dict)
    for r in records:
        if r.get("cohort") == "cohort_b" and r.get("experiment_id") == nc2.EXPERIMENT_ID:
            out[(r["layer"], r["arm"])][r["unit"]] = r
    return out


def completeness(freeze: dict, records: list[dict]) -> dict:
    """As `analysis/newstruct_confirm.py::completeness`, for this experiment's records."""
    pool = nc2.nc.run_units(nc2.nc.load_units(ROOT), freeze["families"])
    units = [u["unit"] for u in pool]
    have: dict[str, set] = defaultdict(set)
    for r in records:
        if r.get("cohort") == "cohort_b" and r.get("experiment_id") == nc2.EXPERIMENT_ID:
            have[r["unit"]].add((r["layer"], r["arm"]))
    need = len(nc2.LEVELS) * len(nc2.ARMS)
    bad_units = sorted(u for u in units if len(have.get(u, ())) != need)
    bad_fams = {u["family_id"] for u in pool if u["unit"] in bad_units}
    fams = sorted({u["family_id"] for u in pool})
    share = (len(fams) - len(bad_fams)) / len(fams) if fams else 0.0
    return {"complete": not bad_units, "families": len(fams), "complete_families": len(fams) - len(bad_fams),
            "share": share, "incomplete_units": bad_units, "incomplete_families": sorted(bad_fams),
            "floor": COMPLETE_MIN, "analysable": share >= COMPLETE_MIN,
            "keep": {u["unit"] for u in pool if u["family_id"] not in bad_fams}}


def valid_for(val: dict, treat: str, ctrl: str, level: str) -> bool:
    """Protocol 7.4: the v1 rule (no global problem, no failing cell among the contrast's cells) and the episode
    format-failure gap of the contrast's two arms (ANALYSIS-STANDARD section 8)."""
    if not anc.valid_for(val, treat, ctrl, level):
        return False
    gap = val.get("format_gaps", {}).get(f"{level}|{treat}|{ctrl}")
    return bool(gap and gap["ok"])


def analyse(freeze: dict, records: list[dict], errors_log: list[dict], result: dict | None, kw: dict,
            design_sha256: str | None) -> dict:
    comp = completeness(freeze, records)
    fams = Families(freeze["families"], comp.pop("keep"))
    records = [r for r in records if r.get("unit") in fams.units]
    for r in records:
        r["dec"] = fams.outcomes(r)
    val = vs.validity(records, errors_log, freeze, result, design_sha256)
    val["format_gaps"] = vs.contrast_gaps(val, [(t, c, lv) for _id, t, c, _o, _w, lv in PRIMARY + SECONDARY])
    if not comp["analysable"]:
        val = dict(val, valid=False, problems=val["problems"] + [
            f"only {comp['complete_families']}/{comp['families']} families complete (< {COMPLETE_MIN:.0%})"])
    tab = table(records)
    label = f"{freeze['model']}:newstruct-confirm-v2"
    prim = {cid: nab.contrast(tab, fams, cid, t, c, o, w, lv, label, kw) for cid, t, c, o, w, lv in PRIMARY}
    sec = {cid: nab.contrast(tab, fams, cid, t, c, o, w, lv, label, kw) for cid, t, c, o, w, lv in SECONDARY}
    stale = fams.expected("stale")
    for group in (prim, sec):
        for v in group.values():
            if v is not None:
                v["format_gap"] = dict(val["format_gaps"][f"{v['level']}|{v['treatment']}|{v['control']}"],
                                       own_units_gap=vs.sample_gap(tab, stale, v["treatment"], v["control"],
                                                                   v["level"]))
    ph = clustered.holm({k: v["p"] for k, v in prim.items() if v is not None})
    for k, v in prim.items():
        if v is not None:
            v["p_holm"] = ph.get(k)
            v["decision"] = nab.decide(v, ph[k], valid_for(val, v["treatment"], v["control"], v["level"]))
    sh = clustered.holm({k: v["p"] for k, v in sec.items() if v is not None})
    for k, v in sec.items():
        if v is not None:
            v["p_holm_secondary"] = sh.get(k)
            v["outcome_exploratory"] = nab.decide(v, sh[k], valid_for(val, v["treatment"], v["control"], v["level"]))
    labels = {k: (v["decision"] if v is not None else "measurement_problem") for k, v in prim.items()}
    return {"experiment_id": nc2.EXPERIMENT_ID, "model": freeze["model"], "families": len(freeze["families"]),
            "units": len(fams.units), "budget_s": freeze.get("budget_s"), "validity": val,
            "failing_cells": sorted(bad_cells(val)),
            "failing_gaps": sorted(k for k, g in val["format_gaps"].items() if not g["ok"]),
            "completeness": comp, "global_problems": global_problems(val), "primary": prim, "secondary": sec,
            "descriptives": nab.descriptives(tab, fams), "labels": labels, "hypotheses": {"H22": h22_verdict(labels)}}


def main(argv: list[str] | None = None, kw: dict | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    rd = Path(args.run)
    freeze = json.loads((rd / "freeze.json").read_text(encoding="utf-8"))
    if freeze.get("experiment_id") != nc2.EXPERIMENT_ID:
        raise SystemExit(f"{rd} is not a {nc2.EXPERIMENT_ID} run")
    if freeze.get("purpose") != "confirmatory":
        raise SystemExit(f"refused: {rd} is a {freeze.get('purpose')} run, not the confirmatory run (protocol 7)")
    st = rd / "status.json"
    if st.exists() and json.loads(st.read_text(encoding="utf-8")).get("state") == "running":
        raise SystemExit(f"refused: {rd} is still running (no interim look, protocol section 8)")
    res_path = rd / "result.json"
    result = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else None
    design = nb.common.sha256_bytes(nb.common.canonical_json(nc2.verify_design(ROOT)))
    out = analyse(freeze, nab.read_jsonl(rd / "main.jsonl"), nab.read_jsonl(rd / "errors.jsonl"), result, kw or {},
                  design)
    out["run"] = rd.as_posix()
    od = Path(args.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / "newstruct-confirm-v2.json").write_bytes(
        (json.dumps(out, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))
    print(json.dumps({"labels": out["labels"], "hypotheses": out["hypotheses"],
                      "valid": out["validity"]["valid"], "failing_gaps": out["failing_gaps"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
