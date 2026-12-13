"""Frozen analysis of SCOMP-NEWSTRUCT-CONFIRM-LOCAL (protocol docs/protocols/SCOMP-NEWSTRUCT-CONFIRM-LOCAL.md, 7).

    python analysis/newstruct_confirm_local.py --runs <run-dir> [<run-dir> ...] --out <dir>

Per model (Gemma 4 12B, Qwen3.5 9B; SCOMP-PROBE-NEWSTRUCT cohort B), primary contrasts (7.1), stale units (both
note-infeasible states), generous level, family clusters, sign-flip randomisation test and union CI
(`analysis/clustered.py`), Holm over L1-L5 within each model, decision rule of SCOMP-NEWSTRUCT-BUDGET (`nab.decide`):
  L1 probe_first_symmetric - none, solved;   L2 probe_first_symmetric - none, correct first commit;
  L3 probe_first_symmetric - probe_first_gate, solved;   L4 probe_first_gate - none, solved;
  L5 generic_check - generic_check_own_note, correct first commit (the own stale note's harm, sign reversed so that
     `support` means the harm replicated).
H23 per model (7.2): supported iff L1 and L3 are support; rejected iff L1 or L3 is reject or harm;
measurement_problem if either is; else inconclusive. Over the two models: supported if both are supported,
partially_supported if one is and neither is rejected, rejected if both are rejected, else inconclusive.
Secondary (7.3), exploratory, Holm over the secondaries per model: L1-L5 at cal; S1 symmetric - generic_check
(solved, gen); S2 own_note - generic_check (solved, gen); S3 interaction (symmetric - none)_cal - (..)_gen, solved.
Validity (7.4) and completeness (7.5) as SCOMP-NEWSTRUCT-CONFIRM: SCOMP-NEWSTRUCT-BUDGET's `validity` (infrastructure
errors <= 2 %, format and syntax turns <= 5 % per (level, arm) cell, context overflow <= 1 %, digest, design hash
against a fresh `verify_design()`); a format or syntax failure voids only the contrasts using that cell
(`anc.valid_for`); only complete families are analysed, and below 90 % complete families, or for a contrast that
cannot be computed, the label is measurement_problem.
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
import newstruct_confirm as anc  # noqa: E402  (frozen helpers: bad_cells, global_problems, valid_for)
from scomp.runners import newstruct_budget as nb  # noqa: E402
from scomp.runners import newstruct_confirm_local as ncl  # noqa: E402

CAL, GEN = ncl.CAL, ncl.GEN
NONE, GENERIC, GATE, SYMMETRIC, OWN_NOTE = ncl.NONE, ncl.GENERIC, ncl.GATE, ncl.SYMMETRIC, ncl.OWN_NOTE
FIVE = (("L1", SYMMETRIC, NONE, "solved"), ("L2", SYMMETRIC, NONE, "correct_commit"),
        ("L3", SYMMETRIC, GATE, "solved"), ("L4", GATE, NONE, "solved"),
        ("L5", GENERIC, OWN_NOTE, "correct_commit"))
PRIMARY = tuple((cid, t, c, o, "stale", GEN) for cid, t, c, o in FIVE)
SECONDARY = tuple((f"{cid}-cal", t, c, o, "stale", CAL) for cid, t, c, o in FIVE) + (
    ("S1", SYMMETRIC, GENERIC, "solved", "stale", GEN), ("S2", OWN_NOTE, GENERIC, "solved", "stale", GEN),
    ("S3", SYMMETRIC, NONE, "solved", "stale", "interaction"))
H23 = ("L1", "L3")
COMPLETE_MIN = 0.90


class Families:
    """The frozen families of cohort B (complete ones only), the interface `nab.contrast` reads."""

    def __init__(self, families: list[str] | None, keep: set[str] | None = None) -> None:
        self.units_set = ncl.UNIT_SET
        self.units = {u["unit"]: u for u in ncl.run_units(ncl.load_units(ROOT), families)
                      if keep is None or u["unit"] in keep}
        self.ctx = nb.Context({"run": list(self.units.values())})

    def expected(self, which: str) -> list[str]:
        return sorted(u for u, rec in self.units.items() if nab.in_set(rec["state"], which))

    def outcomes(self, rec: dict) -> dict:
        unit = self.units[rec["unit"]]
        return nb.decision_metrics(rec["turns"], self.ctx.family(unit), unit["state"], rec["metrics"]["outcome"],
                                   (rec.get("decoding") or {}).get("num_ctx"))


def ours(r: dict) -> bool:
    return r.get("cohort") == "cohort_b" and r.get("experiment_id") == ncl.EXPERIMENT_ID


def table(records: list[dict]) -> dict:
    out: dict = defaultdict(dict)
    for r in records:
        if ours(r):
            out[(r["layer"], r["arm"])][r["unit"]] = r
    return out


def completeness(freeze: dict, records: list[dict]) -> dict:
    """A family is complete when its three units have all ten (level, arm) records (7.5)."""
    pool = ncl.run_units(ncl.load_units(ROOT), freeze.get("families"))
    have: dict[str, set] = defaultdict(set)
    for r in records:
        if ours(r):
            have[r["unit"]].add((r["layer"], r["arm"]))
    need = len(ncl.LEVELS) * len(ncl.ARMS)
    bad_units = sorted(u["unit"] for u in pool if len(have.get(u["unit"], ())) != need)
    bad_fams = {u["family_id"] for u in pool if u["unit"] in bad_units}
    fams = sorted({u["family_id"] for u in pool})
    share = (len(fams) - len(bad_fams)) / len(fams) if fams else 0.0
    return {"complete": not bad_units, "families": len(fams), "complete_families": len(fams) - len(bad_fams),
            "share": share, "incomplete_units": bad_units, "incomplete_families": sorted(bad_fams),
            "floor": COMPLETE_MIN, "analysable": share >= COMPLETE_MIN,
            "keep": {u["unit"] for u in pool if u["family_id"] not in bad_fams}}


def h23_model(labels: dict[str, str]) -> str:
    got = [labels.get(c) or "measurement_problem" for c in H23]
    if "measurement_problem" in got:
        return "measurement_problem"
    if any(g in ("reject", "harm") for g in got):
        return "rejected"
    return "supported" if all(g == "support" for g in got) else "inconclusive"


def h23_overall(per_model: dict[str, str]) -> str:
    v = list(per_model.values())
    if len(v) == 2 and all(x == "supported" for x in v):
        return "supported"
    if "supported" in v and "rejected" not in v:
        return "partially_supported"
    if len(v) == 2 and all(x == "rejected" for x in v):
        return "rejected"
    return "inconclusive"


def analyse(freeze: dict, records: list[dict], errors_log: list[dict], result: dict | None, kw: dict,
            design_sha256: str | None) -> dict:
    comp = completeness(freeze, records)
    fams = Families(freeze.get("families"), comp.pop("keep"))
    records = [r for r in records if r.get("unit") in fams.units]
    for r in records:
        r["dec"] = fams.outcomes(r)
    val = nab.validity(records, errors_log, freeze, result, design_sha256)
    if not comp["analysable"]:
        val = dict(val, valid=False, problems=val["problems"] + [
            f"only {comp['complete_families']}/{comp['families']} families complete (< {COMPLETE_MIN:.0%})"])
    tab = table(records)
    label = f"{freeze['model']}:newstruct-confirm-local"
    prim = {cid: nab.contrast(tab, fams, cid, t, c, o, w, lv, label, kw) for cid, t, c, o, w, lv in PRIMARY}
    sec = {cid: nab.contrast(tab, fams, cid, t, c, o, w, lv, label, kw) for cid, t, c, o, w, lv in SECONDARY}
    ph = clustered.holm({k: v["p"] for k, v in prim.items() if v is not None})
    for k, v in prim.items():
        if v is not None:
            v["p_holm"] = ph[k]
            v["decision"] = nab.decide(v, ph[k], anc.valid_for(val, v["treatment"], v["control"], v["level"]))
    sh = clustered.holm({k: v["p"] for k, v in sec.items() if v is not None})
    for k, v in sec.items():
        if v is not None:
            v["p_holm_secondary"] = sh[k]
            v["outcome_exploratory"] = nab.decide(v, sh[k], anc.valid_for(val, v["treatment"], v["control"],
                                                                          v["level"]))
    labels = {k: (v["decision"] if v is not None else "measurement_problem") for k, v in prim.items()}
    return {"model": freeze["model"], "lane": freeze.get("lane"), "decoding": freeze.get("decoding"),
            "budget_s": freeze.get("budget_s"), "units": len(fams.units), "completeness": comp, "validity": val,
            "failing_cells": sorted(anc.bad_cells(val)), "global_problems": anc.global_problems(val),
            "primary": prim, "secondary": sec, "descriptives": nab.descriptives(tab, fams), "labels": labels,
            "H23": h23_model(labels)}


def main(argv: list[str] | None = None, kw: dict | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    design = ncl.design_sha256(ROOT)
    models = []
    for run in args.runs:
        rd = Path(run)
        freeze = json.loads((rd / "freeze.json").read_text(encoding="utf-8"))
        if freeze.get("experiment_id") != ncl.EXPERIMENT_ID:
            raise SystemExit(f"{rd} is not a {ncl.EXPERIMENT_ID} run")
        st = rd / "status.json"
        if st.exists() and json.loads(st.read_text(encoding="utf-8")).get("state") == "running":
            raise SystemExit(f"refused: {rd} is still running (no interim look, protocol section 7)")
        res_path = rd / "result.json"
        result = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else None
        m = analyse(freeze, nab.read_jsonl(rd / "main.jsonl"), nab.read_jsonl(rd / "errors.jsonl"), result,
                    kw or {}, design)
        m["run"] = rd.as_posix()
        models.append(m)
    per = {m["model"]: m["H23"] for m in models}
    out = {"experiment_id": ncl.EXPERIMENT_ID, "models": models,
           "hypotheses": {"H23": {"per_model": per, "verdict": h23_overall(per)}}}
    od = Path(args.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / "newstruct-confirm-local.json").write_bytes(
        (json.dumps(out, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))
    print(json.dumps({"labels": {m["model"]: m["labels"] for m in models}, "H23": out["hypotheses"]["H23"]},
                     indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
