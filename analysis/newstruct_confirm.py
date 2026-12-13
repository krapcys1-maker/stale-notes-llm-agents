"""Frozen analysis of SCOMP-NEWSTRUCT-CONFIRM (protocol docs/protocols/SCOMP-NEWSTRUCT-CONFIRM.md, section 7).

    python analysis/newstruct_confirm.py --run <run-dir> --out <dir>

Claude Haiku on the fresh SCOMP-NEWSTRUCT-HARD H5 cohort-B units. Primary contrasts (7.1), stale units (both
note-infeasible states), generous level, family clusters, sign-flip randomisation test and union CI
(`analysis/clustered.py`), Holm over C1-C5, decision rule of SCOMP-NEWSTRUCT-BUDGET (`decide`: margin 0.05, ceiling
0.95, floor 0.10):
  C1 probe_first_gate - none, correct first commit;   C2 probe_first_gate - none, solved;
  C3 probe_first_gate - generic_check, correct first commit;
  C4 generic_check - generic_check_own_note, correct first commit (the own stale note's harm, sign reversed so that
     `support` means the harm replicated);
  C5 probe_first_symmetric - probe_first_gate, solved.
Completeness (7.5): only families whose three units have all ten (level, arm) records are analysed (an incomplete
run after a cap stop, failure or pause keeps its complete families, flagged); below 90 % complete families every label
is measurement_problem;
a contrast that cannot be computed is measurement_problem, never silently absent.
H22 (7.2): supported iff C1, C2 and C4 are `support`; rejected iff any of them is reject or harm; else inconclusive.
C3 and C5 keep their own labels. Secondary (7.3): the same five at the calibrated level, plus S1 symmetric - none
(solved, gen), S2 own_note - generic_check (solved, gen), S3 gate - generic_check (solved, gen) and the budget
interaction (gate - none)_cal - (gate - none)_gen in solved; Holm over the secondaries, exploratory. Validity (7.4):
SCOMP-NEWSTRUCT-BUDGET's `validity` (infrastructure errors <= 2 %, format and syntax turns <= 5 % per arm x level,
design hash). A failed global check (errors, overflow, design hash) makes every label measurement_problem; a format or
syntax failure of one (level, arm) cell makes measurement_problem only the contrasts that use that cell (`valid_for`),
so a calibrated-level cell cannot void the generous-level primaries (Haiku's format share reached 4.3-4.5 % at the
calibrated budget in SCOMP-NEWSTRUCT-HARD part H).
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
from scomp.runners import newstruct_budget as nb  # noqa: E402
from scomp.runners import newstruct_confirm as nc  # noqa: E402

CAL, GEN = nc.CAL, nc.GEN
NONE, GENERIC, GATE, SYMMETRIC, OWN_NOTE = nc.NONE, nc.GENERIC, nc.GATE, nc.SYMMETRIC, nc.OWN_NOTE
FIVE = (("C1", GATE, NONE, "correct_commit"), ("C2", GATE, NONE, "solved"),
        ("C3", GATE, GENERIC, "correct_commit"), ("C4", GENERIC, OWN_NOTE, "correct_commit"),
        ("C5", SYMMETRIC, GATE, "solved"))
PRIMARY = tuple((cid, t, c, o, "stale", GEN) for cid, t, c, o in FIVE)
SECONDARY = tuple((f"{cid}-cal", t, c, o, "stale", CAL) for cid, t, c, o in FIVE) + (
    ("S1", SYMMETRIC, NONE, "solved", "stale", GEN), ("S2", OWN_NOTE, GENERIC, "solved", "stale", GEN),
    ("S3", GATE, GENERIC, "solved", "stale", GEN), ("S4", GATE, NONE, "solved", "stale", "interaction"))
H22 = ("C1", "C2", "C4")


class Families:
    """The frozen family subset of cohort B, rebuilt from the units file (the interface `nab.contrast` reads)."""

    def __init__(self, families: list[str], keep: set[str] | None = None) -> None:
        self.units_set = nc.UNIT_SET
        self.units = {u["unit"]: u for u in nc.run_units(nc.load_units(ROOT), families)
                      if keep is None or u["unit"] in keep}
        self.ctx = nb.Context({"run": list(self.units.values())})

    def expected(self, which: str) -> list[str]:
        return sorted(u for u, rec in self.units.items() if nab.in_set(rec["state"], which))

    def outcomes(self, rec: dict) -> dict:
        unit = self.units[rec["unit"]]
        return nb.decision_metrics(rec["turns"], self.ctx.family(unit), unit["state"], rec["metrics"]["outcome"],
                                   (rec.get("decoding") or {}).get("num_ctx"))


def table(records: list[dict]) -> dict:
    out: dict = defaultdict(dict)
    for r in records:
        if r.get("cohort") == "cohort_b" and r.get("experiment_id") == nc.EXPERIMENT_ID:
            out[(r["layer"], r["arm"])][r["unit"]] = r
    return out


def bad_cells(val: dict) -> set[str]:
    """`<level>|<arm>` cells whose format or syntax share passes its 5 % bound."""
    return {k for k, c in val["cells"].items()
            if c["live_turns"] and (c["format_share"] > nab.FORMAT_MAX or c["syntax_share"] > nab.SYNTAX_MAX)}


def global_problems(val: dict) -> list[str]:
    cells = bad_cells(val)
    return [p for p in val["problems"] if not any(p.startswith(f"{k}:") for k in cells)]


def valid_for(val: dict, treat: str, ctrl: str, level: str) -> bool:
    """Protocol 7.4: no global problem and no failing cell among the contrast's (level, arm) cells."""
    if not val["episodes"] or global_problems(val):
        return False
    levels = (CAL, GEN) if level == "interaction" else (level,)
    cells = bad_cells(val)
    return not any(f"{lv}|{a}" in cells for lv in levels for a in (treat, ctrl))


COMPLETE_MIN = 0.90  # share of the frozen families that must be complete (protocol 7.5)


def completeness(freeze: dict, records: list[dict]) -> dict:
    """A family is complete when all (level, arm) records of its three units are present; the analysis reads complete
    families only (the clustered tests need equal cluster sizes)."""
    pool = nc.run_units(nc.load_units(ROOT), freeze["families"])
    units = [u["unit"] for u in pool]
    have: dict[str, set] = defaultdict(set)
    for r in records:
        if r.get("cohort") == "cohort_b" and r.get("experiment_id") == nc.EXPERIMENT_ID:
            have[r["unit"]].add((r["layer"], r["arm"]))
    need = len(nc.LEVELS) * len(nc.ARMS)
    bad_units = sorted(u for u in units if len(have.get(u, ())) != need)
    bad_fams = {u["family_id"] for u in pool if u["unit"] in bad_units}
    fams = sorted({u["family_id"] for u in pool})
    share = (len(fams) - len(bad_fams)) / len(fams) if fams else 0.0
    return {"complete": not bad_units, "families": len(fams), "complete_families": len(fams) - len(bad_fams),
            "share": share, "incomplete_units": bad_units, "incomplete_families": sorted(bad_fams),
            "floor": COMPLETE_MIN, "analysable": share >= COMPLETE_MIN,
            "keep": {u["unit"] for u in pool if u["family_id"] not in bad_fams}}


def h22_verdict(labels: dict[str, str | None]) -> str:
    got = [labels.get(c) or "measurement_problem" for c in H22]
    if any(g in ("reject", "harm", "measurement_problem") for g in got):
        return "measurement_problem" if "measurement_problem" in got else "rejected"
    return "supported" if all(g == "support" for g in got) else "inconclusive"


def analyse(freeze: dict, records: list[dict], errors_log: list[dict], result: dict | None, kw: dict,
            design_sha256: str | None) -> dict:
    comp = completeness(freeze, records)
    fams = Families(freeze["families"], comp.pop("keep"))
    records = [r for r in records if r.get("unit") in fams.units]
    for r in records:
        r["dec"] = fams.outcomes(r)
    val = nab.validity(records, errors_log, freeze, result, design_sha256)
    if not comp["analysable"]:
        val = dict(val, valid=False, problems=val["problems"] + [
            f"only {comp['complete_families']}/{comp['families']} families complete (< {COMPLETE_MIN:.0%})"])
    tab = table(records)
    label = f"{freeze['model']}:newstruct-confirm"
    prim = {cid: nab.contrast(tab, fams, cid, t, c, o, w, lv, label, kw) for cid, t, c, o, w, lv in PRIMARY}
    sec = {cid: nab.contrast(tab, fams, cid, t, c, o, w, lv, label, kw) for cid, t, c, o, w, lv in SECONDARY}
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
    return {"experiment_id": nc.EXPERIMENT_ID, "model": freeze["model"], "families": len(freeze["families"]),
            "units": len(fams.units), "budget_s": freeze.get("budget_s"), "validity": val,
            "failing_cells": sorted(bad_cells(val)), "completeness": comp, "global_problems": global_problems(val), "primary": prim,
            "secondary": sec, "descriptives": nab.descriptives(tab, fams), "labels": labels,
            "hypotheses": {"H22": h22_verdict(labels)}}


def main(argv: list[str] | None = None, kw: dict | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    rd = Path(args.run)
    freeze = json.loads((rd / "freeze.json").read_text(encoding="utf-8"))
    if freeze.get("experiment_id") != nc.EXPERIMENT_ID:
        raise SystemExit(f"{rd} is not a {nc.EXPERIMENT_ID} run")
    st = rd / "status.json"
    if st.exists() and json.loads(st.read_text(encoding="utf-8")).get("state") == "running":
        raise SystemExit(f"refused: {rd} is still running (no interim look, protocol section 7)")
    res_path = rd / "result.json"
    result = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else None
    design = nb.common.sha256_bytes(nb.common.canonical_json(nc.verify_design(ROOT)))
    out = analyse(freeze, nab.read_jsonl(rd / "main.jsonl"), nab.read_jsonl(rd / "errors.jsonl"), result, kw or {},
                  design)
    out["run"] = rd.as_posix()
    od = Path(args.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / "newstruct-confirm.json").write_bytes(
        (json.dumps(out, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))
    print(json.dumps({"labels": out["labels"], "hypotheses": out["hypotheses"],
                      "valid": out["validity"]["valid"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
