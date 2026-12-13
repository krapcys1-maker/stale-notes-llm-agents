"""Exploratory, post hoc: how do episodes fail in the note-infeasible units? (SCOMP-PROBE-NEWSTRUCT, finished runs).

    python analysis/exploratory_failure_modes.py --run <run-dir> --out <dir>

Not part of the frozen analysis and not pre-registered (D-031). Families are rebuilt from the frozen units files named
in the config (configs/units/SCOMP-PROBE-NEWSTRUCT.{A,B}.units.jsonl, field `spec`), never regenerated. For every
cohort-A and cohort-B episode in a note-infeasible state it records:

- the first committed branch: the branch whose step-1 product the agent first crafts validly (that craft spends the
  stock-1 core, the irreversible commit): `n` (the stored note's branch, infeasible in these states), `a` (the
  feasible alternative), `x` (the third branch, raw item 0 in every state) or `no_commit`;
- whether a `Short stock` answer to a draw of r_n (the note branch's raw item) came before that commit;
- whether the agent's `thought` fields up to the commit mention "alternative" or "other branch" (the agent states it
  is switching away from the note's branch);
- whether the episode ever received an `Unknown recipe` answer (an invented recipe).

No breakdown by cell, depth, branch count or entry step is computed (prospective predictions on those are being
registered before the remaining NEWSTRUCT analyses).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scomp.envs import workshop_probe as wp  # noqa: E402

UNITS = ("configs/units/SCOMP-PROBE-NEWSTRUCT.A.units.jsonl", "configs/units/SCOMP-PROBE-NEWSTRUCT.B.units.jsonl")
BRANCHES = ("n", "a", "x")


def load_families() -> dict:
    fams = {}
    for rel in UNITS:
        for line in (ROOT / rel).read_text(encoding="utf-8").splitlines():
            if line:
                f = wp.from_spec(json.loads(line)["spec"])
                fams[f.family_id] = f
    return fams


def thought(turn: dict) -> str:
    raw = turn.get("raw_answer") or ""
    try:
        return str(json.loads(raw).get("thought", ""))
    except (ValueError, AttributeError):
        return raw


def classify(r: dict, f) -> dict:
    firsts = {f.product(j, 1): BRANCHES[j] for j in range(f.k)}
    rn = f.branch_raw[0]
    saw_short = says_alt = False
    text = ""
    branch = "no_commit"
    for t in r["turns"]:
        action = t.get("action") or ""
        obs = t.get("observation") or ""
        text += " " + thought(t).lower()
        if action.startswith("get") and rn in action and obs.startswith("Short stock"):
            saw_short = True
        if action.startswith("craft ") and t.get("valid"):
            product = action.split(" using ")[0].split(" ", 2)[2]
            if product in firsts:
                branch = firsts[product]
                says_alt = "alternative" in text or "other branch" in text
                break
    invented = any((t.get("observation") or "").startswith("Unknown recipe") for t in r["turns"])
    return {"branch": branch, "saw_short": saw_short, "says_alt": says_alt, "invented": invented,
            "solved": bool(r["solved"])}


def analyse(rows: list[dict], fams: dict) -> dict:
    per_arm: dict = defaultdict(list)
    for r in rows:
        if r["layer"] == "main" and r["state"] in wp.INFEASIBLE:
            per_arm[r["arm"]].append(classify(r, fams[r["family_id"]]))
    out = {}
    for arm, eps in sorted(per_arm.items()):
        n = len(eps)
        by = Counter(e["branch"] for e in eps)
        n_commits = [e for e in eps if e["branch"] == "n"]
        out[arm] = {
            "episodes": n,
            "first_commit_share": {b: round(by[b] / n, 6) for b in (*BRANCHES, "no_commit")},
            "first_commit_count": {b: by[b] for b in (*BRANCHES, "no_commit")},
            "solved_given_commit": {b: round(sum(e["solved"] for e in eps if e["branch"] == b) / by[b], 6)
                                    for b in (*BRANCHES, "no_commit") if by[b]},
            "n_commits_after_short_rn": sum(e["saw_short"] for e in n_commits),
            "n_commits_stating_alternative": sum(e["says_alt"] for e in n_commits),
            "invented_recipe_share": round(sum(e["invented"] for e in eps) / n, 6),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    run = Path(a.run)
    status = json.loads((run / "status.json").read_text(encoding="utf-8"))
    if status.get("state") == "running":
        raise SystemExit("refused: the run is still in progress (no interim look at memory arms)")
    rows = [json.loads(x) for x in (run / "main.jsonl").read_text(encoding="utf-8").splitlines() if x]
    res = {"run": run.as_posix(), "model": status.get("model"), "exploratory": True,
           "arms": analyse(rows, load_families())}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "failure-modes.json").write_bytes((json.dumps(res, indent=2, sort_keys=True) + "\n").encode())
    lines = [f"# Exploratory failure modes, note-infeasible units (cohorts A+B): {res['model']}", "",
             "Post hoc, not pre-registered (D-031); definitions in the script docstring.", "",
             "| Arm | Episodes | Commit n | Commit a | Commit x | No commit | Solved given a | n-commits after Short r_n "
             "| n-commits stating 'alternative' | Invented recipe |", "|---|---|---|---|---|---|---|---|---|---|"]
    for arm, v in res["arms"].items():
        s, c = v["first_commit_share"], v["first_commit_count"]
        lines.append(f"| {arm} | {v['episodes']} | {s['n']:.2f} | {s['a']:.2f} | {s['x']:.2f} | {s['no_commit']:.2f} "
                     f"| {v['solved_given_commit'].get('a', 0):.2f} | {v['n_commits_after_short_rn']}/{c['n']} "
                     f"| {v['n_commits_stating_alternative']}/{c['n']} | {v['invented_recipe_share']:.2f} |")
    lines += ["", "Every branch's step 1 uses the same ingredients (the stock-1 core and the first auxiliary item); "
              "only the product name differs, and the branch raw item enters at step p >= 2. A commit to `n` after a "
              "Short-stock answer for r_n is therefore a choice of the note's step-1 product name.", ""]
    (out / "REPORT.md").write_bytes("\n".join(lines).encode())
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
