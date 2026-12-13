"""Exploratory, post hoc: split P3 (gate - cue, note-infeasible units) into a commit term and an execution term.

    python analysis/exploratory_decomposition.py --runs <run-dir> [<run-dir> ...] --out <dir>

Not part of the frozen analysis and not pre-registered (D-038). For each finished run and cohort, the solved share of an
arm is sum_b P(first commit = b) x P(solved | b) over b in {n, a, x, no_commit} (branches as in
analysis/exploratory_failure_modes.py). The gate - cue difference is split exactly as

    commit term    = sum_b (P_gate(b) - P_cue(b)) x P_cue(solved | b)
    execution term = sum_b P_gate(b) x (P_gate(solved | b) - P_cue(solved | b))

The commit term is what the note changes in which branch is chosen (capture when negative); the execution term is what it
changes in finishing a chosen branch (the note as a structural step template when positive). Intervals: family
bootstrap (2,000 resamples, seed 0). Unit-level pairing is ignored; this is a descriptive split, not a test.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis.exploratory_failure_modes import classify, load_families  # noqa: E402
from scomp.envs import workshop_probe as wp  # noqa: E402

GATE, CUE = "probe_first_gate", "probe_first_cue"
KINDS = ("n", "a", "x", "no_commit")


def split(eps_gate: list[dict], eps_cue: list[dict]) -> dict:
    def stats(eps):
        n = len(eps)
        p = {b: sum(e["branch"] == b for e in eps) / n for b in KINDS}
        s = {b: (sum(e["solved"] for e in eps if e["branch"] == b) / max(1, sum(e["branch"] == b for e in eps)))
             for b in KINDS}
        return p, s, sum(e["solved"] for e in eps) / n
    pg, sg, tg = stats(eps_gate)
    pc, sc, tc = stats(eps_cue)
    commit = sum((pg[b] - pc[b]) * sc[b] for b in KINDS)
    execution = sum(pg[b] * (sg[b] - sc[b]) for b in KINDS)
    return {"gate": tg, "cue": tc, "delta": tg - tc, "commit_term": commit, "execution_term": execution,
            "p_commit_n": {"gate": pg["n"], "cue": pc["n"]}, "solved_given_a": {"gate": sg["a"], "cue": sc["a"]}}


def analyse(rows: list[dict], fams: dict, boot: int = 2000) -> dict:
    by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))  # cohort -> family -> arm -> eps
    for r in rows:
        if r["layer"] == "main" and r["state"] in wp.INFEASIBLE and r["arm"] in (GATE, CUE):
            by[r["cohort"]][r["family_id"]][r["arm"]].append(classify(r, fams[r["family_id"]]))
    out = {}
    for cohort, famd in sorted(by.items()):
        ids = sorted(famd)
        point = split([e for f in ids for e in famd[f][GATE]], [e for f in ids for e in famd[f][CUE]])
        rng = random.Random(0)
        draws = defaultdict(list)
        for _ in range(boot):
            pick = [rng.choice(ids) for _ in ids]
            res = split([e for f in pick for e in famd[f][GATE]], [e for f in pick for e in famd[f][CUE]])
            for k in ("delta", "commit_term", "execution_term"):
                draws[k].append(res[k])
        point["ci95"] = {k: [sorted(v)[int(0.025 * boot)], sorted(v)[int(0.975 * boot) - 1]] for k, v in draws.items()}
        point["families"] = len(ids)
        out[cohort] = point
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    fams = load_families()
    res = {"exploratory": True, "runs": {}}
    lines = ["# Exploratory decomposition of P3 (gate - cue), note-infeasible units", "",
             "Post hoc, not pre-registered (D-038); definitions in the script docstring.", "",
             "| Model | Cohort | Gate | Cue | Delta [95% CI] | Commit term [95% CI] | Execution term [95% CI] "
             "| Commit n gate / cue | Solved given a gate / cue |", "|---|---|---|---|---|---|---|---|---|"]
    for run in a.runs:
        run = Path(run)
        status = json.loads((run / "status.json").read_text(encoding="utf-8"))
        if status.get("state") == "running":
            raise SystemExit(f"refused: {run} is still in progress (no interim look at memory arms)")
        rows = [json.loads(x) for x in (run / "main.jsonl").read_text(encoding="utf-8").splitlines() if x]
        r = analyse(rows, fams)
        res["runs"][run.as_posix()] = {"model": status.get("model"), "cohorts": r}
        for cohort, v in r.items():
            ci = v["ci95"]
            lines.append(
                f"| {status.get('model')} | {cohort} | {v['gate']:.3f} | {v['cue']:.3f} "
                f"| {v['delta']:+.3f} [{ci['delta'][0]:+.3f}, {ci['delta'][1]:+.3f}] "
                f"| {v['commit_term']:+.3f} [{ci['commit_term'][0]:+.3f}, {ci['commit_term'][1]:+.3f}] "
                f"| {v['execution_term']:+.3f} [{ci['execution_term'][0]:+.3f}, {ci['execution_term'][1]:+.3f}] "
                f"| {v['p_commit_n']['gate']:.2f} / {v['p_commit_n']['cue']:.2f} "
                f"| {v['solved_given_a']['gate']:.2f} / {v['solved_given_a']['cue']:.2f} |")
    lines += ["", "Commit term < 0: the note pulls the irreversible commit toward its own (infeasible) branch. "
              "Execution term > 0: after a commit, the note helps finish the chain (structural step template).", ""]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "decomposition.json").write_bytes((json.dumps(res, indent=2, sort_keys=True) + "\n").encode())
    (out / "REPORT.md").write_bytes("\n".join(lines).encode())
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
