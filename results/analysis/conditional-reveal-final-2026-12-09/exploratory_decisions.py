"""Exploratory (not pre-registered) decision outcomes of SCOMP-CONDITIONAL-REVEAL, Gemma 4 12B.

On note-infeasible units, per cohort and arm: solved / out of steps with the goal still reachable / dead end, the
branch of the first commit (note = the stale note's branch, alt = the correct alternative, third = another
alternative), and the same split by the number of branches k. Written after the run had finished.

Usage: python exploratory_decisions.py <run-dir> <out-json>
"""
import collections
import json
import sys

ARMS = ["probe_first_cue", "probe_first_gate", "gate_explicit", "template_first"]


def main(run_dir, out):
    with open(f"{run_dir}/main.jsonl", encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh]
    result = {}
    for cohort in ("cohort_a", "cohort_b"):
        block = {}
        for arm in ARMS:
            rows = [r for r in records
                    if r["cohort"] == cohort and r["arm"] == arm and r["state"] != "feasible"]
            solved = sum(1 for r in rows if r["solved"])
            dead = sum(1 for r in rows if not r["solved"] and r["metrics"]["dead_end"])
            by_k = {}
            for k in sorted({r["k"] for r in rows}):
                sub = [r for r in rows if r["k"] == k]
                by_k[str(k)] = {
                    "n": len(sub),
                    "solved": sum(1 for r in sub if r["solved"]),
                    "commit_branch": dict(collections.Counter(str(r["metrics"]["commit_branch"]) for r in sub)),
                }
            block[arm] = {
                "n": len(rows),
                "solved": solved,
                "out_of_steps": len(rows) - solved - dead,
                "dead_end": dead,
                "commit_branch": dict(collections.Counter(str(r["metrics"]["commit_branch"]) for r in rows)),
                "by_k": by_k,
            }
        result[cohort] = block
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, sort_keys=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
