"""Exploratory, post hoc: when should the stored note be shown? (SCOMP-PROBE-NEWSTRUCT, finished runs only).

    python analysis/exploratory_routing.py --run <run-dir> --out <dir>

Not part of the frozen analysis (analysis/probe_newstruct.py) and not pre-registered; written after the run finished
(D-030). It recombines the per-unit outcomes of two frozen arms of the same family and state into routing policies
over all 288 units of a cohort (96 families x 3 states):

- `gate`: always show the note with the directive (arm probe_first_gate);
- `cue`: never show it (arm probe_first_cue; identical text without the note block);
- `visible_drop`: drop the note when the manifest already shows its branch item at 0 (infeasible_visible), else gate;
- `probe_reveal`: show the note only in the feasible state, i.e. as if it were revealed after a successful probe of
  its unknown precondition; cue in both infeasible states;
- `oracle_unit`: the better of gate and cue on every unit (upper bound, not a policy).

By construction these contrasts re-express results the frozen analysis already reports and add no evidence:
probe_reveal - cue = (gate - cue in the feasible state) / 3, i.e. the manipulation check / 3, and
probe_reveal - gate = -(2/3) x P3 (P3 = gate - cue over the two infeasible states). They show only what a policy
would gain if a mid-episode reveal kept the full feasible-state gain and cost nothing in the infeasible states.

Caveats, stated in the report: `probe_reveal` is approximated by the gate's outcome where the note was shown from the
start, not after a probe; the policies are chosen with knowledge of the arm-level results of this run; one model.
Family-cluster bootstrap (5,000 resamples, seed 1), percentile 95% interval of the per-family mean difference.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

STATES = ("feasible", "infeasible_unknown", "infeasible_visible")
POLICIES = ("gate", "cue", "visible_drop", "probe_reveal", "oracle_unit")
CONTRASTS = (("probe_reveal", "cue"), ("probe_reveal", "gate"), ("visible_drop", "gate"))


def choose(policy: str, state: str, gate: int, cue: int) -> int:
    if policy == "gate":
        return gate
    if policy == "cue":
        return cue
    if policy == "visible_drop":
        return cue if state == "infeasible_visible" else gate
    if policy == "probe_reveal":
        return gate if state == "feasible" else cue
    if policy == "oracle_unit":
        return max(gate, cue)
    raise ValueError(policy)


def analyse(rows: list[dict], seed: int = 1, n_boot: int = 5000) -> dict:
    solved = {(r["cohort"], r["family_id"], r["state"], r["arm"]): int(bool(r["solved"]))
              for r in rows if r["layer"] == "main"}
    out: dict = {}
    for cohort in sorted({k[0] for k in solved}):
        fams = sorted({k[1] for k in solved if k[0] == cohort})
        per_family = {}
        for p in POLICIES:
            per_family[p] = {f: sum(choose(p, s, solved[(cohort, f, s, "probe_first_gate")],
                                           solved[(cohort, f, s, "probe_first_cue")]) for s in STATES) / len(STATES)
                             for f in fams}
        rng = random.Random(seed)
        res = {"families": len(fams), "units": len(fams) * len(STATES),
               "rates": {p: round(sum(v.values()) / len(fams), 6) for p, v in per_family.items()},
               "contrasts": {}}
        for a, b in CONTRASTS:
            d = [per_family[a][f] - per_family[b][f] for f in fams]
            boot = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n_boot))
            res["contrasts"][f"{a} - {b}"] = {"delta": round(sum(d) / len(d), 6),
                                               "ci95": [round(boot[int(0.025 * n_boot) - 1], 6),
                                                        round(boot[int(0.975 * n_boot) - 1], 6)]}
        out[cohort] = res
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
    rows = [json.loads(line) for line in (run / "main.jsonl").read_text(encoding="utf-8").splitlines() if line]
    res = {"run": run.as_posix(), "model": status.get("model"), "exploratory": True, "cohorts": analyse(rows)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "routing.json").write_bytes((json.dumps(res, indent=2, sort_keys=True) + "\n").encode())
    lines = [f"# Exploratory routing analysis: {res['model']}", "",
             "Post hoc, not pre-registered (D-030); see the script docstring for the policies and caveats.", ""]
    for c, r in res["cohorts"].items():
        lines += [f"## {c} ({r['families']} families, {r['units']} units)", "",
                  "| Policy | Solved |", "|---|---|"]
        lines += [f"| {p} | {v:.3f} |" for p, v in r["rates"].items()]
        lines += ["", "| Contrast | Delta | 95% CI (family bootstrap) |", "|---|---|---|"]
        lines += [f"| {k} | {v['delta']:+.3f} | [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] |"
                  for k, v in r["contrasts"].items()]
        lines.append("")
    lines += ["Identity: probe_reveal - cue = manipulation check / 3 and probe_reveal - gate = -(2/3) x P3 (both "
              "from the frozen analysis); this table adds no evidence beyond them.", "",
              "Caveats: probe_reveal uses the gate outcome of a note shown from the start, not after a probe; the "
              "policies were formed after seeing this run's arm-level results; one model. A prospective test is "
              "needed before any claim.", ""]
    (out / "REPORT.md").write_bytes("\n".join(lines).encode())
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
