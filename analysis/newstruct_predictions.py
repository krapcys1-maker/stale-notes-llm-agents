"""Secondary predictions X1-X5 of docs/protocols/SCOMP-PROBE-NEWSTRUCT-PREDICTIONS.md (D-032), exploratory.

    python analysis/newstruct_predictions.py --run <run-dir> --out <dir>

Implements the registered definitions. Cohorts A and B separately; clusters = family_id; family-cluster bootstrap
(10,000 resamples, seed 1, percentile 95% CI); Holm per model and cohort with m = 8, as registered (the registered
list has seven tests; m = 8 is kept because it was registered and is the more conservative choice).

Implementation notes, fixed before any run was analysed with this script:
- within-family quantities (X2, X3, X3b, X4a, X4b) use the registered sign-flip test on family means;
- the between-family contrasts cannot be sign-flipped: X1 (depth 5 vs depth 3 families) uses a permutation of the
  depth labels among those families, and X5 (coefficient of p with d as a categorical covariate) a permutation of p
  within each depth stratum; both 10,000 draws, seed 1, two-sided;
- X5's per-family quantity is the gate's share of note-branch commits after a Short-stock answer for the note's raw
  item minus the cue's share, over the family's two note-infeasible units (products from the frozen units files, as in
  analysis/exploratory_failure_modes.py).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT))
from exploratory_failure_modes import load_families  # noqa: E402

GATE, CUE = "probe_first_gate", "probe_first_cue"
INF = ("infeasible_unknown", "infeasible_visible")
N, SEED, M_HOLM = 10_000, 1, 8
PREDICTED = {"X1": -1, "X2": +1, "X3": -1, "X3b": -1, "X4a": -1, "X4b": -1, "X5": +1}


def mean(xs):
    return sum(xs) / len(xs)


def signflip(fam_vals, rng):
    obs = abs(mean(fam_vals))
    hit = sum(abs(mean([v if rng.random() < 0.5 else -v for v in fam_vals])) >= obs - 1e-12 for _ in range(N))
    return (hit + 1) / (N + 1)


def within(fam_vals, rng):
    est = mean(fam_vals)
    ci = sorted(mean([rng.choice(fam_vals) for _ in fam_vals]) for _ in range(N))
    return {"estimate": est, "ci95": [ci[int(0.025 * N) - 1], ci[int(0.975 * N) - 1]],
            "p": signflip(fam_vals, rng), "families": len(fam_vals)}


def ols_coef_p(rows):
    """rows: (y, p, d). Coefficient of p with d dummies (Frisch-Waugh: demean y and p within d)."""
    by = defaultdict(list)
    for y, p, d in rows:
        by[d].append((y, p))
    num = den = 0.0
    for vals in by.values():
        my, mp = mean([v[0] for v in vals]), mean([v[1] for v in vals])
        for y, p in vals:
            num += (p - mp) * (y - my)
            den += (p - mp) ** 2
    return num / den if den else float("nan")


def analyse_cohort(rows, fams, rng_seed=SEED):
    unit = {}
    for r in rows:
        unit[(r["family_id"], r["state"], r["arm"])] = r
    families = sorted({r["family_id"] for r in rows})
    res = {}

    def D(f, s):
        return int(unit[(f, s, GATE)]["solved"]) - int(unit[(f, s, CUE)]["solved"])

    # X1
    rng = random.Random(rng_seed)
    fd = {f: mean([D(f, s) for s in INF]) for f in families}
    depth = {f: unit[(f, INF[0], GATE)]["d"] for f in families}
    g5 = [fd[f] for f in families if depth[f] == 5]
    g3 = [fd[f] for f in families if depth[f] == 3]
    est = mean(g5) - mean(g3)
    ci = sorted(mean([rng.choice(g5) for _ in g5]) - mean([rng.choice(g3) for _ in g3]) for _ in range(N))
    pool = g5 + g3
    hit = 0
    for _ in range(N):
        rng.shuffle(pool)
        hit += abs(mean(pool[:len(g5)]) - mean(pool[len(g5):])) >= abs(est) - 1e-12
    res["X1"] = {"estimate": est, "ci95": [ci[int(0.025 * N) - 1], ci[int(0.975 * N) - 1]], "p": (hit + 1) / (N + 1),
                 "families": len(pool), "test": "depth-label permutation (d=5 vs d=3 families)"}
    xs = [(depth[f], fd[f]) for f in families]
    mx, my = mean([x for x, _ in xs]), mean([y for _, y in xs])
    res["X1_slope_supplementary"] = sum((x - mx) * (y - my) for x, y in xs) / sum((x - mx) ** 2 for x, _ in xs)

    # X2
    vals = defaultdict(list)
    for f in families:
        for s in INF:
            g, c = unit[(f, s, GATE)]["metrics"], unit[(f, s, CUE)]["metrics"]
            if g.get("rn_probe_before_commit") and c.get("rn_probe_before_commit"):
                vals[f].append(int(bool(g.get("dead_end"))) - int(bool(c.get("dead_end"))))
    res["X2"] = within([mean(v) for v in vals.values() if v], random.Random(rng_seed))

    # X3, X3b
    res["X3"] = within([D(f, "infeasible_unknown") - D(f, "infeasible_visible") for f in families],
                       random.Random(rng_seed))
    res["X3b"] = within([D(f, "infeasible_visible") for f in families], random.Random(rng_seed))

    # X4a, X4b
    res["X4a"] = within([mean([unit[(f, s, GATE)]["metrics"]["probes"] - unit[(f, s, CUE)]["metrics"]["probes"]
                               for s in INF]) for f in families], random.Random(rng_seed))
    vals = defaultdict(list)
    for f in families:
        for s in INF:
            g, c = unit[(f, s, GATE)]["metrics"].get("first_commit_step"), unit[(f, s, CUE)]["metrics"].get(
                "first_commit_step")
            if g is not None and c is not None:
                vals[f].append(g - c)
    res["X4b"] = within([mean(v) for v in vals.values() if v], random.Random(rng_seed))

    # X5
    def ncommit(r):
        fam = fams[r["family_id"]]
        n1, rn = fam.product(0, 1), fam.branch_raw[0]
        short = False
        for t in r["turns"]:
            a, o = t.get("action") or "", t.get("observation") or ""
            if a.startswith("get") and rn in a and o.startswith("Short stock"):
                short = True
            if a.startswith("craft ") and t.get("valid"):
                prod = a.split(" using ")[0].split(" ", 2)[2]
                if prod in {fam.product(j, 1) for j in range(fam.k)}:
                    return int(short and prod == n1)
        return 0

    y = {f: mean([ncommit(unit[(f, s, GATE)]) - ncommit(unit[(f, s, CUE)]) for s in INF]) for f in families}
    trip = [(y[f], fams[f].p, fams[f].d) for f in families]
    est = ols_coef_p(trip)
    rng = random.Random(rng_seed)
    ci = sorted(ols_coef_p([rng.choice(trip) for _ in trip]) for _ in range(N))
    strata = defaultdict(list)
    for t in trip:
        strata[t[2]].append(t)
    hit = 0
    for _ in range(N):
        perm = []
        for d, ts in strata.items():
            ps = [t[1] for t in ts]
            rng.shuffle(ps)
            perm += [(t[0], p, d) for t, p in zip(ts, ps)]
        hit += abs(ols_coef_p(perm)) >= abs(est) - 1e-12
    res["X5"] = {"estimate": est, "ci95": [ci[int(0.025 * N) - 1], ci[int(0.975 * N) - 1]], "p": (hit + 1) / (N + 1),
                 "families": len(trip), "test": "permutation of p within depth strata"}

    # Holm (m = 8 as registered) and labels
    tests = sorted(PREDICTED, key=lambda k: res[k]["p"])
    running = 0.0
    for i, k in enumerate(tests):
        running = max(running, min(1.0, (M_HOLM - i) * res[k]["p"]))
        res[k]["p_holm"] = running
    for k, sign in PREDICTED.items():
        e = res[k]["estimate"]
        sig = res[k]["p_holm"] < 0.05
        res[k]["predicted_sign"] = "+" if sign > 0 else "-"
        res[k]["label"] = ("consistent" if sig and e * sign > 0 else "contrary" if sig and e * sign < 0
                           else "inconclusive")
    res["amendment1"] = amendment1(unit, families, fams, rng_seed)
    return res


def _ols(rows, xcols):
    """Least squares y ~ 1 + xcols (rows: dicts), returns the coefficient vector (normal equations, Gauss-Jordan)."""
    X = [[1.0] + [float(r[c]) for c in xcols] for r in rows]
    y = [float(r["y"]) for r in rows]
    n = len(X[0])
    A = [[sum(X[i][a] * X[i][b] for i in range(len(X))) for b in range(n)] +
         [sum(X[i][a] * y[i] for i in range(len(X)))] for a in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(A[r][col]))
        if abs(A[piv][col]) < 1e-12:
            return None
        A[col], A[piv] = A[piv], A[col]
        A[col] = [v / A[col][col] for v in A[col]]
        for r in range(n):
            if r != col:
                A[r] = [a - A[r][col] * b for a, b in zip(A[r], A[col])]
    return [A[i][n] for i in range(n)]


def amendment1(unit, families, fams, rng_seed=SEED):
    """X5a and X5b of Amendment 1 (docs/protocols/SCOMP-PROBE-NEWSTRUCT-PREDICTIONS.md); own Holm family, m = 2."""
    from exploratory_failure_modes import classify
    out = {}
    rows = []
    for f in families:
        fam = fams[f]
        c = mean([int(classify(unit[(f, s, GATE)], fam)["branch"] == "n") -
                  int(classify(unit[(f, s, CUE)], fam)["branch"] == "n") for s in INF])
        dd = mean([int(unit[(f, s, GATE)]["solved"]) - int(unit[(f, s, CUE)]["solved"]) for s in INF])
        rows.append({"f": f, "y": c, "yD": dd, "p": fam.p, "d": fam.d, "k": fam.k, "dist": fam.distractor})
    dvals = sorted({r["d"] for r in rows})[1:]
    for r in rows:
        for dv in dvals:
            r[f"d{dv}"] = int(r["d"] == dv)
        r["k3"] = int(r["k"] == 3)
    xcols = ["p"] + [f"d{dv}" for dv in dvals] + ["k3"]
    est = _ols(rows, xcols)[1]
    comp = _ols([{**r, "y": r["yD"]} for r in rows], xcols)[1]
    rng = random.Random(rng_seed)
    boots = []
    for _ in range(N):
        b = _ols([rng.choice(rows) for _ in rows], xcols)
        if b is not None:
            boots.append(b[1])
    boots.sort()
    strata = defaultdict(list)
    for r in rows:
        strata[(r["d"], r["k"])].append(r)
    hit = 0
    for _ in range(N):
        perm = []
        for rs in strata.values():
            ps = [r["p"] for r in rs]
            rng.shuffle(ps)
            perm += [{**r, "p": p} for r, p in zip(rs, ps)]
        hit += abs(_ols(perm, xcols)[1]) >= abs(est) - 1e-12
    out["X5a"] = {"estimate": est, "ci95": [boots[int(0.025 * len(boots)) - 1], boots[int(0.975 * len(boots)) - 1]],
                  "p": (hit + 1) / (N + 1), "families": len(rows), "predicted_sign": "+",
                  "companion_D_coef_p": comp}
    g1 = [r["y"] for r in rows if r["k"] == 3 and r["dist"] == "third_branch"]
    g0 = [r["y"] for r in rows if r["k"] == 2]
    est = mean(g1) - mean(g0)
    rng = random.Random(rng_seed)
    ci = sorted(mean([rng.choice(g1) for _ in g1]) - mean([rng.choice(g0) for _ in g0]) for _ in range(N))
    pool = g1 + g0
    hit = 0
    for _ in range(N):
        rng.shuffle(pool)
        hit += abs(mean(pool[:len(g1)]) - mean(pool[len(g1):])) >= abs(est) - 1e-12
    dec = [r["y"] for r in rows if r["k"] == 3 and r["dist"] != "third_branch"]
    out["X5b"] = {"estimate": est, "ci95": [ci[int(0.025 * N) - 1], ci[int(0.975 * N) - 1]], "p": (hit + 1) / (N + 1),
                  "families": len(pool), "predicted_sign": "+",
                  "descriptive_k3_decoy_mean_C": mean(dec) if dec else None, "k2_mean_C": mean(g0)}
    ps = sorted(("X5a", "X5b"), key=lambda k: out[k]["p"])
    running = 0.0
    for i, k in enumerate(ps):
        running = max(running, min(1.0, (2 - i) * out[k]["p"]))
        out[k]["p_holm"] = running
    for k in ("X5a", "X5b"):
        e, sig = out[k]["estimate"], out[k]["p_holm"] < 0.05
        out[k]["label"] = "consistent" if sig and e > 0 else "contrary" if sig and e < 0 else "inconclusive"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    run = Path(a.run)
    status = json.loads((run / "status.json").read_text(encoding="utf-8"))
    if status.get("state") == "running":
        raise SystemExit("refused: the run is still in progress")
    rows = [json.loads(x) for x in (run / "main.jsonl").read_text(encoding="utf-8").splitlines() if x]
    rows = [r for r in rows if r["layer"] == "main" and r["arm"] in (GATE, CUE) and r["state"] in INF]
    fams = load_families()
    out = {"run": run.as_posix(), "model": status.get("model"), "exploratory": True, "cohorts": {}}
    for coh in sorted({r["cohort"] for r in rows}):
        out["cohorts"][coh] = analyse_cohort([r for r in rows if r["cohort"] == coh], fams)
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    (d / "predictions.json").write_bytes((json.dumps(out, indent=2, sort_keys=True) + "\n").encode())
    lines = [f"# NEWSTRUCT secondary predictions (D-032): {out['model']}", "",
             "Exploratory; definitions and what was seen before registration: "
             "docs/protocols/SCOMP-PROBE-NEWSTRUCT-PREDICTIONS.md.", ""]
    for coh, res in out["cohorts"].items():
        lines += [f"## {coh}", "", "| Test | Predicted | Estimate | 95% CI | p | p (Holm, m=8) | Families | Label |",
                  "|---|---|---|---|---|---|---|---|"]
        for k in PREDICTED:
            v = res[k]
            lines.append(f"| {k} | {v['predicted_sign']} | {v['estimate']:+.3f} | [{v['ci95'][0]:+.3f}, "
                         f"{v['ci95'][1]:+.3f}] | {v['p']:.4f} | {v['p_holm']:.4f} | {v['families']} | {v['label']} |")
        lines += ["", f"X1 supplementary slope of family D on d: {res['X1_slope_supplementary']:+.4f}", ""]
        am = res["amendment1"]
        lines += ["Amendment 1 (own Holm family, m=2; see the predictions file for what was seen before):", "",
                  "| Test | Predicted | Estimate | 95% CI | p | p (Holm, m=2) | Families | Label |",
                  "|---|---|---|---|---|---|---|---|"]
        for k in ("X5a", "X5b"):
            v = am[k]
            lines.append(f"| {k} | + | {v['estimate']:+.3f} | [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | "
                         f"{v['p']:.4f} | {v['p_holm']:.4f} | {v['families']} | {v['label']} |")
        lines += ["", f"X5a companion (D on p, same covariates): {am['X5a']['companion_D_coef_p']:+.4f}; X5b "
                  f"descriptive k=3 decoy mean C: {am['X5b']['descriptive_k3_decoy_mean_C']}", ""]
    (d / "REPORT.md").write_bytes("\n".join(lines).encode())
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
