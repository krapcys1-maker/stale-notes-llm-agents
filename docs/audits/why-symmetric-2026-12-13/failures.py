"""How stale episodes fail, generous limit: the state of knowledge about the committed route at the first valid craft, and paired
contrasts of versions.  Checks the review findings of 2026-12-13.  Writes failures.csv and contrasts.csv.  Exploratory."""
import collections, csv, json, random, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; HERE = Path(__file__).parent
import sys; sys.path.insert(0, str(ROOT))
from scomp.envs import workshop_probe as wp
U = {u["unit"]: u for c in "AB" for u in map(json.loads, open(ROOT / f"configs/units/SCOMP-PROBE-NEWSTRUCT.{c}.units.jsonl", encoding="utf-8"))}
N, G, O, P, S, C, E = "none", "generic_check", "generic_check_own_note", "probe_first_gate", "probe_first_symmetric", "probe_first_cue", "gate_explicit"
def boot(d, n=10000):
    v = list(d.values()); rng = random.Random(0); b = sorted(sum(sum(x) for x in s) / sum(len(x) for x in s) for s in (rng.choices(v, k=len(v)) for _ in range(n)))
    return 100 * b[int(.025 * n)], 100 * b[int(.975 * n)]
fail, con = [], []
for exp, run in (("BUDGET", "scomp-newstruct-budget-{}-20261209-v1"), ("CONFIRM-LOCAL", "scomp-newstruct-confirm-local-{}-20261210-v1")):
    for m in ("gemma4", "qwen35"):
        R = collections.defaultdict(dict)
        for line in open(ROOT / "results/raw" / run.format(m) / "main.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r["state"] == "feasible" or r["level"] != "gen" or r.get("error"): continue
            raw = U[r["unit"]]["spec"]["branch_raw"]; got, empty = set(), set()
            for t in r["turns"]:
                a, o = str(t.get("action") or ""), str(t.get("observation") or "")
                if a.startswith("craft") and t.get("valid"): break
                q = re.match(r"get \d+ (.+)", a)
                if q and o.startswith("Got"): got.add(q[1])
                if q and o.startswith("Short stock"): empty.add(q[1])
            b = r["metrics"]["commit_branch"]; i = {"note": 0, "alt": 1, "third": 2}.get(b)
            know = "no commitment" if i is None else "empty" if raw[i] in empty else "collected" if raw[i] in got else "printed 0" if wp.from_spec(U[r["unit"]]["spec"]).observed_stock(r["state"]).get(raw[i]) == 0 else "untested"
            R[r["arm"]][r["unit"]] = (bool(r["solved"]), b if i is not None else "-", know, r["state"], r["family_id"])
        for a in (N, G, O, C, P, S, E):
            if a not in R: continue
            x = R[a].values(); lost = [y for y in x if not y[0]]; c = collections.Counter((y[1], y[2]) for y in lost)
            fail.append(dict(experiment=exp, model=m, arm=a, n=len(x), failed=len(lost), built_note_route_found_empty=c["note", "empty"], built_dead_third_found_empty=c["third", "empty"],
                             built_note_route_untested=c["note", "untested"], built_dead_third_untested=c["third", "untested"], built_dead_printed_zero=c["third", "printed 0"] + c["note", "printed 0"], right_route_but_failed=sum(v for k, v in c.items() if k[0] == "alt"), no_commitment=sum(v for k, v in c.items() if k[0] == "-")))
        for a, b in ((P, N), (P, O), (O, N), (O, G), (C, N), (P, C), (S, G), (S, N), (E, P)):
            if a not in R or b not in R: continue
            for st in ("all stale", "infeasible_visible", "infeasible_unknown"):
                d = collections.defaultdict(list)
                for u in set(R[a]) | set(R[b]):  # an errored episode counts as a failure, as in the registered analysis
                    x, y = R[a].get(u), R[b].get(u); z = x or y
                    if st in ("all stale", z[3]): d[z[4]].append((x[0] if x else 0) - (y[0] if y else 0))
                k = sum(map(len, d.values())); lo, hi = boot(d); con.append(dict(experiment=exp, model=m, treatment=a, control=b, units=st, n=k, diff=round(100 * sum(map(sum, d.values())) / k, 6), lo=round(lo, 6), hi=round(hi, 6)))
for name, rows in (("failures", fail), ("contrasts", con)):
    w = csv.DictWriter(open(HERE / f"{name}.csv", "w", encoding="utf-8", newline=""), list(rows[0])); w.writeheader(); w.writerows(rows)
for r in fail: print(*r.values())
for r in con:
    if r["units"] == "all stale" or (r["treatment"], r["control"]) == (P, N): print(*r.values())
