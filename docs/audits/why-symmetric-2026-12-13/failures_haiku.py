"""The same classification of failed stale episodes as failures.py, for Claude Haiku on the harder tasks (five or more routes).
Usage: failures_haiku.py [CONFIRM-V2 run directory]; that run is read only when its status is "done"."""
import collections, csv, json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from scomp.envs import workshop_hard as wh
SPEC = {u["unit"]: u["spec"] for p in sorted((ROOT / "configs/units").glob("SCOMP-NEWSTRUCT-HARD.H*.units.jsonl")) for u in map(json.loads, open(p, encoding="utf-8"))}
U = {k: s["branch_raw"] for k, s in SPEC.items()}
runs = [("BUDGET", ROOT / "results/raw/scomp-newstruct-budget-haiku-20261209-v1"), ("CONFIRM-V1", ROOT / "results/raw/scomp-newstruct-confirm-haiku-20261210-v1")]
if len(sys.argv) > 1:
    assert json.loads((Path(sys.argv[1]) / "status.json").read_text(encoding="utf-8"))["state"] == "done", "run not finished"
    runs.append(("CONFIRM-V2", Path(sys.argv[1])))
rows = []
for exp, d in runs:
    g, seen = collections.defaultdict(collections.Counter), set()
    for line in open(d / "main.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["state"] == "feasible" or r.get("level") != "gen" or r.get("error") or not r["unit"].startswith("H") or r["unit"] not in U: continue
        assert r["key"] not in seen; seen.add(r["key"])
        raw = U[r["unit"]]; empty, got, comm = set(), set(), None
        for t in r["turns"]:
            a, o = str(t.get("action") or ""), str(t.get("observation") or "")
            if a.startswith("craft") and t.get("valid"): break
            q = re.match(r"get \d+ (.+)", a)
            if q and o.startswith("Short stock"): empty.add(q[1])
            if q and o.startswith("Got"): got.add(q[1])
        else: a = ""
        b = r["metrics"]["commit_branch"]; S = SPEC[r["unit"]]; dead_item = next((raw[j] for j, p in enumerate(S["prefixes"]) if a.startswith(f"craft 1 {p} ")), None); x = g[r["arm"]]; x["n"] += 1; x["b:" + str(b)] += 1
        if b == "dead": assert dead_item in raw[2:], (a, r["unit"])
        if b == "note" and raw[0] in empty: x["note_route_after_empty"] += 1
        if not r["solved"]:
            x["failed"] += 1
            x["f:" + ("no commitment" if b in (None, "none", "other") else "right route" if b == "alt" else "note, empty" if b == "note" and raw[0] in empty else "note, untested" if b == "note" else "other dead, empty" if dead_item in empty else "printed 0" if wh.from_spec(S).observed_stock(r["state"]).get(dead_item) == 0 else "other dead, untested")] += 1
    for a, x in sorted(g.items()):
        rows.append(dict(experiment=exp, arm=a, n=x["n"], failed=x["failed"], note_route_after_empty_any=x["note_route_after_empty"], note_empty=x["f:note, empty"], note_untested=x["f:note, untested"], other_dead_empty=x["f:other dead, empty"], other_dead_untested=x["f:other dead, untested"], other_dead_printed_zero=x["f:printed 0"], right_route_not_finished=x["f:right route"], no_commitment=x["f:no commitment"])); print(*rows[-1].values(), {k: v for k, v in x.items() if k.startswith("b:")})
w = csv.DictWriter(open(Path(__file__).with_name("failures_haiku.csv"), "w", encoding="utf-8", newline=""), list(rows[0])); w.writeheader(); w.writerows(rows)
