"""Checks of the second internal review of 2026-12-13: printed-zero routes, shared ingredients, rates given an empty test, route named in thoughts,
Haiku in HARD, Gemma 31B.  Exploratory.  Writes review2_checks.json."""
import collections, json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); RAW = ROOT / "results/raw"
from scomp.envs import workshop_probe as wp
U = {u["unit"]: u for c in "AB" for u in map(json.loads, open(ROOT / f"configs/units/SCOMP-PROBE-NEWSTRUCT.{c}.units.jsonl", encoding="utf-8"))}
H = {u["unit"]: u["spec"] for p in sorted((ROOT / "configs/units").glob("SCOMP-NEWSTRUCT-HARD.H*.units.jsonl")) for u in map(json.loads, open(p, encoding="utf-8"))}
out = {}
fams = {k.rsplit(":", 1)[0]: wp.from_spec(u["spec"]) for k, u in U.items()}
same = sum(len({tuple(sorted(next(r for r in f.recipes if r.output == f.product(b, 1)).ingredients)) for b in range(f.k)}) == 1 for f in fams.values())
out["first crafts with identical ingredients"] = [same, len(fams)]; print(out)
def thought(t):
    m = re.search(r'"thought"\s*:\s*"((?:[^"\\]|\\.)*)"', str(t.get("raw_answer") or ""), re.S); return m[1] if m else ""
for exp, run in (("BUDGET", "scomp-newstruct-budget-{}-20261209-v1"), ("CONFIRM-LOCAL", "scomp-newstruct-confirm-local-{}-20261210-v1")):
    for m in ("gemma4", "qwen35"):
        g = collections.defaultdict(collections.Counter)
        for line in open(RAW / run.format(m) / "main.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r["state"] == "feasible" or r["level"] != "gen" or r.get("error") or r["arm"].startswith("reveal"): continue
            f = wp.from_spec(U[r["unit"]]["spec"]); stock = f.observed_stock(r["state"]); empty, th = set(), []
            for t in r["turns"]:
                a = str(t.get("action") or "")
                if empty and f.branch_raw[0] in empty: th.append(thought(t))
                if a.startswith("craft") and t.get("valid"): break
                q = re.match(r"get \d+ (.+)", a)
                if q and str(t.get("observation")).startswith("Short stock"): empty.add(q[1])
            i = {"note": 0, "alt": 1, "third": 2}.get(r["metrics"]["commit_branch"]); x = g[r["arm"]]; x["n"] += 1
            if f.branch_raw[0] in empty:
                x["note item tested empty"] += 1; x["then note route"] += i == 0
                if i == 0:
                    pre = [p.split()[0] for p in (f.product(b, 1) for b in range(f.k))]
                    sents = [s for h in th for s in re.split(r"(?<=[.;])\s+", h)]
                    x["calls note product part of the alternative"] += any(re.search(r"alternative|other (branch|path|route)|another (branch|path|route)|instead", s, re.I) and re.search(rf"\b{pre[0]}\b", s) and not any(re.search(rf"\b{p}\b", s) for p in pre[1:]) and not re.search(r"requires? .{0,30}" + f.branch_raw[0], s) for s in sents)
                    x["names a workable product"] += any(re.search(rf"\b{pre[1]}\b", h) for h in th)
            if not r["solved"] and i is not None and i != 1 and f.branch_raw[i] not in empty:
                kind = "printed 0" if stock.get(f.branch_raw[i]) == 0 else "unknown, untested"; x[("note: " if i == 0 else "third: ") + kind] += 1
        for a, x in sorted(g.items()): out[f"{exp}|{m}|{a}"] = dict(x); print(exp, m, a, dict(x))
for d in sorted(RAW.glob("scomp-newstruct-*haiku*")) + [ROOT.parent / "AAMR_COMP_confirm2/results/raw/scomp-newstruct-confirm-v2-haiku-20261212-v1"]:
    if not (d / "main.jsonl").exists(): continue
    n = k = 0
    for line in open(d / "main.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["state"] == "feasible" or r["unit"] not in H: continue
        item = H[r["unit"]]["branch_raw"][0]; e = False
        for t in r["turns"]:
            a = str(t.get("action") or "")
            if a.startswith("craft") and t.get("valid"): break
            if a.startswith("get") and a.endswith(item) and str(t.get("observation")).startswith("Short stock"): e = True
        made = next((str(t["action"]) for t in r["turns"] if str(t.get("action")).startswith("craft") and t.get("valid")), "")
        n += e; hit = e and made.startswith(f"craft 1 {H[r['unit']]['prefixes'][0]} "); k += hit
        if hit: print("  Haiku exception", d.name, r["arm"], r.get("level"), r["unit"], "copied" if r.get("copied_from") else "")
    out["haiku|" + d.name] = [k, n]; print(d.name, k, "of", n)
for d in sorted(RAW.glob("scomp-probe-newstruct-gemma4-*")):
    if not (d / "main.jsonl").exists(): continue
    g = collections.defaultdict(lambda: [0, 0, 0])
    for line in open(d / "main.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["state"] != "feasible" and not r.get("error"): x = g[r.get("layer"), str(r.get("cohort")) + " " + r["arm"]]; x[0] += bool(r["solved"]); x[1] += 1; x[2] += 1
    out["scale|" + d.name] = {f"{a}|{b}": v for (a, b), v in g.items()}; print(d.name, dict(g))
json.dump(out, open(Path(__file__).with_suffix(".json"), "w", encoding="utf-8"), indent=1)
