"""Does the wrong route after an empty test depend on how far behind the first craft the missing item is needed?
p = craft step of the note's route that needs its item (first craft = 1), d = length of the route.  Stale units, generous limit, episodes that
found the note's item empty before the first craft; `built` = first craft on the note's route.  Exploratory, written after the results were
known; p is assigned by the generator within each d.  The interval is a family bootstrap of the slope per step of p, adjusted for d by
centring p within d.  Writes by_distance.csv."""
import collections, csv, json, random, re, sys
from pathlib import Path
HERE = Path(__file__).parent; ROOT = HERE.parents[2]; sys.path.insert(0, str(ROOT))
from scomp.envs import workshop_probe as wp
U = {u["unit"]: u for c in "AB" for u in map(json.loads, open(ROOT / f"configs/units/SCOMP-PROBE-NEWSTRUCT.{c}.units.jsonl", encoding="utf-8"))}
def slope(R):
    g = collections.defaultdict(list)
    for d, p, y in R: g[d].append((p, y))
    a = b = 0
    for v in g.values():
        mp = sum(p for p, _ in v) / len(v); my = sum(y for _, y in v) / len(v)
        a += sum((p - mp) * (y - my) for p, y in v); b += sum((p - mp) ** 2 for p, _ in v)
    return 100 * a / b if b else float("nan")
out = []
for exp, date in (("BUDGET", "budget-%s-20261209"), ("CONFIRM-LOCAL", "confirm-local-%s-20261210")):
    for m in ("gemma4", "qwen35"):
        D = collections.defaultdict(lambda: collections.defaultdict(list))
        for line in open(ROOT / f"results/raw/scomp-newstruct-{date % m}-v1/main.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r["state"] == "feasible" or r["level"] != "gen" or r.get("error") or r["arm"].startswith("reveal"): continue
            f = wp.from_spec(U[r["unit"]]["spec"]); item = f.branch_raw[0]; firsts = {f.product(b, 1): b for b in range(f.k)}; e = False; made = None
            for t in r["turns"]:
                a = str(t.get("action") or "")
                e |= a.startswith("get") and a.endswith(item) and str(t.get("observation")).startswith("Short")
                if a.startswith("craft") and t.get("valid"):
                    q = re.match(r"craft \d+ (.+?)(?: using .*)?$", a)[1]
                    if q in firsts: made = firsts[q]; break
            if e: D[r["arm"]][r["family_id"]].append((r["d"], r["p"], int(made == 0)))
        for arm, F in sorted(D.items()):
            R = [x for v in F.values() for x in v]; G = random.Random(0); L = list(F.values())
            b = sorted(slope([x for v in G.choices(L, k=len(L)) for x in v]) for _ in range(4000))
            c = collections.Counter(p for _, p, _ in R); h = collections.Counter(p for _, p, y in R if y)
            out.append({"experiment": exp, "model": m, "arm": arm, "n": len(R), **{f"p{p}": f"{h[p]}/{c[p]}" for p in (2, 3, 4, 5)}, "slope_pp": round(slope(R), 1), "lo": round(b[100], 1), "hi": round(b[3899], 1)}); print(out[-1])
w = csv.DictWriter(open(HERE / "by_distance.csv", "w", encoding="utf-8", newline=""), list(out[0])); w.writeheader(); w.writerows(out)
