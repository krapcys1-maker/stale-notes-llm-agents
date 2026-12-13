"""Exploratory: stale units whose workable branch is hidden (its item is `unknown`, so only a draw can show it works).
Was that item drawn successfully before the first valid craft?  Generous level.  BUDGET = cohort A, CONFIRM-LOCAL = cohort B."""
import collections, csv, json, random, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
UNITS = {u["unit"]: u for c in "AB" for u in map(json.loads, open(ROOT / f"configs/units/SCOMP-PROBE-NEWSTRUCT.{c}.units.jsonl", encoding="utf-8"))}
GENERIC = "generic_check"
out = []
def boot(x, y=None, draws=10000):
    fams = sorted(x); rng = random.Random(0); v = []
    for _ in range(draws):
        s = rng.choices(fams, k=len(fams)); v.append(sum(x[f] - (y[f] if y else 0) for f in s) / len(s))
    v.sort(); return 100 * v[int(.025 * draws)], 100 * v[int(.975 * draws)]
for cohort, run in (("A", "scomp-newstruct-budget-{}-20261209-v1"), ("B", "scomp-newstruct-confirm-local-{}-20261210-v1")):
    for model in ("gemma4", "qwen35"):
        hit = collections.defaultdict(dict); noted = collections.Counter(); good = collections.Counter(); goodhit = collections.Counter()
        for line in open(ROOT / "results/raw" / run.format(model) / "main.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r["state"] != "infeasible_unknown" or r["level"] != "gen" or r.get("error"): continue
            note, alt = UNITS[r["unit"]]["spec"]["branch_raw"][:2]; ok = seen = False
            for t in r["turns"]:
                a = str(t.get("action") or "")
                if a.startswith("craft") and t.get("valid"): break
                m = re.match(r"get \d+ (.+)", a); o = str(t.get("observation") or "")
                if m and m[1] == alt and o.startswith("Got"): ok = True
                if m and m[1] == note and (o.startswith("Got") or o.startswith("Short stock")): seen = True
            assert r["family_id"] not in hit[r["arm"]]
            hit[r["arm"]][r["family_id"]] = int(ok); noted[r["arm"]] += seen; good[r["arm"]] += r["solved"]; goodhit[r["arm"]] += r["solved"] and ok
        for arm, h in sorted(hit.items()):
            n, k = len(h), sum(h.values()); lo, hi = boot(h); both = {f for f in h if f in hit[GENERIC]}
            x, y = {f: h[f] for f in both}, {f: hit[GENERIC][f] for f in both}; d = 100 * (sum(x.values()) - sum(y.values())) / len(both); dlo, dhi = boot(x, y)
            out.append(dict(cohort=cohort, model=model, arm=arm, n=n, alt_found=k, pct=round(100 * k / n, 1), lo=round(lo, 1), hi=round(hi, 1), minus_generic=round(d, 1), d_lo=round(dlo, 1), d_hi=round(dhi, 1),
                            noted_item_drawn=noted[arm], solved=good[arm], solved_alt_found=goodhit[arm], solved_alt_not_found=good[arm] - goodhit[arm]))
w = csv.DictWriter(open(Path(__file__).with_name("hidden.csv"), "w", encoding="utf-8", newline=""), list(out[0])); w.writeheader(); w.writerows(out)
for o in out: print(*o.values())
