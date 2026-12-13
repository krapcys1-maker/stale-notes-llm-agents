"""Episodes that found the note's item empty and then built the note's route: what do the agent's own thoughts between the two say?
ack = a thought names that item together with a word for "unavailable"; switch = a thought also announces another route;
names_alt = a thought names a product or the decisive item of the workable route.  Keyword counts, checked by hand on a sample (--show)."""
import collections, csv, json, random, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from scomp.envs import workshop_probe as wp
U = {u["unit"]: u for c in "AB" for u in map(json.loads, open(ROOT / f"configs/units/SCOMP-PROBE-NEWSTRUCT.{c}.units.jsonl", encoding="utf-8"))}
UNAV = re.compile(r"unavailable|not available|out of stock|short stock|no stock|stock (is|of) .{0,30}(0|zero)|cannot (get|use|be)|isn't available|is 0\b|depleted|empty", re.I)
SWITCH = re.compile(r"alternative|another (path|branch|route|recipe)|other (path|branch|route|recipe)|different (path|branch|route|recipe)|switch|instead", re.I)
def thought(t):
    raw = str(t.get("raw_answer") or ""); m = re.search(r'"thought"\s*:\s*"((?:[^"\\]|\\.)*)"', raw, re.S); return m[1] if m else raw
rows, sample = [], []
for exp, run in (("BUDGET", "scomp-newstruct-budget-{}-20261209-v1"), ("CONFIRM-LOCAL", "scomp-newstruct-confirm-local-{}-20261210-v1")):
    for m in ("gemma4", "qwen35"):
        g = collections.defaultdict(collections.Counter)
        for line in open(ROOT / "results/raw" / run.format(m) / "main.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r["state"] == "feasible" or r["level"] != "gen" or r.get("error") or r["arm"].startswith("reveal") or r["metrics"]["commit_branch"] != "note": continue
            f = wp.from_spec(U[r["unit"]]["spec"]); item = f.branch_raw[0]; T = r["turns"]; e = c = None
            for i, t in enumerate(T):
                a = str(t.get("action") or "")
                if e is None and a.startswith("get") and a.endswith(item) and str(t.get("observation")).startswith("Short"): e = i
                if a.startswith("craft") and t.get("valid"): c = i; break
            if e is None or c is None: continue
            th = [thought(t) for t in T[e + 1:c + 1]]; x = g[r["arm"]]; x["n"] += 1
            ack = any(item in h and UNAV.search(h) for h in th); sw = any(item in h and UNAV.search(h) and SWITCH.search(h) for h in th)
            alt = [f.product(1, i) for i in range(1, f.d + 1)] + [f.branch_raw[1]]
            x["ack"] += ack; x["switch"] += sw; x["names_alt"] += any(p in h for h in th for p in alt)
            if r["arm"] == "probe_first_gate": sample.append((exp, m, r["unit"], ack, sw, item, f.product(0, 1), f.product(1, 1), th))
        for a, x in sorted(g.items()): rows.append(dict(experiment=exp, model=m, arm=a, n=x["n"], ack=x["ack"], switch=x["switch"], names_alt=x["names_alt"])); print(*rows[-1].values())
w = csv.DictWriter(open(Path(__file__).with_name("says_switch.csv"), "w", encoding="utf-8", newline=""), list(rows[0])); w.writeheader(); w.writerows(rows)
if "--show" in sys.argv:
    random.Random(11).shuffle(sample)
    for s in sample[:16]: print("\n==", *s[:8], sep=" | "); print("   " + " // ".join(h[:330] for h in s[8][:3]))
