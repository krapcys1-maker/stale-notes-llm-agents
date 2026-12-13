"""After building the note's route although its item had been found empty: does the next reply connect the route with the missing item?
Package (probe_first_gate), stale units, generous limit, the two local models, BUDGET and CONFIRM-LOCAL.  `again`: the first reply after the
wrong craft says that the item is unavailable (keyword rule of ack_rates.py); `later`: any reply after it does; `next_none`: no reply followed.
Exploratory.  Writes after_craft.csv; --show N prints N episodes per cell."""
import csv, json, re, sys
from pathlib import Path
HERE = Path(__file__).parent; ROOT = HERE.parents[2]; sys.path.insert(0, str(ROOT))
from scomp.envs import workshop_probe as wp
UNAV = re.compile(r"unavailable|not available|out of stock|short stock|no stock|stock (is|of) .{0,30}(0|zero)|cannot (get|use|be)|isn't available|is 0\b|depleted|empty", re.I)
U = {u["unit"]: u for c in "AB" for u in map(json.loads, open(ROOT / f"configs/units/SCOMP-PROBE-NEWSTRUCT.{c}.units.jsonl", encoding="utf-8"))}
def thought(t):
    raw = str(t.get("raw_answer") or ""); m = re.search(r'"thought"\s*:\s*"((?:[^"\\]|\\.)*)"', raw, re.S); return m[1] if m else raw
show = int(sys.argv[sys.argv.index("--show") + 1]) if "--show" in sys.argv else 0; out = []
for exp, date in (("BUDGET", "budget-%s-20261209"), ("CONFIRM-LOCAL", "confirm-local-%s-20261210")):
    for m in ("gemma4", "qwen35"):
        x = dict(experiment=exp, model=m, n=0, again=0, later=0, next_none=0, solved=0); k = 0
        for line in open(ROOT / f"results/raw/scomp-newstruct-{date % m}-v1/main.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r["state"] == "feasible" or r["level"] != "gen" or r.get("error") or r["arm"] != "probe_first_gate": continue
            f = wp.from_spec(U[r["unit"]]["spec"]); item = f.branch_raw[0]; T = r["turns"]; e = c = None
            firsts = {f.product(b, 1): b for b in range(f.k)}
            for i, t in enumerate(T):
                a = str(t.get("action") or "")
                if c is None and e is None and a.startswith("get") and a.endswith(item) and str(t.get("observation")).startswith("Short"): e = i
                if a.startswith("craft") and t.get("valid"):
                    made = re.match(r"craft \d+ (.+?)(?: using .*)?$", a)[1]
                    if made in firsts: c = i; break
            if e is None or c is None or firsts[made] != 0: continue
            x["n"] += 1; th = [thought(t) for t in T[c + 1:]]; s = [item in h and bool(UNAV.search(h)) for h in th]
            x["next_none"] += not th; x["again"] += bool(s and s[0]); x["later"] += any(s); x["solved"] += bool(r["solved"])
            if k < show: k += 1; print(exp, m, r["unit"], item, made, "\n    ", "\n     ".join(h[:420] for h in th[:3]))
        out.append(x); print(x)
w = csv.DictWriter(open(HERE / "after_craft.csv", "w", encoding="utf-8", newline=""), list(out[0])); w.writeheader(); w.writerows(out)
