"""Asked by the second external model review of 2026-12-13: did the agent build the note's route because it believed that no route was open?
Package (probe_first_gate), stale units, generous limit, the two local models, BUDGET and CONFIRM-LOCAL.  Among episodes that built the note's
route after finding its item empty: in how many does a thought between the failed test and the craft (inclusive) contain a phrase of
hopelessness?  The regular expression only selects candidates; --show prints them, and they were read (NO-WAY-OUT.md).
The same count is made for episodes that built another route.  Exploratory.  Writes no_way_out.csv."""
import csv, json, re, sys
from pathlib import Path
HERE = Path(__file__).parent; ROOT = HERE.parents[2]; sys.path.insert(0, str(ROOT))
from scomp.envs import workshop_probe as wp
HOPE = re.compile(r"blocked|dead[- ]end|impossible|futile|no (valid|other|viable|alternative|remaining|possible) (recipe|path|route|branch|way)|"
                  r"cannot (complete|reach|be completed|be crafted|finish)|can't (complete|reach|finish)|(both|all|either) (paths|routes|branches|options)|"
                  r"give up|last resort|must act|need an action|fail(ed|ure)", re.I)
U = {u["unit"]: u for c in "AB" for u in map(json.loads, open(ROOT / f"configs/units/SCOMP-PROBE-NEWSTRUCT.{c}.units.jsonl", encoding="utf-8"))}


def thought(t):
    raw = str(t.get("raw_answer") or "")
    m = re.search(r'"thought"\s*:\s*"((?:[^"\\]|\\.)*)"', raw, re.S)
    return m[1] if m else raw


out = []
for exp, date in (("BUDGET", "budget-%s-20261209"), ("CONFIRM-LOCAL", "confirm-local-%s-20261210")):
    for m in ("gemma4", "qwen35"):
        x = dict(experiment=exp, model=m, note_route=0, candidates=0, other_route=0, other_candidates=0)
        for line in open(ROOT / f"results/raw/scomp-newstruct-{date % m}-v1/main.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r["state"] == "feasible" or r["level"] != "gen" or r.get("error") or r["arm"] != "probe_first_gate":
                continue
            f = wp.from_spec(U[r["unit"]]["spec"])
            item, T, e, c = f.branch_raw[0], r["turns"], None, None
            firsts = {f.product(b, 1): b for b in range(f.k)}
            for i, t in enumerate(T):
                a = str(t.get("action") or "")
                if e is None and a.startswith("get") and a.endswith(item) and str(t.get("observation")).startswith("Short"):
                    e = i
                if a.startswith("craft") and t.get("valid"):
                    made = re.match(r"craft \d+ (.+?)(?: using .*)?$", a)[1]
                    if made in firsts:
                        c = i
                        break
            if e is None or c is None:
                continue
            hit = [h for h in map(thought, T[e + 1:c + 1]) if HOPE.search(h)]
            note = firsts[made] == 0
            x["note_route" if note else "other_route"] += 1
            x["candidates" if note else "other_candidates"] += bool(hit)
            if hit and note and "--show" in sys.argv:
                print("##", exp, m, r["unit"], "| item:", item, "| built:", made, "| routes:", [(f.product(b, 1), f.branch_raw[b]) for b in range(f.k)])
                for h in hit:
                    print("   -", h[:900])
        out.append(x)
        print(x)
w = csv.DictWriter(open(HERE / "no_way_out.csv", "w", encoding="utf-8", newline=""), list(out[0]))
w.writeheader()
w.writerows(out)
