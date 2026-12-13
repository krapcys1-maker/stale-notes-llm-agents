"""Is building after a failed test only the ambiguous wording "the alternative branch"?  With two routes the phrase has one meaning.
Stale units, generous limit: episodes whose first craft is on a route whose item the agent had found empty, by number of routes."""
import collections, csv, json, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
U = {u["unit"]: u for c in "AB" for u in map(json.loads, open(ROOT / f"configs/units/SCOMP-PROBE-NEWSTRUCT.{c}.units.jsonl", encoding="utf-8"))}
out = []
for exp, run in (("BUDGET", "scomp-newstruct-budget-{}-20261209-v1"), ("CONFIRM-LOCAL", "scomp-newstruct-confirm-local-{}-20261210-v1")):
    for m in ("gemma4", "qwen35"):
        g = collections.defaultdict(lambda: [0, 0, 0])
        for line in open(ROOT / "results/raw" / run.format(m) / "main.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r["state"] == "feasible" or r["level"] != "gen" or r.get("error"): continue
            raw = U[r["unit"]]["spec"]["branch_raw"]; empty = set()
            for t in r["turns"]:
                a = str(t.get("action") or "")
                if a.startswith("craft") and t.get("valid"): break
                q = re.match(r"get \d+ (.+)", a)
                if q and str(t.get("observation")).startswith("Short stock"): empty.add(q[1])
            i = {"note": 0, "alt": 1, "third": 2}.get(r["metrics"]["commit_branch"]); x = g[r["arm"], r["k"]]
            x[0] += 1; x[1] += not r["solved"]; x[2] += i is not None and raw[i] in empty and not r["solved"]
        for (a, k), x in sorted(g.items()):
            if not a.startswith("reveal"): out.append(dict(experiment=exp, model=m, arm=a, k=k, n=x[0], failed=x[1], built_after_empty=x[2]))
w = csv.DictWriter(open(Path(__file__).with_name("wording.csv"), "w", encoding="utf-8", newline=""), list(out[0])); w.writeheader(); w.writerows(out)
for o in out:
    if o["arm"] in ("none", "probe_first_gate", "probe_first_cue", "generic_check_own_note"): print(*o.values())
