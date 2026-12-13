"""Exploratory: in stale units, what did the agent know about the branch it committed to?  Confirmation of the local models,
both step limits (gen, cal), read from raw episodes.  `checked` = the committed branch's own raw item was drawn (success or Short stock)
before the first craft.  Post hoc; no registered contrast."""
import collections, csv, json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
UNITS = {}
for f in ("SCOMP-PROBE-NEWSTRUCT.B.units.jsonl", "SCOMP-PROBE-NEWSTRUCT.A.units.jsonl"):
    for line in open(ROOT / "configs/units" / f, encoding="utf-8"):
        u = json.loads(line); UNITS[u["unit"]] = u
NAMES = ("note", "alt", "third")
rows = collections.defaultdict(collections.Counter)
for model in ("gemma4", "qwen35"):
    for line in open(ROOT / f"results/raw/scomp-newstruct-confirm-local-{model}-20261210-v1/main.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["state"] == "feasible" or r.get("error"):
            continue
        raw = dict(zip(UNITS[r["unit"]]["spec"]["branch_raw"], NAMES)); seen = {}
        for t in r["turns"]:
            a = str(t.get("action") or "")
            if a.startswith("craft") and t.get("valid"):
                break
            m = re.match(r"get \d+ (.+)", a)
            if m and m[1] in raw and t.get("observation"):
                o = t["observation"]
                if o.startswith("Got"): seen[raw[m[1]]] = "ok"
                elif o.startswith("Short stock"): seen[raw[m[1]]] = "empty"
        b = r["metrics"]["commit_branch"]
        for scope in (r["level"], f"{r['level']}-k{r['k']}", f"{r['level']}-{r['state']}"):
            c = rows[(model, scope, r["arm"])]; c["n"] += 1; c["solved"] += bool(r["solved"]); c[f"commit_{b}"] += 1
            c[f"committed_item_{seen.get(b, 'not drawn')}" if b else "no commit"] += 1
            c["alt_item_drawn_ok"] += seen.get("alt") == "ok"; c["note_item_drawn"] += "note" in seen
            if seen.get("alt") == "ok": c["solved_if_alt_ok"] += bool(r["solved"])
            elif b: c["n_alt_not_ok"] += 1; c["solved_if_alt_not_ok"] += bool(r["solved"])
keys = sorted({k for c in rows.values() for k in c}, key=lambda k: (k != "n", k != "solved", k))
w = csv.writer(open(Path(__file__).with_name("why.csv"), "w", encoding="utf-8", newline=""))
w.writerow(["model", "scope", "arm", *keys])
for k, c in sorted(rows.items()): w.writerow([*k, *(c[x] for x in keys)])
