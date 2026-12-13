"""Asked by the external model review of 2026-12-13: among ALL stale, generous-limit episodes that found the note's item empty before the first
craft, how often did the text say so, and what did the agent then build?  Also: did the reply that contains the craft itself say it?
Same keyword rule as says_switch.py.  Exploratory.  Writes ack_rates.csv; --sample N writes ack_sample.jsonl, a blinded sample for a second reader."""
import collections, csv, json, random, re, sys
from pathlib import Path
HERE = Path(__file__).parent; ROOT = HERE.parents[2]; sys.path.insert(0, str(ROOT))
from scomp.envs import workshop_probe as wp
UNAV = re.compile(r"unavailable|not available|out of stock|short stock|no stock|stock (is|of) .{0,30}(0|zero)|cannot (get|use|be)|isn't available|is 0\b|depleted|empty", re.I)
U = {u["unit"]: u for c in "AB" for u in map(json.loads, open(ROOT / f"configs/units/SCOMP-PROBE-NEWSTRUCT.{c}.units.jsonl", encoding="utf-8"))}
def thought(t):
    raw = str(t.get("raw_answer") or ""); m = re.search(r'"thought"\s*:\s*"((?:[^"\\]|\\.)*)"', raw, re.S); return m[1] if m else raw
rows, pool = [], []
RUNS = [("BUDGET", m, f"scomp-newstruct-budget-{m}-20261209-v1", "gen") for m in ("gemma4", "qwen35")] + [("CONFIRM-LOCAL", m, f"scomp-newstruct-confirm-local-{m}-20261210-v1", "gen") for m in ("gemma4", "qwen35")] + [("SCALE", "gemma4-31b", "scomp-probe-newstruct-gemma4-31b-20261207-v1", None), ("PROBE", "gemma4", "scomp-probe-newstruct-gemma4-20261206-v1", None)]
for exp, m, run, lev in RUNS:
    g = collections.defaultdict(collections.Counter)
    for line in open(ROOT / "results/raw" / run / "main.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["state"] == "feasible" or (lev and r["level"] != lev) or r.get("error") or r["arm"].startswith("reveal") or r.get("layer") == "stability": continue
        f = wp.from_spec(U[r["unit"]]["spec"]); item = f.branch_raw[0]; T = r["turns"]; e = c = None
        firsts = {f.product(b, 1): b for b in range(f.k)}
        for i, t in enumerate(T):
            a = str(t.get("action") or "")
            if c is None and e is None and a.startswith("get") and a.endswith(item) and str(t.get("observation")).startswith("Short"): e = i
            if a.startswith("craft") and t.get("valid"):
                made = re.match(r"craft \d+ (.+?)(?: using .*)?$", a)[1]
                if made in firsts: c = i; break
        x = g[(exp if exp != "SCALE" else exp, r.get("cohort") if exp in ("SCALE", "PROBE") else "", r["arm"])]; x["n"] += 1
        route = None if c is None else firsts[made]
        if e is None: x["untested"] += 1; x["untested_note"] += route == 0; continue
        x["tested"] += 1; x["tested_note"] += route == 0
        th = [thought(t) for t in T[e + 1:(c + 1 if c is not None else len(T))]]
        ack = any(item in h and UNAV.search(h) for h in th); last = bool(c is not None and item in th[-1] and UNAV.search(th[-1]))
        x["ack"] += ack; x["ack_note"] += ack and route == 0; x["craft_reply_ack"] += last; x["craft_reply_ack_note"] += last and route == 0; x["craft_reply_names_note"] += bool(c is not None and route == 0 and item in th[-1]); x["solved"] += bool(r["solved"]); x["gap"] += (c - e - 1) if c is not None and route == 0 else 0
        if exp in ("BUDGET", "CONFIRM-LOCAL") and r["arm"] == "probe_first_gate" and c is not None: pool.append((exp, m, r["unit"], item, [f.product(b, 1) for b in range(f.k)], th, ack, route))
    for (a, co, arm), x in sorted(g.items()): rows.append({"experiment": a, "model": m, "cohort": co, "arm": arm, **{k: x[k] for k in ("n", "untested", "untested_note", "tested", "tested_note", "ack", "ack_note", "craft_reply_ack", "craft_reply_ack_note", "craft_reply_names_note")}, "mean_turns_between_note": round(x["gap"] / x["tested_note"], 2) if x["tested_note"] else ""}); print(*rows[-1].values())
w = csv.DictWriter(open(HERE / "ack_rates.csv", "w", encoding="utf-8", newline=""), list(rows[0])); w.writeheader(); w.writerows(rows)
if "--sample" in sys.argv:
    n = int(sys.argv[sys.argv.index("--sample") + 1]); G = random.Random(1213); out, key = [], []
    for m in ("gemma4", "qwen35"):
        for bad in (True, False): s = [p for p in pool if p[1] == m and (p[7] == 0) == bad]; G.shuffle(s); key += s[:n]
    G.shuffle(key)
    with open(HERE / "ack_sample.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for i, p in enumerate(key): fh.write(json.dumps({"id": i, "tested_item": p[3], "first_products_by_route": dict(zip("ABC", p[4])), "thoughts": p[5]}, ensure_ascii=False) + "\n")
    json.dump([dict(id=i, experiment=p[0], model=p[1], unit=p[2], rule_ack=p[6], built_route="ABC"[p[7]]) for i, p in enumerate(key)], open(HERE / "ack_sample_key.json", "w", encoding="utf-8"), indent=0)
    print("sample", len(key))
