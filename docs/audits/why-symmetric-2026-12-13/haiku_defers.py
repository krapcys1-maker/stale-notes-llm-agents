"""Haiku, note + generic check, stale, generous limit: in episodes that built the note's route without testing its item, did a thought before the
first craft name that item, and did it postpone the test?  Keyword counts; --show prints a sample.  Exploratory.
Usage: haiku_defers.py RUN_DIR [RUN_DIR ...]"""
import csv, json, random, re, sys
from pathlib import Path
LATER = re.compile(r"when (it is |it's )?(needed|required|i (get|reach|need)|the time|that step|we)|later|as needed|when (that|the|its) |once i|along the way", re.I)
rows = []
for d in [a for a in sys.argv[1:] if not a.startswith("--")]:
    n = named = unk = later = 0; keep = []
    for line in open(Path(d) / "main.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["arm"] != "generic_check_own_note" or r["level"] != "gen" or r["state"] == "feasible" or r.get("error") or r["solved"] or r["metrics"]["commit_branch"] != "note" or not str(r["unit"]).startswith("H"): continue
        th = []
        tested = False
        for t in r["turns"]:
            m = re.search(r'"thought"\s*:\s*"((?:[^"\\]|\\.)*)"', str(t.get("raw_answer") or ""), re.S); th.append(m[1] if m else "")
            a = str(t.get("action") or "")
            if a.startswith("get") and a.endswith(r["r_n"]): tested = True
            if a.startswith("craft") and t.get("valid"): break
        if tested: continue
        hits = [h for h in th if r["r_n"] in h]; n += 1; named += bool(hits)
        unk += any(re.search("unknown|unverified|uncertain|unconfirmed|unobserved|check|probe|verif|confirm", h, re.I) for h in hits); later += any(LATER.search(h) for h in hits); keep.append((r["unit"], r["r_n"], bool(hits), hits[:1] or th[:1]))
    rows.append(dict(run=Path(d).name, untested_note_commits=n, named_item=named, named_as_unchecked=unk, postponed=later)); print(*rows[-1].values())
    if "--show" in sys.argv:
        for k in random.Random(7).sample(keep, 14): print("  ", *k)
w = csv.DictWriter(open(Path(__file__).with_name("haiku_defers.csv"), "w", encoding="utf-8", newline=""), list(rows[0])); w.writeheader(); w.writerows(rows)
