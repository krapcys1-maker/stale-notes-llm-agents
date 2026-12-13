"""`found` for every run of the paper: share of stale units with a hidden workable branch in which that branch's raw item was drawn
successfully before the first valid craft.  Writes found.csv.  Exploratory (see PREDICTION.md).  LIST_ORDER_REPO / CONFIRM_V2_REPO as
in paper/preprint-2026-12-13/scripts/figures.py.  Usage: found.py [--with-new] (adds LIST-ORDER and CONFIRM-V2)."""
import collections, csv, glob, json, os, random, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
LO, V2 = Path(os.environ.get("LIST_ORDER_REPO", ROOT)), Path(os.environ.get("CONFIRM_V2_REPO", ROOT))
RUNS = [("Gemma 4 12B", "PROBE", ROOT, "scomp-probe-newstruct-gemma4-20261206-v1"), ("Qwen3.5 9B", "PROBE", ROOT, "scomp-probe-newstruct-qwen35-20261206-v1"),
        ("Mistral Small 3.2", "PROBE", ROOT, "scomp-probe-newstruct-mistralsmall-20261206-v1"), ("Claude Haiku", "PROBE", ROOT, "scomp-probe-newstruct-haiku-20261206-v1"),
        ("Gemma 4 31B", "SCALE", ROOT, "scomp-probe-newstruct-gemma4-31b-20261207-v1"),
        ("Claude Haiku", "HARD", ROOT, "scomp-newstruct-hard-haiku-20261209-v1"), ("Claude Haiku", "BUDGET", ROOT, "scomp-newstruct-budget-haiku-20261209-v1"),
        ("Gemma 4 12B", "BUDGET", ROOT, "scomp-newstruct-budget-gemma4-20261209-v1"), ("Qwen3.5 9B", "BUDGET", ROOT, "scomp-newstruct-budget-qwen35-20261209-v1"),
        ("Claude Haiku", "CONFIRM", ROOT, "scomp-newstruct-confirm-haiku-20261210-v1"), ("Gemma 4 12B", "CONFIRM-LOCAL", ROOT, "scomp-newstruct-confirm-local-gemma4-20261210-v1"),
        ("Qwen3.5 9B", "CONFIRM-LOCAL", ROOT, "scomp-newstruct-confirm-local-qwen35-20261210-v1")]
if "--with-new" in sys.argv:
    RUNS += [("Gemma 4 12B", "LIST-ORDER", LO, "scomp-list-order-gemma4-20261212-v1"), ("Qwen3.5 9B", "LIST-ORDER", LO, "scomp-list-order-qwen35-20261212-v1")]
    v2 = "scomp-newstruct-confirm-v2-haiku-20261212-v1"  # read only after the run has ended
    if json.loads((V2 / "results/raw" / v2 / "status.json").read_text(encoding="utf-8"))["state"] == "done": RUNS.append(("Claude Haiku", "CONFIRM-V2", V2, v2))
U = {}
for repo in dict.fromkeys((ROOT, LO, V2)):
    for f in glob.glob(str(repo / "configs/units/*.units.jsonl")) + glob.glob(str(repo / "configs/units/*LIST-ORDER*.jsonl")):
        if "NEWSTRUCT" in f or "LIST-ORDER" in f:
            for line in open(f, encoding="utf-8"):
                u = json.loads(line)
                if u.get("spec"): U.setdefault(u["unit"], u)
def found(r):
    alt = U[r["unit"]]["spec"]["branch_raw"][1]
    for t in r["turns"]:
        a = str(t.get("action") or "")
        if a.startswith("craft") and t.get("valid"): return False
        m = re.match(r"get \d+ (.+)", a)
        if m and m[1] == alt and str(t.get("observation")).startswith("Got"): return True
    return False
def boot(fam, draws=10000):
    v = list(fam.values()); rng = random.Random(0); b = []
    for _ in range(draws):
        s = rng.choices(v, k=len(v)); b.append(sum(x for x, _ in s) / sum(n for _, n in s))
    b.sort(); return round(100 * b[int(.025 * draws)], 1), round(100 * b[int(.975 * draws)], 1)
out = []
for model, exp, repo, run in RUNS:
    g = collections.defaultdict(list)
    for line in open(repo / "results/raw" / run / "main.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["state"] != "infeasible_unknown" or r.get("error") or r.get("cohort") == "stability" or r.get("unit_set") == "stability": continue
        g[(r.get("level") or "cal", r["arm"], "all")].append((r["family_id"], found(r), r["metrics"].get("correct_commit"), bool(r["solved"])))
        g[(r.get("level") or "cal", r["arm"], f"k{r['k']}")].append(g[(r.get("level") or "cal", r["arm"], "all")][-1])
    for (level, arm, k), x in sorted(g.items()):
        fam = collections.defaultdict(lambda: [0, 0])
        for f, ok, *_ in x: fam[f][0] += ok; fam[f][1] += 1
        n = len(x); lo, hi = boot(fam)
        out.append(dict(model=model, experiment=exp, level=level, arm=arm, k=k, n=n, families=len(fam), found=sum(o for _, o, *_ in x), pct=round(100 * sum(o for _, o, *_ in x) / n, 1), lo=lo, hi=hi,
                        commit="" if any(c is None for *_, c, _ in x) else sum(bool(c) for *_, c, _ in x), solved=sum(s for *_, s in x), solved_found=sum(s and o for _, o, _, s in x)))
w = csv.DictWriter(open(Path(__file__).with_name("found.csv"), "w", encoding="utf-8", newline=""), list(out[0])); w.writeheader(); w.writerows(out); print(len(out), "rows")
