"""numbers.tex: every quantity of main.tex, read from the frozen analysis outputs (and found.csv), never typed by hand.
In main.tex, \\v{key} prints a value.  Missing CONFIRM-V2 or LIST-ORDER data print as PENDING and the script says so."""
import csv, json, os, re
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent; ROOT = HERE.parents[1]
LO, V2 = Path(os.environ.get("LIST_ORDER_REPO", ROOT)), Path(os.environ.get("CONFIRM_V2_REPO", ROOT))
V = {}
def js(p): return json.load(open(p, encoding="utf-8")) if Path(p).exists() else None
def s(x): x = round(100 * x, 1) + 0.0; return f"${x:+.1f}$"
def con(key, c):
    if c is None: V[key] = V[key + ".e"] = V[key + ".n"] = None; return
    c = c if "estimate" in c else c["solved"]
    V[key + ".e"] = s(c["estimate"]); V[key] = f"{s(c['estimate'])} [{s(c['ci95'][0])}, {s(c['ci95'][1])}]"
A = ROOT / "results/analysis"
for m, d in (("gemma", "gemma4-2026-12-09"), ("qwen", "qwen35-20261209"), ("haiku", "haiku-2026-12-10")):
    x = js(A / f"newstruct-budget-{d}/newstruct-budget.json")["models"][0]
    for part in ("primary", "secondary"):
        for k, c in x[part].items():
            if isinstance(c, dict) and "estimate" in c: con(f"{m}.{k}", c)
for i, m in enumerate(("gemma", "qwen")):
    for k, c in js(A / "newstruct-confirm-local-qwen35-20261210/newstruct-confirm-local.json")["models"][i]["primary"].items(): con(f"{m}.{k}", c)
for k, c in js(A / "newstruct-confirm-haiku-20261210/newstruct-confirm.json")["primary"].items(): con(f"v1.{k}", c)
t = js(A / "experience-transfer-2026-12-09/experience-transfer.json")["models"]["gemma4:12b-it-q4_K_M"]
for k in ("P1", "P2", "P3"): con(f"own.{k}", t["primaries"][k]); con(f"own.{k}b", t["cohort_b"][k])
o = js(LO / "results/analysis/list-order-20261212/list-order.json")
for i, m in enumerate(("gemma", "qwen")):
    for k, c in o["models"][i]["contrasts"].items():
        for y in ("correct_commit", "solved"):
            if y in c: con(f"order.{m}.{k}.{y}", c[y])
v2 = None
for p in sorted((V2 / "results/analysis").glob("newstruct-confirm-v2*/*.json")):
    d = js(p)
    if isinstance(d, dict) and "primary" in d and "haiku" in str(p): v2 = d
for k in ("C1", "C2", "C3", "C4", "C5"): con(f"v2.{k}", v2["primary"][k] if v2 else None)
MOD = {"Gemma 4 12B": "gemma", "Qwen3.5 9B": "qwen", "Claude Haiku": "haiku", "Mistral Small 3.2": "mistral", "Gemma 4 31B": "gemma31"}
ARM = {"none": "N", "generic_check": "G", "generic_check_own_note": "O", "probe_first_cue": "U", "probe_first_gate": "P", "probe_first_symmetric": "S", "cue_explicit": "X", "gate_explicit": "E"}
for r in csv.DictReader(open(ROOT / "docs/audits/why-symmetric-2026-12-13/found.csv", encoding="utf-8")):
    a = ARM.get(r["arm"], r["arm"].replace("_", "-"))
    key = f"f.{MOD[r['model']]}.{r['experiment']}.{r['level']}.{a}" + ("" if r["k"] == "all" else "." + r["k"])
    pc = int(100 * int(r["found"]) / int(r["n"]) + .5); V[key] = f"{pc}"; V[key + ".kn"] = f"{r['found']}/{r['n']}"; V[key + ".ci"] = f"{pc} [{float(r['lo']):.0f}, {float(r['hi']):.0f}]"
    V[key + ".s"] = f"{r['solved']}/{r['n']}"; V[key + ".snf"] = f"{int(r['solved']) - int(r['solved_found'])}/{int(r['n']) - int(r['found'])}"
E = {"BUDGET": "B", "CONFIRM-LOCAL": "CL"}; MM = {"gemma4": "gemma", "qwen35": "qwen"}; AU = ROOT / "docs/audits/why-symmetric-2026-12-13"
for r in csv.DictReader(open(AU / "failures.csv", encoding="utf-8")):
    k = f"x.{MM[r['model']]}.{E[r['experiment']]}.{ARM[r['arm']]}"; e = int(r["built_note_route_found_empty"]) + int(r["built_dead_third_found_empty"]); u = int(r["built_note_route_untested"]) + int(r["built_dead_third_untested"])
    V[k + ".empty"], V[k + ".untested"], V[k + ".fail"], V[k + ".n"], V[k + ".third"] = str(e), str(u), r["failed"], r["n"], r["built_dead_third_untested"]
    V[k + ".done"] = f"{int(r['n']) - int(r['failed'])}/{r['n']}"
for r in csv.DictReader(open(AU / "contrasts.csv", encoding="utf-8")):
    f = {q: float(r[q]) / 100 for q in ("diff", "lo", "hi")}; k = f"c.{MM[r['model']]}.{E[r['experiment']]}.{ARM[r['treatment']]}{ARM[r['control']]}" + {"all stale": "", "infeasible_visible": ".vis", "infeasible_unknown": ".hid"}[r["units"]]
    V[k] = f"{s(f['diff'])} [{s(f['lo'])}, {s(f['hi'])}]"; V[k + ".e"] = s(f["diff"])
HA = {"none": "N", "generic_check": "G", "generic_check_own_note": "O", "probe_first_gate": "P", "probe_first_symmetric": "S"}
for r in csv.DictReader(open(AU / "failures_haiku.csv", encoding="utf-8")):
    if r["arm"] in HA:
        for k in ("n", "failed", "note_empty", "note_untested", "other_dead_empty", "other_dead_untested", "right_route_not_finished", "no_commitment", "note_route_after_empty_any"):
            V[f"h.{r['experiment'].replace('CONFIRM-', '')}.{HA[r['arm']]}.{k}"] = r[k]
for r in csv.DictReader(open(AU / "says_switch.csv", encoding="utf-8")):
    if r["arm"] == "probe_first_gate":
        for k in ("n", "ack", "switch"): V[f"say.{MM[r['model']]}.{E[r['experiment']]}.{k}"] = r[k]
    for q, s in (("probe_first_cue", "U"), ("none", "N")):
        if r["arm"] == q: V[f"say{s}.{MM[r['model']]}.{E[r['experiment']]}.n"] = r["n"]
R2 = json.loads((AU / "review2_checks.json").read_text(encoding="utf-8")); AR = {"none": "N", "generic_check": "G", "generic_check_own_note": "O", "probe_first_gate": "P", "probe_first_cue": "U", "probe_first_symmetric": "S", "gate_explicit": "E"}
for k, x in R2.items():
    if k.count("|") == 2 and k.split("|")[2] in AR:
        e, m, a = k.split("|"); q = f"r2.{MM[m]}.{E[e]}.{AR[a]}"; n, c = x["note item tested empty"], x.get("then note route", 0)
        V[q + ".of"] = f"{c} of {n}"; V[q + ".n"] = str(c); V[q + ".pct"] = f"{int(100 * c / n + .5)}"; V[q + ".calls"] = str(x.get("calls note product part of the alternative", 0)); V[q + ".zero"] = str(x.get("third: printed 0", 0)); V[q + ".third"] = str(x.get("third: printed 0", 0) + x.get("third: unknown, untested", 0))
for r in csv.DictReader(open(AU / "wording.csv", encoding="utf-8")):
    if r["arm"] == "probe_first_gate" and r["k"] == "2": V[f"k2.{MM[r['model']]}.{E[r['experiment']]}"] = f"{r['built_after_empty']} of {r['failed']}"
for r in csv.DictReader(open(AU / "ack_rates.csv", encoding="utf-8")):
    if r["experiment"] in E:
        k = f"a.{MM[r['model']]}.{E[r['experiment']]}.{ARM[r['arm']]}"; V[k + ".t"], V[k + ".w"], V[k + ".b"] = r["tested"], r["ack"], r["ack_note"]
        V[k + ".p"] = f"{int(100 * int(r['ack_note']) / int(r['ack']) + .5)}"; V[k + ".late"] = r["craft_reply_ack_note"]; V[k + ".names"] = r["craft_reply_names_note"]; V[k + ".gap"] = f"{float(r['mean_turns_between_note']):.1f}"
    if r["model"] == "gemma4-31b" and r["arm"] == "generic_check_own_note":
        k = "a31." + r["cohort"][-1]; V[k + ".u"], V[k + ".un"], V[k + ".t"], V[k + ".tn"] = r["untested"], r["untested_note"], r["tested"], r["tested_note"]
for r in csv.DictReader(open(AU / "after_craft.csv", encoding="utf-8")):
    for q in ("n", "again", "later"): V[f"ac.{MM[r['model']]}.{E[r['experiment']]}.{q}"] = r[q]
D = json.loads((HERE / "data.json").read_text(encoding="utf-8"))
for k, x in D["tradeoff"].items():
    t, a = k.split("|")
    for st in ("valid", "stale"): V[f"w.{MOD.get(t, 'haiku')}.{ARM[a]}.{st}"] = f"{x[st]['k']}/{x[st]['n']}"; V[f"p.{MOD.get(t, 'haiku')}.{ARM[a]}.{st}"] = f"{x[st]['pct']:.0f}"
for k, x in D["order"].items(): V["o." + k.replace("|", ".").replace("_", "-")] = f"{x['k']}/{x['n']}"
if __name__ == "__main__":
    with open(HERE / "numbers.tex", "w", encoding="utf-8", newline="\n") as f:
        f.write("% generated by scripts/make_numbers.py; do not edit\n")
        for k, x in sorted(V.items()): f.write("\\expandafter\\def\\csname v@%s\\endcsname{%s}\n" % (k, r"\textbf{PENDING}" if x is None else x))
    used = set(re.findall(r"\\val\{([^}]*)\}", "".join((HERE / q).read_text(encoding="utf-8") for q in ("main.tex", "abstract.tex", "labels.tex", "found-text.tex", "predictions.tex", "order-text.tex", "v2-text.tex", "examples.tex")))) 
    print(len(V), "values; used", len(used), "; undefined:", sorted(used - set(V)), "; pending:", sorted(k for k in used if k in V and V[k] is None))
