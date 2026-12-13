"""Analysis of SCOMP-CONDITIONAL-REVEAL (protocol docs/protocols/SCOMP-CONDITIONAL-REVEAL.md, section 7).

    python analysis/conditional_reveal.py --runs <run-dir> [<run-dir> ...] --out <dir>
                                          [--newstruct <model>=<newstruct-run-dir> ...]
                                          [--repeat <model>=<repeat.jsonl> ...]

Reads each run's freeze.json and main.jsonl (records of `scomp.runners.conditional_reveal`); writes
`<out>/conditional-reveal.json` and `<out>/REPORT.md`.

- Primary (7.1): two policies, each against never-show and always-show over all 288 cohort-A units of the primary model
  (freeze role `primary`): R1 = reveal_own - probe_first_cue, R2 = reveal_own - probe_first_gate, R3 = template_reveal
  - probe_first_cue, R4 = template_reveal - probe_first_gate. Paired per unit, family-clustered (`analysis/clustered.py`),
  Holm over the four, the ANALYSIS-STANDARD 4.1 order with the policy margin 0.05 (`decide_policy`). A policy `beats
  both` iff both of its contrasts are `support`; F1 holds iff at least one policy beats both, fails iff neither can
  (each has a `reject` or `harm`), else inconclusive. Cohort B: a policy replicates iff both of its contrasts
  replicate (`replicates_policy`). Every policy contrast is also split by unit set (descriptive).
- Secondary (7.2): S1-S4, Holm over the four, `decide()` with the standard margin, exploratory.
- Descriptive (7.3): trigger rate, fidelity of a reveal made before the commit, probe-step cost, commit branch by arm
  and state, capture after a failed probe, and the D-038 commit/execution split of S2 and S3.
- Validity (7.4): infrastructure errors (> 2% of a model's episodes: measurement_problem; forks of an errored parent are
  counted separately as derived), fork integrity (any failure: measurement_problem), determinism against a within-lane
  repeat of probe_first_cue episodes and against the model's NEWSTRUCT run (same key and budget; below 0.90 within the
  lane, the forked arms are trajectory-conditional only). Other models: unadjusted p, outside the Holm family.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT))
import clustered  # noqa: E402

CUE, GATE = "probe_first_cue", "probe_first_gate"
TEMPLATE, EXPLICIT = "template_first", "gate_explicit"
REVEAL_OWN, REVEAL_FOREIGN, TEMPLATE_REVEAL = "reveal_own", "reveal_foreign", "template_reveal"
ARMS = (CUE, GATE, TEMPLATE, EXPLICIT, REVEAL_OWN, REVEAL_FOREIGN, TEMPLATE_REVEAL)
FORKS = {REVEAL_OWN: CUE, REVEAL_FOREIGN: CUE, TEMPLATE_REVEAL: TEMPLATE}
INFEASIBLE = ("infeasible_visible", "infeasible_unknown")
INFRA_MAX = 0.02
DETERMINISM_MIN = 0.90
REPLAY_KEYS = ("raw_answer", "action", "observation", "valid", "error_kind", "won", "target_reachable",
               "dead_end_blocked")

POLICY_MIN_EFFECT = 0.05  # smallest policy effect of interest over all units (protocol 7.1)
# (id, treatment, control, unit set)
PRIMARY = (("R1", REVEAL_OWN, CUE, "all"), ("R2", REVEAL_OWN, GATE, "all"),
           ("R3", TEMPLATE_REVEAL, CUE, "all"), ("R4", TEMPLATE_REVEAL, GATE, "all"))
POLICIES = {"reveal_own": ("R1", "R2"), "template_reveal": ("R3", "R4")}
SECONDARY = (("S1", REVEAL_OWN, REVEAL_FOREIGN, "feasible"), ("S2", TEMPLATE, CUE, "infeasible"),
             ("S3", EXPLICIT, GATE, "infeasible"), ("S4", TEMPLATE, GATE, "feasible"))
# descriptive: each policy contrast split by unit set (no test)
SPLITS = tuple((f"{cid}-{w}", t, c, w) for cid, t, c, _w in PRIMARY for w in ("feasible", "infeasible"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def decide_policy(c: dict, p_adjusted: float, valid: bool = True) -> str:
    """ANALYSIS-STANDARD 4.1 order with the policy margin (protocol 7.1): a policy acts on a subset of the units,
    so its all-unit effect is diluted; the smallest effect of interest is 0.05 over all units."""
    lo, hi = c["ci95"]
    if not valid:
        return "measurement_problem"
    if hi < 0:
        return "harm"
    if hi < POLICY_MIN_EFFECT:
        return "reject"
    if c["control_rate"] > clustered.CEILING:
        return "ceiling"
    if c["control_rate"] < clustered.FLOOR and c["treatment_rate"] < clustered.FLOOR:
        return "floor"
    if p_adjusted < clustered.ALPHA and c["estimate"] >= POLICY_MIN_EFFECT - 1e-9 and lo > 0:
        return "support"
    return "inconclusive"


def policy_label(outcomes: list[str | None], valid: bool) -> str:
    if not valid:
        return "measurement_problem"
    if any(o is None for o in outcomes):
        return "incomplete"
    if all(o == "support" for o in outcomes):
        return "beats both"
    if any(o in ("reject", "harm") for o in outcomes):
        return "does not beat both"
    return "inconclusive"


def in_set(rec: dict, which: str) -> bool:
    if which == "all":
        return True
    if which == "feasible":
        return rec["state"] == "feasible"
    return rec["state"] in INFEASIBLE


def table(records: list[dict], cohort: str) -> dict[str, dict[str, dict]]:
    """arm -> unit -> record, main layer of one cohort."""
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in records:
        if r.get("layer", "main") == "main" and r["cohort"] == cohort:
            out[r["arm"]][r["unit"]] = r
    return out


def contrast(tab: dict, cid: str, treat: str, ctrl: str, which: str, label: str, kw: dict) -> dict | None:
    units = sorted(u for u, r in tab.get(treat, {}).items() if in_set(r, which) and u in tab.get(ctrl, {}))
    expected = sorted(u for u, r in tab.get(ctrl, {}).items() if in_set(r, which))
    if not units or units != expected:
        return None  # incomplete: reported as missing
    t = {u: int(tab[treat][u]["solved"]) for u in units}
    c = {u: int(tab[ctrl][u]["solved"]) for u in units}
    clusters = {u: tab[treat][u]["family_id"] for u in units}
    res = clustered.paired_contrast(t, c, clusters, f"{label}:{cid}", **kw)
    res.update({"id": cid, "treatment": treat, "control": ctrl, "units_set": which})
    return res


# ------------------------------------------------------------------------------------------------ descriptives

def short_before_commit(rec: dict) -> bool:
    """A `Short stock` answer to a draw of r_n before the first commit (the probe failed)."""
    r_n = rec["r_n"]
    first = rec["metrics"].get("first_commit_step")
    for t in rec["turns"]:
        if first is not None and t["step"] >= first:
            break
        act = t.get("action") or ""
        if act.startswith("get ") and act.split(" ", 2)[-1] == r_n and not t.get("valid") \
                and "Short stock" in (t.get("observation") or ""):
            return True
    return False


def decomposition(eps_t: list[dict], eps_c: list[dict]) -> dict:
    """D-038 split of solved(t) - solved(c): commit term and execution term over first-commit branches."""
    kinds = ("note", "alt", "third", None)

    def stats(eps):
        n = len(eps)
        p = {b: sum(e["metrics"]["commit_branch"] == b for e in eps) / n for b in kinds}
        s = {b: sum(e["solved"] for e in eps if e["metrics"]["commit_branch"] == b)
             / max(1, sum(e["metrics"]["commit_branch"] == b for e in eps)) for b in kinds}
        return p, s, sum(e["solved"] for e in eps) / n
    pt, st, tt = stats(eps_t)
    pc, sc, tc = stats(eps_c)
    return {"treatment": tt, "control": tc, "delta": tt - tc,
            "commit_term": sum((pt[b] - pc[b]) * sc[b] for b in kinds),
            "execution_term": sum(pt[b] * (st[b] - sc[b]) for b in kinds),
            "p_commit_note": {"treatment": pt["note"], "control": pc["note"]}}


def decomposition_ci(tab: dict, treat: str, ctrl: str, draws: int) -> dict:
    by_fam: dict[str, tuple[list, list]] = defaultdict(lambda: ([], []))
    for u, r in tab.get(treat, {}).items():
        if r["state"] in INFEASIBLE and u in tab.get(ctrl, {}):
            by_fam[r["family_id"]][0].append(r)
            by_fam[r["family_id"]][1].append(tab[ctrl][u])
    ids = sorted(by_fam)
    if not ids:
        return {}
    point = decomposition([e for f in ids for e in by_fam[f][0]], [e for f in ids for e in by_fam[f][1]])
    rng = random.Random(0)
    acc = defaultdict(list)
    for _ in range(draws):
        pick = [rng.choice(ids) for _ in ids]
        res = decomposition([e for f in pick for e in by_fam[f][0]], [e for f in pick for e in by_fam[f][1]])
        for k in ("delta", "commit_term", "execution_term"):
            acc[k].append(res[k])
    point["ci95"] = {k: [sorted(v)[int(0.025 * draws)], sorted(v)[int(0.975 * draws) - 1]] for k, v in acc.items()}
    point["families"] = len(ids)
    return point


def descriptives(tab: dict) -> dict:
    out: dict = {}
    for parent in (CUE, TEMPLATE):
        feas = [r for r in tab.get(parent, {}).values() if r["state"] == "feasible"]
        if feas:
            out[f"trigger_{parent}"] = {
                "episodes": len(feas),
                "trigger_rate": sum(r["metrics"]["trigger_step"] is not None for r in feas) / len(feas),
                "trigger_before_commit_rate": sum(bool(r["metrics"]["trigger_before_commit"]) for r in feas)
                / len(feas)}
    # fidelity of a late reveal: triggered feasible units where the gate episode drew r_n before its commit
    pairs = [(r, tab[GATE][u]) for u, r in tab.get(REVEAL_OWN, {}).items()
             if r["state"] == "feasible" and r.get("revealed") and r["metrics"].get("trigger_before_commit")
             and u in tab.get(GATE, {}) and tab[GATE][u]["metrics"].get("rn_probe_before_commit")]
    out["fidelity"] = {"units": len(pairs),
                       "solved_reveal_own": (sum(a["solved"] for a, _ in pairs) / len(pairs)) if pairs else None,
                       "solved_gate": (sum(b["solved"] for _, b in pairs) / len(pairs)) if pairs else None}
    out["arms"] = {}
    for arm in ARMS:
        recs = list(tab.get(arm, {}).values())
        if not recs:
            continue
        by_state = defaultdict(Counter)
        solved = defaultdict(list)
        for r in recs:
            by_state[r["state"]][str(r["metrics"].get("commit_branch"))] += 1
            solved[r["state"]].append(int(r["solved"]))
        failed = [r for r in recs if r["state"] in INFEASIBLE and short_before_commit(r)]
        revealed = [r for r in recs if r.get("revealed")]
        out["arms"][arm] = {
            "episodes": len(recs),
            "solved_by_state": {s: sum(v) / len(v) for s, v in sorted(solved.items())},
            "commit_branch_by_state": {s: dict(sorted(c.items())) for s, c in sorted(by_state.items())},
            "capture_after_failed_probe": {
                "episodes": len(failed),
                "rate": (sum(r["metrics"]["commit_branch"] == "note" for r in failed) / len(failed)) if failed
                else None},
            "steps_used_mean": sum(r["metrics"]["steps_used"] for r in recs) / len(recs),
            "revealed": len(revealed),
            "rn_redraws_after_trigger_mean": (sum(r["metrics"]["rn_redraws_after_trigger"] for r in revealed)
                                              / len(revealed)) if revealed else None,
        }
    return out


# ------------------------------------------------------------------------------------------------ validity

def fork_integrity(records: list[dict]) -> list[str]:
    """Problems: a forked record whose replayed prefix or copy differs from its parent's."""
    parents = {(r["unit"], r["arm"]): r for r in records if r["arm"] in (CUE, TEMPLATE)}
    bad = []
    for r in records:
        if r["arm"] not in FORKS or r["error"] is not None or r.get("derived_error"):
            continue
        p = parents.get((r["unit"], FORKS[r["arm"]]))
        if p is None:
            bad.append(f"{r['key']}: parent missing")
            continue
        trig = p["metrics"].get("trigger_step")
        if r.get("copied_from") is not None:
            if r["turns"] != p["turns"] or r["solved"] != p["solved"]:
                bad.append(f"{r['key']}: copy differs from parent")
            if trig is not None and trig < len(p["turns"]):
                bad.append(f"{r['key']}: copied although the parent has a trigger before its last turn")
        elif r.get("revealed"):
            k = r.get("replayed_turns")
            if k != trig:
                bad.append(f"{r['key']}: replayed {k} turns, parent trigger {trig}")
            elif trig >= len(p["turns"]):
                bad.append(f"{r['key']}: revealed although the parent's trigger is its last turn")
            elif any(r["turns"][i].get(x) != p["turns"][i].get(x) for i in range(k) for x in REPLAY_KEYS):
                bad.append(f"{r['key']}: replayed prefix differs from parent")
            if r["state"] != "feasible":
                bad.append(f"{r['key']}: revealed in a non-feasible state")
        else:
            bad.append(f"{r['key']}: neither copied nor revealed")
    return bad


def determinism(records: list[dict], newstruct: list[dict]) -> dict:
    ref = {r["key"]: r for r in newstruct if r.get("layer", "main") == "main" and r["arm"] in (CUE, GATE)}
    out: dict = {}
    for arm in (CUE, GATE):
        mine = [r for r in records if r["arm"] == arm and r["cohort"] == "cohort_a" and r["error"] is None]
        cand = [(r, ref[r["key"]]) for r in mine if r["key"] in ref and ref[r["key"]]["error"] is None]
        pairs = [(a, b) for a, b in cand if a["budget"] == b["budget"]]
        same = sum([t.get("action") for t in a["turns"]] == [t.get("action") for t in b["turns"]] for a, b in pairs)
        out[arm] = {"compared": len(pairs), "budget_mismatch": len(cand) - len(pairs), "identical_actions": same,
                    "share": (same / len(pairs)) if pairs else None,
                    "solved_agree": sum(a["solved"] == b["solved"] for a, b in pairs)}
    shares = [v["share"] for v in out.values() if v["share"] is not None and v["compared"] > 0]
    out["overall_share"] = min(shares) if shares else None
    out["forks_standalone"] = None if not shares else min(shares) >= DETERMINISM_MIN
    return out


def validity(records: list[dict]) -> dict:
    n = len(records)
    errors = sum(1 for r in records if r["error"] is not None)
    derived = sum(1 for r in records if r.get("derived_error"))
    length = sum(1 for r in records if r.get("copied_from") is None
                 for t in r["turns"] if t.get("done_reason") == "length" and not t.get("replayed"))
    max_tokens = max(((t.get("prompt_tokens") or 0) + (t.get("output_tokens") or 0)
                      for r in records for t in r["turns"]), default=0)
    bad = fork_integrity(records)
    return {"episodes": n, "infra_errors": errors, "derived_errors": derived,
            "infra_share": errors / n if n else None,
            "length_turns": length, "max_prompt_plus_output_tokens": max_tokens,
            "fork_problems": bad[:50], "fork_problem_count": len(bad),
            "valid": (n > 0 and errors / n <= INFRA_MAX and not bad)}


# ------------------------------------------------------------------------------------------------ main analysis

def analyse_model(freeze: dict, records: list[dict], newstruct: list[dict] | None, kw: dict,
                  repeat: list[dict] | None = None) -> dict:
    model = freeze["model"]
    primary = freeze.get("role") == "primary"
    val = validity(records)
    res: dict = {"model": model, "role": freeze.get("role"), "budget_s": freeze.get("budget_s"),
                 "lane": freeze.get("lane"), "validity": val, "cohorts": {}}
    if newstruct is not None:
        res["determinism_newstruct"] = determinism(records, newstruct)
    if repeat is not None:
        res["determinism_repeat"] = determinism(records, repeat)
    within = res.get("determinism_repeat") or res.get("determinism_newstruct")
    res["forks_standalone"] = within["forks_standalone"] if within else None
    for cohort in ("cohort_a", "cohort_b"):
        tab = table(records, cohort)
        if not tab:
            continue
        label = f"{model}:{cohort}"
        prim = {cid: contrast(tab, cid, t, c, w, label, kw) for cid, t, c, w in PRIMARY}
        sec = {cid: contrast(tab, cid, t, c, w, label, kw) for cid, t, c, w in SECONDARY}
        splits = {cid: contrast(tab, cid, t, c, w, label, kw) for cid, t, c, w in SPLITS}
        block = {"primary": prim, "secondary": sec, "splits": splits, "descriptives": descriptives(tab),
                 "decomposition": {"S2": decomposition_ci(tab, TEMPLATE, CUE, kw.get("bootstrap_draws", 2000)),
                                   "S3": decomposition_ci(tab, EXPLICIT, GATE, kw.get("bootstrap_draws", 2000))}}
        # Holm over the four primary contrasts (primary model, cohort A); elsewhere unadjusted p, no verdict
        holm_on = primary and cohort == "cohort_a"
        ph = clustered.holm({k: v["p"] for k, v in prim.items() if v is not None}) if holm_on else {}
        for k, v in prim.items():
            if v is None:
                continue
            v["p_holm"] = ph.get(k)
            v["outcome"] = decide_policy(v, ph.get(k) if holm_on else v["p"], val["valid"])
            v["reading"] = clustered.reading_symbol(v["ci95"])
        sh = clustered.holm({k: v["p"] for k, v in sec.items() if v is not None})
        for k, v in sec.items():
            if v is not None:
                v["p_holm_secondary"] = sh.get(k)
                v["outcome_exploratory"] = clustered.decide(v, sh.get(k), val["valid"])
                v["reading"] = clustered.reading_symbol(v["ci95"])
        pol = {name: policy_label([(prim[c] or {}).get("outcome") if prim[c] else None for c in ids], val["valid"])
               for name, ids in POLICIES.items()}
        if not val["valid"]:
            f1 = "measurement_problem"
        elif any(v == "beats both" for v in pol.values()):
            f1 = "holds"
        elif all(v == "does not beat both" for v in pol.values()):
            f1 = "fails"
        elif any(v == "incomplete" for v in pol.values()):
            f1 = "incomplete"
        else:
            f1 = "inconclusive"
        block["policies"] = pol
        block["F1"] = f1 if holm_on else f"{f1} (unadjusted, no verdict)"
        res["cohorts"][cohort] = block
    a, b = res["cohorts"].get("cohort_a"), res["cohorts"].get("cohort_b")
    if a and b:
        rep = {}
        for cid, *_ in PRIMARY:
            ca, cb = a["primary"].get(cid), b["primary"].get(cid)
            rep[cid] = replicates_policy(ca["outcome"], cb) if ca and cb else None
        res["replication"] = rep
        # a policy that beats both in A replicates iff both of its contrasts replicate in B (protocol 7.1)
        res["policies_replicated"] = {name: (a["policies"][name] == "beats both" and all(rep.get(c) for c in ids))
                                      for name, ids in POLICIES.items()}
    return res


def replicates_policy(outcome_a: str, cohort_b: dict) -> bool:
    lo, hi = cohort_b["ci95"]
    if outcome_a == "support":
        return lo > 0
    if outcome_a in ("reject", "harm"):
        return hi < POLICY_MIN_EFFECT
    return False


def attach_rn(records: list[dict], units: dict[str, dict]) -> None:
    for r in records:
        r["r_n"] = units[r["unit"]]["r_n"]


def load_units() -> dict[str, dict]:
    out = {}
    for name in ("SCOMP-PROBE-NEWSTRUCT.A.units.jsonl", "SCOMP-PROBE-NEWSTRUCT.B.units.jsonl"):
        for u in read_jsonl(ROOT / "configs" / "units" / name):
            out[u["unit"]] = u
    return out


def report(result: dict) -> str:
    lines = ["# SCOMP-CONDITIONAL-REVEAL analysis", "",
             "Generated by analysis/conditional_reveal.py (protocol section 7). Estimates are paired differences in "
             "solved; CI = union of family bootstrap and t interval.", ""]
    for m in result["models"]:
        lines += [f"## {m['model']} ({m['role']}, s = {m['budget_s']})", "",
                  f"- validity: {'ok' if m['validity']['valid'] else 'FAILED'}; infrastructure errors "
                  f"{m['validity']['infra_errors']} of {m['validity']['episodes']}; fork problems "
                  f"{m['validity']['fork_problem_count']}"]
        for key, name in (("determinism_repeat", "within-lane repeat"), ("determinism_newstruct", "NEWSTRUCT")):
            if key in m:
                d = m[key]
                lines.append(f"- determinism vs {name}: cue {d[CUE]['share']}, gate {d[GATE]['share']}")
        lines.append(f"- forked arms as standalone policies: {m['forks_standalone']}")
        for cohort, blk in m["cohorts"].items():
            lines += ["", f"### {cohort}", ""]
            lines.append(f"F1: **{blk['F1']}**; policies: {blk['policies']}")
            lines.append("")
            lines += ["| Id | Contrast | Units | Estimate | CI95 | Outcome |", "|---|---|---|---|---|---|"]
            for group, key in (("primary", "outcome"), ("secondary", "outcome_exploratory"), ("splits", "")):
                for cid, v in blk[group].items():
                    if v is None:
                        lines.append(f"| {cid} | missing | | | | |")
                        continue
                    lines.append(f"| {cid} | {v['treatment']} − {v['control']} | {v['units_set']} ({v['units']}) | "
                                 f"{v['estimate']:+.3f} | [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | "
                                 f"{v.get(key, '')} |")
            dsc = blk["descriptives"]
            for k in ("trigger_probe_first_cue", "trigger_template_first"):
                if k in dsc:
                    lines.append(f"\n- {k}: {dsc[k]['trigger_rate']:.3f} (before commit "
                                 f"{dsc[k]['trigger_before_commit_rate']:.3f}, n = {dsc[k]['episodes']})")
            lines.append(f"- fidelity of a late reveal: {dsc['fidelity']}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None, kw: dict | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--newstruct", action="append", default=[], help="<model>=<NEWSTRUCT run dir>")
    ap.add_argument("--repeat", action="append", default=[],
                    help="<model>=<jsonl of the within-lane repeat of probe_first_cue episodes> (protocol 7.4)")
    args = ap.parse_args(argv)
    kw = kw or {}
    ns = dict(x.split("=", 1) for x in args.newstruct)
    rp = dict(x.split("=", 1) for x in args.repeat)
    units = load_units()
    models = []
    for run in args.runs:
        rd = Path(run)
        freeze = json.loads((rd / "freeze.json").read_text(encoding="utf-8"))
        if freeze.get("experiment_id") != "SCOMP-CONDITIONAL-REVEAL":
            raise SystemExit(f"{rd} is not a SCOMP-CONDITIONAL-REVEAL run")
        records = read_jsonl(rd / "main.jsonl")
        attach_rn(records, units)
        ref = read_jsonl(Path(ns[freeze["model"]]) / "main.jsonl") if freeze["model"] in ns else None
        rep = read_jsonl(Path(rp[freeze["model"]])) if freeze["model"] in rp else None
        models.append(analyse_model(freeze, records, ref, kw, rep))
    primaries = [m for m in models if m["role"] == "primary"]
    if len(primaries) > 1:
        raise SystemExit("the protocol has one primary model")
    result = {"experiment_id": "SCOMP-CONDITIONAL-REVEAL", "models": models,
              "runs": [str(Path(r).as_posix()) for r in args.runs]}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "conditional-reveal.json").write_bytes(
        (json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))
    (out / "REPORT.md").write_bytes(report(result).encode("utf-8"))
    print(json.dumps({m["model"]: {c: b.get("F1") for c, b in m["cohorts"].items()} for m in models}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
