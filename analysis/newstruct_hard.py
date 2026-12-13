"""Analysis of SCOMP-NEWSTRUCT-HARD (protocol docs/protocols/SCOMP-NEWSTRUCT-HARD.md, section 7).

    python analysis/newstruct_hard.py --run <run-dir> --out <dir> [--reference <NEWSTRUCT run-dir>]

One run directory (one model; `freeze.json` + `main.jsonl` of scomp.runners.newstruct_hard, parts A and optionally
B). The level is the one recorded in `freeze.json`; the expected unit sets are that level's units files. Writes
`<out>/newstruct-hard.json` and `<out>/REPORT.md`. Committed before any data of the experiment.

Fixed before any data, in NEWSTRUCT's vocabulary (the contrasts, the manipulation check, the secondary set and the
mechanism counts are computed by the frozen NEWSTRUCT analysis functions, `analysis/probe_newstruct.py`, on the
shared `analysis/clustered.py`):

- **P3** gate - cue, **P2** gate - own note, **P1** gate - foreign example, on the 192 cohort-A note-infeasible units
  (family clusters; family-pair clusters for P1); Holm over the three (one model); outcome by `clustered.decide`
  (support / reject / harm / ceiling / floor / inconclusive / measurement_problem). Exploratory: one model, outside
  the NEWSTRUCT Holm family and verdicts.
- **Manipulation check** gate - cue in the 96 note-feasible units, CI lower bound > 0; if it fails, every primary is
  `measurement_problem`.
- **Capture measures** (first committed branch as in analysis/exploratory_failure_modes.py, cohort A, note-infeasible
  units, episodes without an infrastructure error): M1 post-probe capture in the gate arm (among episodes with a
  Short stock answer to r_n before the first commit, the share whose first commit is to n); M2 the same in the cue
  arm; M3 the share of first commits to n in generic_check_own_note (all eligible episodes); M3-base the same in
  generic_check (no note shown). Each with a 95% family-cluster bootstrap interval (2,000 resamples, seed 0) and the
  exact Clopper-Pearson interval; `not estimable` when the denominator has fewer than 20 episodes or more than 1% of
  the bootstrap draws have an empty denominator.
- **Headroom** (protocol section 6, registered before any data): for each measure, the ceiling or floor that makes
  it unmeasurable, evaluated on the data and reported beside the estimate.
- **Validity**: NEWSTRUCT's (format and syntax turns, format-failure gap, infrastructure errors, design hash, digest,
  units files frozen with the run) plus the context rule: at most 1% of the episodes of an arm within 64 tokens of
  num_ctx (prompt + output) or ending with done_reason `length`.
- Cohort B (if complete): the same primaries and manipulation check; a primary replicates per
  `clustered.replicates`.
- `--reference`: the same capture measures and solved rates on a NEWSTRUCT run (e.g. the gemma4:31b
  SCOMP-NEWSTRUCT-SCALE run), side by side, descriptive only.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))
import clustered  # noqa: E402
import lab_analysis as la  # noqa: E402
import probe_newstruct as pna  # noqa: E402
from lab_analysis import Cells  # noqa: E402

GATE, CUE, OWN, FOREIGN, GENERIC = pna.GATE, pna.CUE, pna.OWN, pna.FOREIGN, pna.GENERIC
ARMS_A, ARMS_4, PRIMARY = pna.ARMS_A, pna.ARMS_4, pna.PRIMARY
INFEASIBLE = ("infeasible_visible", "infeasible_unknown")
HAIKU_PART = "H"
API_PROVIDERS = ("anthropic", "openrouter")
# measure -> (arm, post-probe only)
CAPTURE = {"M1": (GATE, True), "M2": (CUE, True), "M3": (OWN, False), "M3_base": (GENERIC, False)}
MIN_DENOMINATOR = 20
BOOT = 2000
NEAR_LIMIT_MAX = 0.01
NUM_CTX = 8192
CONTEXT_MARGIN = 64


# ------------------------------------------------------------------------------------------------ capture measures

def eligible(r: dict) -> bool:
    return (r.get("layer") == "main" and r.get("cohort") == "cohort_a" and r.get("state") in INFEASIBLE
            and r.get("error") is None)


def commit_of(r: dict) -> tuple[str, bool]:
    """(first committed branch n / a / x / no_commit, Short stock on r_n before it) from the record's metrics."""
    m = r["metrics"]
    return (m.get("first_commit_branch") or "no_commit"), bool(m.get("rn_short_before_commit"))


def per_family(rows: list[dict], classify=commit_of) -> dict:
    """family -> measure -> [numerator, denominator] (cohort A, note-infeasible, no infrastructure error)."""
    out: dict = defaultdict(lambda: {m: [0, 0] for m in CAPTURE})
    for r in rows:
        if not eligible(r):
            continue
        branch, saw_short = classify(r)
        for m, (arm, post) in CAPTURE.items():
            if r["arm"] != arm or (post and not (saw_short and branch != "no_commit")):
                continue
            out[r["family_id"]][m][0] += branch == "n"
            out[r["family_id"]][m][1] += 1
    return out


def clopper_pearson(k: int, n: int) -> list[float] | None:
    return None if n == 0 else la.exact_conditional_ci(k, n - k)


def capture(fam: dict, boot: int = BOOT) -> dict:
    ids = sorted(fam)
    rng = random.Random(0)
    picks = [[rng.choice(ids) for _ in ids] for _ in range(boot)] if ids else []
    out = {}
    for m in CAPTURE:
        num = sum(fam[f][m][0] for f in ids)
        den = sum(fam[f][m][1] for f in ids)
        rates, dropped = [], 0
        for p in picks:
            d = sum(fam[f][m][1] for f in p)
            if d == 0:
                dropped += 1
            else:
                rates.append(sum(fam[f][m][0] for f in p) / d)
        rates.sort()
        estimable = den >= MIN_DENOMINATOR and dropped <= 0.01 * boot and bool(rates)
        out[m] = {"arm": CAPTURE[m][0], "numerator": num, "denominator": den,
                  "rate": num / den if den else None,
                  "ci95_cluster": ([rates[int(0.025 * len(rates))], rates[int(0.975 * len(rates)) - 1]]
                                   if rates else None),
                  "ci95_exact": clopper_pearson(num, den), "dropped_draws": dropped,
                  "estimable": estimable,
                  "note": None if estimable else f"not estimable (denominator {den} < {MIN_DENOMINATOR} or "
                                                 f"{dropped} empty bootstrap draws)"}
    return out


def branch_shares(rows: list[dict]) -> dict:
    """Per arm, the share of first commits to n / a / x / no_commit and of Short-stock-before-commit (descriptive)."""
    out: dict = {}
    for r in rows:
        if not eligible(r):
            continue
        b, short = commit_of(r)
        cell = out.setdefault(r["arm"], {"episodes": 0, "n": 0, "a": 0, "x": 0, "no_commit": 0, "rn_short_first": 0,
                                         "distractor_probes": 0})
        cell["episodes"] += 1
        cell[b] += 1
        cell["rn_short_first"] += short
        cell["distractor_probes"] += r["metrics"].get("distractor_probes") or 0
    for v in out.values():
        n = v["episodes"]
        for k in ("n", "a", "x", "no_commit", "rn_short_first"):
            v[f"{k}_share"] = v[k] / n if n else None
        v["distractor_probes_mean"] = v["distractor_probes"] / n if n else None
    return dict(sorted(out.items()))


# ------------------------------------------------------------------------------------------------ validity, headroom

def near_limit(r: dict) -> bool:
    m = r["metrics"]
    if m.get("near_context_limit") or m.get("truncated_turns"):
        return True
    return any((t.get("prompt_tokens") or 0) + (t.get("output_tokens") or 0) >= NUM_CTX - CONTEXT_MARGIN
               for t in r.get("turns") or [])


def context_validity(c: Cells, cohort: str, arms) -> dict:
    out: dict = {"arms": {}, "failures": []}
    for a in arms:
        recs = c.arm_records(cohort, a)
        share = sum(near_limit(r) for r in recs) / len(recs) if recs else 0.0
        mx = max((r["metrics"].get("max_context_tokens") or 0 for r in recs), default=0)
        out["arms"][a] = {"near_limit_share": share, "max_context_tokens": mx}
        if share > NEAR_LIMIT_MAX:
            out["failures"].append(f"context: {share:.3f} of {a} episodes near num_ctx > {NEAR_LIMIT_MAX}")
    return out


def rate(c: Cells, cohort: str, arm: str, feasible: bool) -> float | None:
    recs = [r for r in c.arm_records(cohort, arm) if bool(r["note_feasible"]) == feasible and r.get("error") is None]
    return sum(bool(r["solved"]) for r in recs) / len(recs) if recs else None


def headroom(c: Cells, cap: dict) -> dict:
    """Protocol section 6: the registered ceiling / floor of each measure, evaluated on cohort A."""
    ceil, floor = clustered.CEILING, clustered.FLOOR
    inf = {a: rate(c, "cohort_a", a, False) for a in ARMS_A}
    fea = {a: rate(c, "cohort_a", a, True) for a in ARMS_A}

    def both_floor(t, k):
        return inf[t] is not None and inf[k] is not None and inf[t] < floor and inf[k] < floor

    out = {
        "manipulation_check": {"control_rate_feasible": fea[CUE], "treatment_rate_feasible": fea[GATE],
                               "unmeasurable": fea[CUE] is not None and fea[CUE] > ceil,
                               "rule": "probe_first_cue > 0.90 in note-feasible units: no room to show the note's "
                                       "value when it is the answer; P3, P2 and P1 become measurement_problem even "
                                       "if the check's interval passes (protocol 6)"},
    }
    for pid, _h, t, k, _cl in PRIMARY:
        out[pid] = {"control_rate": inf[k], "treatment_rate": inf[t],
                    "ceiling": inf[k] is not None and inf[k] > ceil, "floor": both_floor(t, k),
                    "rule": f"{k} > 0.90 blocks support (harm and reject stay measurable); {t} and {k} both "
                            "< 0.10 blocks support"}
    out["harm_own_note"] = {"control_rate": inf[GENERIC], "treatment_rate": inf[OWN],
                            "floor": inf[GENERIC] is not None and inf[GENERIC] < floor,
                            "rule": "generic_check < 0.10 in note-infeasible units: a stale note cannot lower the "
                                    "solved rate measurably (harm unmeasurable)"}
    for m in CAPTURE:
        out[m] = {"denominator": cap[m]["denominator"], "unmeasurable": not cap[m]["estimable"],
                  "rule": f"fewer than {MIN_DENOMINATOR} eligible episodes (M1, M2: few Short-stock-before-commit "
                          "episodes, i.e. the arm rarely probes r_n first) -> not estimable; a rate of 0 or 1 is a "
                          "result, reported with its exact interval"}
    return out


# ------------------------------------------------------------------------------------------------ run analysis

def units_files(freeze: dict) -> dict[str, str]:
    files = freeze.get("units_files")
    if not files:
        raise SystemExit("freeze.json has no units_files (not a SCOMP-NEWSTRUCT-HARD run)")
    return files


def analyse_run(run_dir: Path, units_root: Path = ROOT, reference: Path | None = None, **kw) -> dict:
    run = la.load_run(Path(run_dir))
    if run["freeze"].get("experiment_id") not in (None, "SCOMP-NEWSTRUCT-HARD"):
        raise SystemExit(f"{run_dir} is not a SCOMP-NEWSTRUCT-HARD run")
    files = units_files(run["freeze"])
    expected = la.expected_units(files, units_root)
    part_h = HAIKU_PART in (run["freeze"].get("parts") or [])
    arms_a = ARMS_A  # part H runs all seven part-A arms since protocol revision 3 (D-049)
    if part_h:  # part H: the frozen family subset of cohort A x the seven part-A arms (protocol 5.2)
        fams = set(run["freeze"].get("families") or [])
        if not fams:
            raise SystemExit("part H run without its frozen family subset")
        expected["cohort_a"] = {u for u in expected["cohort_a"] if u.split(":")[2] in fams}
    api = run["freeze"].get("provider") in API_PROVIDERS
    c = Cells(run["records"])
    tag = run["model"]
    checks = la.run_checks(run, files, units_root)
    val_a = pna.validity(c, "cohort_a", arms_a, run_failures=checks)
    # the num_ctx rule is the local lane's bound (protocol 7); an API model has no num_ctx
    ctx_a = {"arms": {}, "failures": [], "not_applicable": "API lane"} if api else context_validity(c, "cohort_a",
                                                                                                   arms_a)
    val_a["context"] = ctx_a
    val_a["failures"] = val_a["failures"] + ctx_a["failures"]
    val_a["ok"] = not val_a["failures"]
    man = pna.manipulation(c, tag, **kw)
    why = la.complete_cohort(c, "cohort_a", arms_a, expected["cohort_a"])
    prim = {} if why else pna.model_primaries(c, tag, **kw)
    if why is None and not all(v is not None and "ci95" in v for v in prim.values()):
        why, prim = "cohort_a: a primary contrast could not be estimated", {}
    holm = clustered.holm({pid: r["p"] for pid, r in prim.items()})
    fam = per_family(run["records"])
    cap = capture(fam)
    head = headroom(c, cap)
    # protocol 6: the manipulation check at its ceiling is unmeasurable -> every primary is measurement_problem
    valid = val_a["ok"] and man["passed"] and not head["manipulation_check"]["unmeasurable"]
    outcomes = {}
    for pid, res in prim.items():
        res["p_holm"] = holm[pid]
        res["outcome"] = clustered.decide(res, holm[pid], valid=valid)
        res["reading"] = clustered.reading_symbol(res["ci95"])
        outcomes[pid] = res["outcome"]
    # cohort B (replication), only with its exact unit set x the four arms
    has_b = not part_h and any(coh == "cohort_b" for (_l, coh, _u, _a) in c.by)
    why_b = la.complete_cohort(c, "cohort_b", ARMS_4, expected["cohort_b"]) if has_b else "cohort_b: not run"
    val_b = man_b = None
    prim_b: dict = {}
    replication: dict = {}
    if has_b and why_b is None:
        val_b = pna.validity(c, "cohort_b", ARMS_4, run_failures=checks)
        ctx_b = {"failures": []} if api else context_validity(c, "cohort_b", ARMS_4)
        val_b["failures"] = val_b["failures"] + ctx_b["failures"]
        val_b["ok"] = not val_b["failures"]
        man_b = pna.manipulation(c, tag, cohort="cohort_b", **kw)
        cue_b = rate(c, "cohort_b", CUE, True)
        man_b["ceiling"] = cue_b is not None and cue_b > clustered.CEILING  # protocol 6, on cohort B
        prim_b = pna.model_primaries(c, tag, cohort="cohort_b", **kw)
        for pid, res in prim_b.items():
            ok_b = (val_b["ok"] and man_b["passed"] and not man_b["ceiling"] and res is not None
                    and "ci95" in res)
            replication[pid] = (clustered.replicates(outcomes[pid], res) if (ok_b and pid in outcomes)
                                else "not counted (cohort B invalid, failed manipulation check or missing)")
    out = {
        "experiment_id": "SCOMP-NEWSTRUCT-HARD", "model": tag, "role": run["role"], "dir": run["dir"],
        "level": run["freeze"].get("level"), "budget_s": run["freeze"].get("budget_s"),
        "parts": run["freeze"].get("parts"), "families_per_cell": (run["freeze"].get("haiku_sizing") or {}).get(
            "per_cell"),
        "grid_point": run["freeze"].get("grid_point"), "admitted": run["freeze"].get("admitted"),
        "calibration": {k: (run["freeze"].get("calibration") or {}).get(k)
                        for k in ("evaluated_labels", "rates", "p3_ceiling_risk", "cue_floor_risk", "outcome")},
        "validity_a": val_a, "manipulation": man, "complete_a": why is None, "dropped": why,
        "primaries": prim, "outcomes": outcomes, "holm_family_size": len(prim),
        "cohort_b": {"complete": why_b is None, "why": why_b, "validity": val_b, "manipulation": man_b,
                     "primaries": prim_b, "replicates": replication},
        "capture": cap, "branch_shares": branch_shares(run["records"]), "headroom": head,
        "solved_rates_cohort_a": {a: {"infeasible": rate(c, "cohort_a", a, False),
                                      "feasible": rate(c, "cohort_a", a, True)} for a in ARMS_A},
        "secondary": pna.secondary(c, tag, **kw), "mechanism": pna.mechanism(c),
        "prompt_tokens": pna.prompt_tokens(c),
    }
    out["questions"] = questions(out)
    if reference is not None:
        out["reference"] = reference_measures(Path(reference))
    return out


def _est(res: dict | None) -> list | None:
    if not res or "ci95" not in res:
        return None
    return [res["estimate"], res["ci95"][0], res["ci95"][1]]


def questions(r: dict) -> dict:
    """The three questions of protocol section 1, each with its registered measures (no new test)."""
    sec = r["secondary"]
    return {
        "Q1_needs_and_benefits": {
            "no_procedure_arms_below_ceiling": {a: r["solved_rates_cohort_a"][a] for a in ("none", GENERIC, CUE)},
            "manipulation_check_gate_minus_cue_feasible": _est(r["manipulation"]["contrast"]),
            "P3_gate_minus_cue_infeasible": _est(r["primaries"].get("P3")),
            "P1_gate_minus_foreign_infeasible": _est(r["primaries"].get("P1")),
        },
        "Q2_stale_note_harm": {
            "own_note_minus_generic_infeasible": _est(sec.get(f"{OWN}-{GENERIC}:infeasible")),
            "P3_harm_label": r["outcomes"].get("P3"),
            "M3_commit_to_stale_branch_own_note": r["capture"]["M3"]["rate"],
            "M3_base_commit_to_note_branch_without_note": r["capture"]["M3_base"]["rate"],
        },
        "Q3_probe_first_protects": {
            "P2_gate_minus_own_note_infeasible": _est(r["primaries"].get("P2")),
            "M1_post_probe_capture_gate": r["capture"]["M1"]["rate"],
            "M2_post_probe_commit_cue": r["capture"]["M2"]["rate"],
        },
    }


def reference_measures(run_dir: Path) -> dict:
    """The capture measures and solved rates of a NEWSTRUCT run (frozen units, exploratory classifier)."""
    from analysis.exploratory_failure_modes import classify, load_families
    fams = load_families()
    run = la.load_run(run_dir)
    rows = run["records"]

    def cls(r):
        x = classify(r, fams[r["family_id"]])
        return x["branch"], x["saw_short"]
    cap = capture(per_family(rows, cls))
    c = Cells(rows)
    return {"dir": str(run_dir), "model": run["model"], "budget_s": run["freeze"].get("budget_s"),
            "capture": cap,
            "solved_rates_cohort_a": {a: {"infeasible": rate(c, "cohort_a", a, False),
                                          "feasible": rate(c, "cohort_a", a, True)} for a in ARMS_A}}


# ------------------------------------------------------------------------------------------------ report

def _f(x) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def report(r: dict) -> str:
    lines = [f"# SCOMP-NEWSTRUCT-HARD: {r['model']} at {r['level']}/s{r['budget_s']} (exploratory, one model)", "",
             f"- validity A: {'ok' if r['validity_a']['ok'] else r['validity_a']['failures']}",
             f"- manipulation check (gate - cue, note-feasible): {la.fmt(r['manipulation']['contrast'])} -> "
             f"{'passed' if r['manipulation']['passed'] else 'FAILED'}"]
    if r["dropped"]:
        lines.append(f"- cohort A incomplete: {r['dropped']}")
    lines += ["", "| Contrast | Estimate [95% CI] | Holm p | Outcome | Headroom |", "|---|---|---|---|---|"]
    for pid, res in r["primaries"].items():
        h = r["headroom"][pid]
        flag = "ceiling" if h["ceiling"] else "floor" if h["floor"] else "ok"
        lines.append(f"| {pid} | {la.fmt(res)} | {res['p_holm']:.4f} | {res['outcome']} | {flag} |")
    lines += ["", "| Capture measure | Arm | n / N | Rate | Cluster CI | Exact CI |", "|---|---|---|---|---|---|"]
    for m, v in r["capture"].items():
        ci = v["ci95_cluster"]
        ex = v["ci95_exact"]
        lines.append(f"| {m} | {v['arm']} | {v['numerator']} / {v['denominator']} | {_f(v['rate'])} | "
                     f"{'n/a' if ci is None else f'[{ci[0]:.3f}, {ci[1]:.3f}]'} | "
                     f"{'n/a' if ex is None else f'[{ex[0]:.3f}, {ex[1]:.3f}]'} |"
                     + ("" if v["estimable"] else " not estimable"))
    lines += ["", "Solved rates, cohort A (infeasible / feasible): " + ", ".join(
        f"{a} {_f(v['infeasible'])} / {_f(v['feasible'])}" for a, v in r["solved_rates_cohort_a"].items())]
    lines += ["", "Questions (protocol section 1):", "", "```", json.dumps(r["questions"], indent=2), "```"]
    if r["cohort_b"]["complete"]:
        lines += ["", f"Cohort B replication: {r['cohort_b']['replicates']}"]
    else:
        lines += ["", f"Cohort B: {r['cohort_b']['why']}"]
    if r.get("reference"):
        ref = r["reference"]
        lines += ["", f"Reference (NEWSTRUCT run {ref['model']}, s = {ref['budget_s']}, descriptive): " + ", ".join(
            f"{m} {_f(v['rate'])} ({v['numerator']}/{v['denominator']})" for m, v in ref["capture"].items())]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", default="", help="a NEWSTRUCT run directory for the descriptive comparison")
    a = ap.parse_args(argv)
    status = Path(a.run) / "status.json"
    if status.exists() and json.loads(status.read_text(encoding="utf-8")).get("state") == "running":
        raise SystemExit(f"refused: {a.run} is still in progress (no interim look at memory arms)")
    res = analyse_run(Path(a.run), reference=Path(a.reference) if a.reference else None)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "newstruct-hard.json").write_bytes(
        json.dumps(res, indent=2, sort_keys=True, default=la.json_default).encode("utf-8") + b"\n")
    (out / "REPORT.md").write_bytes(report(res).encode("utf-8"))
    print(report(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
