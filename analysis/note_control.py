"""Frozen analysis of SCOMP-NOTE-CONTROL (protocol docs/protocols/SCOMP-NOTE-CONTROL.md, section 7).

    python analysis/note_control.py --runs <run-dir> [<run-dir> ...] --out <dir>

Each run directory is one model (`freeze.json` + `main.jsonl` of scomp.runners.note_control; parts A, B and
stability; one directory per model, two directories of one model are refused). The model's role is the one recorded
in its `freeze.json` (`freeze --role`; runs frozen without it: the config role): `primary` and `fallback_primary`
models enter the Holm family and the hypothesis verdict. Writes `<out>/note-control.json` and `<out>/REPORT.md`. Every clustered
estimate uses analysis/clustered.py (ANALYSIS-STANDARD, section 2) through the shared analysis/lab_analysis.py.

Fixed before any model call:
- primary contrast (7) per model: P1 = own_stale_note - foreign_solution (H10) on the 144 cohort-A state-1 units,
  72 family-pair clusters of 2; Holm over the primary models with a complete cohort A;
- manipulation check (7): own_gold - no_note on the same units, estimate >= +0.15 and CI lower bound > 0, else the
  model's primary is `measurement_problem`; in cohort B the same check gates the replication outcome;
- decisions: standard section 4.1 (clustered.decide); ceiling is judged on foreign_solution (the control);
- validity (standard section 8): format turns <= 5% and syntax turns <= 5% of turns per arm; format-failure episode
  share differs by <= 5 pp between own_stale_note and foreign_solution; infrastructure errors <= 2% of episodes;
  the verify_design output hash is recorded in freeze.json; the model digest did not change during the run;
- completeness (standard section 3): a model's cohort A is complete only with exactly the units-file unit set x all
  six arms; otherwise the model is dropped (no primary, no Holm slot, reported). Cohort B counts for replication
  only with exactly its unit set x the four arms, and only when the model's B outcome is not `measurement_problem`
  (B validity and the B manipulation check pass; second review round);
- clusters: the family pair for every contrast (protocol section 3: content is swapped inside a pair); the stability
  sample holds whole pairs, so it keeps pair clusters;
- secondary (descriptive, Holm within the set): own_branch_neutral - foreign_solution, own_branch_neutral -
  own_stale_note, foreign_solution - placebo, placebo - no_note, own_stale_note - no_note, and every contrast (the
  primary and the manipulation check included) by observability (visible / partial); unit-level exact McNemar for
  the primary (clustered.paired_contrast); stability flip rates; cohort B replication; the pooled A+B primary
  (descriptive, standard 4.3); with a single complete primary model a `reject` is labelled "rejected for that model
  only" (standard 4.2);
- reading (protocol 7, table): the primary outcome with the reading symbol of foreign_solution - placebo.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clustered  # noqa: E402
import lab_analysis as la  # noqa: E402
from lab_analysis import Cells, complete_cohort, contrast  # noqa: E402

EXPERIMENT_ID = "SCOMP-NOTE-CONTROL"
NO_NOTE, PLACEBO, FOREIGN = "no_note", "placebo", "foreign_solution"
STALE, NEUTRAL, GOLD = "own_stale_note", "own_branch_neutral", "own_gold"
ARMS_A = (NO_NOTE, PLACEBO, FOREIGN, STALE, NEUTRAL, GOLD)
ARMS_4 = (STALE, FOREIGN, GOLD, NO_NOTE)
PRIMARY = ("P1", "H10", STALE, FOREIGN)
MANIPULATION = (GOLD, NO_NOTE)
MANIPULATION_MIN = 0.15
SECONDARY_PAIRS = ((NEUTRAL, FOREIGN), (NEUTRAL, STALE), (FOREIGN, PLACEBO), (PLACEBO, NO_NOTE), (STALE, NO_NOTE))
OBSERVABILITY = ("visible", "partial")
CLUSTER = "pair"
ROOT = Path(__file__).resolve().parent.parent
UNITS_FILES = {"cohort_a": "configs/units/SCOMP-NOTE-CONTROL.A.units.jsonl",
               "cohort_b": "configs/units/SCOMP-NOTE-CONTROL.B.units.jsonl"}
READINGS = {
    "support": "the goal's stored content carries value beyond a generic worked example",
    "format": "the note acts as a format example; its goal content adds nothing in state 1",
    "none": "notes do not help in state 1 at all",
    "no_conclusion": "no conclusion about H10",
}
_TOL = 1e-9


def expected_units(root: Path = ROOT) -> dict[str, set[str]]:
    return la.expected_units(UNITS_FILES, root)


def run_checks(run: dict) -> list[str]:
    return la.run_checks(run, UNITS_FILES, ROOT)


def validity(c: Cells, cohort: str, arms: tuple[str, ...], layer: str = "main",
             run_failures: list[str] | None = None) -> dict:
    pid, _h, t, k = PRIMARY
    return la.validity(c, cohort, arms, [(pid, t, k)], layer, run_failures)


def manipulation(c: Cells, label: str, cohort: str = "cohort_a", **kw) -> dict:
    """own_gold - no_note >= +0.15 with CI lower bound > 0 (protocol 7); else measurement_problem."""
    units = c.units(cohort)
    res = contrast(c, cohort, *MANIPULATION, units, CLUSTER, f"{label}:{cohort}:manipulation", **kw)
    passed = (bool(res) and "ci95" in res and res["estimate"] >= MANIPULATION_MIN - _TOL and res["ci95"][0] > 0)
    return {"units": len(units), "contrast": res, "passed": passed}


def primary(c: Cells, label: str, cohort: str = "cohort_a", layer: str = "main", **kw) -> dict | None:
    _pid, _h, t, k = PRIMARY
    units = c.units(cohort, layer)
    return contrast(c, cohort, t, k, units, CLUSTER, f"{label}:{cohort}:{layer}:P1", layer, **kw)


def secondary(c: Cells, label: str, **kw) -> dict:
    out: dict = {}
    every = c.units("cohort_a")
    by_obs = {o: c.units("cohort_a", observability=o) for o in OBSERVABILITY}
    for t, k in SECONDARY_PAIRS:
        out[f"{t}-{k}"] = contrast(c, "cohort_a", t, k, every, CLUSTER, f"{label}:{t}-{k}", **kw)
    _pid, _h, pt, pk = PRIMARY
    for t, k in ((pt, pk), MANIPULATION, *SECONDARY_PAIRS):
        for o, units in by_obs.items():
            out[f"{t}-{k}:{o}"] = contrast(c, "cohort_a", t, k, units, CLUSTER, f"{label}:{t}-{k}:{o}", **kw)
    pv = {k: v["p"] for k, v in out.items() if isinstance(v, dict) and "p" in v}
    for k, padj in clustered.holm(pv).items():
        out[k]["p_holm_secondary"] = padj
    return out


def mechanism(c: Cells, cohort: str = "cohort_a") -> dict:
    """Per arm: failure modes (re-analysis definitions) and the committed branch (0 = the stored note's)."""
    out = {}
    arms = ARMS_A if cohort == "cohort_a" else ARMS_4
    for a in arms:
        recs = c.arm_records(cohort, a)
        if recs:
            modes = Counter(str(r["metrics"].get("failure_mode")) for r in recs)
            branches = Counter(str(r["metrics"].get("committed_branch")) for r in recs)
            out[a] = {"units": len(recs), "solved": sum(1 for r in recs if r["solved"]) / len(recs),
                      "failure_mode": dict(sorted(modes.items())), "committed_branch": dict(sorted(branches.items()))}
    return out


def stability(c: Cells, label: str, **kw) -> dict:
    flips = la.flip_rates(c)
    prim = primary(c, label, cohort="stability", layer="stability", **kw) if flips else None
    return {"flips": flips, "primary": prim}


def pooled_ab(c: Cells, label: str, **kw) -> dict | None:
    """Standard 4.3: pooled A + B estimate of the primary contrast (descriptive; never changes a verdict). Unit and
    pair ids carry their cohort, so clusters stay apart."""
    _pid, _h, t, k = PRIMARY
    tv, kv, clu = {}, {}, {}
    for coh in ("cohort_a", "cohort_b"):
        us = c.units(coh)
        tv.update(c.solved(coh, t, us))
        kv.update(c.solved(coh, k, us))
        clu.update(c.cluster(us, CLUSTER))
    if not tv or set(tv) != set(kv):
        return None
    return clustered.paired_contrast(tv, kv, clu, f"{label}:pooled:P1", **kw)


def reading(outcome: str | None, foreign_placebo: dict | None) -> str:
    """Protocol 7, reading table."""
    if outcome == "support":
        return READINGS["support"]
    if outcome in ("reject", "harm"):
        if not foreign_placebo or "ci95" not in foreign_placebo:
            return READINGS["no_conclusion"]
        return READINGS["format"] if clustered.reading_symbol(foreign_placebo["ci95"]) == "+" else READINGS["none"]
    return READINGS["no_conclusion"]


def prompt_tokens(c: Cells) -> dict:
    return la.prompt_tokens(c, ARMS_A)


def analyse_runs(run_dirs: list[Path], units_root: Path = ROOT, **kw) -> dict:
    expected = expected_units(units_root)
    pid, hyp, _t, _k = PRIMARY
    models = la.load_runs(run_dirs)
    for run in models:
        run["cells"] = Cells(run["records"])
    per_model: dict = {}
    pvals: dict = {}
    dropped: dict[str, str] = {}
    for m in models:
        c, tag = m["cells"], m["model"]
        checks = run_checks(m)
        val_a = validity(c, "cohort_a", ARMS_A, run_failures=checks)
        man = manipulation(c, tag, **kw)
        why = complete_cohort(c, "cohort_a", ARMS_A, expected["cohort_a"])
        # standard section 3: an incomplete cohort A drops the model (no primary, no Holm slot, reported)
        prim = None if why else primary(c, tag, **kw)
        if why is None and not (prim and "ci95" in prim):
            why = "cohort_a: the primary contrast could not be estimated"
            prim = None
        per_model[tag] = {"role": m["role"], "dir": m["dir"], "validity_a": val_a, "manipulation": man,
                          "primary": prim, "complete_a": why is None, "dropped": why, "outcome": None}
        if why:
            dropped[tag] = why
        elif la.is_primary(m["role"]):
            pvals[tag] = prim["p"]
    holm = clustered.holm(pvals)
    outcomes: dict[str, str] = {}
    for m in models:
        tag = m["model"]
        pm = per_model[tag]
        c = m["cells"]
        pm["secondary"] = secondary(c, tag, **kw)
        res = pm["primary"]
        if res is not None:
            valid = pm["validity_a"]["ok"] and pm["manipulation"]["passed"]
            padj = holm.get(tag)
            res["p_holm"] = padj
            o = clustered.decide(res, padj if padj is not None else res["p"], valid=valid)
            res["reading"] = clustered.reading_symbol(res["ci95"])
            pm["reading"] = reading(o, pm["secondary"].get(f"{FOREIGN}-{PLACEBO}"))
            if not la.is_primary(m["role"]):
                o = f"{o} (secondary model, descriptive)"
            res["outcome"] = o
            pm["outcome"] = o
            if la.is_primary(m["role"]):
                outcomes[tag] = o
        # cohort B replication: only an exact B unit set x the four arms counts; its own manipulation check gates it
        val_b = validity(c, "cohort_b", ARMS_4, run_failures=run_checks(m))
        man_b = manipulation(c, tag, cohort="cohort_b", **kw)
        why_b = complete_cohort(c, "cohort_b", ARMS_4, expected["cohort_b"])
        has_b = any(coh == "cohort_b" for (_l, coh, _u, _a) in c.by)
        b = None if why_b else primary(c, tag, cohort="cohort_b", **kw)
        pm.update(validity_b=val_b, manipulation_b=man_b, complete_b=why_b, cohort_b=b)
        pm["outcome_b"] = ("missing" if not has_b else "incomplete" if why_b else
                           clustered.decide(b, b["p"], valid=val_b["ok"] and man_b["passed"])
                           if (b and "ci95" in b) else "incomplete")
        pm["pooled_ab"] = pooled_ab(c, tag, **kw) if (pm["dropped"] is None and why_b is None) else None
        pm["prompt_tokens"] = prompt_tokens(c)
        pm["mechanism"] = {"cohort_a": mechanism(c), "cohort_b": mechanism(c, "cohort_b")}
        pm["stability"] = stability(c, tag, **kw)
    n_complete = len(pvals)
    va = clustered.hypothesis_verdict(outcomes) if outcomes else "inconclusive"
    primaries = [t for t in outcomes]
    ob = {t: per_model[t]["outcome_b"] for t in primaries}
    # replication counts a model's B contrast only when its B outcome is a decision (not measurement_problem)
    ob_rep, cb = la.replication_inputs(ob, {t: per_model[t]["cohort_b"] for t in primaries})
    final = clustered.final_verdict(va, outcomes, ob_rep, cb)
    label = None
    if n_complete == 1:  # standard 4.2: single complete primary model
        only = next(iter(outcomes.values()), None)
        label = ("rejected for that model only" if only in ("reject", "harm") else
                 f"single primary model ({va}; best possible: partially supported)")
    verdict = {"contrast": pid, "hypothesis": hyp, "outcomes_a": outcomes, "verdict_a": va, "outcomes_b": ob,
               "final": final, "label": label}
    return {"experiment_id": EXPERIMENT_ID, "models": per_model, "holm_family_size": len(pvals),
            "complete_primary_models": n_complete, "dropped_models": dropped, "verdict": verdict}


def report(result: dict) -> str:
    v = result["verdict"]
    lines = ["# SCOMP-NOTE-CONTROL — analysis (protocol section 7)", "",
             f"Holm family: {result['holm_family_size']} primary tests "
             f"({result['complete_primary_models']} primary models with a complete cohort A).", ""]
    if result["dropped_models"]:
        lines += ["Dropped (incomplete cohort A, standard section 3): " + "; ".join(
            f"{t}: {why}" for t, why in result["dropped_models"].items()), ""]
    lines += ["## Verdict", "",
              "| Contrast | Hypothesis | Outcomes (cohort A) | Verdict A | Cohort B | Final | Note |",
              "|---|---|---|---|---|---|---|",
              f"| {v['contrast']} own_stale_note - foreign_solution | {v['hypothesis']} | {v['outcomes_a']} | "
              f"{v['verdict_a']} | {v['outcomes_b']} | {v['final']} | {v['label'] or ''} |"]
    for tag, pm in result["models"].items():
        lines += ["", f"## {tag} ({pm['role']})", ""]
        if pm["dropped"]:
            lines.append(f"- dropped: {pm['dropped']}")
        lines += [f"- validity A: {'ok' if pm['validity_a']['ok'] else pm['validity_a']['failures']}",
                  f"- manipulation check (own_gold - no_note >= +0.15, CI lower > 0): "
                  f"{la.fmt(pm['manipulation']['contrast'])} -> "
                  f"{'passed' if pm['manipulation']['passed'] else 'FAILED'}",
                  f"- P1 own_stale_note - foreign_solution: {la.fmt(pm['primary'])} -> {pm['outcome']}"]
        if pm.get("reading"):
            lines.append(f"- reading: {pm['reading']}")
        lines.append(f"- cohort B P1: {la.fmt(pm['cohort_b'])} -> {pm['outcome_b']} (manipulation "
                     f"{'passed' if pm['manipulation_b']['passed'] else 'failed'})")
        if pm["complete_b"]:
            lines.append(f"- cohort B not used: {pm['complete_b']}")
        lines.append(f"- pooled A+B P1 (descriptive): {la.fmt(pm['pooled_ab'])}")
        for key, res in pm["secondary"].items():
            if ":" not in key:
                lines.append(f"- secondary {key}: {la.fmt(res)}")
        lines.append("- failure modes (cohort A): " + "; ".join(
            f"{a} {v['failure_mode']}" for a, v in pm["mechanism"]["cohort_a"].items()))
        lines.append("- prompt tokens per arm (cohort A, mean first turn / mean per episode): " + ", ".join(
            f"{a} {la.num(v['first_turn_mean'])} / {la.num(v['episode_mean'])}"
            for a, v in pm["prompt_tokens"].items()))
        flips = pm["stability"]["flips"]
        if flips:
            lines.append("- stability flip rates: " + ", ".join(
                f"{a} {v['flip_rate']:.2f}" for a, v in sorted(flips.items())))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    result = analyse_runs([Path(d) for d in a.runs])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "note-control.json").write_bytes(
        json.dumps(result, indent=2, sort_keys=True, default=la.json_default).encode("utf-8") + b"\n")
    (out / "REPORT.md").write_bytes(report(result).encode("utf-8"))
    print(json.dumps(result["verdict"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
