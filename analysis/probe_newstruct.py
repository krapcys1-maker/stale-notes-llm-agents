"""Frozen analysis of SCOMP-PROBE-NEWSTRUCT (protocol docs/protocols/SCOMP-PROBE-NEWSTRUCT.md, section 7).

    python analysis/probe_newstruct.py --runs <run-dir> [<run-dir> ...] --out <dir>

Each run directory is one model (`freeze.json` + `main.jsonl` of scomp.runners.probe_newstruct; parts A, B and
stability; one directory per model, two directories of one model are refused). The model's role is the one recorded
in its `freeze.json` (`freeze --role`; runs frozen without it: the config role): `primary` and `fallback_primary`
models enter the Holm family and the hypothesis verdicts. Writes `<out>/probe-newstruct.json` and `<out>/REPORT.md`. Every clustered
estimate uses analysis/clustered.py (ANALYSIS-STANDARD, section 2).

Fixed before any model call:
- primary contrasts (7.1) on the 192 cohort-A note-infeasible units: P3 = gate - cue (H14, family clusters of 2),
  P2 = gate - own note (H13, family clusters), P1 = gate - foreign example (H12, family-pair clusters of 4);
- manipulation check (7.2): gate - cue in the 96 note-feasible units, CI lower bound > 0, else every primary of that
  model is `measurement_problem`; the same check in cohort B's note-feasible units gates the model's B outcomes;
- validity (standard section 8): format turns <= 5% and syntax turns <= 5% of turns per arm; format-failure episode
  share differs by <= 5 pp between the arms of a primary; infrastructure errors <= 2% of episodes; the
  verify_design output hash is recorded in freeze.json; the model digest did not change during the run (no
  `digest_changed` entry in errors.jsonl, result.json digest equal to the frozen one);
- syntax turn: a multi-item `get` or a `format_syntax_error`; format turn: `format_json_error` or truncation;
- completeness (standard section 3): a model's cohort A is complete only with exactly the units-file unit set x all
  seven arms (288 x 7; 192 infeasible + 96 feasible units per arm). Otherwise the model is dropped: no primaries,
  no Holm slot, the drop reported. Cohort B counts for replication only with exactly its unit set x the four arms,
  and only when the model's B outcome is not `measurement_problem` (B validity and the B manipulation check pass;
  second review round);
- clusters: contrasts with a foreign-example arm (P1, generic_check_foreign_example,
  probe_first_cue_foreign_example) cluster by family pair, all others by family (standard section 1); the stability
  sample uses family clusters (its families' partners are not re-drawn);
- the pooled A+B estimate of every primary contrast is reported, descriptive only (standard 4.3); with a single
  complete primary model, a `reject` is labelled "rejected for that model only" (standard 4.2).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clustered  # noqa: E402
import lab_analysis as la  # noqa: E402
from lab_analysis import (  # noqa: E402,F401  (shared layer, re-exported)
    FORMAT_GAP_MAX, FORMAT_MAX, INFRA_MAX, STABILITY_FLIP_MAX, SYNTAX_MAX, Cells, _jsonl, complete_cohort, contrast,
    exact_conditional_ci, file_sha256, load_run, turn_rate,
)

GATE, CUE = "probe_first_gate", "probe_first_cue"
OWN, FOREIGN = "generic_check_own_note", "generic_check_foreign_example"
GENERIC, NONE, CUE_FOREIGN = "generic_check", "none", "probe_first_cue_foreign_example"
ARMS_A = (NONE, GENERIC, FOREIGN, OWN, CUE, GATE, CUE_FOREIGN)
ARMS_4 = (GATE, CUE, OWN, FOREIGN)
PRIMARY = (("P3", "H14", GATE, CUE, "family"),
           ("P2", "H13", GATE, OWN, "family"),
           ("P1", "H12", GATE, FOREIGN, "pair"))
SECONDARY_PAIRS = ((OWN, GENERIC), (GATE, CUE_FOREIGN), (CUE, GENERIC), (OWN, FOREIGN), (GENERIC, NONE),
                   (FOREIGN, GENERIC))
FOREIGN_ARMS = (FOREIGN, CUE_FOREIGN)
ROOT = Path(__file__).resolve().parent.parent
UNITS_FILES = {"cohort_a": "configs/units/SCOMP-PROBE-NEWSTRUCT.A.units.jsonl",
               "cohort_b": "configs/units/SCOMP-PROBE-NEWSTRUCT.B.units.jsonl"}


def expected_units(root: Path = ROOT) -> dict[str, set[str]]:
    """Unit ids of the frozen cohort-A and cohort-B units files (the exact sets a complete cohort covers)."""
    return la.expected_units(UNITS_FILES, root)


def cluster_kind(*arms: str) -> str:
    """Standard section 1: a contrast that shows a foreign example clusters by family pair."""
    return la.cluster_kind(arms, FOREIGN_ARMS)


def run_checks(run: dict) -> list[str]:
    """Run-level validity (standard section 8): verify_design hash recorded; model digest unchanged."""
    return la.run_checks(run, UNITS_FILES, ROOT)


def validity(c: Cells, cohort: str, arms: tuple[str, ...], layer: str = "main",
             run_failures: list[str] | None = None) -> dict:
    return la.validity(c, cohort, arms, [(pid, t, k) for pid, _h, t, k, _cl in PRIMARY], layer, run_failures)



def manipulation(c: Cells, label: str, cohort: str = "cohort_a", **kw) -> dict:
    units = c.units(cohort, feasible=True)
    suffix = "" if cohort == "cohort_a" else f":{cohort}"
    res = contrast(c, cohort, GATE, CUE, units, "family", f"{label}:manipulation{suffix}", **kw)
    passed = bool(res) and "ci95" in res and res["ci95"][0] > 0
    return {"units": len(units), "contrast": res, "passed": passed}


def model_primaries(c: Cells, label: str, cohort: str = "cohort_a", layer: str = "main", **kw) -> dict:
    units = c.units(cohort, layer, feasible=False)
    out = {}
    for pid, _h, t, k, cl in PRIMARY:
        kind = cl if layer == "main" else "family"  # stability sample: partners may be missing -> family clusters
        out[pid] = contrast(c, cohort, t, k, units, kind, f"{label}:{cohort}:{layer}:{pid}", layer, **kw)
    return out


def secondary(c: Cells, label: str, **kw) -> dict:
    out: dict = {}
    infeasible = c.units("cohort_a", feasible=False)
    feasible = c.units("cohort_a", feasible=True)
    every = c.units("cohort_a")
    for pid, _h, t, k, cl in PRIMARY:
        out[f"{pid}:feasible"] = contrast(c, "cohort_a", t, k, feasible, cl, f"{label}:{pid}:feasible", **kw)
        # all three states of a family share the family cluster; the pair cluster holds six units per pair
        out[f"{pid}:all_units"] = contrast(c, "cohort_a", t, k, every, cl, f"{label}:{pid}:all", **kw)
        for key in ("k", "d"):
            for val in sorted({c.meta[u][key] for u in infeasible}):
                sub = [u for u in infeasible if c.meta[u][key] == val]
                out[f"{pid}:{key}={val}"] = contrast(c, "cohort_a", t, k, sub, cl, f"{label}:{pid}:{key}{val}", **kw)
    for t, k in SECONDARY_PAIRS:
        out[f"{t}-{k}:infeasible"] = contrast(c, "cohort_a", t, k, infeasible, cluster_kind(t, k),
                                              f"{label}:{t}-{k}", **kw)
    # factorial interaction in infeasible units: (gate - cue) - (own - generic)
    arms = {a: c.solved("cohort_a", a, infeasible) for a in (GATE, CUE, OWN, GENERIC)}
    if infeasible and all(len(v) == len(infeasible) for v in arms.values()):
        vals = {u: (arms[GATE][u] - arms[CUE][u]) - (arms[OWN][u] - arms[GENERIC][u]) for u in infeasible}
        try:
            out["interaction:infeasible"] = clustered.analyse(vals, c.cluster(infeasible, "family"),
                                                              f"{label}:interaction", **kw)
        except ValueError as err:  # unbalanced clusters (incomplete data of a dropped model)
            out["interaction:infeasible"] = {"error": str(err)}
    harm = out.get("P2:feasible")
    out["directive_harm_feasible"] = bool(harm and "ci95" in harm and harm["ci95"][1] < 0)
    pv = {k: v["p"] for k, v in out.items() if isinstance(v, dict) and "p" in v}
    for k, padj in clustered.holm(pv).items():
        out[k]["p_holm_secondary"] = padj
    return out


def mechanism(c: Cells) -> dict:
    infeasible = c.units("cohort_a", feasible=False)
    out = {}
    for a in ARMS_A:
        recs = c.arm_records("cohort_a", a, units=infeasible)
        if recs:
            out[a] = {"units": len(recs),
                      "rn_probe_before_commit": sum(1 for r in recs if r["metrics"].get("rn_probe_before_commit"))
                      / len(recs),
                      "dead_end": sum(1 for r in recs if r["metrics"].get("dead_end")) / len(recs),
                      "solved": sum(1 for r in recs if r["solved"]) / len(recs)}
    return out




def stability(c: Cells, label: str, **kw) -> dict:
    flips = la.flip_rates(c)
    prim = model_primaries(c, label, cohort="stability", layer="stability", **kw) if flips else {}
    return {"flips": flips, "primaries": prim}



def pooled_ab(c: Cells, label: str, **kw) -> dict:
    """Standard 4.3: pooled A + B estimate of every primary contrast over the note-infeasible units of both cohorts
    (descriptive; never changes a verdict). Unit, family and pair ids carry their cohort, so clusters stay apart."""
    units = {coh: c.units(coh, feasible=False) for coh in ("cohort_a", "cohort_b")}
    out = {}
    for pid, _h, t, k, cl in PRIMARY:
        tv, kv, clu = {}, {}, {}
        for coh, us in units.items():
            tv.update(c.solved(coh, t, us))
            kv.update(c.solved(coh, k, us))
            clu.update(c.cluster(us, cl))
        if not tv or set(tv) != set(kv):
            out[pid] = None
            continue
        out[pid] = clustered.paired_contrast(tv, kv, clu, f"{label}:pooled:{pid}", **kw)
    return out

def prompt_tokens(c: Cells) -> dict:
    """Prompt length in tokens per arm (protocol 4.3), cohort A: first-turn prompt and per-episode total, means."""
    return la.prompt_tokens(c, ARMS_A)



def analyse_runs(run_dirs: list[Path], units_root: Path = ROOT, **kw) -> dict:
    expected = expected_units(units_root)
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
        # standard section 3: an incomplete cohort A drops the model (no primaries, no Holm slot, reported)
        prim = {} if why else model_primaries(c, tag, **kw)
        if why is None and not all(v is not None and "ci95" in v for v in prim.values()):
            why = "cohort_a: a primary contrast could not be estimated"
            prim = {}
        per_model[tag] = {"role": m["role"], "dir": m["dir"], "validity_a": val_a, "manipulation": man,
                          "primaries": prim, "complete_a": why is None, "dropped": why, "outcomes": {}}
        if why:
            dropped[tag] = why
        elif la.is_primary(m["role"]):
            for pid in prim:
                pvals[(tag, pid)] = prim[pid]["p"]
    holm = clustered.holm(pvals)
    outcomes: dict[str, dict[str, str]] = {pid: {} for pid, *_ in PRIMARY}
    for m in models:
        tag = m["model"]
        pm = per_model[tag]
        valid = pm["validity_a"]["ok"] and pm["manipulation"]["passed"]
        for pid, *_ in PRIMARY:
            res = pm["primaries"].get(pid)
            if res is None:  # dropped model: no outcome
                continue
            padj = holm.get((tag, pid))
            res["p_holm"] = padj
            o = clustered.decide(res, padj if padj is not None else res["p"], valid=valid)
            if not la.is_primary(m["role"]):
                o = f"{o} (secondary model, descriptive)"
            res["outcome"] = o
            res["reading"] = clustered.reading_symbol(res["ci95"])
            pm["outcomes"][pid] = o
            if la.is_primary(m["role"]):
                outcomes[pid][tag] = o
        # cohort B replication: only an exact B unit set x the four arms counts
        val_b = validity(m["cells"], "cohort_b", ARMS_4, run_failures=run_checks(m))
        why_b = complete_cohort(m["cells"], "cohort_b", ARMS_4, expected["cohort_b"])
        has_b = any(coh == "cohort_b" for (_l, coh, _u, _a) in m["cells"].by)
        b = {} if why_b else model_primaries(m["cells"], tag, cohort="cohort_b", **kw)
        man_b = manipulation(m["cells"], tag, cohort="cohort_b", **kw) if has_b else None
        pm["validity_b"] = val_b
        pm["manipulation_b"] = man_b
        pm["complete_b"] = why_b
        pm["cohort_b"] = b
        valid_b = val_b["ok"] and bool(man_b and man_b["passed"])
        pm["outcomes_b"] = {pid: ("missing" if not has_b else "incomplete" if why_b else
                                  clustered.decide(b[pid], b[pid]["p"], valid=valid_b)
                                  if b.get(pid) and "ci95" in b[pid] else "incomplete")
                            for pid, *_ in PRIMARY}
        pm["pooled_ab"] = (pooled_ab(m["cells"], tag, **kw) if (pm["dropped"] is None and why_b is None) else
                           {pid: None for pid, *_ in PRIMARY})
        pm["prompt_tokens"] = prompt_tokens(m["cells"])
        pm["secondary"] = secondary(m["cells"], tag, **kw)
        pm["mechanism"] = mechanism(m["cells"])
        pm["stability"] = stability(m["cells"], tag, **kw)
    n_complete = len({tag for (tag, _pid) in pvals})
    verdicts = {}
    for pid, hyp, *_ in PRIMARY:
        va = clustered.hypothesis_verdict(outcomes[pid]) if outcomes[pid] else "inconclusive"
        primaries = [m["model"] for m in models if la.is_primary(m["role"]) and m["model"] in outcomes[pid]]
        ob = {t: per_model[t]["outcomes_b"][pid] for t in primaries}
        # replication counts a model's B contrast only when its B outcome is a decision (not measurement_problem)
        ob_rep, cb = la.replication_inputs(ob, {t: per_model[t]["cohort_b"].get(pid) for t in primaries})
        final = clustered.final_verdict(va, outcomes[pid], ob_rep, cb)
        label = None
        if n_complete == 1:  # standard 4.2: single complete primary model
            only = next(iter(outcomes[pid].values()), None)
            label = ("rejected for that model only" if only in ("reject", "harm") else
                     f"single primary model ({va}; best possible: partially supported)")
        verdicts[pid] = {"hypothesis": hyp, "outcomes_a": outcomes[pid], "verdict_a": va, "outcomes_b": ob,
                         "final": final, "label": label}
    return {"experiment_id": "SCOMP-PROBE-NEWSTRUCT", "models": per_model, "holm_family_size": len(pvals),
            "complete_primary_models": n_complete, "dropped_models": dropped, "verdicts": verdicts}


_fmt = la.fmt
_num = la.num
_json_default = la.json_default


def report(result: dict) -> str:
    lines = ["# SCOMP-PROBE-NEWSTRUCT — analysis (protocol section 7)", "",
             f"Holm family: {result['holm_family_size']} primary tests "
             f"({result['complete_primary_models']} primary models with a complete cohort A).", ""]
    if result["dropped_models"]:
        lines += ["Dropped (incomplete cohort A, standard section 3): " + "; ".join(
            f"{t}: {why}" for t, why in result["dropped_models"].items()), ""]
    lines += ["## Verdicts", "",
              "| Contrast | Hypothesis | Outcomes (cohort A) | Verdict A | Cohort B | Final | Note |",
              "|---|---|---|---|---|---|---|"]
    for pid, v in result["verdicts"].items():
        lines.append(f"| {pid} | {v['hypothesis']} | {v['outcomes_a']} | {v['verdict_a']} | {v['outcomes_b']} | "
                     f"{v['final']} | {v['label'] or ''} |")
    for tag, pm in result["models"].items():
        lines += ["", f"## {tag} ({pm['role']})", ""]
        if pm["dropped"]:
            lines.append(f"- dropped: {pm['dropped']}")
        lines += [f"- validity A: {'ok' if pm['validity_a']['ok'] else pm['validity_a']['failures']}",
                  f"- manipulation check (gate - cue, note-feasible): {_fmt(pm['manipulation']['contrast'])} -> "
                  f"{'passed' if pm['manipulation']['passed'] else 'FAILED'}"]
        for pid, res in pm["primaries"].items():
            lines.append(f"- {pid}: {_fmt(res)} -> {pm['outcomes'].get(pid)}")
        if pm["manipulation_b"] is not None:
            lines.append(f"- cohort B validity: {'ok' if pm['validity_b']['ok'] else pm['validity_b']['failures']}; "
                         f"manipulation check: {_fmt(pm['manipulation_b']['contrast'])} -> "
                         f"{'passed' if pm['manipulation_b']['passed'] else 'FAILED'}")
        for pid, res in pm["cohort_b"].items():
            lines.append(f"- cohort B {pid}: {_fmt(res)} -> {pm['outcomes_b'][pid]}")
        if pm["complete_b"]:
            lines.append(f"- cohort B not used: {pm['complete_b']}")
        for pid, res in pm["pooled_ab"].items():
            lines.append(f"- pooled A+B {pid} (descriptive): {_fmt(res)}")
        lines.append(f"- directive harm in note-feasible units: {pm['secondary']['directive_harm_feasible']}")
        lines.append("- mechanism (infeasible units, r_n probed before commit): " + ", ".join(
            f"{a} {v['rn_probe_before_commit']:.2f}" for a, v in pm["mechanism"].items()))
        lines.append("- prompt tokens per arm (cohort A, mean first turn / mean per episode): " + ", ".join(
            f"{a} {_num(v['first_turn_mean'])} / {_num(v['episode_mean'])}" for a, v in pm["prompt_tokens"].items()))
    return "\n".join(lines) + "\n"




def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    result = analyse_runs([Path(d) for d in a.runs])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe-newstruct.json").write_bytes(
        json.dumps(result, indent=2, sort_keys=True, default=_json_default).encode("utf-8") + b"\n")
    (out / "REPORT.md").write_bytes(report(result).encode("utf-8"))
    print(json.dumps(result["verdicts"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
