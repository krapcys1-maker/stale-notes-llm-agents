"""Frozen analysis of SCOMP-EXPERIENCE-TRANSFER (protocol docs/protocols/SCOMP-EXPERIENCE-TRANSFER.md, section 7).

    python analysis/experience_transfer.py --runs <run-dir> [<run-dir> ...] --out <dir>

Each run directory is one model (`freeze.json`, `main.jsonl` and `bank-A.json` / `bank-B.json` of
scomp.runners.experience_transfer; parts A, B and stability; two directories of one model are refused). The model's
role is the one recorded in its `freeze.json`: `primary` and `fallback_primary` models enter the Holm family and the
verdicts. Writes `<out>/experience-transfer.json` and `<out>/REPORT.md`. Every clustered estimate uses
analysis/clustered.py (ANALYSIS-STANDARD, section 2). Written and tested on synthetic outcomes before any model call.

Fixed before any model call:
- primary contrasts (7.1), intention to treat over the 288 cohort-A test units (every unit, covered by a note or
  not), family clusters of 3 units: P1 = own_memory_scomp - generic_check (H15), P2 = own_memory_scomp -
  own_memory_unfiltered (H16), P3 = own_memory_scomp - cue_only (H17); Holm over 3 contrasts x the primary models
  with a complete cohort A; decisions, verdicts and replication by the standard (sections 4-5);
- validity (standard section 8 and protocol 7.3), any failure -> `measurement_problem` for every primary of the
  model: format turns <= 5% and syntax turns <= 5% of turns per arm; format-failure episode share differs by <= 5 pp
  between the arms of a primary; infrastructure errors <= 2% of episodes; verify_design hash in freeze.json; model
  digest unchanged; the units files are the frozen ones; phase 1 complete (every family attempted up to its first
  success or three times, nothing after a success); the writer re-run on the stored phase-1 trajectories reproduces
  the bank and its hash; every covered family retrieves its own note and no uncovered family retrieves one; every
  phase-2 record carries the bank hash, and the bank was hashed before the first phase-2 episode of the cohort;
- abstention (protocol 5): share of covered cohort-A test units whose own-note classification was not the expected
  one; > 10% -> P2 and P3 `measurement_problem` for that model (P1 is unaffected);
- completeness (standard section 3): cohort A is complete only with exactly its 288 units x the five arms; otherwise
  the model is dropped (no primaries, no Holm slot, reported). Cohort B counts for replication only with exactly its
  288 units x the four primary arms and a B outcome that is a decision (B validity, B bank checks and B abstention
  as in A, so P2/P3 of B can be `measurement_problem` alone);
- the pooled A+B estimate of every primary (descriptive); with a single complete primary model the standard 4.2 label;
- coverage (share of trained families with a note, per attempt) is reported next to every result; it changes no
  verdict. The reading of section 7.4 is attached per model.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clustered  # noqa: E402
import lab_analysis as la  # noqa: E402
from lab_analysis import Cells, _jsonl, complete_cohort, contrast  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scomp.memory import writer  # noqa: E402  (pure; the bank re-run of protocol 7.3)

GENERIC = "generic_check"
UNFILTERED = "own_memory_unfiltered"
CUE = "cue_only"
SCOMP = "own_memory_scomp"
GOLD = "scomp_gold_reference"
ARMS_A = (GENERIC, UNFILTERED, CUE, SCOMP, GOLD)
ARMS_4 = (SCOMP, GENERIC, UNFILTERED, CUE)
PRIMARY = (("P1", "H15", SCOMP, GENERIC),
           ("P2", "H16", SCOMP, UNFILTERED),
           ("P3", "H17", SCOMP, CUE))
ABSTENTION_GATED = ("P2", "P3")
ABSTENTION_MAX = 0.10
ATTEMPTS = 3
UNITS_FILES = {"cohort_a": "configs/units/SCOMP-EXPERIENCE-TRANSFER.A.test.units.jsonl",
               "cohort_b": "configs/units/SCOMP-EXPERIENCE-TRANSFER.B.test.units.jsonl"}
TRAINING_FILES = {"training_a": "configs/units/SCOMP-EXPERIENCE-TRANSFER.A.training.units.jsonl",
                  "training_b": "configs/units/SCOMP-EXPERIENCE-TRANSFER.B.training.units.jsonl"}
COHORT_BANK = {"cohort_a": ("A", "training_a"), "cohort_b": ("B", "training_b")}
HARM_PAIRS = ((UNFILTERED, GENERIC), (SCOMP, CUE), (SCOMP, GENERIC))


def expected_units(root: Path = ROOT) -> dict[str, set[str]]:
    return la.expected_units(UNITS_FILES, root)


def training_units(root: Path = ROOT) -> dict[str, list[dict]]:
    return {k: _jsonl(root / p) for k, p in TRAINING_FILES.items()}


def run_checks(run: dict, root: Path = ROOT) -> list[str]:
    """Standard section 8 run-level checks (verify_design hash, digest, frozen units files)."""
    return la.run_checks(run, {**UNITS_FILES, **TRAINING_FILES}, root)


# ------------------------------------------------------------------------------------------------ memory checks

def _first_win(att: dict[int, dict]) -> dict | None:
    return next((att[a] for a in sorted(att) if att[a]["solved"] and att[a].get("error") is None), None)


def phase1_by_family(records: list[dict], cohort: str) -> dict[str, dict[int, dict]]:
    out: dict[str, dict[int, dict]] = {}
    for r in records:
        if r.get("phase") == 1 and r.get("cohort") == cohort:
            out.setdefault(r["family_id"], {})[int(r["attempt"])] = r
    return out


def rebuild_bank(records: list[dict], training: list[dict], model: str) -> tuple[list[dict], dict[str, dict]]:
    """Protocol 7.3: the writer re-run on the stored phase-1 trajectories (each family's first successful attempt).
    Returns (bank entries, per-family phase-1 summary)."""
    cohort = training[0]["cohort"]
    done = phase1_by_family(records, cohort)
    notes, fams = [], {}
    for u in sorted(training, key=lambda x: x["family_id"]):
        att = done.get(u["family_id"], {})
        win = _first_win(att)
        note = None
        if win is not None:
            note = writer.write_note(win["turns"], True, u["spec"]["target"], {
                "model": model, "cohort": cohort, "family_id": u["family_id"], "attempt": win["attempt"],
                "episode": win["key"]})
            if note is not None:
                notes.append(note)
        fams[u["family_id"]] = {"attempts": sorted(att), "solved_attempt": win["attempt"] if win else None,
                                "note_len": len(note["actions"]) if note else None, "optimal_len": u["l_opt"],
                                "k": u["k"], "d": u["d"]}
    return writer.bank_entries(notes), fams


def memory_checks(run: dict, cohort: str, training: list[dict]) -> tuple[list[str], dict]:
    """Protocol 7.3 for one cohort: phase 1 complete, bank reproduced, own-note retrieval, bank before phase 2.
    Returns (failures, coverage summary)."""
    bank_id, tcohort = COHORT_BANK[cohort]
    fails: list[str] = []
    recs = run["records"]
    done = phase1_by_family(recs, tcohort)
    for u in training:
        att = done.get(u["family_id"], {})
        wins = [a for a in sorted(att) if att[a]["solved"]]
        need = list(range(1, (wins[0] if wins else ATTEMPTS) + 1))
        if sorted(att) != need:
            fails.append(f"{tcohort}: phase 1 of {u['family_id']} has attempts {sorted(att)}, expected {need}")
            break
    p1 = [r for r in recs if r.get("phase") == 1 and r.get("cohort") == tcohort]
    if p1 and sum(1 for r in p1 if r.get("error")) / len(p1) > la.INFRA_MAX:
        fails.append(f"{tcohort}: infrastructure errors above {la.INFRA_MAX:.0%} of the phase-1 episodes")
    entries, fams = rebuild_bank(recs, training, run["model"])
    sha = writer.bank_sha256(entries)
    bank = run.get("banks", {}).get(bank_id)
    if bank is None:
        fails.append(f"bank-{bank_id}.json missing")
    else:
        if writer.bank_sha256(bank.get("entries") or []) != bank.get("bank_sha256"):
            fails.append(f"bank-{bank_id}.json: entries do not match its hash")
        if bank.get("bank_sha256") != sha:
            fails.append(f"bank-{bank_id}: the writer re-run gives {sha[:12]}, stored {str(bank.get('bank_sha256'))[:12]}")
    own = {e["family_id"]: e["note_id"] for e in entries}
    phase2 = [r for r in recs if r.get("phase") == 2 and r.get("cohort") == cohort]
    # the stability layer re-draws cohort-A units with bank A: same retrieval and hash checks
    groups = [(cohort, phase2)] + ([("stability", [r for r in recs if r.get("phase") == 2
                                                    and r.get("cohort") == "stability"])]
                                   if cohort == "cohort_a" else [])
    for name, grp in groups:
        bad_ret = [r["key"] for r in grp if bool(r.get("covered")) != (r["family_id"] in own)
                   or (r.get("covered") and r.get("note_id") != own.get(r["family_id"]))]
        if bad_ret:
            fails.append(f"{name}: {len(bad_ret)} phase-2 records do not retrieve exactly their own family's note")
        if any(r.get("bank_sha256") != sha for r in grp):
            fails.append(f"{name}: phase-2 records without the reproduced bank hash")
    uses = [r for _name, grp in groups for r in grp]
    if bank is not None and uses:
        try:
            hashed = datetime.fromisoformat(bank["hashed_utc"])
            first = min(datetime.fromisoformat(r["started_utc"]) for r in uses)
            if first < hashed:
                fails.append(f"{cohort}: a phase-2 episode started before bank-{bank_id} was hashed")
        except (KeyError, TypeError, ValueError):
            fails.append(f"bank-{bank_id}: no valid hashed_utc or started_utc")
    n = len(training)
    covered = [v for v in fams.values() if v["note_len"]]
    summary = {
        "families": n, "covered": len(covered),
        "coverage": len(covered) / n if n else None,
        "coverage_by_attempt": {str(a): sum(1 for v in fams.values() if v["solved_attempt"] and v["solved_attempt"]
                                            <= a) / n for a in range(1, ATTEMPTS + 1)} if n else {},
        "note_length_ratio_mean": (sum(v["note_len"] / v["optimal_len"] for v in covered) / len(covered)
                                   if covered else None),
        "optimal_share": (sum(1 for v in covered if v["note_len"] == v["optimal_len"]) / len(covered)
                          if covered else None),
        "bank_sha256": sha, "per_family": fams,
    }
    return fails, summary


def abstention(c: Cells, cohort: str, layer: str = "main") -> dict:
    """Share of covered units (of the cohort) whose own-note classification was an abstention (protocol 5)."""
    units: dict[str, dict] = {}
    for (lay, coh, u, a), r in c.by.items():
        if lay == layer and coh == cohort and a == GENERIC:
            units[u] = r
    covered = [r for r in units.values() if r.get("covered")]
    n_abs = sum(1 for r in covered if r.get("abstained"))
    rate = n_abs / len(covered) if covered else None
    return {"covered_units": len(covered), "abstained_units": n_abs, "rate": rate,
            "above_max": rate is not None and rate > ABSTENTION_MAX}


# ------------------------------------------------------------------------------------------------ contrasts

def validity(c: Cells, cohort: str, arms: tuple[str, ...], layer: str = "main",
             run_failures: list[str] | None = None) -> dict:
    return la.validity(c, cohort, arms, [(pid, t, k) for pid, _h, t, k in PRIMARY], layer, run_failures)


def model_primaries(c: Cells, label: str, cohort: str = "cohort_a", layer: str = "main", units=None, **kw) -> dict:
    units = c.units(cohort, layer) if units is None else units
    return {pid: contrast(c, cohort, t, k, units, "family", f"{label}:{cohort}:{layer}:{pid}", layer, **kw)
            for pid, _h, t, k in PRIMARY}


def covered_families(summary: dict) -> set[str]:
    return {f for f, v in summary["per_family"].items() if v["note_len"]}


def secondary(c: Cells, label: str, summary_a: dict, **kw) -> dict:
    """Protocol 7.2 (descriptive; Holm within this set)."""
    out: dict = {}
    every = c.units("cohort_a")
    cov = covered_families(summary_a)
    pp_units = [u for u in every if c.meta[u]["family_id"] in cov]
    for pid, _h, t, k in PRIMARY:
        out[f"{pid}:per_protocol"] = contrast(c, "cohort_a", t, k, pp_units, "family", f"{label}:{pid}:pp", **kw)
        for feas in (True, False):
            sub = c.units("cohort_a", feasible=feas)
            out[f"{pid}:note_{'feasible' if feas else 'infeasible'}"] = contrast(
                c, "cohort_a", t, k, sub, "family", f"{label}:{pid}:feas{feas}", **kw)
        for key in ("k", "d"):
            for val in sorted({c.meta[u][key] for u in every}):
                sub = [u for u in every if c.meta[u][key] == val]
                out[f"{pid}:{key}={val}"] = contrast(c, "cohort_a", t, k, sub, "family", f"{label}:{pid}:{key}{val}",
                                                     **kw)
    out["gold-own_memory_scomp"] = contrast(c, "cohort_a", GOLD, SCOMP, every, "family", f"{label}:gold-own", **kw)
    infeasible = c.units("cohort_a", feasible=False)
    for t, k in HARM_PAIRS:
        res = contrast(c, "cohort_a", t, k, infeasible, "family", f"{label}:harm:{t}-{k}", **kw)
        out[f"harm:{t}-{k}:note_infeasible"] = res
    pv = {k: v["p"] for k, v in out.items() if isinstance(v, dict) and "p" in v}
    for k, padj in clustered.holm(pv).items():
        out[k]["p_holm_secondary"] = padj
    out["harm_flags"] = {k: bool(v and "ci95" in v and v["ci95"][1] < 0) for k, v in out.items()
                         if k.startswith("harm:")}
    out["directive_harm_feasible"] = bool(out.get("P2:note_feasible") and "ci95" in out["P2:note_feasible"]
                                          and out["P2:note_feasible"]["ci95"][1] < 0)
    return out


def quality_relation(c: Cells, summary_a: dict) -> dict:
    """Coverage and note quality vs the per-family differences (descriptive means, no test)."""
    fam_diff: dict[str, dict[str, list[int]]] = {}
    for u in c.units("cohort_a"):
        f = c.meta[u]["family_id"]
        for pid, _h, t, k in PRIMARY:
            tv, kv = c.solved("cohort_a", t, [u]), c.solved("cohort_a", k, [u])
            if u in tv and u in kv:
                fam_diff.setdefault(f, {}).setdefault(pid, []).append(tv[u] - kv[u])
    groups = {"uncovered": [], "covered_optimal": [], "covered_longer": []}
    for f, v in summary_a["per_family"].items():
        g = ("uncovered" if not v["note_len"] else "covered_optimal" if v["note_len"] == v["optimal_len"]
             else "covered_longer")
        groups[g].append(f)
    out = {}
    for g, fams in groups.items():
        row = {"families": len(fams)}
        for pid, *_ in PRIMARY:
            vals = [sum(fam_diff[f][pid]) / len(fam_diff[f][pid]) for f in fams if f in fam_diff and pid in fam_diff[f]]
            row[pid] = sum(vals) / len(vals) if vals else None
        out[g] = row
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
    """Standard 4.3: pooled A + B estimate of every primary over both cohorts' 288 test units (descriptive)."""
    out = {}
    for pid, _h, t, k in PRIMARY:
        tv, kv, clu = {}, {}, {}
        for coh in ("cohort_a", "cohort_b"):
            us = c.units(coh)
            tv.update(c.solved(coh, t, us))
            kv.update(c.solved(coh, k, us))
            clu.update(c.cluster(us, "family"))
        if not tv or set(tv) != set(kv):
            out[pid] = None
            continue
        out[pid] = clustered.paired_contrast(tv, kv, clu, f"{label}:pooled:{pid}", **kw)
    return out


def sharing(records: list[dict]) -> dict:
    """Episodes recorded as copies of a prompt-identical arm of the same unit (runner module docstring)."""
    p2 = [r for r in records if r.get("phase") == 2]
    return {"phase2_records": len(p2), "shared": sum(1 for r in p2 if r.get("shared_from")),
            "phase1_records": sum(1 for r in records if r.get("phase") == 1)}


READING = {
    ("support", "support", "support"): "self-acquired memory with SCOMP beats no memory, raw memory and the directive "
                                       "alone",
    ("support", "not support", "support"): "the memory content helps; the directive adds nothing beyond showing it",
    ("support", "support", "not support"): "the gain comes from the directive, not from the remembered procedure",
}


def reading(outcomes: dict[str, str]) -> str:
    """Protocol 7.4 (support / not support per contrast)."""
    sym = tuple("support" if outcomes.get(pid) == "support" else "not support" for pid in ("P1", "P2", "P3"))
    if sym[0] != "support":
        return "no evidence that a self-acquired SCOMP memory helps on new instances"
    return READING.get(sym, "P1 support only: the package helps, neither component separately established "
                            "(no row of the reading table)")


# ------------------------------------------------------------------------------------------------ main analysis

def load(run_dirs) -> list[dict]:
    runs = la.load_runs(run_dirs)
    for r in runs:
        r["banks"] = {}
        for b in ("A", "B"):
            p = Path(r["dir"]) / f"bank-{b}.json"
            if p.exists():
                r["banks"][b] = json.loads(p.read_text(encoding="utf-8"))
        r["cells"] = Cells([x for x in r["records"] if x.get("phase") == 2])
    return runs


def decide_cohort(res: dict, pid: str, p: float, valid: bool, abst: dict) -> str:
    ok = valid and not (pid in ABSTENTION_GATED and abst["above_max"])
    return clustered.decide(res, p, valid=ok)


def analyse_runs(run_dirs: list[Path], units_root: Path = ROOT, **kw) -> dict:
    expected = expected_units(units_root)
    training = training_units(units_root)
    models = load(run_dirs)
    per_model: dict = {}
    pvals: dict = {}
    dropped: dict[str, str] = {}
    for m in models:
        c, tag = m["cells"], m["model"]
        checks = run_checks(m, units_root)
        mem_fail_a, cov_a = memory_checks(m, "cohort_a", training["training_a"])
        val_a = validity(c, "cohort_a", ARMS_A, run_failures=checks + mem_fail_a)
        abst_a = abstention(c, "cohort_a")
        why = complete_cohort(c, "cohort_a", ARMS_A, expected["cohort_a"])
        prim = {} if why else model_primaries(c, tag, **kw)
        if why is None and not all(v is not None and "ci95" in v for v in prim.values()):
            why = "cohort_a: a primary contrast could not be estimated"
            prim = {}
        per_model[tag] = {"role": m["role"], "dir": m["dir"], "validity_a": val_a, "coverage_a": cov_a,
                          "abstention_a": abst_a, "primaries": prim, "complete_a": why is None, "dropped": why,
                          "outcomes": {}, "sharing": sharing(m["records"])}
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
        for pid, *_ in PRIMARY:
            res = pm["primaries"].get(pid)
            if res is None:
                continue
            padj = holm.get((tag, pid))
            res["p_holm"] = padj
            o = decide_cohort(res, pid, padj if padj is not None else res["p"], pm["validity_a"]["ok"],
                              pm["abstention_a"])
            if not la.is_primary(m["role"]):
                o = f"{o} (secondary model, descriptive)"
            res["outcome"] = o
            res["reading"] = clustered.reading_symbol(res["ci95"])
            res["coverage"] = pm["coverage_a"]["coverage"]
            pm["outcomes"][pid] = o
            if la.is_primary(m["role"]):
                outcomes[pid][tag] = o
        pm["reading"] = reading({pid: pm["outcomes"].get(pid, "").split(" ")[0] for pid, *_ in PRIMARY}) \
            if pm["outcomes"] else None
        # cohort B replication: exact unit set x the four arms, own bank checks and abstention gate
        mc = m["cells"]
        has_b = any(coh == "cohort_b" for (_l, coh, _u, _a) in mc.by)
        mem_fail_b, cov_b = memory_checks(m, "cohort_b", training["training_b"]) if has_b else ([], None)
        val_b = validity(mc, "cohort_b", ARMS_4, run_failures=run_checks(m, units_root) + mem_fail_b)
        abst_b = abstention(mc, "cohort_b")
        why_b = complete_cohort(mc, "cohort_b", ARMS_4, expected["cohort_b"])
        b = {} if why_b else model_primaries(mc, tag, cohort="cohort_b", **kw)
        pm.update(validity_b=val_b, coverage_b=cov_b, abstention_b=abst_b, complete_b=why_b, cohort_b=b)
        pm["outcomes_b"] = {pid: ("missing" if not has_b else "incomplete" if why_b else
                                  decide_cohort(b[pid], pid, b[pid]["p"], val_b["ok"], abst_b)
                                  if b.get(pid) and "ci95" in b[pid] else "incomplete")
                            for pid, *_ in PRIMARY}
        pm["pooled_ab"] = (pooled_ab(mc, tag, **kw) if (pm["dropped"] is None and why_b is None) else
                           {pid: None for pid, *_ in PRIMARY})
        pm["prompt_tokens"] = la.prompt_tokens(mc, ARMS_A)
        if pm["dropped"] is None:
            pm["secondary"] = secondary(mc, tag, pm["coverage_a"], **kw)
            pm["quality_relation"] = quality_relation(mc, pm["coverage_a"])
        else:
            pm["secondary"], pm["quality_relation"] = {}, {}
        pm["mechanism"] = mechanism(mc)
        pm["stability"] = stability(mc, tag, **kw)
    n_complete = len({tag for (tag, _pid) in pvals})
    verdicts = {}
    for pid, hyp, *_ in PRIMARY:
        va = clustered.hypothesis_verdict(outcomes[pid]) if outcomes[pid] else "inconclusive"
        primaries = [m["model"] for m in models if la.is_primary(m["role"]) and m["model"] in outcomes[pid]]
        ob = {t: per_model[t]["outcomes_b"][pid] for t in primaries}
        ob_rep, cb = la.replication_inputs(ob, {t: per_model[t]["cohort_b"].get(pid) for t in primaries})
        final = clustered.final_verdict(va, outcomes[pid], ob_rep, cb)
        label = None
        if n_complete == 1:
            only = next(iter(outcomes[pid].values()), None)
            label = ("rejected for that model only" if only in ("reject", "harm") else
                     f"single primary model ({va}; best possible: partially supported)")
        verdicts[pid] = {"hypothesis": hyp, "outcomes_a": outcomes[pid], "verdict_a": va, "outcomes_b": ob,
                         "final": final, "label": label,
                         "coverage_a": {t: per_model[t]["coverage_a"]["coverage"] for t in primaries}}
    return {"experiment_id": "SCOMP-EXPERIENCE-TRANSFER", "models": per_model, "holm_family_size": len(pvals),
            "complete_primary_models": n_complete, "dropped_models": dropped, "verdicts": verdicts}


def report(result: dict) -> str:
    fmt = la.fmt
    lines = ["# SCOMP-EXPERIENCE-TRANSFER — analysis (protocol section 7)", "",
             f"Holm family: {result['holm_family_size']} primary tests "
             f"({result['complete_primary_models']} primary models with a complete cohort A).", ""]
    if result["dropped_models"]:
        lines += ["Dropped (incomplete cohort A, standard section 3): " + "; ".join(
            f"{t}: {why}" for t, why in result["dropped_models"].items()), ""]
    lines += ["## Verdicts", "",
              "| Contrast | Hypothesis | Outcomes (cohort A) | Coverage A | Verdict A | Cohort B | Final | Note |",
              "|---|---|---|---|---|---|---|---|"]
    for pid, v in result["verdicts"].items():
        lines.append(f"| {pid} | {v['hypothesis']} | {v['outcomes_a']} | {v['coverage_a']} | {v['verdict_a']} | "
                     f"{v['outcomes_b']} | {v['final']} | {v['label'] or ''} |")
    for tag, pm in result["models"].items():
        cov = pm["coverage_a"]
        lines += ["", f"## {tag} ({pm['role']})", "",
                  f"- coverage A: {cov['covered']}/{cov['families']} families "
                  f"(by attempt {cov['coverage_by_attempt']}); note length / optimal "
                  f"{cov['note_length_ratio_mean']}; optimal notes {cov['optimal_share']}",
                  f"- abstention A: {pm['abstention_a']['abstained_units']}/{pm['abstention_a']['covered_units']} "
                  f"covered units ({pm['abstention_a']['rate']})",
                  f"- validity A: {'ok' if pm['validity_a']['ok'] else pm['validity_a']['failures']}",
                  f"- episodes shared between prompt-identical arms: {pm['sharing']}"]
        if pm["dropped"]:
            lines.append(f"- dropped: {pm['dropped']}")
        for pid, res in pm["primaries"].items():
            lines.append(f"- {pid}: {fmt(res)} -> {pm['outcomes'].get(pid)}")
        if pm.get("reading"):
            lines.append(f"- reading (7.4): {pm['reading']}")
        for pid, res in pm["cohort_b"].items():
            lines.append(f"- cohort B {pid}: {fmt(res)} -> {pm['outcomes_b'][pid]}")
        if pm["complete_b"]:
            lines.append(f"- cohort B not used: {pm['complete_b']}")
        for pid, res in pm["pooled_ab"].items():
            lines.append(f"- pooled A+B {pid} (descriptive): {fmt(res)}")
        sec = pm["secondary"]
        for key in ("P1:per_protocol", "P2:per_protocol", "P3:per_protocol", "gold-own_memory_scomp"):
            if key in sec:
                lines.append(f"- {key}: {fmt(sec[key])}")
        if sec:
            lines.append(f"- harm flags (note-infeasible units): {sec['harm_flags']}; directive harm in "
                         f"note-feasible units: {sec['directive_harm_feasible']}")
        lines.append("- stability flip rates: " + ", ".join(
            f"{a} {v['flip_rate']}" for a, v in pm["stability"]["flips"].items()))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    result = analyse_runs([Path(d) for d in a.runs])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "experience-transfer.json").write_bytes(
        json.dumps(result, indent=2, sort_keys=True, default=la.json_default).encode("utf-8") + b"\n")
    (out / "REPORT.md").write_bytes(report(result).encode("utf-8"))
    print(json.dumps(result["verdicts"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
