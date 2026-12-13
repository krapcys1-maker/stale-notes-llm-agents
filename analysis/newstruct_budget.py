"""Analysis of SCOMP-NEWSTRUCT-BUDGET (protocol docs/protocols/SCOMP-NEWSTRUCT-BUDGET.md, section 7).

    python analysis/newstruct_budget.py --runs <run-dir> [<run-dir> ...] --out <dir>
                                        [--newstruct <model>=<newstruct-run-dir> ...]
                                        [--haiku-cal <model>=<SCOMP-NEWSTRUCT-HARD part-H run dir>]

Reads each run's freeze.json, status.json, errors.jsonl and main.jsonl (records of
`scomp.runners.newstruct_budget`); refuses a run whose status is `running` (no interim look). Writes
`<out>/newstruct-budget.json` and `<out>/REPORT.md`.

Decision outcomes are recomputed from each record's turns with the runner's own definition
(`scomp.runners.newstruct_budget.decision_metrics`): `correct_commit` (the first valid craft of a step-1 product is the
feasible branch's; no commit = 0), `capture` (a commit to the note branch after the agent's own failed draw of r_n),
`outcome_class` (solved / dead_end / out_of_steps).

- Primary (7.1), part C, Holm over B1-B4 per primary model (freeze role `primary`) and within Claude Haiku (the run on
  the HARD H5 units, `units_set` hard_h5, part G at gen only; its `cal` level is the SCOMP-NEWSTRUCT-HARD part-H run,
  given with --haiku-cal, else B3 is missing and Holm runs over B1, B2, B4): B1 gate - none, correct commit, stale,
  gen; B2 gate - none, solved, stale, gen; B3 the budget interaction (gate - generic_check)_cal -
  (gate - generic_check)_gen, solved, stale; B4 reveal_own - none, solved, all, gen. Decision rule `decide`
  (margin 0.05, ceiling 0.95, floor 0.10; B3 has no
  ceiling or floor and calls a negative CI `reverse`); the label is stored under `decision`, the outcome measure under
  `outcome`. Per-model reading `model_reading`; hypotheses H18-H20 over the primary models `hypothesis_verdict`, H21
  from Claude Haiku alone.
- Secondary (7.2), S1-S11, Holm over the secondaries present in the analysed parts, the same rule, exploratory.
- Descriptive (7.3): per level x arm x unit set, `none` first; k split; primaries split by state.
- Validity (7.4) and the generous-budget binding flag; the bridge to the frozen NEWSTRUCT run at cal (NEWSTRUCT units).
Other models: unadjusted p, outside any Holm family, no verdict.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT))
import clustered  # noqa: E402
from scomp.runners import newstruct_budget as nb  # noqa: E402
from scomp.runners.syntax_control import MULTI_GET_RE  # noqa: E402

CAL, GEN = nb.CAL, nb.GEN
NONE, GENERIC, CUE, GATE = nb.NONE, nb.GENERIC, nb.CUE, nb.GATE
EXPLICIT, CUE_EXPLICIT, SYMMETRIC, OWN_NOTE = nb.EXPLICIT, nb.CUE_EXPLICIT, nb.SYMMETRIC, nb.OWN_NOTE
REVEAL_OWN, REVEAL_NONE = nb.REVEAL_OWN, nb.REVEAL_NONE
ARMS_ORDER = (NONE, GENERIC, CUE, GATE, REVEAL_OWN, REVEAL_NONE, EXPLICIT, CUE_EXPLICIT, SYMMETRIC, OWN_NOTE)
INFEASIBLE = ("infeasible_visible", "infeasible_unknown")
FORKS = {a: p for a, (p, _proc) in nb.FORKS.items()}

MARGIN = 0.05
CEILING = 0.95
FLOOR = 0.10
ALPHA = clustered.ALPHA
INFRA_MAX = 0.02
FORMAT_MAX = 0.05
SYNTAX_MAX = 0.05
OVERFLOW_MAX = 0.01
BINDING_MAX = 0.10
NEGATIVE = ("reject", "harm", "reverse")
REPLAY_KEYS = ("raw_answer", "action", "observation", "valid", "error_kind", "won", "target_reachable",
               "dead_end_blocked")

# (id, treatment, control, outcome, unit set, level); B3 is the interaction over both levels
PRIMARY = (("B1", GATE, NONE, "correct_commit", "stale", GEN),
           ("B2", GATE, NONE, "solved", "stale", GEN),
           ("B3", GATE, GENERIC, "solved", "stale", "interaction"),
           ("B4", REVEAL_OWN, NONE, "solved", "all", GEN))
SECONDARY = (("S1", EXPLICIT, CUE_EXPLICIT, "correct_commit", "stale", GEN),
             ("S2", EXPLICIT, CUE_EXPLICIT, "solved", "stale", GEN),
             ("S3", CUE_EXPLICIT, NONE, "correct_commit", "stale", GEN),
             ("S4", CUE, SYMMETRIC, "capture", "stale", GEN),
             ("S5", GATE, CUE, "solved", "stale", GEN),
             ("S6", GATE, GENERIC, "correct_commit", "stale", GEN),
             ("S7", REVEAL_OWN, GATE, "solved", "all", GEN),
             ("S8", REVEAL_NONE, NONE, "solved", "all", GEN),
             ("S9", GATE, NONE, "solved", "feasible", GEN),
             ("S10", OWN_NOTE, GENERIC, "correct_commit", "stale", GEN),
             ("S11", OWN_NOTE, GENERIC, "solved", "stale", GEN))
HYPOTHESES = {"H18": ("B1", "B2"), "H19": ("B3",), "H20": ("B4",)}
HYPOTHESES_HAIKU = {"H21": ("B1", "B2")}  # Claude Haiku alone (HARD H5 units), same rule as H18
STATE_SPLITS = (("B1", "infeasible_visible"), ("B1", "infeasible_unknown"), ("B2", "infeasible_visible"),
                ("B2", "infeasible_unknown"), ("B3", "infeasible_visible"), ("B3", "infeasible_unknown"),
                ("B4", "feasible"), ("B4", "stale"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ------------------------------------------------------------------------------------------------ outcomes

class Families:
    """The units a run's model ran (NEWSTRUCT cohort A, or the Haiku subset of the HARD H5 cohort A), rebuilt by the
    runner's own `run_units`, for recomputing decision outcomes from the turns."""

    def __init__(self, units_set: str = nb.NEWSTRUCT_SET, families: list[str] | None = None) -> None:
        self.units_set = units_set
        self.units = {u["unit"]: u for u in nb.run_units(nb.load_units(ROOT), units_set, families)}
        self.ctx = nb.Context({"run": list(self.units.values())})

    def expected(self, which: str) -> list[str]:
        return sorted(u for u, rec in self.units.items() if in_set(rec["state"], which))

    def outcomes(self, rec: dict) -> dict:
        unit = self.units[rec["unit"]]
        fam = self.ctx.family(unit)
        return nb.decision_metrics(rec["turns"], fam, unit["state"], rec["metrics"]["outcome"],
                                   (rec.get("decoding") or {}).get("num_ctx"))


def in_set(state: str, which: str) -> bool:
    if which == "all":
        return True
    if which == "feasible":
        return state == "feasible"
    if which == "stale":
        return state in INFEASIBLE
    return state == which


def value(rec: dict, outcome: str) -> int:
    if outcome == "solved":
        return int(bool(rec["solved"]))
    return int(bool(rec["dec"][outcome]))


def table(records: list[dict]) -> dict[tuple[str, str], dict[str, dict]]:
    """(level, arm) -> unit -> record, cohort A."""
    out: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    for r in records:
        if r.get("cohort") == "cohort_a":
            out[(r["layer"], r["arm"])][r["unit"]] = r
    return out


def contrast(tab: dict, fams: Families, cid: str, treat: str, ctrl: str, outcome: str, which: str, level: str,
             label: str, kw: dict) -> dict | None:
    if level == "interaction":
        return interaction(tab, fams, cid, treat, ctrl, outcome, which, label, kw)
    units = fams.expected(which)
    t_cell, c_cell = tab.get((level, treat), {}), tab.get((level, ctrl), {})
    if not units or any(u not in t_cell or u not in c_cell for u in units):
        return None  # incomplete: reported as missing
    t = {u: value(t_cell[u], outcome) for u in units}
    c = {u: value(c_cell[u], outcome) for u in units}
    clusters = {u: fams.units[u]["family_id"] for u in units}
    res = clustered.paired_contrast(t, c, clusters, f"{label}:{cid}", **kw)
    res.update({"id": cid, "treatment": treat, "control": ctrl, "outcome": outcome, "units_set": which,
                "level": level})
    return res


def interaction(tab: dict, fams: Families, cid: str, treat: str, ctrl: str, outcome: str, which: str, label: str,
                kw: dict) -> dict | None:
    """B3: per-unit (t_cal - c_cal) - (t_gen - c_gen); positive = the gain shrinks when the budget stops binding."""
    units = fams.expected(which)
    cells = {(lv, a): tab.get((lv, a), {}) for lv in (CAL, GEN) for a in (treat, ctrl)}
    if not units or any(u not in cell for cell in cells.values() for u in units):
        return None
    v = {k: {u: value(cell[u], outcome) for u in units} for k, cell in cells.items()}
    d = {u: (v[(CAL, treat)][u] - v[(CAL, ctrl)][u]) - (v[(GEN, treat)][u] - v[(GEN, ctrl)][u]) for u in units}
    clusters = {u: fams.units[u]["family_id"] for u in units}
    res = clustered.analyse(d, clusters, f"{label}:{cid}", **kw)
    n = len(units)
    rates = {f"{a}_{lv}": sum(v[(lv, a)].values()) / n for lv in (CAL, GEN) for a in (treat, ctrl)}
    res.update({"id": cid, "treatment": treat, "control": ctrl, "outcome": outcome, "units_set": which,
                "level": "interaction", "rates": rates,
                "delta_cal": rates[f"{treat}_{CAL}"] - rates[f"{ctrl}_{CAL}"],
                "delta_gen": rates[f"{treat}_{GEN}"] - rates[f"{ctrl}_{GEN}"]})
    return res


def decide(c: dict, p_adjusted: float, valid: bool = True) -> str:
    """Protocol 7.1, in order: measurement_problem, harm (interaction: reverse), reject, ceiling, floor, support,
    inconclusive; margin 0.05."""
    lo, hi = c["ci95"]
    inter = c.get("level") == "interaction"
    if not valid:
        return "measurement_problem"
    if hi < 0:
        return "reverse" if inter else "harm"
    if hi < MARGIN:
        return "reject"
    if not inter:
        if c["control_rate"] > CEILING:
            return "ceiling"
        if c["control_rate"] < FLOOR and c["treatment_rate"] < FLOOR:
            return "floor"
    if p_adjusted < ALPHA and c["estimate"] >= MARGIN - 1e-9 and lo > 0:
        return "support"
    return "inconclusive"


def model_reading(outcomes: dict[str, str | None], valid: bool, binding: bool) -> str:
    """Protocol 7.1: the per-model reading from B1-B3."""
    if not valid:
        return "measurement_problem"
    o1, o2, o3 = outcomes.get("B1"), outcomes.get("B2"), outcomes.get("B3")
    if o1 is None or o2 is None or o3 is None:
        return "incomplete"
    if o1 == "support" and o2 == "support":
        label = "decision_benefit"
    elif o2 == "support" and o1 in NEGATIVE:
        label = "execution_benefit"
    elif o3 == "support" and o1 in NEGATIVE and o2 in NEGATIVE:
        label = "step_economy"
    elif o1 in NEGATIVE and o2 in NEGATIVE:
        label = "no_benefit"
    else:
        label = "inconclusive"
    return f"{label} (generous budget binding)" if binding else label


def model_hypotheses(outcomes: dict[str, str | None], valid: bool, hypotheses: dict | None = None) -> dict[str, str]:
    """Per-model outcome of each hypothesis (protocol 7.1): H18 (H21 for Claude Haiku) support iff B1 and B2 support,
    reject iff either is reject or harm; H19 = B3 (reverse counts as reject); H20 = B4."""
    out = {}
    for hid, ids in (hypotheses or HYPOTHESES).items():
        os_ = [outcomes.get(i) for i in ids]
        if not valid:
            out[hid] = "measurement_problem"
        elif any(o is None for o in os_):
            out[hid] = "incomplete"
        elif all(o == "support" for o in os_):
            out[hid] = "support"
        elif any(o in NEGATIVE for o in os_):
            out[hid] = "reject"
        else:
            out[hid] = "inconclusive"
    return out


def hypothesis_verdict(per_model: dict[str, str]) -> str:
    """Over the primary models (standard 4.2 without cohort B): supported = support in every one of at least two
    models; partially_supported = support in exactly one and reject in none; rejected = reject in every one of at least
    two models; a single model: partially_supported / rejected for that model only; else inconclusive."""
    n = len(per_model)
    sup = sum(1 for o in per_model.values() if o == "support")
    rej = sum(1 for o in per_model.values() if o == "reject")
    if n == 0:
        return "no primary model"
    if n >= 2 and sup == n:
        return "supported"
    if n >= 2 and rej == n:
        return "rejected"
    if sup == 1 and rej == 0:
        return "partially_supported"
    if n == 1 and rej == 1:
        return "rejected for that model only"
    return "inconclusive"


# ------------------------------------------------------------------------------------------------ validity

def live_turns(rec: dict) -> list[dict]:
    if rec.get("copied_from") is not None or rec.get("derived_error"):
        return []
    return [t for t in rec["turns"] if not t.get("replayed")]


def fork_integrity(records: list[dict]) -> list[str]:
    """Problems: a forked record whose replayed prefix or copy differs from its parent's (same level and unit)."""
    parents = {(r["layer"], r["unit"], r["arm"]): r for r in records if r["arm"] in FORKS.values()}
    bad = []
    for r in records:
        if r["arm"] not in FORKS or r["error"] is not None or r.get("derived_error"):
            continue
        p = parents.get((r["layer"], r["unit"], FORKS[r["arm"]]))
        if p is None:
            bad.append(f"{r['key']}: parent missing")
            continue
        trig = p["metrics"].get("trigger_step")
        if r.get("copied_from") is not None:
            same = len(r["turns"]) == len(p["turns"]) and all(
                a.get(x) == b.get(x) for a, b in zip(r["turns"], p["turns"]) for x in REPLAY_KEYS)
            if not same or r["solved"] != p["solved"] or not all(t.get("replayed") for t in r["turns"]):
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


def validity(records: list[dict], errors_log: list[dict], freeze: dict, result: dict | None,
             design_sha256: str | None = None) -> dict:
    """Protocol 7.4. `design_sha256`: the hash of a fresh `verify_design()`, compared with freeze.json's."""
    calls = [r for r in records if r.get("copied_from") is None and not r.get("derived_error")]
    errors = sum(1 for r in calls if r["error"] is not None)
    derived = sum(1 for r in records if r.get("derived_error"))
    cells: dict[str, dict] = {}
    by_cell = defaultdict(list)
    for r in records:
        by_cell[f"{r['layer']}|{r['arm']}"].append(r)
    problems = []
    total_live = overflow = 0
    num_ctx = (freeze.get("decoding") or {}).get("num_ctx")
    for key, recs in sorted(by_cell.items()):
        turns = [t for r in recs for t in live_turns(r)]
        n = len(turns)
        fmt = sum(1 for t in turns if t.get("error_kind") == "format_json_error" or t.get("done_reason") == "length")
        syn = sum(1 for t in turns if MULTI_GET_RE.match(t.get("action") or "")
                  or t.get("error_kind") == "format_syntax_error")
        trunc = sum(1 for t in turns if t.get("done_reason") == "length")
        ovf = (sum(1 for t in turns if (t.get("prompt_tokens") or 0) + (t.get("output_tokens") or 0)
                   >= num_ctx - nb.OVERFLOW_MARGIN) if num_ctx else 0)
        total_live += n
        overflow += ovf
        cells[key] = {"live_turns": n, "format_share": fmt / n if n else 0.0, "syntax_share": syn / n if n else 0.0,
                      "truncated_turns": trunc, "context_overflow_turns": ovf}
        if n and fmt / n > FORMAT_MAX:
            problems.append(f"{key}: format turns {fmt}/{n} > {FORMAT_MAX:.0%}")
        if n and syn / n > SYNTAX_MAX:
            problems.append(f"{key}: syntax turns {syn}/{n} > {SYNTAX_MAX:.0%}")
    infra_share = errors / len(calls) if calls else None
    if calls and infra_share > INFRA_MAX:
        problems.append(f"infrastructure errors {errors}/{len(calls)} > {INFRA_MAX:.0%}")
    if total_live and overflow / total_live > OVERFLOW_MAX:
        problems.append(f"context overflow {overflow}/{total_live} live turns > {OVERFLOW_MAX:.0%}")
    if any(e.get("kind") == "digest_changed" for e in errors_log):
        problems.append("digest_changed entry in errors.jsonl")
    if result is not None and result.get("model_digest") != freeze.get("model_digest"):
        problems.append("result.json model digest differs from freeze.json")
    if not freeze.get("design_sha256"):
        problems.append("no verify_design hash in freeze.json")
    elif design_sha256 is not None and freeze["design_sha256"] != design_sha256:
        problems.append("freeze.json design hash differs from a fresh verify_design()")
    forks = fork_integrity(records)
    problems += forks[:20]
    return {"episodes": len(records), "model_calling_episodes": len(calls), "infra_errors": errors,
            "infra_share": infra_share, "derived_errors": derived, "live_turns": total_live,
            "context_overflow_turns": overflow, "cells": cells, "fork_problem_count": len(forks),
            "problems": problems, "valid": bool(records) and not problems}


def binding_flag(tab: dict, fams: Families) -> dict:
    """Protocol 7.4: share of stale episodes ending out of steps (goal reachable) per part-C arm at gen."""
    stale = fams.expected("stale")
    shares = {}
    for arm in nb.CORE_FULL + tuple(nb.FORKS):
        cell = tab.get((GEN, arm), {})
        recs = [cell[u] for u in stale if u in cell]
        if recs:
            shares[arm] = sum(r["dec"]["outcome_class"] == "out_of_steps" for r in recs) / len(recs)
    return {"out_of_steps_share_stale_gen": shares, "max": max(shares.values()) if shares else None,
            "binding": any(v > BINDING_MAX for v in shares.values())}


# ------------------------------------------------------------------------------------------------ descriptives

def describe(recs: list[dict]) -> dict:
    n = len(recs)
    failed = [r for r in recs if r["dec"]["rn_short_before_commit"]]
    solved = [r for r in recs if r["solved"]]
    live = [t for r in recs for t in live_turns(r)]
    return {
        "live_turns": len(live),
        "format_turns": sum(1 for t in live if t.get("error_kind") == "format_json_error"),
        "syntax_turns": sum(1 for t in live if MULTI_GET_RE.match(t.get("action") or "")
                            or t.get("error_kind") == "format_syntax_error"),
        "truncated_turns": sum(1 for t in live if t.get("done_reason") == "length"),
        "context_overflow_turns": sum(r["dec"]["context_overflow_turns"] for r in recs),
        "episodes": n,
        "solved": sum(int(r["solved"]) for r in recs) / n,
        "correct_commit": sum(int(r["dec"]["correct_commit"]) for r in recs) / n,
        "capture": sum(int(r["dec"]["capture"]) for r in recs) / n,
        "capture_after_failed_probe": {"episodes": len(failed),
                                       "rate": (sum(int(r["dec"]["capture"]) for r in failed) / len(failed))
                                       if failed else None},
        "commit_branch": dict(sorted(Counter(str(r["metrics"].get("commit_branch")) for r in recs).items())),
        "outcome_class": dict(sorted(Counter(r["dec"]["outcome_class"] for r in recs).items())),
        "steps_used_mean": sum(r["metrics"]["steps_used"] for r in recs) / n,
        "steps_to_success_mean": (sum(r["metrics"]["steps_used"] for r in solved) / len(solved)) if solved else None,
        "probes_mean": sum(r["metrics"]["probes"] for r in recs) / n,
        "budget_mean": sum(r["budget"] for r in recs) / n,
    }


def descriptives(tab: dict, fams: Families) -> dict:
    out: dict = {"cells": {}, "k_split_correct_commit_stale_gen": {}}
    for level in (CAL, GEN):
        for arm in ARMS_ORDER:
            cell = tab.get((level, arm), {})
            if not cell:
                continue
            block = {}
            for which in ("stale", "feasible", "all", *INFEASIBLE):
                recs = [cell[u] for u in fams.expected(which) if u in cell]
                if recs:
                    block[which] = describe(recs)
            out["cells"][f"{level}|{arm}"] = block
    for arm in ARMS_ORDER:
        cell = tab.get((GEN, arm), {})
        if not cell:
            continue
        row = {}
        for k in sorted({u["k"] for u in fams.units.values()}):
            recs = [cell[u] for u in fams.expected("stale") if u in cell and fams.units[u]["k"] == k]
            if recs:
                row[f"k{k}"] = {"episodes": len(recs),
                                "correct_commit": sum(int(r["dec"]["correct_commit"]) for r in recs) / len(recs),
                                "solved": sum(int(r["solved"]) for r in recs) / len(recs)}
        out["k_split_correct_commit_stale_gen"][arm] = row
    return out


def bridge(tab: dict, fams: Families, frozen: list[dict]) -> dict:
    """Protocol 7.4: at cal, stale units have the frozen NEWSTRUCT inputs; per core arm the rates of both runs and the
    shares of units with the same outcome and the same action sequence (descriptive)."""
    ref = {(r["unit"], r["arm"]): r for r in frozen
           if r.get("layer", "main") == "main" and r.get("cohort") == "cohort_a" and r.get("error") is None}
    out = {}
    for arm in nb.CORE_FULL:
        pairs = [(tab[(CAL, arm)][u], ref[(u, arm)]) for u in fams.expected("stale")
                 if u in tab.get((CAL, arm), {}) and (u, arm) in ref and tab[(CAL, arm)][u]["error"] is None]
        pairs = [(a, b) for a, b in pairs if a["budget"] == b["budget"]]
        if not pairs:
            continue
        for _a, b in pairs:
            b.setdefault("dec", fams.outcomes(b))
        n = len(pairs)
        out[arm] = {"units": n,
                    "solved": {"this": sum(int(a["solved"]) for a, _ in pairs) / n,
                               "frozen": sum(int(b["solved"]) for _, b in pairs) / n},
                    "correct_commit": {"this": sum(int(a["dec"]["correct_commit"]) for a, _ in pairs) / n,
                                       "frozen": sum(int(b["dec"]["correct_commit"]) for _, b in pairs) / n},
                    "same_outcome": sum(a["solved"] == b["solved"] for a, b in pairs) / n,
                    "same_actions": sum([t.get("action") for t in a["turns"]] == [t.get("action") for t in b["turns"]]
                                        for a, b in pairs) / n}
    return out


# ------------------------------------------------------------------------------------------------ main analysis

def holm_family(freeze: dict) -> str | None:
    """`primary` (H18-H20), `haiku` (Claude Haiku on the HARD H5 units: its own Holm family, H21) or None."""
    if freeze.get("units_set") == nb.HARD_SET:
        return "haiku"
    return "primary" if freeze.get("role") == "primary" else None


def hard_cal_records(hard_records: list[dict], fams: Families) -> list[dict]:
    """Claude Haiku's calibrated level (protocol 7.1): the SCOMP-NEWSTRUCT-HARD part-H run on the same units and arms
    at H5/s1, relabelled as level `cal` for this run's units. Its budget is HARD's frozen L*_safe + 1, which equals
    `cal` in the infeasible_unknown units and is 2 (infeasible_visible) or 3 (feasible) steps shorter elsewhere. An
    errored record is kept and counts as unsolved, as in this run."""
    out = []
    for r in hard_records:
        if r.get("unit") in fams.units and r.get("arm") in nb.HAIKU_FULL:
            out.append(dict(r, layer=CAL, cohort="cohort_a", source="SCOMP-NEWSTRUCT-HARD part H"))
    return out


def analyse_model(freeze: dict, records: list[dict], errors_log: list[dict], result: dict | None, fams: Families,
                  kw: dict, frozen: list[dict] | None = None, design_sha256: str | None = None,
                  cal_records: list[dict] | None = None) -> dict:
    model = freeze["model"]
    family = holm_family(freeze)
    primary = family is not None
    for r in records:
        r["dec"] = fams.outcomes(r)
    val = validity(records, errors_log, freeze, result, design_sha256)
    for r in cal_records or []:
        r["dec"] = fams.outcomes(r)
    tab = table(records + list(cal_records or []))
    label = f"{model}:newstruct-budget"
    prim = {cid: contrast(tab, fams, cid, t, c, o, w, lv, label, kw) for cid, t, c, o, w, lv in PRIMARY}
    sec = {cid: contrast(tab, fams, cid, t, c, o, w, lv, label, kw) for cid, t, c, o, w, lv in SECONDARY}
    splits = {}
    for cid, which in STATE_SPLITS:
        _i, t, c, o, _w, lv = next(p for p in PRIMARY if p[0] == cid)
        splits[f"{cid}-{which}"] = contrast(tab, fams, f"{cid}-{which}", t, c, o, which, lv, label, kw)
    ph = clustered.holm({k: v["p"] for k, v in prim.items() if v is not None}) if primary else {}
    for k, v in prim.items():
        if v is not None:
            v["p_holm"] = ph.get(k)
            v["decision"] = decide(v, ph.get(k) if primary else v["p"], val["valid"])
            v["reading"] = clustered.reading_symbol(v["ci95"])
    sh = clustered.holm({k: v["p"] for k, v in sec.items() if v is not None})
    for k, v in sec.items():
        if v is not None:
            v["p_holm_secondary"] = sh.get(k)
            v["outcome_exploratory"] = decide(v, sh.get(k), val["valid"])
            v["reading"] = clustered.reading_symbol(v["ci95"])
    bind = binding_flag(tab, fams)
    outcomes = {k: (v["decision"] if v is not None else None) for k, v in prim.items()}
    reading = model_reading(outcomes, val["valid"], bind["binding"])
    suffix = {"primary": "", "haiku": " (Claude Haiku, HARD H5 units, own Holm family)",
              None: " (unadjusted, no verdict)"}[family]
    res = {"model": model, "role": freeze.get("role"), "holm_family": family, "units_set": fams.units_set,
           "units": len(fams.units), "budget_s": freeze.get("budget_s"),
           "s_gen": freeze.get("s_gen"), "decoding": freeze.get("decoding"), "lane": freeze.get("lane"),
           "parts": freeze.get("parts"), "validity": val, "binding": bind, "primary": prim, "secondary": sec,
           "splits": splits, "descriptives": descriptives(tab, fams),
           "reading": reading + suffix,
           "hypotheses": model_hypotheses(outcomes, val["valid"], HYPOTHESES_HAIKU if family == "haiku" else None)}
    if frozen is not None and fams.units_set == nb.NEWSTRUCT_SET:
        res["bridge_newstruct"] = bridge(tab, fams, frozen)
    if cal_records is not None:
        res["calibrated_level_from"] = {"run": "SCOMP-NEWSTRUCT-HARD part H", "records": len(cal_records)}
    return res


def fmt_ci(v: dict) -> str:
    return f"[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"


def report(result: dict) -> str:
    lines = ["# SCOMP-NEWSTRUCT-BUDGET analysis", "",
             "Generated by analysis/newstruct_budget.py (protocol section 7). Paired differences per unit, "
             "family-clustered; CI = union of family bootstrap and t interval; margin 0.05.", "",
             "## Hypotheses (H18-H20: primary models; H21: Claude Haiku)", ""]
    for hid, v in result["hypotheses"].items():
        lines.append(f"- {hid}: **{v['verdict']}** (per model: {v['per_model']})")
    for m in result["models"]:
        val = m["validity"]
        lines += ["", f"## {m['model']} ({m['role']}, units {m['units_set']} ({m['units']}), s_cal = {m['budget_s']}, "
                      f"s_gen = {m['s_gen']}, decoding {m['decoding']})", "",
                  f"- validity: {'ok' if val['valid'] else 'FAILED: ' + '; '.join(val['problems'][:5])}; "
                  f"infrastructure errors {val['infra_errors']} of {val['model_calling_episodes']}; fork problems "
                  f"{val['fork_problem_count']}; context-overflow turns {val['context_overflow_turns']}",
                  f"- generous-budget binding flag: {m['binding']['binding']} (max out-of-steps share in stale units "
                  f"at gen {m['binding']['max']})",
                  f"- reading: **{m['reading']}**", "",
                  "| Id | Contrast | Outcome | Units | Level | Estimate | CI95 | Outcome label |",
                  "|---|---|---|---|---|---|---|---|"]
        for group, key in (("primary", "decision"), ("secondary", "outcome_exploratory"), ("splits", "")):
            for cid, v in m[group].items():
                if v is None:
                    lines.append(f"| {cid} | missing | | | | | | |")
                    continue
                lines.append(f"| {cid} | {v['treatment']} − {v['control']} | {v['outcome']} | {v['units_set']} "
                             f"({v['units']}) | {v['level']} | {v['estimate']:+.3f} | {fmt_ci(v)} | "
                             f"{v.get(key, '')} |")
        for level in (GEN, CAL):
            lines += ["", f"Stale units, level {level}; `none` first:", "",
                      "| Arm | Solved | Correct commit | Solved / out of steps / dead end | Capture after failed probe "
                      "| Steps to success |", "|---|---|---|---|---|---|"]
            for arm in ARMS_ORDER:
                d = m["descriptives"]["cells"].get(f"{level}|{arm}", {}).get("stale")
                if not d:
                    continue
                oc = d["outcome_class"]
                cap = d["capture_after_failed_probe"]
                sts = d["steps_to_success_mean"]
                cap_s = "—" if cap["rate"] is None else f"{cap['rate']:.3f}"
                sts_s = "—" if sts is None else f"{sts:.1f}"
                lines.append(f"| {arm} | {d['solved']:.3f} | {d['correct_commit']:.3f} | {oc.get('solved', 0)} / "
                             f"{oc.get('out_of_steps', 0)} / {oc.get('dead_end', 0)} | {cap_s} "
                             f"(n = {cap['episodes']}) | {sts_s} |")
        if "bridge_newstruct" in m:
            lines += ["", f"- bridge to the frozen NEWSTRUCT run (cal, stale units): {m['bridge_newstruct']}"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None, kw: dict | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--newstruct", action="append", default=[], help="<model>=<frozen NEWSTRUCT run dir> (bridge)")
    ap.add_argument("--haiku-cal", action="append", default=[],
                    help="<model>=<SCOMP-NEWSTRUCT-HARD part-H run dir>: Claude Haiku's calibrated level (B3)")
    args = ap.parse_args(argv)
    kw = kw or {}
    ns = dict(x.split("=", 1) for x in args.newstruct)
    hc = dict(x.split("=", 1) for x in args.haiku_cal)
    fams_by_set: dict[tuple, Families] = {}
    design = None
    models = []
    for run in args.runs:
        rd = Path(run)
        freeze = json.loads((rd / "freeze.json").read_text(encoding="utf-8"))
        if freeze.get("experiment_id") != nb.EXPERIMENT_ID:
            raise SystemExit(f"{rd} is not a {nb.EXPERIMENT_ID} run")
        status_path = rd / "status.json"
        if status_path.exists() and json.loads(status_path.read_text(encoding="utf-8")).get("state") == "running":
            raise SystemExit(f"refused: {rd} is still running (no interim look, protocol section 7)")
        result_path = rd / "result.json"
        result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else None
        frozen = read_jsonl(Path(ns[freeze["model"]]) / "main.jsonl") if freeze["model"] in ns else None
        uset = freeze.get("units_set", nb.NEWSTRUCT_SET)
        subset = sorted(freeze["families"]) if uset == nb.HARD_SET else None
        fams = fams_by_set.setdefault((uset, tuple(subset or ())), Families(uset, subset))
        if freeze.get("families") is not None and sorted(freeze["families"]) != sorted(
                {u["family_id"] for u in fams.units.values()}):
            raise SystemExit(f"{rd}: frozen family list differs from the runner's units of {uset}")
        cal = None
        if freeze["model"] in hc:
            if uset != nb.HARD_SET:
                raise SystemExit("--haiku-cal applies to a run on the HARD units only")
            hdir = Path(hc[freeze["model"]])
            hfz = json.loads((hdir / "freeze.json").read_text(encoding="utf-8"))
            st_file = hdir / "status.json"
            hst = json.loads(st_file.read_text(encoding="utf-8")) if st_file.exists() else {}
            want = (nb.nh.EXPERIMENT_ID, freeze["model"], "run", nb.HARD_LEVEL, nb.HARD_S)
            got = tuple(hfz.get(k) for k in ("experiment_id", "model", "kind", "level", "budget_s"))
            if got != want or nb.nh.HAIKU_PART not in (hfz.get("parts") or []) or hst.get("state") != "done":
                raise SystemExit(f"--haiku-cal {hdir} is not a finished {nb.nh.EXPERIMENT_ID} part-H run of "
                                 f"{freeze['model']} at {nb.HARD_LEVEL}/s{nb.HARD_S}")
            cal = hard_cal_records(read_jsonl(Path(hc[freeze["model"]]) / "main.jsonl"), fams)
        if design is None:
            design = nb.common.sha256_bytes(nb.common.canonical_json(nb.verify_design(ROOT)))
        models.append(analyse_model(freeze, read_jsonl(rd / "main.jsonl"), read_jsonl(rd / "errors.jsonl"), result,
                                    fams, kw, frozen, design, cal))
    hyps = {}
    for hid in HYPOTHESES:
        per = {m["model"]: m["hypotheses"][hid] for m in models if m["holm_family"] == "primary"}
        hyps[hid] = {"per_model": per, "verdict": hypothesis_verdict(per)}
    for hid in HYPOTHESES_HAIKU:
        per = {m["model"]: m["hypotheses"][hid] for m in models if m["holm_family"] == "haiku"}
        hyps[hid] = {"per_model": per, "verdict": hypothesis_verdict(per)}
    result = {"experiment_id": nb.EXPERIMENT_ID, "hypotheses": hyps, "models": models,
              "runs": [str(Path(r).as_posix()) for r in args.runs]}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "newstruct-budget.json").write_bytes(
        (json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))
    (out / "REPORT.md").write_bytes(report(result).encode("utf-8"))
    print(json.dumps({"hypotheses": {k: v["verdict"] for k, v in hyps.items()},
                      "readings": {m["model"]: m["reading"] for m in models}}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
