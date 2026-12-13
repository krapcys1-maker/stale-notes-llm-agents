"""Validity checks of docs/protocols/ANALYSIS-STANDARD.md section 8, complete (SCOMP-NEWSTRUCT-CONFIRM-V2).

`analysis/newstruct_budget.py::validity` (SCOMP-NEWSTRUCT-BUDGET protocol 7.4, used unchanged by the v1 CONFIRM
analysis) implements the per-cell turn shares, infrastructure errors, design hash and fork integrity, but not section
8's rule that the two arms of a primary contrast differ by at most 5 percentage points in the share of *episodes* with
a format failure, nor the check that the model id and API version are recorded and unchanged. That omission let the
v1 run (results/raw/scomp-newstruct-confirm-haiku-20261210-v1, gaps of 18-37 pp, mostly turns cut at the 2048-token
output limit) pass as a run whose only failing cells were per-cell turn shares. This module adds the missing rules
beside the old function, which stays as it was (the v1 analysis and the BUDGET analysis import it).

Definitions (as in `scomp.runners.lab.base_turn_metrics` and `nab.validity`): a *format turn* is a live turn with
`error_kind == "format_json_error"` or `done_reason == "length"`; an episode has a *format failure* when any live turn
is a format turn. The gap of a contrast is |share(treatment arm) - share(control arm)| over all episodes of the two
arms at the contrast's level (the convention of `analysis/lab_analysis.py::validity`); an interaction contrast
needs both levels. The gap over the contrast's own units is reported next to it, descriptively. The failures are also
split by cause (output limit, refusal stop, other unparsable JSON) for the report; the rule applies to their union.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT))

import newstruct_budget as nab  # noqa: E402

FORMAT_GAP_MAX = 0.05  # standard section 8: percentage points, as a fraction
CAUSES = ("length", "refusal", "other_json")


def is_format_turn(t: dict) -> bool:
    return t.get("error_kind") == "format_json_error" or t.get("done_reason") == "length"


def turn_cause(t: dict) -> str | None:
    """Why a format turn failed: the output limit, a `refusal` stop, or another unparsable answer."""
    if not is_format_turn(t):
        return None
    if t.get("done_reason") == "length":
        return "length"
    if t.get("done_reason") == "refusal":
        return "refusal"
    return "other_json"


def episode_causes(rec: dict) -> set[str]:
    return {c for c in (turn_cause(t) for t in nab.live_turns(rec)) if c}


def episode_shares(records: list[dict]) -> dict[str, dict]:
    """Per `<level>|<arm>` cell: episodes, episodes with a format failure, their share, and the episodes with each
    cause (an episode can have several)."""
    cells: dict[str, dict] = defaultdict(lambda: {"episodes": 0, "failed": 0, **{c: 0 for c in CAUSES}})
    for r in records:
        c = cells[f"{r['layer']}|{r['arm']}"]
        causes = episode_causes(r)
        c["episodes"] += 1
        c["failed"] += int(bool(causes))
        for k in causes:
            c[k] += 1
    return {k: dict(v, share=v["failed"] / v["episodes"] if v["episodes"] else 0.0) for k, v in sorted(cells.items())}


def format_gap(shares: dict[str, dict], treat: str, ctrl: str, level: str) -> dict:
    """The section 8 gap of one contrast. `level` is a level or "interaction" (both levels, the larger gap)."""
    levels = ("cal", "gen") if level == "interaction" else (level,)
    gaps, parts = [], {}
    for lv in levels:
        t, c = shares.get(f"{lv}|{treat}"), shares.get(f"{lv}|{ctrl}")
        if t is None or c is None or not t["episodes"] or not c["episodes"]:
            return {"gap": None, "ok": False, "reason": f"no episodes in {lv}|{treat} or {lv}|{ctrl}"}
        gaps.append(abs(t["share"] - c["share"]))
        parts[lv] = {treat: t["share"], ctrl: c["share"]}
    gap = max(gaps)
    return {"gap": gap, "ok": gap <= FORMAT_GAP_MAX + 1e-12, "max": FORMAT_GAP_MAX, "shares": parts}


def sample_gap(tab: dict, units: list[str], treat: str, ctrl: str, level: str) -> float | None:
    """Descriptive: the same gap over the contrast's own units (stale units for C1-C5)."""
    levels = ("cal", "gen") if level == "interaction" else (level,)
    out = []
    for lv in levels:
        t, c = tab.get((lv, treat), {}), tab.get((lv, ctrl), {})
        have = [u for u in units if u in t and u in c]
        if not have:
            return None
        out.append(abs(sum(bool(episode_causes(t[u])) for u in have) / len(have)
                       - sum(bool(episode_causes(c[u])) for u in have) / len(have)))
    return max(out)


def model_problems(records: list[dict], freeze: dict) -> list[str]:
    """Section 8, last item: the model id and the API version are recorded in freeze.json and every record is of that
    model (a response of another model is refused at run time by `ModelMismatch`)."""
    problems = []
    meta = freeze.get("model_meta") or {}
    if freeze.get("provider") == "anthropic":
        if meta.get("model") != freeze.get("model") or not meta.get("anthropic_version_header"):
            problems.append("freeze.json does not record the model id and the API version")
    elif not freeze.get("model_digest"):
        problems.append("freeze.json records no model digest")
    other = sorted({r.get("model") for r in records if r.get("model") != freeze.get("model")})
    if other:
        problems.append(f"records of another model than freeze.json's: {other}")
    return problems


def validity(records: list[dict], errors_log: list[dict], freeze: dict, result: dict | None,
             design_sha256: str | None = None) -> dict:
    """`nab.validity` plus the model-id check and the episode format-failure shares per (level, arm) cell. The gap of
    a contrast is added by `contrast_gaps` (it needs the contrasts)."""
    val = nab.validity(records, errors_log, freeze, result, design_sha256)
    extra = model_problems(records, freeze)
    shares = episode_shares([r for r in records if r.get("copied_from") is None and not r.get("derived_error")])
    problems = val["problems"] + extra
    return dict(val, problems=problems, valid=bool(records) and not problems, episode_format_failure=shares)


def contrast_gaps(val: dict, contrasts) -> dict[str, dict]:
    """`contrasts`: (treatment, control, level) triples. The gap check of each, keyed `<level>|<treatment>|<control>`."""
    shares = val["episode_format_failure"]
    return {f"{lv}|{t}|{c}": format_gap(shares, t, c, lv) for t, c, lv in contrasts}
