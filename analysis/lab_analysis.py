"""Shared analysis layer of the SCOMP experiments analysed under docs/protocols/ANALYSIS-STANDARD.md
(SCOMP-PROBE-NEWSTRUCT, SCOMP-NOTE-CONTROL): loading a run directory, run-level validity (standard section 8), exact
unit-set completeness (standard section 3), the per-model record index with family and family-pair clusters
(standard section 1), per-arm validity, paired contrasts on analysis/clustered.py with the exact conditional CI,
stability flip rates and prompt tokens per arm.

Written for and reviewed with SCOMP-PROBE-NEWSTRUCT (commit f44fbbb) and moved without a change of behaviour; the
experiment scripts keep their contrasts, decisions and reports. Second review round (2026-12-06), for both
experiments: the role is read from freeze.json (`freeze --role`; fallback_primary counts as primary); two run
directories of one model are refused (`load_runs`); a cohort-B contrast counts for replication only when that
model's B outcome is a decision, not measurement_problem, missing or incomplete (`replication_inputs`).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clustered  # noqa: E402

FORMAT_MAX = 0.05
SYNTAX_MAX = 0.05
FORMAT_GAP_MAX = 0.05
INFRA_MAX = 0.02
STABILITY_FLIP_MAX = 0.10
ROOT = Path(__file__).resolve().parent.parent


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


PRIMARY_ROLES = ("primary", "fallback_primary")
NO_REPLICATION = ("missing", "incomplete", "measurement_problem")


def load_run(run_dir: Path) -> dict:
    """One run directory. The role is the one recorded at freeze (`freeze --role`); runs frozen before the role was
    recorded fall back to the config role."""
    run_dir = Path(run_dir)
    freeze = json.loads((run_dir / "freeze.json").read_text(encoding="utf-8"))
    recs = _jsonl(run_dir / "main.jsonl")
    tag = freeze["model"]
    role = freeze.get("role") or next((m.get("role") for m in freeze["config"].get("models", [])
                                       if m.get("tag") == tag), None)
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8")) if (run_dir / "result.json").exists() \
        else None
    return {"dir": str(run_dir), "model": tag, "role": role, "parts": freeze.get("parts", []), "records": recs,
            "freeze": freeze, "errors": _jsonl(run_dir / "errors.jsonl"), "result": result}


def load_runs(run_dirs) -> list[dict]:
    """The run directories of one analysis: one per model (one directory per (experiment, model) holds all its
    parts); two directories of the same model are refused."""
    runs = [load_run(Path(d)) for d in run_dirs]
    seen: dict[str, str] = {}
    for r in runs:
        if r["model"] in seen:
            raise ValueError(f"two run directories of model {r['model']}: {seen[r['model']]} and {r['dir']}; one "
                             "run directory per (experiment, model) holds all its parts")
        seen[r["model"]] = r["dir"]
    return runs


def is_primary(role: str | None) -> bool:
    return role in PRIMARY_ROLES


def replication_inputs(outcomes_b: dict[str, str], cohort_b: dict[str, dict]) -> tuple[dict, dict]:
    """(outcomes_b, cohort_b) passed to clustered.final_verdict: a model's cohort-B contrast and outcome count only
    when its B outcome is a decision (B complete, B validity and the B manipulation check passed)."""
    ok = {t for t, o in outcomes_b.items() if o not in NO_REPLICATION}
    return ({t: o for t, o in outcomes_b.items() if t in ok},
            {t: v for t, v in cohort_b.items() if t in ok and v and "ci95" in v})


def expected_units(units_files: dict[str, str], root: Path = ROOT) -> dict[str, set[str]]:
    """Unit ids of the frozen units files (the exact sets a complete cohort covers)."""
    return {k: {u["unit"] for u in _jsonl(root / p)} for k, p in units_files.items()}


def cluster_kind(arms, foreign_arms) -> str:
    """Standard section 1: a contrast that shows a foreign example clusters by family pair."""
    return "pair" if any(a in foreign_arms for a in arms) else "family"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_checks(run: dict, units_files: dict[str, str], root: Path = ROOT) -> list[str]:
    """Run-level validity (standard section 8): verify_design hash recorded; model digest unchanged; the units files
    are the ones frozen with the run."""
    out = []
    if not run["freeze"].get("design_sha256"):
        out.append("verify_design output hash missing in freeze.json")
    if any(e.get("kind") == "digest_changed" for e in run["errors"]):
        out.append("model digest changed during the run (errors.jsonl)")
    res = run.get("result")
    if res is not None and res.get("model_digest") != run["freeze"].get("model_digest"):
        out.append("result.json model digest differs from the frozen digest")
    frozen = run["freeze"].get("sha256") or {}
    for path in units_files.values():  # the unit sets checked for completeness are the frozen ones
        if path in frozen and (root / path).exists() and frozen[path] != file_sha256(root / path):
            out.append(f"{path} differs from the file frozen with the run")
    return out


class Cells:
    """One model's records: (layer, cohort, unit, arm) -> record (stability records keep cohort `stability`)."""

    def __init__(self, records: list[dict]) -> None:
        self.by = {(r["layer"], r["cohort"], r["unit"], r["arm"]): r for r in records}
        self.meta = {r["unit"]: r for r in records}

    def units(self, cohort: str, layer: str = "main", feasible: bool | None = None, **match) -> list[str]:
        out = set()
        for (lay, coh, u, _a), r in self.by.items():
            if lay != layer or coh != cohort:
                continue
            if feasible is not None and bool(r["note_feasible"]) != feasible:
                continue
            if any(r.get(k) != v for k, v in match.items()):
                continue
            out.add(u)
        return sorted(out)

    def solved(self, cohort: str, arm: str, units: list[str], layer: str = "main") -> dict[str, int]:
        return {u: int(self.by[(layer, cohort, u, arm)]["solved"]) for u in units if (layer, cohort, u, arm) in self.by}

    def arm_records(self, cohort: str, arm: str, layer: str = "main", units: list[str] | None = None) -> list[dict]:
        keep = set(units) if units is not None else None
        return [r for (lay, coh, u, a), r in self.by.items()
                if lay == layer and coh == cohort and a == arm and (keep is None or u in keep)]

    def cluster(self, units: list[str], kind: str) -> dict[str, str]:
        key = "family_id" if kind == "family" else "pair_id"
        return {u: self.meta[u][key] for u in units}


def complete_cohort(c: Cells, cohort: str, arms: tuple[str, ...], expected: set[str]) -> str | None:
    """None if the main layer of `cohort` holds exactly `expected` x `arms`; else the reason."""
    have = {(u, a) for (lay, coh, u, a) in c.by if lay == "main" and coh == cohort}
    want = {(u, a) for u in expected for a in arms}
    if have == want:
        return None
    missing, extra = want - have, have - want
    return f"{cohort}: {len(missing)} of {len(want)} (unit, arm) episodes missing, {len(extra)} unexpected"


def turn_rate(recs: list[dict], key: str) -> float:
    turns = sum(r["metrics"]["turns"] for r in recs)
    return sum(r["metrics"][key] for r in recs) / turns if turns else 0.0


def validity(c: Cells, cohort: str, arms: tuple[str, ...], primary_pairs, layer: str = "main",
             run_failures: list[str] | None = None) -> dict:
    """Standard section 8 per arm; `primary_pairs` are (id, treatment, control) for the format-failure gap."""
    out: dict = {"arms": {}, "ok": True, "failures": list(run_failures or [])}
    for a in arms:
        recs = c.arm_records(cohort, a, layer)
        fr, sr = turn_rate(recs, "format_turns"), turn_rate(recs, "syntax_turns")
        out["arms"][a] = {"episodes": len(recs), "format_turn_rate": fr, "syntax_turn_rate": sr}
        if fr > FORMAT_MAX:
            out["failures"].append(f"format turns {fr:.3f} > {FORMAT_MAX} in {a}")
        if sr > SYNTAX_MAX:
            out["failures"].append(f"syntax turns {sr:.3f} > {SYNTAX_MAX} in {a}")
    share = {}
    for a in arms:
        recs = c.arm_records(cohort, a, layer)
        share[a] = sum(1 for r in recs if r["metrics"]["format_turns"] > 0) / len(recs) if recs else 0.0
    for pid, t, k in primary_pairs:
        if t in share and k in share and abs(share[t] - share[k]) > FORMAT_GAP_MAX:
            out["failures"].append(f"format-failure share gap {abs(share[t] - share[k]):.3f} in {pid} ({t} vs {k})")
    recs = [r for (lay, coh, _u, _a), r in c.by.items() if lay == layer and coh == cohort]
    infra = sum(1 for r in recs if r.get("error")) / len(recs) if recs else 0.0
    out["infra_error_rate"] = infra
    if infra > INFRA_MAX:
        out["failures"].append(f"infrastructure errors {infra:.3f} > {INFRA_MAX}")
    out["ok"] = not out["failures"]
    return out


def exact_conditional_ci(wins: int, losses: int, level: float = 0.95) -> list[float] | None:
    """Clopper-Pearson CI of wins / (wins + losses) (exact, conditional on the discordant units; unclustered)."""
    n = wins + losses
    if n == 0:
        return None
    a = (1 - level) / 2

    def ppf(q: float, x: float, y: float) -> float:
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = (lo + hi) / 2
            if clustered._betainc(x, y, mid) < q:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    lower = 0.0 if wins == 0 else ppf(a, wins, n - wins + 1)
    upper = 1.0 if wins == n else ppf(1 - a, wins + 1, n - wins)
    return [lower, upper]


def contrast(c: Cells, cohort: str, t: str, k: str, units: list[str], cluster_kind: str, label: str,
             layer: str = "main", **kw) -> dict | None:
    tv, kv = c.solved(cohort, t, units, layer), c.solved(cohort, k, units, layer)
    if not units or len(tv) != len(units) or len(kv) != len(units):
        return None
    try:
        res = clustered.paired_contrast(tv, kv, c.cluster(units, cluster_kind), label, **kw)
    except ValueError as err:  # unbalanced clusters (incomplete data)
        return {"error": str(err)}
    res["exact_conditional_ci95"] = exact_conditional_ci(res["wins"], res["losses"])
    return res


def flip_rates(c: Cells, source_cohort: str = "cohort_a") -> dict:
    """Stability layer: per arm, the share of re-drawn units whose solved outcome differs from the main layer."""
    flips: dict = {}
    for (lay, _coh, u, a), r in c.by.items():
        if lay != "stability":
            continue
        main = c.by.get(("main", source_cohort, u, a))
        if main is None:
            continue
        cell = flips.setdefault(a, {"units": 0, "flips": 0})
        cell["units"] += 1
        cell["flips"] += int(bool(main["solved"]) != bool(r["solved"]))
    for v in flips.values():
        v["flip_rate"] = v["flips"] / v["units"] if v["units"] else None
        v["reliability_limitation"] = v["flip_rate"] is not None and v["flip_rate"] > STABILITY_FLIP_MAX
    return flips


def prompt_tokens(c: Cells, arms: tuple[str, ...], cohort: str = "cohort_a") -> dict:
    """Prompt length in tokens per arm: first-turn prompt and per-episode total, means."""
    out = {}
    for a in arms:
        recs = c.arm_records(cohort, a)
        first = [r["turns"][0]["prompt_tokens"] for r in recs
                 if r.get("turns") and r["turns"][0].get("prompt_tokens") is not None]
        total = [r["metrics"]["prompt_tokens"] for r in recs if r["metrics"].get("prompt_tokens") is not None]
        if recs:
            out[a] = {"episodes": len(recs),
                      "first_turn_mean": sum(first) / len(first) if first else None,
                      "episode_mean": sum(total) / len(total) if total else None}
    return out


def fmt(res: dict | None) -> str:
    if not res or "ci95" not in res:
        return "n/a"
    return (f"{res['estimate']:+.3f} [{res['ci95'][0]:+.3f}, {res['ci95'][1]:+.3f}] p={res['p']:.4f} "
            f"({res['treatment_rate']:.2f} vs {res['control_rate']:.2f}; {res['wins']}W/{res['losses']}L)")


def num(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0f}"


def json_default(o):
    import math
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    raise TypeError(type(o))
