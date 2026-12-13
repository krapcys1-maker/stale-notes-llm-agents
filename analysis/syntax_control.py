"""Frozen analysis of SCOMP-SYNTAX-CONTROL (protocol docs/protocols/SCOMP-SYNTAX-CONTROL.md, section 7).

    python analysis/syntax_control.py --runs <run-dir> [<run-dir> ...] --out <dir>

Each run directory is one model (`freeze.json` + `main.jsonl` of scomp.runners.syntax_control). The model's role
(primary / secondary) is read from the config copied into its `freeze.json`. Writes `<out>/syntax-control.json` and
`<out>/REPORT.md`. Uses analysis/clustered.py for every clustered estimate (ANALYSIS-STANDARD, section 2).

Definitions (fixed before any model call):
- syntax turn: a turn whose action is a multi-item `get` (a `get` containing a comma) or a `format_syntax_error`
  (audits/2026-12-06/A-workshop/syntax_failures.py; 378 such turns in SCOMP-15C `none` + `cue_only_no_memory`);
- format turn: a `format_json_error` turn or a truncated answer (`done_reason == "length"`);
- cluster: the family (two states per family in Parts A and C).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clustered  # noqa: E402

GATE, CUE, NONE, UNF = "integrated_3way_gate", "cue_only_no_memory", "none", "retrieval_unfiltered"
DROP, WARN, UNF14 = "filter_drop", "filter_warn_and_adapt", "retrieval_unfiltered_14"
PROMPTS = ("frozen", "syntax_rule")
E_F_MIN = 0.20
MANIPULATION_FALL = 0.70
SYNTAX_ADOPT_MAX = 0.05
FORMAT_MAX = 0.05
FORMAT_GAP_MAX = 0.05
INFRA_MAX = 0.02
STABILITY_FLIP_MAX = 0.10
ADOPTION_MODELS_PREFIX = ("gemma4", "qwen3.5")  # later experiments' GPU primary models (protocol 4.3)
SECONDARY_CONTRASTS = ((GATE, CUE), (GATE, NONE), (GATE, UNF), (CUE, NONE), (CUE, UNF), (UNF, NONE))
HISTORICAL = {"qwen2.5": "results/raw/scomp15c-qwen25-v1/main.jsonl",
              "gemma4": "results/raw/scomp15a-gemma4-v1/main.jsonl",
              "qwen3.5": "results/raw/scomp15b-qwen35-v1/main.jsonl"}
ROOT = Path(__file__).resolve().parent.parent


def load_run(run_dir: Path) -> dict:
    freeze = json.loads((run_dir / "freeze.json").read_text(encoding="utf-8"))
    recs = [json.loads(line) for line in (run_dir / "main.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    tag = freeze["model"]
    role = next((m.get("role") for m in freeze["config"].get("models", []) if m.get("tag") == tag), None)
    return {"dir": str(run_dir), "model": tag, "role": role, "parts": freeze["parts"], "records": recs}


class Cells:
    """Index of one model's records: (layer, part, unit, arm, prompt) -> record."""

    def __init__(self, records: list[dict]) -> None:
        self.by = {(r["layer"], r["part"], r["unit"], r["base_arm"], r["prompt"]): r for r in records}
        self.family = {r["unit"]: r["family_id"] for r in records}

    def units(self, part: str, layer: str = "main") -> list[str]:
        return sorted({k[2] for k in self.by if k[0] == layer and k[1] == part})

    def solved(self, part: str, arm: str, prompt: str, layer: str = "main") -> dict[str, int]:
        return {u: int(self.by[(layer, part, u, arm, prompt)]["solved"]) for u in self.units(part, layer)
                if (layer, part, u, arm, prompt) in self.by}

    def cell(self, part: str, arm: str, prompt: str, layer: str = "main") -> list[dict]:
        return [r for k, r in self.by.items() if k[0] == layer and k[1] == part and k[3] == arm and k[4] == prompt]


def turn_rate(recs: list[dict], key: str) -> float:
    turns = sum(r["metrics"]["turns"] for r in recs)
    return sum(r["metrics"][key] for r in recs) / turns if turns else 0.0


def validity(c: Cells, part: str, arms: tuple[str, ...], records: list[dict]) -> dict:
    out = {"cells": {}, "ok": True, "failures": []}
    for a in arms:
        for p in PROMPTS:
            recs = c.cell(part, a, p)
            fr = turn_rate(recs, "format_turns")
            out["cells"][f"{a}@{p}"] = {"episodes": len(recs), "format_turn_rate": fr,
                                        "syntax_turn_rate": turn_rate(recs, "syntax_turns")}
            if fr > FORMAT_MAX:
                out["ok"] = False
                out["failures"].append(f"format turns {fr:.3f} > {FORMAT_MAX} in {a}@{p}")
    for p in PROMPTS:
        share = {}
        for a in (GATE, CUE):
            recs = c.cell(part, a, p)
            share[a] = sum(1 for r in recs if r["metrics"]["format_turns"] > 0) / len(recs) if recs else 0.0
        if GATE in arms and abs(share[GATE] - share[CUE]) > FORMAT_GAP_MAX:
            out["ok"] = False
            out["failures"].append(f"format-failure share gap gate vs cue {abs(share[GATE] - share[CUE]):.3f} under {p}")
    main = [r for r in records if r["layer"] == "main"]
    infra = sum(1 for r in main if r.get("error")) / len(main) if main else 0.0
    out["infra_error_rate"] = infra
    if infra > INFRA_MAX:
        out["ok"] = False
        out["failures"].append(f"infrastructure errors {infra:.3f} > {INFRA_MAX}")
    return out


def h11_part(c: Cells, part: str, label: str, records: list[dict], **kw) -> dict:
    """Manipulation check, E_f, E_s, G and D on one part (A or C) of the primary model; protocol 7.1-7.3."""
    units = c.units(part)
    fam = {u: c.family[u] for u in units}
    g = {p: c.solved(part, GATE, p) for p in PROMPTS}
    cu = {p: c.solved(part, CUE, p) for p in PROMPTS}
    complete = all(len(g[p]) == len(units) and len(cu[p]) == len(units) for p in PROMPTS) and bool(units)
    val = validity(c, part, (NONE, UNF, CUE, GATE), records)
    syn = {p: sum(r["metrics"]["syntax_turns"] for a in (NONE, CUE) for r in c.cell(part, a, p)) for p in PROMPTS}
    fall = (1.0 - syn["syntax_rule"] / syn["frozen"]) if syn["frozen"] else None
    manip_ok = fall is not None and fall >= MANIPULATION_FALL
    out = {"units": len(units), "complete": complete, "validity": val,
           "manipulation": {"syntax_turns_none_cue": syn, "fall": fall, "passed": manip_ok}}
    if not complete:
        out["decision"] = "measurement_problem"
        out["reason"] = "incomplete"
        return out
    e_f = clustered.paired_contrast(g["frozen"], cu["frozen"], fam, f"{label}:E_f", **kw)
    e_s = clustered.paired_contrast(g["syntax_rule"], cu["syntax_rule"], fam, f"{label}:E_s", **kw)
    gv = {u: (g["syntax_rule"][u] - cu["syntax_rule"][u]) - 0.5 * (g["frozen"][u] - cu["frozen"][u]) for u in units}
    dv = {u: (g["syntax_rule"][u] - cu["syntax_rule"][u]) - (g["frozen"][u] - cu["frozen"][u]) for u in units}
    G = clustered.analyse(gv, fam, f"{label}:G", **kw)
    D = clustered.analyse(dv, fam, f"{label}:D", **kw)
    ratio = e_s["estimate"] / e_f["estimate"] if e_f["estimate"] >= E_F_MIN else None
    if not manip_ok or not val["ok"]:
        decision, reason = "measurement_problem", "manipulation check or validity check failed"
    elif e_f["estimate"] < E_F_MIN:
        decision, reason = "inconclusive_replication", f"E_f = {e_f['estimate']:.3f} < {E_F_MIN}"
    elif G["ci95"][1] < 0 and D["ci95"][1] < 0:
        decision, reason = "supported", "CI upper bound of G < 0 and CI of D below 0"
    elif G["ci95"][0] > 0:
        decision, reason = "rejected", "CI lower bound of G > 0"
    else:
        decision, reason = "inconclusive", "CI of G includes 0"
    out.update({"E_f": e_f, "E_s": e_s, "G": G, "D": D, "R": ratio, "decision": decision, "reason": reason})
    return out


def h11_final(a: dict, c: dict | None) -> dict:
    """Protocol 7.3a: a verdict of Part A stands only if it replicates on Part C."""
    da = a["decision"]
    if da not in ("supported", "rejected"):
        return {"verdict": da if da != "inconclusive_replication" else "inconclusive", "replicated": None}
    if c is None or "G" not in c:
        return {"verdict": "inconclusive", "replicated": False, "note": "Part C missing or incomplete"}
    ok_f = c["E_f"]["estimate"] >= E_F_MIN
    if da == "supported":
        rep = ok_f and c["G"]["ci95"][1] < 0
    else:
        rep = ok_f and c["G"]["ci95"][0] > 0
    return {"verdict": da if rep else "inconclusive", "replicated": rep,
            "note": None if rep else f"Part A {da} did not replicate on Part C"}


def stability(c: Cells) -> dict:
    out = {}
    for k, r in c.by.items():
        if k[0] != "stability":
            continue
        main = c.by.get(("main", "A", k[2], k[3], k[4]))
        if main is None:
            continue
        cell = out.setdefault(f"{k[3]}@{k[4]}", {"units": 0, "flips": 0})
        cell["units"] += 1
        cell["flips"] += int(bool(main["solved"]) != bool(r["solved"]))
    for v in out.values():
        v["flip_rate"] = v["flips"] / v["units"] if v["units"] else None
        v["reliability_limitation"] = v["flip_rate"] is not None and v["flip_rate"] > STABILITY_FLIP_MAX
    return out


def adoption(models: list[dict]) -> dict:
    """Protocol 4.3: adopt the syntax block if, under syntax_rule, syntax turns <= 5% in every Part A arm for
    each of the later experiments' GPU primary models."""
    per = {}
    for m in models:
        if not m["model"].startswith(ADOPTION_MODELS_PREFIX):
            continue
        c = m["cells"]
        rates = {a: turn_rate(c.cell("A", a, "syntax_rule"), "syntax_turns") for a in (NONE, UNF, CUE, GATE)}
        complete = all(len(c.cell("A", a, "syntax_rule")) == len(c.units("A")) > 0 for a in rates)
        per[m["model"]] = {"syntax_turn_rate": rates, "complete": complete,
                           "passed": complete and all(v <= SYNTAX_ADOPT_MAX for v in rates.values())}
    found = {p: any(k.startswith(p) for k in per) for p in ADOPTION_MODELS_PREFIX}
    adopt = all(found.values()) and all(v["passed"] for v in per.values())
    return {"models": per, "all_models_present": all(found.values()), "adopt_syntax_block": adopt}


def secondary(c: Cells, kw: dict) -> dict:
    out: dict = {}
    for part, pairs in (("A", SECONDARY_CONTRASTS), ("C", SECONDARY_CONTRASTS), ("B", ((WARN, DROP), (WARN, UNF14)))):
        units = c.units(part)
        if not units:
            continue
        fam = {u: c.family[u] for u in units}
        for p in PROMPTS:
            for t, k in pairs:
                tr, co = c.solved(part, t, p), c.solved(part, k, p)
                if len(tr) == len(co) == len(units):
                    out[f"{part}|{t}-{k}|{p}"] = clustered.paired_contrast(tr, co, fam, f"sec:{part}:{t}:{k}:{p}", **kw)
        if part == "B":
            for t, k in pairs:
                tf, kf = c.solved(part, t, "frozen"), c.solved(part, k, "frozen")
                ts, ks = c.solved(part, t, "syntax_rule"), c.solved(part, k, "syntax_rule")
                if all(len(x) == len(units) for x in (tf, kf, ts, ks)):
                    dv = {u: (ts[u] - ks[u]) - (tf[u] - kf[u]) for u in units}
                    out[f"B|{t}-{k}|interaction"] = clustered.analyse(dv, fam, f"sec:B:{t}:{k}:int", **kw)
    arms = {}
    for part in ("A", "B", "C"):
        for k in {(kk[3], kk[4]) for kk in c.by if kk[0] == "main" and kk[1] == part}:
            recs = c.cell(part, k[0], k[1])
            arms[f"{part}|{k[0]}@{k[1]}"] = {"episodes": len(recs), "solved": sum(int(r["solved"]) for r in recs),
                                            "syntax_turn_rate": turn_rate(recs, "syntax_turns")}
    out["arms"] = dict(sorted(arms.items()))
    return out


def drift(model: str, c: Cells) -> dict | None:
    key = next((k for k in HISTORICAL if model.startswith(k)), None)
    path = ROOT / HISTORICAL[key] if key else None
    if path is None or not path.exists():
        return None
    hist = defaultdict(lambda: [0, 0])
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            s = json.loads(line)["summary"]
            hist[s["arm"]][0] += int(s["success"])
            hist[s["arm"]][1] += 1
    fresh = {a: [sum(c.solved("A", a, "frozen").values()), len(c.solved("A", a, "frozen"))]
             for a in (NONE, UNF, CUE, GATE)}
    return {"historical_run": HISTORICAL[key], "historical": dict(hist), "fresh_frozen_prompt": fresh}


def analyse_runs(run_dirs: list[Path], **kw) -> dict:
    models = []
    for d in run_dirs:
        m = load_run(d)
        m["cells"] = Cells(m["records"])
        models.append(m)
    prim = [m for m in models if m["role"] == "primary"]
    result: dict = {"experiment_id": "SCOMP-SYNTAX-CONTROL", "runs": [m["dir"] for m in models],
                    "models": {m["model"]: m["role"] for m in models}}
    if len(prim) == 1:
        p = prim[0]
        a = h11_part(p["cells"], "A", "H11:A", p["records"], **kw)
        c = h11_part(p["cells"], "C", "H11:C", p["records"], **kw) if p["cells"].units("C") else None
        result["H11"] = {"model": p["model"], "part_A": a, "part_C": c, "final": h11_final(a, c)}
    else:
        result["H11"] = {"final": {"verdict": "measurement_problem", "note": f"{len(prim)} primary runs given"}}
    result["syntax_block_use"] = adoption(models)
    result["per_model"] = {m["model"]: {"stability": stability(m["cells"]), "secondary": secondary(m["cells"], kw),
                                        "drift": drift(m["model"], m["cells"])} for m in models}
    return result


def fmt_ci(x: dict) -> str:
    return f"{x['estimate']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}] p={x['p']:.4f}"


def report(res: dict) -> str:
    lines = ["# SCOMP-SYNTAX-CONTROL — analysis", "", f"Runs: {', '.join(res['runs'])}", ""]
    h = res["H11"]
    lines += ["## H11 (primary model)", "", f"Final verdict: **{h['final']['verdict']}**", ""]
    for part in ("part_A", "part_C"):
        x = h.get(part)
        if not x or "G" not in x:
            continue
        lines += [f"### {part}", "",
                  f"- manipulation: syntax turns none+cue {x['manipulation']['syntax_turns_none_cue']}, "
                  f"fall {x['manipulation']['fall']}, passed {x['manipulation']['passed']}",
                  f"- E_f {fmt_ci(x['E_f'])}", f"- E_s {fmt_ci(x['E_s'])}", f"- G {fmt_ci(x['G'])}",
                  f"- D {fmt_ci(x['D'])}", f"- decision: {x['decision']} ({x['reason']})", ""]
    u = res["syntax_block_use"]
    lines += ["## Use of the syntax block by later experiments (protocol 4.3)", "",
              f"Adopt: **{u['adopt_syntax_block']}**", ""]
    for mname, v in u["models"].items():
        lines.append(f"- {mname}: passed {v['passed']}, rates "
                     + ", ".join(f"{a} {r:.3f}" for a, r in v["syntax_turn_rate"].items()))
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    res = analyse_runs([Path(d) for d in args.runs])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "syntax-control.json").write_bytes(
        (json.dumps(res, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))
    (out / "REPORT.md").write_bytes(report(res).encode("utf-8"))
    print(json.dumps(res["H11"]["final"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
