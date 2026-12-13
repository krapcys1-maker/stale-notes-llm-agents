"""SCOMP-NEWSTRUCT-SCALE analysis (protocol docs/protocols/SCOMP-NEWSTRUCT-SCALE.md, sections 5 and 6).

    python analysis/newstruct_scale.py --large <run-dir> --small <run-dir> [--bridge <episodes.jsonl>] --out <dir>

Committed before any data of the larger model. Cohort A, note-infeasible units only, episodes without an
infrastructure error. First committed branch as in analysis/exploratory_failure_modes.py. Measures, each as
large - small with a 95% family-cluster bootstrap interval (2,000 resamples, seed 0; families drawn jointly for both
models, so the comparison is paired by family; draws in which either rate has an empty denominator are dropped and
counted):

- M1 (primary): post-probe capture in probe_first_gate: among episodes with a `Short stock` answer to r_n before a
  first commit, the share whose first commit is to `n`;
- M2: the same in probe_first_cue (post-probe commit to the note branch without the note);
- M3: share of first commits to `n` in generic_check_own_note.

Descriptive per model: the probe-before-commit rate of each M1/M2 arm; at the first commit turn of probe_first_gate,
the median output tokens and the share of episodes whose `thought` fields up to that turn name the alternative
branch's raw item (D-034); validity: turns ending with done_reason `length`, the maximum prompt + output tokens.

Label of M1 (protocol section 6, applied in this order): point <= -0.10 and CI upper < 0 `size account favoured`;
CI upper < 0 `smaller drop than predicted`; CI lower > 0 `larger model captured more (reasoning account favoured)`;
CI within [-0.05, +0.05] `no size effect`; otherwise `inconclusive`.

The two runs must match on the design (budget_s, design and units hashes, decoding, syntax block, seed prefix);
a mismatch is reported in `checks` and the label is withheld.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis.exploratory_failure_modes import classify, load_families, thought  # noqa: E402
from scomp.envs import workshop_probe as wp  # noqa: E402

GATE, CUE, OWN = "probe_first_gate", "probe_first_cue", "generic_check_own_note"
MEASURES = {"M1": (GATE, True), "M2": (CUE, True), "M3": (OWN, False)}
PREDICTED_DROP = -0.10
BAND = 0.05
MATCH_KEYS = ("budget_s", "design_sha256", "decoding", "syntax_block", "syntax_decision", "seed_prefix")


def eligible(r: dict) -> bool:
    return (r["layer"] == "main" and r["cohort"] == "cohort_a" and r["state"] in wp.INFEASIBLE
            and r.get("error") is None)


def per_family(rows: list[dict], fams: dict) -> dict:
    """family -> measure -> [numerator, denominator]."""
    out: dict = defaultdict(lambda: {m: [0, 0] for m in MEASURES})
    for r in rows:
        if not eligible(r):
            continue
        c = classify(r, fams[r["family_id"]])
        for m, (arm, post_probe) in MEASURES.items():
            if r["arm"] != arm or (post_probe and not (c["saw_short"] and c["branch"] != "no_commit")):
                continue
            out[r["family_id"]][m][0] += c["branch"] == "n"
            out[r["family_id"]][m][1] += 1
    return out


def rate(fam: dict, ids: list[str], m: str) -> float | None:
    num = sum(fam[f][m][0] for f in ids if f in fam)
    den = sum(fam[f][m][1] for f in ids if f in fam)
    return num / den if den else None


def label(point: float, lo: float, hi: float) -> str:
    if point <= PREDICTED_DROP and hi < 0:
        return "size account favoured"
    if hi < 0:
        return "smaller drop than predicted"
    if lo > 0:
        return "larger model captured more (reasoning account favoured)"
    if -BAND <= lo and hi <= BAND:
        return "no size effect"
    return "inconclusive"


def compare(large: dict, small: dict, boot: int = 2000) -> dict:
    ids = sorted(set(large) | set(small))
    rng = random.Random(0)
    picks = [[rng.choice(ids) for _ in ids] for _ in range(boot)]
    res: dict = {"families": len(ids), "families_only_in_one_run": sorted(set(large) ^ set(small))}
    for m in MEASURES:
        a, b = rate(large, ids, m), rate(small, ids, m)
        diffs, dropped = [], 0
        for p in picks:
            x, y = rate(large, p, m), rate(small, p, m)
            if x is None or y is None:
                dropped += 1
            else:
                diffs.append(x - y)
        diffs.sort()
        v = {"large": a, "small": b, "diff": None if a is None or b is None else a - b, "ci95": None,
             "dropped_draws": dropped, "n_large": sum(large[f][m][1] for f in large),
             "n_small": sum(small[f][m][1] for f in small)}
        if diffs and v["diff"] is not None:
            v["ci95"] = [diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs)) - 1]]
        res[m] = v
    m1 = res["M1"]
    m1["label"] = label(m1["diff"], *m1["ci95"]) if m1["ci95"] and m1["dropped_draws"] <= 0.01 * boot else \
        "not estimable"
    return res


def descriptives(rows: list[dict], fams: dict) -> dict:
    out: dict = {}
    for arm in (GATE, CUE):
        eps = [r for r in rows if eligible(r) and r["arm"] == arm]
        cls = [classify(r, fams[r["family_id"]]) for r in eps]
        committed = [c for c in cls if c["branch"] != "no_commit"]
        out[arm] = {"episodes": len(eps),
                    "probe_before_commit": (sum(c["saw_short"] for c in committed) / len(committed)
                                            if committed else None)}
    toks, names = [], []
    for r in rows:
        if not (eligible(r) and r["arm"] == GATE):
            continue
        f = fams[r["family_id"]]
        alt_raw = f.branch_raw[1].lower()
        firsts = {f.product(j, 1) for j in range(f.k)}
        text = ""
        for t in r["turns"]:
            text += " " + thought(t).lower()
            a = t.get("action") or ""
            if a.startswith("craft ") and t.get("valid") and a.split(" using ")[0].split(" ", 2)[2] in firsts:
                toks.append(t.get("output_tokens") or 0)
                names.append(alt_raw in text)
                break
    out["gate_commit_turn"] = {"median_output_tokens": statistics.median(toks) if toks else None,
                               "share_naming_alternative_raw": sum(names) / len(names) if names else None,
                               "episodes": len(toks)}
    turns = [t for r in rows if r.get("error") is None for t in r["turns"]]
    out["validity"] = {"errored_episodes": sum(r.get("error") is not None for r in rows),
                       "length_endings": sum(t.get("done_reason") == "length" for t in turns),
                       "max_prompt_plus_output": max(((t.get("prompt_tokens") or 0) + (t.get("output_tokens") or 0)
                                                      for t in turns), default=0)}
    return out


def design_checks(fl: dict, fs: dict) -> list[str]:
    bad = [k for k in MATCH_KEYS if fl.get(k) != fs.get(k)]
    units = [k for k in set(fl.get("sha256") or {}) | set(fs.get("sha256") or {})
             if k.startswith("configs/units/") and (fl.get("sha256") or {}).get(k) != (fs.get("sha256") or {}).get(k)]
    return bad + sorted(units)


def load(run: Path) -> tuple[list[dict], dict, dict]:
    status = json.loads((run / "status.json").read_text(encoding="utf-8"))
    if status.get("state") == "running":
        raise SystemExit(f"refused: {run} is still in progress (no interim look at memory arms)")
    freeze = json.loads((run / "freeze.json").read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in (run / "main.jsonl").read_text(encoding="utf-8").splitlines() if x]
    return rows, status, freeze


def provenance(run: Path, freeze: dict) -> dict:
    host = run / "remote-host.json"
    return {"run": run.as_posix(), "model": freeze.get("model"), "role": freeze.get("role"),
            "admitted": freeze.get("admitted"), "budget_s": freeze.get("budget_s"),
            "model_digest": freeze.get("model_digest"), "model_meta": freeze.get("model_meta"),
            "remote_host": json.loads(host.read_text(encoding="utf-8")) if host.exists() else None}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--large", required=True)
    ap.add_argument("--small", required=True)
    ap.add_argument("--bridge", default="", help="episodes-form output of the small model on the large model's "
                                                  "box (protocol section 6, lane bridge)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    fams = load_families()
    (lr, _ls, lf), (sr, _ss, sf) = load(Path(a.large)), load(Path(a.small))
    checks = design_checks(lf, sf)
    res = {"large": provenance(Path(a.large), lf), "small": provenance(Path(a.small), sf),
           "design_mismatches": checks, **compare(per_family(lr, fams), per_family(sr, fams)),
           "descriptives": {"large": descriptives(lr, fams), "small": descriptives(sr, fams)}}
    if checks:
        res["M1"]["label"] = "withheld: design mismatch " + ", ".join(checks)
    if a.bridge:
        br = [json.loads(x) for x in Path(a.bridge).read_text(encoding="utf-8").splitlines() if x]
        bf, sm = per_family(br, fams), per_family(sr, fams)
        b = compare(bf, {f: sm[f] for f in bf}, boot=2000)["M1"]
        res["bridge_M1_box_minus_local"] = {k: b[k] for k in ("large", "small", "diff", "ci95", "n_large",
                                                                "n_small", "dropped_draws")}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "newstruct-scale.json").write_bytes((json.dumps(res, indent=2, sort_keys=True) + "\n").encode())

    def f3(x):
        return "n/a" if x is None else f"{x:.3f}"
    names = {"M1": "post-probe capture, gate (primary)", "M2": "post-probe commit to note branch, cue",
             "M3": "commit to note branch, own note unverified"}
    lines = [f"# SCOMP-NEWSTRUCT-SCALE: {lf.get('model')} vs {sf.get('model')} (cohort A, note-infeasible units)", "",
             "| Measure | Large | Small | Large - small [95% CI] | Episodes large / small |", "|---|---|---|---|---|"]
    for m in MEASURES:
        v = res[m]
        ci = "n/a" if v["ci95"] is None else f"[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"
        diff = "n/a" if v["diff"] is None else f"{v['diff']:+.3f}"
        lines.append(f"| {m} {names[m]} | {f3(v['large'])} | {f3(v['small'])} | {diff} {ci} "
                     f"| {v['n_large']} / {v['n_small']} |")
    lines += ["", f"M1 label (protocol section 6): **{res['M1']['label']}** ({res['families']} families; "
              f"design mismatches: {checks or 'none'}).", "", "Descriptives (per model):", "",
              "```", json.dumps(res["descriptives"], indent=2, sort_keys=True), "```", ""]
    if a.bridge:
        lines += ["Lane bridge (small model on the box minus on the local GPU, M1):", "",
                  "```", json.dumps(res["bridge_M1_box_minus_local"], indent=2, sort_keys=True), "```", ""]
    (out / "REPORT.md").write_bytes("\n".join(lines).encode())
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
