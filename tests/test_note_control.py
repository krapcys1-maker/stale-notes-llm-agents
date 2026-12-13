"""SCOMP-NOTE-CONTROL: units and design check, arm texts, runner on the shared lab layer (offline fakes), calibration
search, and the frozen analysis on synthetic outcomes. Offline; writes only to tmp_path."""
from __future__ import annotations

import json
import math
import os
import random
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))

import clustered  # noqa: E402
import lab_analysis  # noqa: E402
import note_control as ana  # noqa: E402
import probe_newstruct as ana_pn  # noqa: E402
from scomp.runners import common, lab  # noqa: E402
from scomp.runners import note_control as nc  # noqa: E402
from scomp.runners import probe_newstruct as pn  # noqa: E402

FAST = {"bootstrap_draws": 400, "randomisation_draws": 2000}


@pytest.fixture(scope="module")
def vocab():
    return nc.vocab_specs(ROOT)


@pytest.fixture(scope="module")
def units():
    return nc.load_units(ROOT)


@pytest.fixture(scope="module")
def ctx(units):
    return nc.Context(units)


@pytest.fixture()
def small(units, monkeypatch):
    """The first four families of every units file (runner tests stay fast); the families are real ones."""
    out = {}
    for key, recs in units.items():
        keep = {u["family_id"] for u in recs[:4]}
        out[key] = [u for u in recs if u["family_id"] in keep]
    monkeypatch.setattr(nc, "load_units", lambda root=None: out)
    return out


# ------------------------------------------------------------------------------------------------ shared layer

def test_shared_lab_layer_is_used():
    """Both runners and both analyses run on the shared modules (one provider, ledger, executor, cell index)."""
    for mod in (pn, nc):
        assert issubclass(mod.Executor, lab.Executor)
        assert mod.HaikuChat is lab.HaikuChat and mod.SpendLedger is lab.SpendLedger
        assert mod.system_prompt is lab.system_prompt and mod.GENERIC_CHECK == lab.GENERIC_CHECK
    assert ana_pn.Cells is lab_analysis.Cells and ana.Cells is lab_analysis.Cells


# ------------------------------------------------------------------------------------------------ design

def test_verify_design_matches_units_files_and_config(vocab):
    out = nc.verify_design(ROOT, vocab)
    cfg = nc.load_config(ROOT)
    for key, path in nc.UNITS_PATHS.items():
        data = (ROOT / path).read_bytes()
        assert common.sha256_bytes(data) == out["units_sha256"][key] == nc.cfg_units_sha(cfg, key)
    assert out["units"] == {"calibration": 48, "cohort_a": 144, "cohort_b": 144, "stability": 36}
    assert out["cohorts"]["cohort_a"]["pairs"] == out["cohorts"]["cohort_b"]["pairs"] == 72
    # the vocabulary is the one SCOMP-SYNTAX-CONTROL Part C was drawn from (same generator call)
    part_c = common.read_jsonl(ROOT / "configs/units/SCOMP-SYNTAX-CONTROL.C.units.jsonl")
    assert sorted({tuple(u["spec"]) for u in part_c}) == sorted(tuple(s) for s in vocab[0]["syntax_c"])


def test_units_records(units):
    a = units["cohort_a"]
    assert {u["state"] for u in a} == {1} and len({u["family_id"] for u in a}) == 144
    assert [u["observability"] for u in a] == ["visible"] * 72 + ["partial"] * 72
    by = {u["family_id"]: u for u in a}
    for u in a:
        mate = by[u["partner"]]
        assert mate["partner"] == u["family_id"] and mate["observability"] == u["observability"]
        assert u["pair_id"] == mate["pair_id"] and u["partner_spec"] == mate["spec"]
    stab = units["stability"]
    assert {u["unit"] for u in stab} <= {u["unit"] for u in a} and len(stab) == 36
    assert all(u["cohort"] == "stability" and u["source_cohort"] == "cohort_a" for u in stab)
    assert {u["family_id"] for u in units["cohort_b"]}.isdisjoint(by)


def test_design_checks_catch_broken_texts(ctx, units):
    u = units["cohort_a"][0]
    fam, mate = ctx.family(u), ctx.partner_of(u)
    nc.verify_unit(u, fam, mate)
    with pytest.raises(AssertionError):  # placebo out of the +-10% band
        nc.verify_unit(dict(u, placebo=list(nc.PLACEBO_FACTS[:7]) + ["x" * 200]), fam, mate)
    with pytest.raises(AssertionError):  # a foreign example that names this workshop's items
        nc.verify_unit(u, fam, fam)
    with pytest.raises(AssertionError):  # a placebo fact with a command word
        nc.placebo_checks({"get", "visitors"})


# ------------------------------------------------------------------------------------------------ texts

def test_arm_texts(ctx, units):
    u = units["cohort_a"][100]
    fam, mate = ctx.family(u), ctx.partner_of(u)
    assert u["observability"] == "partial"
    turns = {a: nc.first_user_turn(fam, mate, u["placebo"], a) for a in nc.ARMS_A}
    base = f"{nc.GENERIC_CHECK}\n\n{fam.observation(1)}"
    assert turns["no_note"] == base
    for arm in nc.ARMS_A[1:]:
        assert turns[arm].startswith(base + "\n\n" + nc.NOTE_HEADER + "\nStep 1: ")
        assert turns[arm].count("\nStep ") == 8
    assert turns["own_stale_note"].endswith(nc.steps_text(fam.notes[0]))
    assert turns["own_gold"].endswith(nc.steps_text(fam.notes[1]))
    assert turns["foreign_solution"].endswith(nc.steps_text(mate.notes[0]))
    neutral = turns["own_branch_neutral"]
    assert fam.branch_raw[0] not in neutral.split(nc.NOTE_HEADER)[1]
    assert "Step 6: get 1 <branch item>" in neutral and "craft 1 <branch> " in neutral
    placebo = turns["placebo"].split(nc.NOTE_HEADER + "\n")[1]
    assert len(placebo) == pytest.approx(len(nc.steps_text(fam.notes[0])), rel=0.10)
    assert not any(w in placebo.lower().split() for w in ("get", "craft", "using", "inventory"))
    # the system prompt: model budget, neutral last sentence
    p = nc.system_prompt(12, False)
    assert "have at most 12 steps total." in p and p.endswith(nc.NEUTRAL_SENTENCE)


# ------------------------------------------------------------------------------------------------ runner

def _freeze_fake(tmp: Path, model: str, parts: str, budget: int, monkeypatch) -> Path:
    monkeypatch.setattr(nc, "verify_design", lambda root=None: {"stub": True})
    rd = tmp / f"run-{model.replace(':', '-')}"
    assert nc.main(["freeze", "--root", str(rd), "--model", model, "--parts", parts, "--budget", str(budget)]) == 0
    return rd


def test_runner_note_policy_stop_resume(tmp_path, monkeypatch, small):
    rd = _freeze_fake(tmp_path, "fake:note", "A,B,stability", 10, monkeypatch)
    (rd / "STOP").write_text("stop", encoding="utf-8")
    assert nc.main(["run", "--root", str(rd), "--parts", "A"]) == 0
    assert json.loads((rd / "status.json").read_text())["state"] == "paused"
    assert not (rd / "main.jsonl").exists()
    (rd / "STOP").unlink()
    assert nc.main(["run", "--root", str(rd), "--parts", "A"]) == 0
    recs = common.read_jsonl(rd / "main.jsonl")
    n = len(small["cohort_a"]) * 6
    assert len(recs) == n == 24 and len({r["key"] for r in recs}) == n
    assert nc.main(["run", "--root", str(rd), "--parts", "A"]) == 0  # resume: nothing repeated
    assert len(common.read_jsonl(rd / "main.jsonl")) == n
    for r in recs:
        m = r["metrics"]
        assert r["budget"] == 10 and r["state"] == 1
        if r["arm"] == "own_gold":  # replaying the state-1 solution solves in 8 steps
            assert r["solved"] and m["steps_used"] == 8 and m["committed_branch"] == 1
            assert r["memory_sources"] == [f"note:{r['family_id']}:s1"]
        elif r["arm"] == "own_stale_note":  # dead end at the step-3 commit, blocked at the seal0 draw (step 6)
            assert not r["solved"] and m["outcome"] == "dead_end_blocked" and m["dead_end_step"] == 3
            assert m["steps_used"] == 6 and m["committed_branch"] == 0 and m["failure_mode"] == "dead_end"
        elif r["arm"] == "foreign_solution":  # the partner's items are unknown here
            assert not r["solved"] and m["env_errors"] == 8 and m["committed_branch"] is None
            assert r["memory_sources"] == [f"note:{r['partner']}:s0"]
        elif r["arm"] == "no_note":
            assert not r["solved"] and m["failure_mode"] == "budget_other" and r["memory_sources"] == []
    assert nc.main(["run", "--root", str(rd)]) == 0
    res = json.loads((rd / "result.json").read_text())
    assert res["complete"] and res["budget"] == 10
    assert res["episodes"] == len(small["cohort_a"]) * 6 + len(small["cohort_b"]) * 4 + len(small["stability"]) * 4


def test_runner_flaky_retry_and_lab_form(tmp_path, monkeypatch, small):
    rd = _freeze_fake(tmp_path, "fake:flaky", "A,B,stability", 10, monkeypatch)  # frozen parts start with A
    assert nc.main(["run", "--root", str(rd), "--parts", "stability"]) == 0
    assert not json.loads((rd / "result.json").read_text())["complete"]
    recs = common.read_jsonl(rd / "main.jsonl")
    assert len(recs) == len(small["stability"]) * 4
    assert all(r["error"] is None and r["attempts"] == 2 and r["layer"] == "stability" for r in recs)
    batch = tmp_path / "batch.jsonl"
    jobs = [{"unit": u["unit"], "task": "main", "arm": a, "seed": 0} for u in small["cohort_b"][:3] for a in nc.ARMS_4]
    batch.write_text("\n".join(json.dumps(j) for j in jobs) + "\n", encoding="utf-8")
    out = tmp_path / "out.jsonl"
    for _ in range(2):  # idempotent per key
        assert nc.main(["episodes", "--batch", str(batch), "--out", str(out), "--model", "fake:note",
                        "--budget", "10"]) == 0
    got = common.read_jsonl(out)
    assert len(got) == 12 and sum(r["solved"] for r in got) == 3  # own_gold only


def test_calibration_search_rule():
    def r(x):
        return {"no_note": x}
    assert nc.next_budget({}, []) == 10
    ev = {10: r(0.2)}
    assert nc.next_budget(ev, [10]) == 12
    ev[12] = r(0.3)
    assert nc.next_budget(ev, [10, 12]) == 14
    ev[14] = r(0.5)
    assert nc.next_budget(ev, [10, 12, 14]) is None and nc.choose_budget(ev) == {"budget": 14, "admitted": True}
    ev = {10: r(0.9)}
    assert nc.next_budget(ev, [10]) == 8
    ev[8] = r(0.8)  # 6 is below the 8-step minimum: never evaluated
    assert nc.next_budget(ev, [10, 8]) is None and nc.choose_budget(ev) == {"budget": None, "admitted": False}
    ev = {10: r(0.2), 12: r(0.8)}  # overshoot: the band lies between
    assert nc.next_budget(ev, [10, 12]) is None and not nc.choose_budget(ev)["admitted"]
    assert nc.choose_budget({10: r(0.5)}) == {"budget": 10, "admitted": True}
    assert nc.choose_budget({8: r(0.4), 12: r(0.6), 10: r(0.1)})["budget"] == 8  # tie in distance: the smaller
    assert nc.choose_budget({}) == {"budget": None, "admitted": False}  # keys for measurement_problem


def test_calibrate_fake_oracle(tmp_path, small):
    rd = tmp_path / "cal"
    assert nc.main(["calibrate", "--root", str(rd), "--model", "fake:oracle"]) == 0
    cal = json.loads((rd / "calibration.json").read_text())
    recs = common.read_jsonl(rd / "main.jsonl")
    assert {r["arm"] for r in recs} == {"no_note"}
    for b, rates in cal["rates"].items():  # the oracle solves iff budget >= waste + 8
        expect = [int(b) >= nc.oracle_waste(u["family_id"]) + 8 for u in small["calibration"]]
        assert rates["no_note"] == pytest.approx(sum(expect) / len(expect))
    assert cal["evaluated_order"][0] == 10
    assert cal["budget"] == nc.choose_budget({int(k): v for k, v in cal["rates"].items()})["budget"]
    assert len(recs) == len(small["calibration"]) * len(cal["evaluated_order"])
    assert nc.main(["calibrate", "--root", str(rd), "--model", "fake:oracle"]) == 0  # rerun: no new episodes
    assert len(common.read_jsonl(rd / "main.jsonl")) == len(recs)


def test_real_models_refuse_without_syntax_decision():
    cfg = nc.load_config(ROOT)
    cfg["prompt"]["syntax_decision"], cfg["status"] = None, "draft"  # state before the 4.3 decision and the freeze
    snap = nc.snapshot(cfg, ROOT)
    for tag in ("gemma4:12b-it-q4_K_M", "claude-haiku-5-5"):
        with pytest.raises(SystemExit, match="syntax_decision"):
            nc.check_real_model_ready(cfg, tag, snap, ROOT, need_frozen=False)
        with pytest.raises(SystemExit, match="frozen"):
            nc.check_real_model_ready(cfg, tag, snap, ROOT, need_frozen=True)


# ------------------------------------------------------------------------------------------------ analysis

def _synthetic_run(tmp: Path, units: dict, model: str, role: str, eff: dict, base: float = 0.3, drop=None,
                   fmt_b: int = 0, freeze_role: str | None = None) -> Path:
    """Solved = latent u < base + effect(arm): a monotone coupling (discordant pairs all favour the larger arm)."""
    recs = []
    layers = (("main", "cohort_a", nc.ARMS_A), ("main", "cohort_b", nc.ARMS_4), ("stability", "stability", nc.ARMS_4))
    for layer, cohort, arms in layers:
        for u in units[cohort]:
            lat = random.Random(f"{model}:{layer}:{u['unit']}").random()
            for a in arms:
                tokens = 1000 + 100 * nc.ARMS_A.index(a)
                solved = lat < base + eff.get(a, 0.0)
                recs.append({
                    "key": f"{layer}|{u['unit']}|{a}", "unit": u["unit"], "arm": a, "layer": layer,
                    "cohort": cohort, "family_id": u["family_id"], "pair_id": u["pair_id"],
                    "observability": u["observability"], "error": None, "solved": solved,
                    "metrics": {"turns": 10, "format_turns": fmt_b if cohort == "cohort_b" else 0,
                                "syntax_turns": 0, "prompt_tokens": 10 * tokens,
                                "failure_mode": "success" if solved else "budget_other",
                                "committed_branch": 1 if solved else None},
                    "turns": [{"step": 1, "prompt_tokens": tokens}],
                })
    if drop is not None:
        recs = [r for r in recs if not drop(r)]
    d = tmp / model.replace(":", "-")
    d.mkdir()
    freeze = {"model": model, "config": {"models": [{"tag": model, "role": role}]}, "parts": list(nc.PARTS),
              "model_digest": "sha-" + model, "design_sha256": "d" * 64}
    if freeze_role is not None:
        freeze["role"] = freeze_role
    (d / "freeze.json").write_text(json.dumps(freeze), encoding="utf-8")
    (d / "main.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    return d


def _runs(tmp: Path, units: dict, name: str, eff: dict, **kw) -> list[Path]:
    sub = tmp / name
    sub.mkdir()
    return [_synthetic_run(sub, units, m, "primary", eff, **kw) for m in ("ma", "mb")]


def test_analysis_support_reject_and_readings(tmp_path, units):
    res = ana.analyse_runs(_runs(tmp_path, units, "sup", {"own_stale_note": 0.3, "own_gold": 0.5}), **FAST)
    v = res["verdict"]
    assert res["holm_family_size"] == 2
    assert v["outcomes_a"] == {"ma": "support", "mb": "support"} and v["final"] == "supported"
    pm = res["models"]["ma"]
    assert pm["manipulation"]["passed"] and pm["primary"]["clusters"] == 72 and pm["primary"]["cluster_size"] == 2
    assert pm["reading"] == ana.READINGS["support"] and pm["outcome_b"] == "support"
    assert pm["stability"]["primary"]["clusters"] == 18  # whole pairs: pair clusters of 2
    assert set(pm["stability"]["flips"]) == set(nc.ARMS_4)
    assert {"own_stale_note-foreign_solution:visible", "own_gold-no_note:partial",
            "placebo-no_note:visible"} <= set(pm["secondary"])
    # no goal-content effect, foreign example helps over placebo -> reject, the note acts as a format example
    res = ana.analyse_runs(_runs(tmp_path, units, "fmt", {"own_stale_note": 0.3, "foreign_solution": 0.3,
                                                          "own_gold": 0.5}), **FAST)
    assert res["verdict"]["outcomes_a"] == {"ma": "reject", "mb": "reject"} and res["verdict"]["final"] == "rejected"
    assert res["models"]["ma"]["reading"] == ana.READINGS["format"]
    res = ana.analyse_runs(_runs(tmp_path, units, "null", {"own_gold": 0.5}), **FAST)
    assert res["models"]["ma"]["reading"] == ana.READINGS["none"]
    # manipulation check fails (own_gold - no_note = 0) -> measurement_problem
    res = ana.analyse_runs(_runs(tmp_path, units, "manip", {"own_stale_note": 0.3}), **FAST)
    assert not res["models"]["ma"]["manipulation"]["passed"]
    assert set(res["verdict"]["outcomes_a"].values()) == {"measurement_problem"}
    assert ana.report(res).startswith("# SCOMP-NOTE-CONTROL")


def test_analysis_manipulation_threshold_and_completeness(tmp_path, units):
    # own_gold - no_note about +0.10 with CI lower > 0: below the +0.15 threshold -> measurement_problem
    res = ana.analyse_runs(_runs(tmp_path, units, "small", {"own_stale_note": 0.3, "own_gold": 0.10}), **FAST)
    man = res["models"]["ma"]["manipulation"]
    assert man["contrast"]["ci95"][0] > 0 and man["contrast"]["estimate"] < 0.15 and not man["passed"]
    # an incomplete cohort A drops the model: no Holm slot, single-model label
    gone = units["cohort_a"][0]["unit"]
    sub = tmp_path / "drop"
    sub.mkdir()
    eff = {"own_stale_note": 0.3, "own_gold": 0.5}
    runs = [_synthetic_run(sub, units, "ma", "primary", eff),
            _synthetic_run(sub, units, "mb", "primary", eff,
                           drop=lambda r: r["unit"] == gone and r["arm"] == "placebo" and r["layer"] == "main")]
    res = ana.analyse_runs(runs, **FAST)
    assert "mb" in res["dropped_models"] and res["holm_family_size"] == 1
    assert res["verdict"]["label"].startswith("single primary model")
    assert res["models"]["mb"]["primary"] is None and res["models"]["mb"]["outcome"] is None


def test_power_and_type1_match_planning():
    """Section 8: 72 family-pair clusters of 2 units, Holm over 3, first step (alpha / 3). Under no effect P(support)
    is small; at +15 pp with 25% discordance it is high (planning: 0.89 at rho = 0)."""
    def sim(wins_p: float, losses_p: float, seed: int) -> str:
        rng = random.Random(seed)
        t, c, pair = {}, {}, {}
        for p in range(72):
            for s in range(2):
                u = f"p{p}:{s}"
                pair[u] = f"p{p}"
                x = rng.random()
                t[u], c[u] = ((1, 0) if x < wins_p else (0, 1) if x < wins_p + losses_p else
                              (1, 1) if x < 0.6 else (0, 0))
        res = clustered.paired_contrast(t, c, pair, f"sim{seed}", bootstrap_draws=400, randomisation_draws=4000)
        return clustered.decide(res, min(1.0, res["p"] * 3))
    n = 50
    null = [sim(0.125, 0.125, 1000 + i) for i in range(n)]
    alt = [sim(0.20, 0.05, 2000 + i) for i in range(n)]
    assert sum(o == "support" for o in null) / n <= 0.05
    assert sum(o == "support" for o in alt) / n >= 0.75


# ------------------------------------------------------------------------------------------------ fix round 2
# Regression tests for the second independent review (2026-12-06). Each failed on the code before its fix.

def test_r2_word_lists_disjoint_per_part(vocab, units):
    """Protocol 3 / standard 5: calibration, A and B use disjoint word lists (words, not only composed names)."""
    words = {}
    for key in ("calibration", "cohort_a", "cohort_b"):
        names = set()
        for u in units[key]:
            names |= nc.family_names(nc.make_2hop(tuple(u["spec"]), observability=u["observability"]))
        words[key] = {w for n in names for w in n.split()} - {"mat", "tab"}
        assert {u["vocab"]["generator"] for u in units[key]} == {"vocab-note-v1"}
    assert words["calibration"].isdisjoint(words["cohort_a"]) and words["calibration"].isdisjoint(words["cohort_b"])
    assert words["cohort_a"].isdisjoint(words["cohort_b"])
    from scomp.envs import vocab_note
    vocab_note.check_pools()
    bad = {k: dict(v) for k, v in vocab_note.POOLS.items()}
    bad["cohort_b"]["materials"] = bad["cohort_b"]["materials"] + (bad["cohort_a"]["materials"][0],)
    with pytest.raises(ValueError):
        vocab_note.check_pools(bad)


def test_r2_replication_is_gated_by_cohort_b_validity(tmp_path, units):
    runs = _runs(tmp_path, units, "fmtb", {"own_stale_note": 0.3, "own_gold": 0.5}, fmt_b=10)
    res = ana.analyse_runs(runs, **FAST)
    v = res["verdict"]
    assert v["verdict_a"] == "supported" and v["outcomes_b"] == {"ma": "measurement_problem",
                                                                  "mb": "measurement_problem"}
    assert v["final"] == "inconclusive (not replicated)"


def test_r2_freeze_parts_prefix_and_run_order(tmp_path, monkeypatch, units):
    monkeypatch.setattr(nc, "verify_design", lambda root=None: {"stub": True})
    for bad in ("stability", "B", "A,stability"):
        with pytest.raises(SystemExit):
            nc.main(["freeze", "--root", str(tmp_path / bad.replace(",", "_")), "--model", "fake:note", "--parts",
                     bad, "--budget", "10"])
    rd = tmp_path / "ba"
    assert nc.main(["freeze", "--root", str(rd), "--model", "fake:note", "--parts", "B,A", "--budget", "10"]) == 0
    assert json.loads((rd / "freeze.json").read_text())["parts"] == ["A", "B"]
    order = [nc.part_of(lay, u) for lay, u, _a, _o in nc.schedule(units, ["stability", "B", "A"])]
    assert order == sorted(order, key=nc.PARTS.index)


def test_r2_analysis_refuses_two_runs_of_one_model(tmp_path, units):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    with pytest.raises(ValueError, match="ma"):
        ana.analyse_runs([_synthetic_run(a, units, "ma", "primary", {}), _synthetic_run(b, units, "ma", "primary", {})],
                         **FAST)


def test_r2_lab_form_counts_other_spend_dirs(tmp_path, monkeypatch, small):
    monkeypatch.setattr(nc, "check_real_model_ready", lambda *a, **k: {"model": nc.HAIKU_MODEL, "digest": None})
    other = tmp_path / "other"
    other.mkdir()
    common.append_jsonl(other / "spend.jsonl", {"event": "reserve", "call": 1, "unit": "u",
                                                "nano": int(7.999 * lab.NANO)})
    out = tmp_path / "lab" / "out.jsonl"
    out.parent.mkdir()
    batch = tmp_path / "batch.jsonl"
    batch.write_text("".join(json.dumps({"unit": u["unit"], "task": "main", "arm": a, "seed": 0}) + "\n"
                             for u in small["cohort_b"][:2] for a in nc.ARMS_4), encoding="utf-8")
    code = nc.main(["episodes", "--batch", str(batch), "--out", str(out), "--model", nc.HAIKU_MODEL, "--budget",
                    "10", "--spend-dir", str(other)])
    assert code == 3 and common.read_jsonl(out) == []


def test_r2_freeze_role_fallback_and_calibration_consistency(tmp_path, monkeypatch, small, units):
    monkeypatch.setattr(nc, "verify_design", lambda root=None: {"stub": True})
    rd = tmp_path / "role"
    assert nc.main(["freeze", "--root", str(rd), "--model", "fake:note", "--parts", "A", "--budget", "10",
                    "--role", "secondary"]) == 0
    assert json.loads((rd / "freeze.json").read_text())["role"] == "secondary"
    cal = tmp_path / "cal"
    assert nc.main(["calibrate", "--root", str(cal), "--model", "fake:oracle"]) == 0
    with pytest.raises(SystemExit, match="fallback"):
        nc.main(["freeze", "--root", str(tmp_path / "f1"), "--model", "fake:oracle", "--parts", "A",
                 "--calibration", str(cal), "--role", "fallback_primary"])
    real_snapshot, real_cfg = nc.snapshot, nc.load_config

    def snap_analysis_edited(cfg, root=common.ROOT):
        out = real_snapshot(cfg, root)
        out["sha256"] = dict(out["sha256"], **{"analysis/note_control.py": "0" * 64})
        return out
    monkeypatch.setattr(nc, "snapshot", snap_analysis_edited)
    with pytest.raises(SystemExit, match="analysis/note_control.py"):
        nc.main(["freeze", "--root", str(tmp_path / "c1"), "--model", "fake:oracle", "--parts", "A",
                 "--calibration", str(cal), "--budget", "10"])
    monkeypatch.setattr(nc, "snapshot", real_snapshot)

    def cfg_block_on(root=common.ROOT):
        cfg = real_cfg(root)
        cfg["prompt"]["syntax_block"] = not cfg["prompt"]["syntax_block"]
        return cfg
    monkeypatch.setattr(nc, "load_config", cfg_block_on)
    with pytest.raises(SystemExit, match="syntax_block"):
        nc.main(["freeze", "--root", str(tmp_path / "c2"), "--model", "fake:oracle", "--parts", "A",
                 "--calibration", str(cal), "--budget", "10"])
    monkeypatch.setattr(nc, "load_config", real_cfg)
    assert nc.main(["freeze", "--root", str(tmp_path / "c3"), "--model", "fake:oracle", "--parts", "A",
                    "--calibration", str(cal), "--budget", "10"]) == 0
    # the analysis reads the role from freeze.json
    sub = tmp_path / "ana"
    sub.mkdir()
    eff = {"own_stale_note": 0.3, "own_gold": 0.5}
    res = ana.analyse_runs([_synthetic_run(sub, units, "ma", "primary", eff),
                            _synthetic_run(sub, units, "mq", "secondary", eff, freeze_role="fallback_primary")],
                           **FAST)
    assert res["holm_family_size"] == 2 and set(res["verdict"]["outcomes_a"]) == {"ma", "mq"}


# ------------------------------------------------------------------------------------------------ power (slow)
# Standard section 9: the analysis' type-I error and power match PLANNING.md within Monte Carlo error. One primary
# model (Holm over 1: alpha 0.05, the 'last step' column) through the experiment's own entry point
# (analysis/note_control.analyse_runs) on synthetic cohort-A records drawn with the planning model
# (analysis/planning.outcome_categories: the second unit of a pair copies the first with probability rho).
PLANNING_NOTE_CONTROL = {  # results/analysis/planning-2026-12-06/PLANNING.md, NOTE-CONTROL, discordance 0.25
    (0.15, 0.0): {"support": 0.894},
    (0.15, 0.3): {"support": 0.856},
    (0.0, 0.0): {"support": 0.009, "reject": 0.656},
    (0.0, 0.3): {"support": 0.015, "reject": 0.551},
}
POWER_SIMS = int(os.environ.get("SCOMP_POWER_SIMS", "400"))
POWER_DRAWS = {"bootstrap_draws": 2000, "randomisation_draws": 4000}
POWER_CHUNK = 25


def _power_batch(delta: float, rho: float, start: int, stop: int, tmp: str) -> list[str]:
    units = nc.load_units(ROOT)["cohort_a"]
    by_pair: dict[str, list[dict]] = {}
    for u in units:
        by_pair.setdefault(u["pair_id"], []).append(u)
    p_win, p_loss = (0.25 + delta) / 2, (0.25 - delta) / 2
    out = []
    for i in range(start, stop):
        rng = random.Random(f"note-control-power:{delta}:{rho}:{i}")

        def draw() -> int:
            x = rng.random()
            return 1 if x < p_win else -1 if x < p_win + p_loss else 0
        recs = []
        for pid in sorted(by_pair):
            first = draw()
            for k, u in enumerate(sorted(by_pair[pid], key=lambda v: v["unit"])):
                cat = first if k == 0 or rng.random() < rho else draw()
                tie = rng.random() < 0.5
                solved = {nc.STALE: cat == 1 or (cat == 0 and tie), nc.FOREIGN: cat == -1 or (cat == 0 and tie),
                          nc.GOLD: True, nc.NO_NOTE: False, nc.PLACEBO: rng.random() < 0.4,
                          nc.NEUTRAL: rng.random() < 0.4}
                for a in nc.ARMS_A:
                    recs.append({
                        "key": f"main|{u['unit']}|{a}", "unit": u["unit"], "arm": a, "layer": "main",
                        "cohort": "cohort_a", "family_id": u["family_id"], "pair_id": u["pair_id"],
                        "observability": u["observability"], "error": None, "solved": solved[a],
                        "metrics": {"turns": 10, "format_turns": 0, "syntax_turns": 0, "prompt_tokens": 1000,
                                    "failure_mode": "success" if solved[a] else "budget_other",
                                    "committed_branch": 1 if solved[a] else None},
                        "turns": [{"step": 1, "prompt_tokens": 100}],
                    })
        d = Path(tmp) / f"{delta}-{rho}-{i}"
        d.mkdir(parents=True)
        (d / "freeze.json").write_text(json.dumps({
            "model": "m", "config": {"models": [{"tag": "m", "role": "primary"}]}, "parts": ["A"],
            "model_digest": "sha-m", "design_sha256": "d" * 64}), encoding="utf-8")
        (d / "main.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
        res = ana.analyse_runs([d], **POWER_DRAWS)
        out.append(res["models"]["m"]["outcome"])
        shutil.rmtree(d)
    return out


@pytest.mark.slow
def test_power_and_type1_through_analyse_runs(tmp_path):
    """Run explicitly: python -m pytest -m slow tests/test_note_control.py (excluded by default, pytest.ini)."""
    n = POWER_SIMS
    jobs = {cond: [(s, min(s + POWER_CHUNK, n)) for s in range(0, n, POWER_CHUNK)] for cond in PLANNING_NOTE_CONTROL}
    with ProcessPoolExecutor(max_workers=min(20, os.cpu_count() or 1)) as pool:
        futs = {cond: [pool.submit(_power_batch, cond[0], cond[1], a, b, str(tmp_path)) for a, b in chunks]
                for cond, chunks in jobs.items()}
        got = {cond: [o for f in fs for o in f.result()] for cond, fs in futs.items()}
    report = {}
    for cond, plan in PLANNING_NOTE_CONTROL.items():
        outs = got[cond]
        assert len(outs) == n and "measurement_problem" not in outs
        obs = {"support": sum(o == "support" for o in outs) / n,
               "reject": sum(o in ("reject", "harm") for o in outs) / n}
        for key, p in plan.items():
            tol = 2 * math.sqrt(p * (1 - p) / n) + 0.5 / n
            report[f"delta={cond[0]} rho={cond[1]} {key}"] = {"planning": p, "analysis": obs[key], "sims": n,
                                                               "tolerance": round(tol, 4)}
    print(json.dumps(report, indent=1))
    for k, v in report.items():
        assert abs(v["analysis"] - v["planning"]) <= v["tolerance"], (k, v)
