"""SCOMP-NEWSTRUCT-CONFIRM-LOCAL runner and analysis: cohort-B units and their freshness in the raw data, the schedule
(five arms at both levels), freeze/run/STOP/resume with a fake policy, the run-time design-hash refusal, the lab form,
the model plan check against the cited calibrations, and the analysis rules (L5 sign, Holm, completeness, H23).
Offline; writes only to tmp_path."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from scomp.runners import common
from scomp.runners import newstruct_budget as nb
from scomp.runners import newstruct_confirm_local as ncl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
FAST = {"bootstrap_draws": 200, "randomisation_draws": 1000}
MODELS = ("gemma4:12b-it-q4_K_M", "qwen3.5:9b-q4_K_M")


@pytest.fixture(scope="module")
def units():
    return ncl.load_units(ROOT)


@pytest.fixture()
def stub_design(monkeypatch):
    monkeypatch.setattr(ncl, "verify_design", lambda root=None: {"stub": True})


def test_design_verifies():
    d = ncl.verify_design(ROOT)
    assert d["families"] == 96 and d["units"] == 288 and d["records"] == 2880
    assert d["budgets_by_d_s2"] == {ncl.CAL: {"d3": 11, "d4": 13, "d5": 15}, ncl.GEN: {"d3": 17, "d4": 19, "d5": 21}}
    cfg = ncl.load_config(ROOT)
    assert cfg["units"]["sha256"] == d["units_sha256"] and cfg["status"] in ("draft", "frozen")
    assert [m["tag"] for m in cfg["models"]] == list(MODELS)


def test_config_decoding_and_calibration_equal_budget_experiments():
    """Decoding, digests, s_cal and calibrations as in the frozen SCOMP-NEWSTRUCT-BUDGET config."""
    mine, budget = ncl.load_config(ROOT), nb.load_config(ROOT)
    for tag in MODELS:
        a, b = nb.model_config(mine, tag), nb.model_config(budget, tag)
        assert a["digest"] == b["digest"] and a["provider"] == "ollama"
        for k in ("temperature", "num_ctx", "num_predict", "budget_s", "calibration"):
            assert a["params"][k] == b["params"][k], (tag, k)
        assert nb.options_for(mine, tag) == nb.options_for(budget, tag)
        assert ncl.model_s(mine, tag, None, ROOT) == 2  # the cited calibration admits the model at s = 2


def cohort_b_uses(raw: Path, units: list[dict]) -> tuple[int, list[str]]:
    """Records of earlier runs of these models on cohort-B units under `raw`, and the problems: none,
    generic_check or the symmetric arm, or an equalised budget level. This experiment's own records are skipped."""
    ids = {u["unit"] for u in units}
    n, bad = 0, []
    for main in raw.glob("*/main.jsonl"):
        for r in common.read_jsonl(main):
            if r.get("experiment_id") == ncl.EXPERIMENT_ID or r.get("model") not in MODELS or r.get("unit") not in ids:
                continue
            n += 1
            if r.get("arm") in (ncl.NONE, ncl.GENERIC, ncl.SYMMETRIC) or r.get("level") in ncl.LEVELS:
                bad.append(f"{main}: {r.get('key')}")
    return n, bad


def test_symmetric_none_and_generic_never_ran_on_cohort_b(units):
    """Freshness read in the raw data: no earlier run of these models has none, generic_check or the symmetric arm
    on a cohort-B unit, or an equalised budget level on it; cohort B did run in SCOMP-PROBE-NEWSTRUCT part B."""
    n, bad = cohort_b_uses(ROOT / "results" / "raw", units)
    assert n > 0 and bad == []


def test_freshness_check_skips_this_experiments_own_records(tmp_path, units):
    u = units[0]
    for name, exp in (("own", ncl.EXPERIMENT_ID), ("other", "SCOMP-OTHER")):
        path = tmp_path / name / "main.jsonl"
        path.parent.mkdir()
        rec = {"experiment_id": exp, "model": MODELS[0], "unit": u["unit"], "arm": ncl.NONE, "level": ncl.GEN,
               "key": f"gen|{u['unit']}|none"}
        path.write_text(json.dumps(rec) + chr(10), encoding="utf-8")
    n, bad = cohort_b_uses(tmp_path, units)
    assert n == 1 and len(bad) == 1 and "other" in bad[0]


def test_run_refuses_another_ollama_host(tmp_path, monkeypatch, stub_design):
    rd = _freeze_fake(tmp_path)
    fz = json.loads((rd / "freeze.json").read_text())
    fz["lane"] = {"ollama_host": "http://127.0.0.1:11435", "lane_note": "test"}
    (rd / "freeze.json").write_text(json.dumps(fz), encoding="utf-8")
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    with pytest.raises(SystemExit, match="ollama_host"):
        ncl.main(["run", "--root", str(rd)])
    assert not (rd / "main.jsonl").exists()
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11435/")
    assert ncl.main(["run", "--root", str(rd)]) == 0  # same host (trailing slash ignored): runs


def test_schedule_runs_five_arms_at_both_levels_in_unit_groups(units):
    sched = ncl.schedule(units, ["L"])
    assert len(sched) == ncl.RECORDS
    groups: list[tuple] = []
    for lv, u, a, _o in sched:
        assert u["level"] == lv and u["part"] == "L" and a in ncl.ARMS
        if not groups or groups[-1] != (lv, u["unit"]):
            groups.append((lv, u["unit"]))
    assert len(groups) == len(set(groups)) == 2 * len(units)
    with pytest.raises(SystemExit):
        ncl.schedule(units, ["Q"])


def _freeze_fake(tmp: Path) -> Path:
    rd = tmp / "run-fake"
    assert ncl.main(["freeze", "--root", str(rd), "--model", "fake:oracle", "--s", "2", "--per-cell", "1"]) == 0
    return rd


def test_fake_run_stops_resumes_and_records(tmp_path, stub_design):
    rd = _freeze_fake(tmp_path)
    fz = json.loads((rd / "freeze.json").read_text())
    assert len(fz["families"]) == 6 and fz["budget_s"] == 2
    (rd / "STOP").write_text("stop", encoding="utf-8")
    assert ncl.main(["run", "--root", str(rd)]) == 0
    assert not (rd / "main.jsonl").exists()
    (rd / "STOP").unlink()
    assert ncl.main(["run", "--root", str(rd)]) == 0
    recs = common.read_jsonl(rd / "main.jsonl")
    assert len(recs) == 6 * 30 and len({r["key"] for r in recs}) == 180
    for r in recs:
        assert r["error"] is None and r["experiment_id"] == ncl.EXPERIMENT_ID and r["part"] == "L"
        assert r["unit_set"] == ncl.UNIT_SET and r["cohort"] == "cohort_b"
        assert r["budget"] == 2 * r["d"] + 3 + (2 if r["level"] == ncl.CAL else 8)
    assert ncl.main(["run", "--root", str(rd)]) == 0 and len(common.read_jsonl(rd / "main.jsonl")) == 180


def test_run_refuses_a_changed_design(tmp_path, monkeypatch, stub_design):
    rd = _freeze_fake(tmp_path)
    monkeypatch.setattr(ncl, "verify_design", lambda root=None: {"stub": "changed"})
    with pytest.raises(SystemExit, match="design hash"):
        ncl.main(["run", "--root", str(rd)])
    assert not (rd / "main.jsonl").exists()


def test_api_models_are_refused(tmp_path, stub_design):
    with pytest.raises(SystemExit, match="not in the config|local models only"):
        ncl.main(["freeze", "--root", str(tmp_path / "x"), "--model", nb.lab.HAIKU_MODEL])


def test_lab_form(tmp_path, units):
    u = units[0]
    batch = tmp_path / "batch.jsonl"
    lines = [{"unit": u["unit"], "task": lv, "arm": a, "seed": 0} for lv in ncl.LEVELS for a in (ncl.NONE,
                                                                                                ncl.SYMMETRIC)]
    batch.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    out = tmp_path / "out" / "episodes.jsonl"
    out.parent.mkdir()
    args = ["episodes", "--batch", str(batch), "--out", str(out), "--model", "fake:oracle", "--s", "2"]
    assert ncl.main(args) == 0 and len(common.read_jsonl(out)) == 4
    assert ncl.main(args) == 0 and len(common.read_jsonl(out)) == 4
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"unit": u["unit"], "task": ncl.GEN, "arm": "probe_first_cue", "seed": 0}) + "\n",
                   encoding="utf-8")
    assert ncl.main(["episodes", "--batch", str(bad), "--out", str(out), "--model", "fake:oracle", "--s", "2"]) == 2


# ------------------------------------------------------------------------------------------------ analysis

def _synthetic(units, n_fam: int, harm: bool = True, sym_good: bool = True):
    """Every (level, arm) record of the first n_fam families with preset outcomes: in stale units symmetric and
    generic_check succeed (symmetric fails if not sym_good), none, gate and the own note fail (the own note
    succeeds if not harm); feasible units all succeed."""
    fams = sorted({u["family_id"] for u in units})[:n_fam]
    recs = []
    for u in ncl.run_units(units, fams):
        stale = u["state"] != "feasible"
        for lv in ncl.LEVELS:
            for a in ncl.ARMS:
                good = (not stale or a == ncl.GENERIC or (a == ncl.SYMMETRIC and sym_good)
                        or (a == ncl.OWN_NOTE and not harm))
                recs.append({"unit": u["unit"], "layer": lv, "level": lv, "arm": a, "cohort": "cohort_b",
                             "experiment_id": ncl.EXPERIMENT_ID, "key": nb.episode_key(lv, u["unit"], a),
                             "solved": good, "error": None, "turns": [], "copied_from": None, "budget": 17,
                             "metrics": {"outcome": "solved" if good else "dead_end", "live_turns": 0,
                                         "steps_used": 10, "probes": 1},
                             "_dec": {"correct_commit": good, "capture": False, "rn_short_before_commit": False,
                                      "context_overflow_turns": 0, "outcome_class": "solved" if good else "dead_end",
                                      "steps_to_success": 10 if good else None, "success": good}})
    return {"model": MODELS[0], "families": fams, "design_sha256": "x", "model_digest": None}, recs


def _analyse(monkeypatch, freeze, recs):
    import newstruct_confirm_local as acl
    monkeypatch.setattr(acl.Families, "outcomes", lambda self, r: r["_dec"])
    return acl.analyse(freeze, recs, [], None, FAST, None)


def test_l5_sign_holm_and_h23_on_synthetic_records(units, monkeypatch):
    import newstruct_confirm_local as acl
    freeze, recs = _synthetic(units, 12)
    out = _analyse(monkeypatch, freeze, recs)
    l5 = out["primary"]["L5"]
    assert (l5["treatment"], l5["control"]) == (ncl.GENERIC, ncl.OWN_NOTE)
    assert l5["estimate"] == pytest.approx(1.0) and l5["decision"] == "support"  # harm = positive L5
    assert out["labels"]["L1"] == out["labels"]["L3"] == "support" and out["H23"] == "supported"
    ps = {k: v["p"] for k, v in out["primary"].items()}
    holm = acl.clustered.holm(ps)
    for k in ps:
        assert out["primary"][k]["p_holm"] == pytest.approx(holm[k]) and holm[k] >= ps[k]
    freeze, recs = _synthetic(units, 12, harm=False, sym_good=False)
    out = _analyse(monkeypatch, freeze, recs)
    assert out["primary"]["L5"]["estimate"] == pytest.approx(0.0) and out["H23"] == "rejected"


def test_incomplete_run_uses_complete_families_or_is_a_measurement_problem(units, monkeypatch):
    freeze, recs = _synthetic(units, 12)
    drop = next(r["unit"] for r in recs if r["unit"].endswith("infeasible_visible"))
    out = _analyse(monkeypatch, freeze, [r for r in recs if not (r["unit"] == drop and r["layer"] == ncl.CAL)])
    assert out["completeness"]["incomplete_units"] == [drop] and out["completeness"]["complete_families"] == 11
    assert out["units"] == 33 and out["H23"] == "supported"
    keep = {u["unit"] for u in ncl.run_units(units, freeze["families"][:6])}
    out = _analyse(monkeypatch, freeze, [r for r in recs if r["unit"] in keep])
    assert set(out["labels"].values()) == {"measurement_problem"} and out["H23"] == "measurement_problem"


def test_h23_over_models():
    import newstruct_confirm_local as acl
    assert acl.h23_overall({"a": "supported", "b": "supported"}) == "supported"
    assert acl.h23_overall({"a": "supported", "b": "inconclusive"}) == "partially_supported"
    assert acl.h23_overall({"a": "supported", "b": "rejected"}) == "inconclusive"
    assert acl.h23_overall({"a": "rejected", "b": "rejected"}) == "rejected"
    assert acl.h23_model({"L1": "support", "L3": "ceiling"}) == "inconclusive"
    assert acl.h23_model({"L1": "support", "L3": None}) == "measurement_problem"
