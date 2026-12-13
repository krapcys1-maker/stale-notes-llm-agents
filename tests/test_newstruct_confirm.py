"""SCOMP-NEWSTRUCT-CONFIRM runner and analysis: fresh cohort-B units, the schedule (five arms at both levels), the
cost sizing from the Haiku ledgers and the cap refusal at freeze, freeze/run/STOP/resume with a fake policy, the
Claude Haiku lane through a fake Anthropic client and its ledger, the lab form, and the per-cell validity rule of the
analysis. Offline; writes only to tmp_path."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scomp.envs import workshop_hard as wh
from scomp.runners import common
from scomp.runners import newstruct_budget as nb
from scomp.runners import newstruct_confirm as nc

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
FAST = {"bootstrap_draws": 200, "randomisation_draws": 1000}
HAIKU = nb.lab.HAIKU_MODEL


@pytest.fixture(scope="module")
def units():
    return nc.load_units(ROOT)


@pytest.fixture()
def one_family(monkeypatch):
    """Every freeze selects only the first family of the seeded subset (3 units, 30 episodes)."""
    orig = nc.select_families
    monkeypatch.setattr(nc, "select_families", lambda us, per_cell: orig(us, per_cell)[:1])
    monkeypatch.setattr(nc, "verify_design", lambda root=None: {"stub": True})


def test_design_verifies_and_units_are_fresh():
    d = nc.verify_design(ROOT)
    assert d["families"] == 96 and d["units"] == 288 and d["records_all_families"] == 2880
    assert d["units_file"].endswith("H5.B.units.jsonl")
    assert d["budgets_by_d"] == {nc.CAL: {"d9": 24, "d10": 26, "d11": 28}, nc.GEN: {"d9": 31, "d10": 33, "d11": 35}}
    cfg = nc.load_config(ROOT)
    assert cfg["units"]["sha256"] == d["units_sha256"] and cfg["status"] in ("draft", "frozen")


def cohort_b_uses(raw: Path, units: list[dict]) -> tuple[int, list[str]]:
    """Records of earlier Haiku runs on HARD units (unit id `H<level>:...`) under `raw`, and the problems: a cohort-B
    unit or family, or a cohort other than calibration / cohort A. This experiment's own records (and its V2 repeat's) are skipped."""
    ids = {u["unit"] for u in units} | {u["family_id"] for u in units}
    n, bad = 0, []
    for main in raw.glob("*haiku*/main.jsonl"):
        for r in common.read_jsonl(main):
            if r.get("experiment_id") in (nc.EXPERIMENT_ID, "SCOMP-NEWSTRUCT-CONFIRM-V2"):  # this experiment and its repeat
                continue
            if r.get("unit") in ids or r.get("family_id") in ids:
                bad.append(f"{main}: {r.get('unit')}")
            if re.match(r"H\d:", str(r.get("unit", ""))):
                n += 1
                if r.get("cohort") not in ("calibration", "cohort_a"):
                    bad.append(f"{main}: cohort {r.get('cohort')}")
    return n, bad


def test_no_haiku_run_used_cohort_b(units):
    """Freshness against the raw data: no earlier Haiku run holds a cohort-B unit or family."""
    n, bad = cohort_b_uses(ROOT / "results" / "raw", units)
    assert n > 0 and bad == []


def test_freshness_check_skips_this_experiments_own_records(tmp_path, units):
    u = units[0]
    own = tmp_path / "scomp-newstruct-confirm-haiku-x" / "main.jsonl"
    other = tmp_path / "scomp-other-haiku-x" / "main.jsonl"
    for path, exp in ((own, nc.EXPERIMENT_ID), (other, "SCOMP-OTHER")):
        path.parent.mkdir()
        path.write_text(json.dumps({"experiment_id": exp, "unit": u["unit"], "family_id": u["family_id"],
                                    "cohort": "cohort_b"}) + "\n", encoding="utf-8")
    n, bad = cohort_b_uses(tmp_path, units)
    assert n == 1 and len(bad) == 2 and all("scomp-other-haiku-x" in b for b in bad)


def test_schedule_runs_five_arms_at_both_levels_in_unit_groups(units):
    fams = nc.select_families(units, 1)
    pool = nc.run_units(units, fams)
    sched = nc.schedule(pool, ["Q"])
    assert len(fams) == len({u["cell"] for u in units}) and len(sched) == len(pool) * 10
    groups: list[tuple] = []
    for lv, u, a, _o in sched:
        assert u["level"] == lv and u["part"] == "Q" and a in nc.ARMS
        if not groups or groups[-1] != (lv, u["unit"]):
            groups.append((lv, u["unit"]))
    assert len(groups) == len(set(groups)) == len(pool) * 2  # each (level, unit) one consecutive group
    assert nc.select_families(units, 3)[:0] == [] and set(nc.select_families(units, 2)) <= set(
        nc.select_families(units, 3))
    with pytest.raises(SystemExit):
        nc.schedule(pool, ["G"])


def _sources(used: list[dict], usd_per_turn: float = 0.001, turns: int = 20) -> dict:
    """Fake cost sources: per level, one solved and one unsolved record of every (state, measured arm)."""
    out = {}
    first = {st: next(u for u in used if u["state"] == st) for st in wh.STATES}
    for lv in nc.LEVELS:
        recs = []
        for st, u in first.items():
            for a in nc.MEASURED_ARMS:
                recs.append({"unit": u["unit"], "arm": a, "state": st, "solved": True, "error": None,
                             "turns": [{}] * turns})
                recs.append({"unit": u["unit"], "arm": a, "state": st, "solved": False, "error": None,
                             "turns": [{}] * 5})
        out[lv] = {"dir": f"fake-{lv}", "usd_per_turn": usd_per_turn, "records": recs}
    return out


def test_sizing_prices_unsolved_at_the_whole_budget_and_symmetric_at_the_largest_arm(units):
    used = nc.read_jsonl(ROOT / nc.USED_UNITS_PATH)
    src = _sources(used)
    s = nc.size(src, 60.0, 1, used, units)
    budgets = {lv: {st: nb.budget_of(nb.leveled(next(u for u in used if u["state"] == st), lv), 1)
                    for st in wh.STATES} for lv in nc.LEVELS}
    per_family = sum(0.001 * (20 + budgets[lv][st]) / 2 for lv in nc.LEVELS for st in wh.STATES) * len(nc.ARMS)
    assert s["per_family_usd"] == pytest.approx(per_family)
    cells = len({u["cell"] for u in units})
    fits = [m for m in nc.PER_CELL_OPTIONS if m * cells * per_family * nc.MARGIN <= min(60.0, nc.SIZING_TARGET_USD)]
    assert s["per_cell"] == (max(fits) if fits else None)
    assert nc.size(src, 0.01, 1, used, units)["per_cell"] is None
    with pytest.raises(SystemExit, match="no cost records"):
        nc.size({lv: dict(v, records=v["records"][2:]) for lv, v in src.items()}, 60.0, 1, used, units)


def _freeze_haiku(rd: Path, monkeypatch, usd_per_turn: float, extra: list[str] = ()) -> int:
    monkeypatch.setattr(nb.lab.HaikuChat, "spacing_s", 0.0)
    monkeypatch.setattr(nc.lab, "check_real_model_ready", lambda *a, **k: {"model": HAIKU, "digest": None})
    used = nc.read_jsonl(ROOT / nc.USED_UNITS_PATH)
    src = _sources(used, usd_per_turn)
    monkeypatch.setattr(nc, "cost_source", lambda d, model: src["cal" if "hard-haiku" in str(d) else "gen"])
    return nc.main(["freeze", "--root", str(rd), "--model", HAIKU, *extra])


def test_freeze_refuses_when_the_cap_would_be_exceeded(tmp_path, monkeypatch, one_family):
    with pytest.raises(SystemExit, match="no families-per-cell fits"):
        _freeze_haiku(tmp_path / "too-dear", monkeypatch, usd_per_turn=5.0)
    assert not (tmp_path / "too-dear" / "freeze.json").exists()
    prior = tmp_path / "prior"
    prior.mkdir()
    led = nb.SpendLedger(prior / "spend.jsonl", 100.0)
    led.reserve("u", 59_990_000_000)  # 59.99 USD booked by an earlier directory of this experiment
    with pytest.raises(SystemExit, match="no families-per-cell fits"):
        _freeze_haiku(tmp_path / "after-prior", monkeypatch, 0.0001, ["--spend-dir", str(prior)])


def test_haiku_run_books_the_ledger_and_writes_confirm_records(tmp_path, monkeypatch, one_family):
    from test_newstruct_budget import _client, _Messages
    rd = tmp_path / "run-haiku"
    assert _freeze_haiku(rd, monkeypatch, 0.0005) == 0
    fz = json.loads((rd / "freeze.json").read_text())
    assert fz["experiment_id"] == nc.EXPERIMENT_ID and fz["units_set"] == nc.UNIT_SET and fz["budget_s"] == 1
    assert fz["api_cap_usd"] == pytest.approx(60.0) and fz["sizing"]["per_cell"] == 16 and len(fz["families"]) == 1
    pool = nc.run_units(nc.load_units(ROOT), fz["families"])
    msgs = _Messages(nb.Context({"run": pool}))
    assert nc.cmd_run(SimpleNamespace(root=str(rd), parts="", client=_client(msgs))) == 0
    recs = common.read_jsonl(rd / "main.jsonl")
    assert len(recs) == 30 and len({r["key"] for r in recs}) == 30
    for r in recs:
        assert r["error"] is None and r["experiment_id"] == nc.EXPERIMENT_ID and r["part"] == "Q"
        assert r["unit_set"] == nc.UNIT_SET and r["cohort"] == "cohort_b" and r["arm"] in nc.ARMS
        assert r["budget"] == 2 * r["d"] + 5 + (1 if r["level"] == nc.CAL else 8)
    led = nb.SpendLedger(rd / "spend.jsonl", 1.0)
    assert led.booked_usd == pytest.approx(len(msgs.requests) * 0.0002)
    res = json.loads((rd / "result.json").read_text())
    assert res["complete"] and res["experiment_id"] == nc.EXPERIMENT_ID

    import newstruct_confirm as anc
    out = anc.analyse(fz, recs, [], res, FAST, None)
    assert set(out["primary"]) == {"C1", "C2", "C3", "C4", "C5"} and set(out["hypotheses"]) == {"H22"}


def test_fake_run_stops_and_resumes_without_repeating(tmp_path, one_family):
    rd = tmp_path / "run-fake"
    assert nc.main(["freeze", "--root", str(rd), "--model", "fake:oracle", "--s", "1", "--per-cell", "1"]) == 0
    (rd / "STOP").write_text("stop", encoding="utf-8")
    assert nc.main(["run", "--root", str(rd)]) == 0
    assert not (rd / "main.jsonl").exists()
    (rd / "STOP").unlink()
    assert nc.main(["run", "--root", str(rd)]) == 0
    assert len(common.read_jsonl(rd / "main.jsonl")) == 30
    assert nc.main(["run", "--root", str(rd)]) == 0
    assert len(common.read_jsonl(rd / "main.jsonl")) == 30
    with pytest.raises(SystemExit, match="not in the config|Claude Haiku only"):
        nc.main(["freeze", "--root", str(tmp_path / "x"), "--model", "gemma4:12b-it-q4_K_M"])


def test_lab_form(tmp_path, units):
    u = units[0]
    batch = tmp_path / "batch.jsonl"
    lines = [{"unit": u["unit"], "task": lv, "arm": a, "seed": 0} for lv in nc.LEVELS for a in (nc.NONE, nc.GATE)]
    batch.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    out = tmp_path / "out" / "episodes.jsonl"
    out.parent.mkdir()
    args = ["episodes", "--batch", str(batch), "--out", str(out), "--model", "fake:oracle", "--s", "1"]
    assert nc.main(args) == 0
    recs = common.read_jsonl(out)
    assert len(recs) == 4 and all(r["experiment_id"] == nc.EXPERIMENT_ID for r in recs)
    assert nc.main(args) == 0 and len(common.read_jsonl(out)) == 4  # idempotent per key
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"unit": u["unit"], "task": nc.GEN, "arm": "reveal_own", "seed": 0}) + "\n",
                   encoding="utf-8")
    assert nc.main(["episodes", "--batch", str(bad), "--out", str(out), "--model", "fake:oracle", "--s", "1"]) == 2


def test_a_failing_calibrated_cell_does_not_void_the_generous_primaries():
    import newstruct_confirm as anc
    val = {"episodes": 10, "problems": ["cal|none: format turns 6/100 > 5%"],
           "cells": {"cal|none": {"live_turns": 100, "format_share": 0.06, "syntax_share": 0.0},
                     "gen|none": {"live_turns": 100, "format_share": 0.01, "syntax_share": 0.0}}}
    assert anc.bad_cells(val) == {"cal|none"} and anc.global_problems(val) == []
    assert anc.valid_for(val, nc.GATE, nc.NONE, nc.GEN)
    assert not anc.valid_for(val, nc.GATE, nc.NONE, nc.CAL)
    assert not anc.valid_for(val, nc.GATE, nc.NONE, "interaction")
    val["problems"].append("infrastructure errors 9/100 > 2%")
    assert not anc.valid_for(val, nc.GATE, nc.NONE, nc.GEN)
    assert anc.h22_verdict({"C1": "support", "C2": "support", "C4": "support"}) == "supported"
    assert anc.h22_verdict({"C1": "support", "C2": "reject", "C4": "support"}) == "rejected"
    assert anc.h22_verdict({"C1": "support", "C2": "ceiling", "C4": "support"}) == "inconclusive"


# ------------------------------------------------------------------------------------------------ review fixes

def _synthetic(units, n_fam: int, harm: bool = True) -> tuple[dict, list[dict]]:
    """Records of every (level, arm) of the first n_fam families with preset decision outcomes: gate and generic
    commit correctly in stale units, none and the own note do not (harm); feasible units all correct."""
    fams = sorted({u["family_id"] for u in units})[:n_fam]
    pool = nc.run_units(units, fams)
    recs = []
    for u in pool:
        stale = u["state"] != "feasible"
        for lv in nc.LEVELS:
            for a in nc.ARMS:
                good = not stale or a in (nc.GATE, nc.GENERIC, nc.SYMMETRIC) or (a == nc.OWN_NOTE and not harm)
                recs.append({"unit": u["unit"], "layer": lv, "level": lv, "arm": a, "cohort": "cohort_b",
                             "experiment_id": nc.EXPERIMENT_ID, "key": nb.episode_key(lv, u["unit"], a),
                             "solved": good, "error": None, "turns": [], "copied_from": None,
                             "budget": 30, "metrics": {"outcome": "solved" if good else "dead_end",
                                                       "live_turns": 0, "steps_used": 20, "probes": 1},
                             "_dec": {"correct_commit": good, "capture": False, "rn_short_before_commit": False,
                                      "context_overflow_turns": 0, "outcome_class": "solved" if good else "dead_end",
                                      "steps_to_success": 20 if good else None, "success": good}})
    return {"model": HAIKU, "families": fams, "design_sha256": "x", "model_digest": None}, recs


def _analyse(monkeypatch, freeze, recs):
    import newstruct_confirm as anc
    monkeypatch.setattr(anc.Families, "outcomes", lambda self, r: r["_dec"])
    return anc.analyse(freeze, recs, [], None, FAST, None)


def test_c4_sign_and_holm_on_synthetic_records(units, monkeypatch):
    import newstruct_confirm as anc
    freeze, recs = _synthetic(units, 12)
    out = _analyse(monkeypatch, freeze, recs)
    c4 = out["primary"]["C4"]
    assert (c4["treatment"], c4["control"]) == (nc.GENERIC, nc.OWN_NOTE)
    assert c4["estimate"] == pytest.approx(1.0) and c4["decision"] == "support"  # harm = positive C4
    assert out["primary"]["C1"]["decision"] == "support" and out["hypotheses"]["H22"] == "supported"
    ps = {k: v["p"] for k, v in out["primary"].items() if v is not None}
    holm = anc.clustered.holm(ps)
    for k in ps:
        assert out["primary"][k]["p_holm"] == pytest.approx(holm[k]) and holm[k] >= ps[k]
    freeze, recs = _synthetic(units, 12, harm=False)
    out = _analyse(monkeypatch, freeze, recs)
    assert out["primary"]["C4"]["estimate"] == pytest.approx(0.0) and out["hypotheses"]["H22"] == "rejected"


def test_incomplete_run_uses_complete_units_or_is_a_measurement_problem(units, monkeypatch):
    freeze, recs = _synthetic(units, 12)
    drop = next(r["unit"] for r in recs if r["unit"].endswith("infeasible_unknown"))
    part = [r for r in recs if not (r["unit"] == drop and r["layer"] == nc.GEN)]  # 11 of 12 families complete
    out = _analyse(monkeypatch, freeze, part)
    comp = out["completeness"]
    assert comp["complete"] is False and comp["incomplete_units"] == [drop] and comp["complete_families"] == 11
    assert out["units"] == 33 and out["labels"]["C1"] == "support"
    few = [r for r in recs if r["unit"] in {x["unit"] for x in nc.run_units(units, freeze["families"][:6])}]
    out = _analyse(monkeypatch, freeze, few)  # 6 of 12 families: below the 90 % floor
    assert set(out["labels"].values()) == {"measurement_problem"}
    assert out["hypotheses"]["H22"] == "measurement_problem"


def test_sizing_keeps_the_prediction_under_the_planning_target(units):
    used = nc.read_jsonl(ROOT / nc.USED_UNITS_PATH)
    s = nc.size(_sources(used, usd_per_turn=0.00075), 60.0, 1, used, units)
    assert s["per_cell"] is not None and s["predicted_usd"] * nc.MARGIN <= nc.SIZING_TARGET_USD == 50.0
    nxt = next(o for o in s["options"] if o["per_cell"] == s["per_cell"] + 1)
    assert nxt["predicted_usd"] * nc.MARGIN > 50.0


def test_lab_form_refuses_the_api_model_without_spend_dirs(tmp_path, monkeypatch, units):
    from test_newstruct_budget import _client, _Messages
    monkeypatch.setattr(nc.lab, "check_real_model_ready", lambda *a, **k: {"model": HAIKU, "digest": None})
    monkeypatch.setattr(nb.lab.HaikuChat, "spacing_s", 0.0)
    batch = tmp_path / "batch.jsonl"
    batch.write_text(json.dumps({"unit": units[0]["unit"], "task": nc.GEN, "arm": nc.NONE, "seed": 0}) + "\n",
                     encoding="utf-8")
    msgs = _Messages(nb.Context({"run": units}))
    args = SimpleNamespace(batch=str(batch), out=str(tmp_path / "o" / "e.jsonl"), model=HAIKU, s=None,
                           spend_dir=[], client=_client(msgs))
    (tmp_path / "o").mkdir()
    with pytest.raises(SystemExit, match="--spend-dir"):
        nc.cmd_episodes(args)
    assert msgs.requests == []
