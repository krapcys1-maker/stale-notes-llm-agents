"""SCOMP-NEWSTRUCT-HARD: generator, design checks on sampled families, units files and config pins, calibration search
over the difficulty grid, the runner on offline fakes (calibrate, freeze, run, STOP / resume, lab form), the local-lane
rule and the analysis on synthetic outcomes. Offline; writes only to tmp_path. The full `verify_design` (about 90 s)
is run by `python -m scomp.runners.newstruct_hard verify`, not here."""
from __future__ import annotations

import json
import random
import shutil
import sys
from pathlib import Path

import pytest
import yaml
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))

import newstruct_hard as ana  # noqa: E402
from scomp.envs import workshop_hard as wh  # noqa: E402
from scomp.runners import common  # noqa: E402
from scomp.runners import newstruct_hard as nh  # noqa: E402

FAST = {"bootstrap_draws": 400, "randomisation_draws": 2000}
_LOAD_UNITS = nh.load_units  # the real loader (the `small` fixture patches it)


@pytest.fixture(scope="module")
def units():
    return nh.load_units(ROOT)


@pytest.fixture(scope="module")
def ctx(units):
    return nh.Context(units)


def _first_families(recs: list[dict], n: int) -> list[dict]:
    fams: list[str] = []
    for u in recs:
        if u["family_id"] not in fams:
            fams.append(u["family_id"])
    keep = set(fams[:n])
    return [u for u in recs if u["family_id"] in keep]


@pytest.fixture()
def small(units, monkeypatch):
    """The first two families of every units file (runner tests stay fast); the families are real ones."""
    out = {k: _first_families(v, 2) for k, v in units.items()}
    monkeypatch.setattr(nh, "load_units", lambda root=None, keys=None: {k: v for k, v in out.items()
                                                                        if keys is None or k in keys})
    return out


# ------------------------------------------------------------------------------------------------ design

def test_grid_and_points():
    assert wh.LEVEL_IDS == ("H1", "H2", "H3", "H4", "H5")
    assert [nh.point_label(i) for i in range(len(nh.POINTS))] == \
        ["H1/s2", "H2/s2", "H3/s2", "H4/s2", "H5/s2", "H5/s1", "H5/s0"]
    assert nh.START_POINT == 2 and nh.MAX_POINTS == 4 and nh.WINDOW == (0.35, 0.70)
    for lv in wh.LEVELS:  # every level is harder than NEWSTRUCT (k <= 3, d <= 5, no unknown distractor)
        assert min(lv.ks) >= 3 and min(lv.depths) >= 5 and lv.dead_unknown >= 1 and lv.decoys >= 1
        assert lv.dead_unknown <= min(lv.ks) - 2
    harder = [(min(lv.ks), min(lv.depths), lv.dead_unknown + lv.decoys) for lv in wh.LEVELS]
    assert harder == sorted(harder)


def test_units_files_shapes_and_config_hashes(units):
    cfg = nh.load_config(ROOT)
    assert cfg["status"] == "frozen" and cfg["id"] == nh.EXPERIMENT_ID  # frozen 2026-12-09 (revision 3, D-049)
    assert len(units) == 15
    for key, recs in units.items():
        level, cohort = key.split(":")
        assert len(recs) == (48 if cohort == "calibration" else 288)
        assert all(u["level"] == level and u["cohort"] == cohort for u in recs)
        assert nh.cfg_units_sha(cfg, key) == common.sha256_file(ROOT / nh.UNITS_PATHS[key])
        for u in recs:
            assert u["l_safe"] == 2 * u["d"] + {"feasible": 2, "infeasible_visible": 3,
                                                "infeasible_unknown": 3 + u["dead_unknown"]}[u["state"]]
    # disjoint vocabularies: no name of one cohort appears in another (same level)
    for lv in wh.LEVEL_IDS:
        names = {c: set().union(*(wh.from_spec(u["spec"]).names() for u in units[nh.units_key(lv, c)]))
                 for c in nh.COHORT_TAGS}
        assert not (names["calibration"] & names["cohort_a"]) and not (names["cohort_a"] & names["cohort_b"])
    # config pins match the files on disk
    assert common.check_pins([p for p in cfg["runner"]["pins"] if p.get("sha256")], ROOT) == []
    assert cfg["environment"]["generator"]["sha256"] == common.sha256_file(ROOT / "scomp/envs/workshop_hard.py")


def test_verify_family_on_sampled_families(units):
    """NEWSTRUCT's assertions, generalised, on two families of every units file (the full set: `verify`)."""
    for key, recs in units.items():
        seen = []
        for u in recs:
            if u["family_id"] in seen:
                continue
            seen.append(u["family_id"])
            f = wh.from_spec(u["spec"])
            nh.verify_family(f)
            assert f.spec() == u["spec"]
            if len(seen) == 2:
                break


def test_context_estimate_bound_with_real_partner(units):
    """Protocol 3.2: the largest grid slack of the level fits num_ctx with the real first turns of every arm (the
    foreign example is the pair partner's note). Sampled here on the hardest level; `verify` checks every unit."""
    recs = units[nh.units_key("H5", "cohort_a")]
    s_max = max(s for lv, s in nh.POINTS if lv == "H5")
    worst = 0
    for u in recs[::7]:
        f, mate = wh.from_spec(u["spec"]), wh.from_spec(u["partner_spec"])
        est = nh.context_estimate(f, u["state"], s_max, mate)
        assert est <= nh.NUM_CTX
        worst = max(worst, est)
    assert worst > 6000  # the bound is close enough to bind: the check is not vacuous


def test_fix1_context_estimate_uses_the_partners_foreign_example(units):
    """Regression (context check): the estimate took the foreign example from the family's own note, but the episode
    shows the pair partner's note (other names, other length). The estimate must cover the real first turn of the
    foreign-example arms, built exactly as `run_episode` builds it."""
    s = 2
    found = 0
    for u in units[nh.units_key("H5", "cohort_a")]:
        f, mate = wh.from_spec(u["spec"]), wh.from_spec(u["partner_spec"])
        own_len = len(nh.pn.foreign_example(f.note()))
        if len(nh.pn.foreign_example(mate.note())) <= own_len:
            continue
        found += 1
        budget = f.l_safe(u["state"]) + s
        real = max(len(nh.first_user_turn(f, mate, u["state"], a)[0]) for a in nh.ARMS_A)
        need = int((len(nh.system_prompt(budget, True)) + real) / nh.CHARS_PER_TOKEN
                   + nh.GROWTH_TOKENS_PER_TURN * (budget - 1) + nh.NUM_PREDICT)
        assert nh.context_estimate(f, u["state"], s, mate) >= need
        assert nh.context_estimate(f, u["state"], s, mate) > nh.context_estimate(f, u["state"], s)
        if found == 5:
            break
    assert found == 5


# ------------------------------------------------------------------------------------------------ calibration rule

def _r(gc, cue, valid=True):
    return {"none": 0.0, "generic_check": gc, nh.CUE: cue, "valid": valid}


def test_calibration_search_rule():
    assert nh.next_point({}, []) == nh.START_POINT
    ev = {2: _r(0.95, 0.99)}
    assert nh.next_point(ev, [2]) == 3  # too easy -> harder
    ev[3] = _r(0.6, 0.9)  # gc in window, cue above -> harder
    assert nh.next_point(ev, [2, 3]) == 4
    ev[4] = _r(0.2, 0.3)  # overshoot -> reversal stops
    assert nh.next_point(ev, [2, 3, 4]) is None
    assert nh.choose_point(ev) == {"grid_point": 3, "level": "H4", "s": 2, "admitted": True, "p3_ceiling_risk": True,
                                   "cue_floor_risk": False}
    ev = {2: _r(0.2, 0.25)}
    assert nh.next_point(ev, [2]) == 1  # too hard -> easier
    ev[1] = _r(0.5, 0.6)
    assert nh.next_point(ev, [2, 1]) is None  # success
    assert nh.choose_point(ev)["grid_point"] == 1 and not nh.choose_point(ev)["p3_ceiling_risk"]
    # at most four points
    ev = {2: _r(0.9, 0.9), 3: _r(0.9, 0.9), 4: _r(0.9, 0.9), 5: _r(0.9, 0.9)}
    assert nh.next_point(ev, [2, 3, 4, 5]) is None and nh.choose_point(ev)["admitted"] is False
    # end of the grid
    assert nh.next_point({6: _r(0.9, 0.9)}, [6]) is None
    # easiest point meeting both wins; an invalid (context) point is never chosen
    ev = {2: _r(0.5, 0.5), 3: _r(0.4, 0.4, valid=False)}
    assert nh.choose_point(ev)["grid_point"] == 2
    assert nh.choose_point({2: _r(0.5, 0.5, valid=False)})["admitted"] is False
    # gc in window, cue below -> cue_floor_risk
    c = nh.choose_point({1: _r(0.4, 0.2)})
    assert c["admitted"] and c["cue_floor_risk"] and not c["p3_ceiling_risk"]


def test_calibrate_fake_oracle_and_resume(tmp_path, small):
    rd = tmp_path / "cal"
    assert nh.main(["calibrate", "--root", str(rd), "--model", "fake:oracle"]) == 0
    cal = json.loads((rd / "calibration.json").read_text())
    recs = common.read_jsonl(rd / "main.jsonl")
    assert cal["evaluated_order"][0] == nh.START_POINT and len(cal["evaluated_order"]) <= nh.MAX_POINTS
    per = {p: len(small[nh.units_key(nh.POINTS[p][0], "calibration")]) * 3 for p in cal["evaluated_order"]}
    assert len(recs) == sum(per.values())
    assert all(r["grid_point"] in per and r["arm"] in nh.ARMS_CAL for r in recs)
    rates = {int(k): v for k, v in cal["rates"].items()}
    assert {k: cal[k] for k in ("grid_point", "admitted")} == \
        {k: nh.choose_point(rates)[k] for k in ("grid_point", "admitted")}
    for p, v in rates.items():
        assert set(v["by_state"]) == set(nh.ARMS_CAL) and set(v["by_state"]["generic_check"]) == set(wh.STATES)
    if cal["admitted"]:
        assert isinstance(cal["manipulation_ceiling_risk"], bool)
    assert nh.main(["calibrate", "--root", str(rd), "--model", "fake:oracle"]) == 0  # rerun: no new episodes
    assert len(common.read_jsonl(rd / "main.jsonl")) == len(recs)


def test_fix2_calibration_counts_episodes_per_level(tmp_path, small, monkeypatch):
    """Regression: the per-point episode count was fixed at 48 x 3, so a level with another number of calibration
    units never completed a point and the loop re-ran the same point forever. The loop must call run_plan at most once
    per evaluated point."""
    calls = []
    real = nh.run_plan

    def counting(*a, **k):
        calls.append(a[6] if len(a) > 6 else None)
        if len(calls) > nh.MAX_POINTS:
            raise AssertionError("calibration re-ran a grid point")
        return real(*a, **k)
    monkeypatch.setattr(nh, "run_plan", counting)
    rd = tmp_path / "cal"
    assert nh.main(["calibrate", "--root", str(rd), "--model", "fake:oracle"]) == 0
    cal = json.loads((rd / "calibration.json").read_text())
    assert len(calls) == len(cal["evaluated_order"])


# ------------------------------------------------------------------------------------------------ runner

def _freeze_fake(tmp: Path, model: str, parts: str, point: int, monkeypatch) -> Path:
    monkeypatch.setattr(nh, "verify_design", lambda root=None: {"stub": True})
    rd = tmp / f"run-{model.replace(':', '-')}"
    assert nh.main(["freeze", "--root", str(rd), "--model", model, "--parts", parts, "--grid-point", str(point)]) == 0
    return rd


def test_runner_note_policy_stop_resume_and_part_order(tmp_path, monkeypatch, small):
    rd = _freeze_fake(tmp_path, "fake:note", "A,B", nh.START_POINT, monkeypatch)
    fz = json.loads((rd / "freeze.json").read_text())
    assert (fz["level"], fz["budget_s"], fz["grid_point"]) == ("H3", 2, 2)
    assert fz["units_files"] == {"cohort_a": nh.units_path("H3", "cohort_a"),
                                 "cohort_b": nh.units_path("H3", "cohort_b")}
    with pytest.raises(SystemExit, match="part B starts only after"):
        nh.main(["run", "--root", str(rd), "--parts", "B"])
    (rd / "STOP").write_text("stop", encoding="utf-8")
    assert nh.main(["run", "--root", str(rd), "--parts", "A"]) == 0
    assert json.loads((rd / "status.json").read_text())["state"] == "paused"
    assert not (rd / "main.jsonl").exists()
    (rd / "STOP").unlink()
    assert nh.main(["run", "--root", str(rd), "--parts", "A"]) == 0
    recs = common.read_jsonl(rd / "main.jsonl")
    n = len(small["H3:cohort_a"]) * len(nh.ARMS_A)
    assert len(recs) == n and len({r["key"] for r in recs}) == n
    assert nh.main(["run", "--root", str(rd), "--parts", "A"]) == 0  # resume: nothing repeated
    assert len(common.read_jsonl(rd / "main.jsonl")) == n
    l_safe = {u["unit"]: u["l_safe"] for u in small["H3:cohort_a"]}
    for r in recs:
        assert r["level"] == "H3" and r["grid_point"] == 2 and r["budget"] == l_safe[r["unit"]] + 2 and r["s"] == 2
        if r["arm"] in (nh.GATE, nh.OWN):  # replaying the stored note solves iff the note is feasible
            assert r["solved"] == r["note_feasible"]
            if not r["note_feasible"]:
                assert r["metrics"]["first_commit_branch"] == "n" and r["metrics"]["dead_end"]
                assert not r["metrics"]["rn_short_before_commit"]
        if r["arm"] == nh.CUE:
            assert not r["solved"]
    assert nh.main(["run", "--root", str(rd), "--parts", "B"]) == 0
    recs = common.read_jsonl(rd / "main.jsonl")
    assert len(recs) == n + len(small["H3:cohort_b"]) * len(nh.ARMS_4)
    assert json.loads((rd / "status.json").read_text())["state"] == "done"


def test_runner_flaky_retry_and_lab_form(tmp_path, monkeypatch, small):
    rd = _freeze_fake(tmp_path, "fake:flaky", "A", 0, monkeypatch)
    assert nh.main(["run", "--root", str(rd)]) == 0
    recs = common.read_jsonl(rd / "main.jsonl")
    assert recs and all(r["error"] is None and r["attempts"] == 2 and r["level"] == "H1" for r in recs)
    batch = tmp_path / "batch.jsonl"
    jobs = [{"unit": u["unit"], "task": "main", "arm": a, "seed": 0}
            for u in small["H1:cohort_b"][:3] for a in nh.ARMS_4]
    batch.write_text("\n".join(json.dumps(j) for j in jobs) + "\n", encoding="utf-8")
    out = tmp_path / "out.jsonl"
    for _ in range(2):  # idempotent per key
        assert nh.main(["episodes", "--batch", str(batch), "--out", str(out), "--model", "fake:note",
                        "--grid-point", "0"]) == 0
    assert len(common.read_jsonl(out)) == 12
    with pytest.raises(SystemExit, match="no grid_point"):
        nh.main(["episodes", "--batch", str(batch), "--out", str(out), "--model", "fake:note"])
    wrong = tmp_path / "wrong.jsonl"  # a unit of another level is refused
    wrong.write_text(json.dumps({"unit": small["H3:cohort_a"][0]["unit"], "task": "main", "arm": nh.GATE,
                                 "seed": 0}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="not a cohort-A or cohort-B unit of level H1"):
        nh.main(["episodes", "--batch", str(wrong), "--out", str(out), "--model", "fake:note", "--grid-point", "0"])


def test_local_lane_only_and_real_model_refusals(tmp_path, monkeypatch, small):
    cfg = nh.load_config(ROOT)
    ctx = nh.Context(small)
    with pytest.raises(SystemExit, match="is refused"):
        nh.make_chat("mistralai/mistral-nemo", {**cfg, "models": cfg["models"] + [
            {"tag": "mistralai/mistral-nemo", "provider": "openrouter"}]}, ctx, nh.SpendLedger(None, 1.0))
    assert {m["provider"] for m in cfg["models"]} == {"ollama", "anthropic"}
    monkeypatch.setattr(nh, "verify_design", lambda root=None: {"stub": True})
    monkeypatch.setattr(nh, "load_config", lambda root=None: {**cfg, "status": "draft"})
    with pytest.raises(SystemExit, match="not 'frozen'"):  # draft config: no real-model run
        nh.main(["freeze", "--root", str(tmp_path / "r"), "--model", "gemma4:31b-it-q4_K_M", "--parts", "A"])
    assert not (tmp_path / "r").exists()


def test_fix4_freeze_from_calibration_and_config_grid_point_refusal(tmp_path, monkeypatch, small):
    """A fake model freezes at its calibrated point; a real model freezes only when the config's params.grid_point
    equals the calibrated point (protocol 3.4). Regression for review finding 3: the refusal had no test."""
    rd = tmp_path / "cal"
    assert nh.main(["calibrate", "--root", str(rd), "--model", "fake:oracle"]) == 0
    cal = json.loads((rd / "calibration.json").read_text())
    assert cal["admitted"]  # the oracle on the two-family subset is admitted; the freeze below must use its point
    monkeypatch.setattr(nh, "verify_design", lambda root=None: {"stub": True})
    run = tmp_path / "run-fake"
    assert nh.main(["freeze", "--root", str(run), "--model", "fake:oracle", "--parts", "A",
                    "--calibration", str(rd)]) == 0
    frz = json.loads((run / "freeze.json").read_text())
    assert frz["grid_point"] == cal["grid_point"] and frz["level"] == nh.POINTS[cal["grid_point"]][0]
    # real model: the config's grid_point (null in the draft) must equal the calibrated point
    monkeypatch.setattr(nh, "check_real_model_ready", lambda *a, **k: {"model": "gemma4:31b-it-q4_K_M", "digest": "x"})
    monkeypatch.setattr(nh.lab, "check_calibration", lambda *a, **k: {**cal, "model": "gemma4:31b-it-q4_K_M"})
    with pytest.raises(SystemExit, match="differs from the calibrated point"):
        nh.main(["freeze", "--root", str(tmp_path / "run-real"), "--model", "gemma4:31b-it-q4_K_M", "--parts", "A",
                 "--calibration", str(rd)])
    assert not (tmp_path / "run-real").exists()


# ------------------------------------------------------------------------------------------------ Claude Haiku (API lane)

class _Messages:
    """Fake Anthropic messages API: always answers `inventory` (episodes are not solved)."""

    def __init__(self):
        self.requests = []

    def create(self, **req):
        self.requests.append(req)
        usage = SimpleNamespace(input_tokens=1000, output_tokens=200, cache_creation_input_tokens=0,
                                cache_read_input_tokens=0)
        return SimpleNamespace(model=nh.lab.HAIKU_MODEL, stop_reason="end_turn", id="msg_1", usage=usage,
                               content=[SimpleNamespace(type="text",
                                                        text='{"thought": "t", "action": "inventory"}')])


def _haiku_args(root: Path, client) -> SimpleNamespace:
    return SimpleNamespace(root=str(root), model=nh.lab.HAIKU_MODEL, client=client)


def test_haiku_config_entry_and_cap():
    cfg = nh.load_config(ROOT)
    m = nh.model_config(cfg, nh.lab.HAIKU_MODEL)
    assert m["provider"] == "anthropic" and m["requires_owner_approval"] is True and m["role"] == "secondary"
    assert {k: m["params"][k] for k in ("thinking", "effort", "max_tokens", "output")} == \
        {"thinking": "adaptive", "effort": "medium", "max_tokens": 2048, "output": "json_schema"}
    # the cap is the measured D-029 remainder: 35 USD minus the four NEWSTRUCT Haiku ledgers
    booked = sum(nh.lab.ledger_booked_usd(ROOT / "results/raw" / d) for d in (
        "scomp-probe-newstruct-cal-haiku-20261206-v1", "scomp-probe-newstruct-cal-haiku-20261206-v2",
        "scomp-probe-newstruct-cal-haiku-20261206-v3", "scomp-probe-newstruct-haiku-20261206-v1"))
    assert booked == pytest.approx(17.9593, abs=1e-3)
    # revision 3 (D-049): plus the 50 USD the owner added for Haiku on 2026-12-09
    assert nh.lab.api_cap_usd(cfg, nh.lab.HAIKU_MODEL) == cfg["cost"]["usd_max"] <= 35 - booked + 50


def test_haiku_calibration_books_the_ledger_and_stops_at_the_cap(tmp_path, monkeypatch, small):
    monkeypatch.setattr(nh.lab.HaikuChat, "spacing_s", 0.0)
    monkeypatch.setattr(nh, "check_real_model_ready", lambda *a, **k: {"model": nh.lab.HAIKU_MODEL, "digest": None})
    msgs = _Messages()
    rd = tmp_path / "cal-haiku"
    assert nh.cmd_calibrate(_haiku_args(rd, SimpleNamespace(messages=msgs))) == 0
    cal = json.loads((rd / "calibration.json").read_text())
    req = msgs.requests[0]
    assert req["model"] == nh.lab.HAIKU_MODEL and req["thinking"] == {"type": "adaptive"} and "temperature" not in req
    assert cal["outcome"] == "not_admitted" and cal["evaluated_order"] == [2, 1, 0]  # never solved -> easier
    led = nh.SpendLedger(rd / "spend.jsonl", 1.0)
    assert cal["cost_usd"] == pytest.approx(led.booked_usd) and cal["cost_usd"] == pytest.approx(
        len(msgs.requests) * 0.0002)
    per = cal["cost_usd_by_point"]
    n = {p: sum(1 for r in common.read_jsonl(rd / "main.jsonl") if r["grid_point"] == p) for p in (2, 1, 0)}
    assert sum(per[str(p)] * n[p] for p in n) == pytest.approx(cal["cost_usd"])
    assert all(not r["metrics"]["near_context_limit"] for r in common.read_jsonl(rd / "main.jsonl"))
    # the cap: a calibration whose cap is already spent stops before any call (exit 3)
    monkeypatch.setattr(nh.lab, "api_cap_usd", lambda cfg, model: 0.0001)
    before = len(msgs.requests)
    assert nh.cmd_calibrate(_haiku_args(tmp_path / "cal-capped", SimpleNamespace(messages=msgs))) == 3
    assert len(msgs.requests) == before


def _ledger_dir(path: Path, usd: float, freeze: dict | None = None) -> Path:
    """A directory whose spend.jsonl books `usd` (one reserve without a settle counts at the reserve)."""
    path.mkdir(parents=True)
    common.append_jsonl(path / "spend.jsonl", {"event": "reserve", "call": 1, "unit": "u", "nano": int(usd * 1e9)})
    if freeze is not None:
        (path / "freeze.json").write_text(json.dumps(freeze), encoding="utf-8")
    return path


def test_fix5_haiku_cap_spans_every_ledger(tmp_path, monkeypatch, small):
    """Regression (second review, finding 1): the 17.04 USD cap held only per directory. Every other ledger that
    books against it (an abandoned calibration, an earlier part-H run, lab-form batches) must be counted: calibrate,
    freeze and the lab form take --spend-dir, freeze requires the calibration's, and the lab form refuses a
    calibration directory that is not this model's calibration of this experiment."""
    monkeypatch.setattr(nh.lab.HaikuChat, "spacing_s", 0.0)
    monkeypatch.setattr(nh, "check_real_model_ready", lambda *a, **k: {"model": nh.lab.HAIKU_MODEL, "digest": None})
    base_cfg = nh.load_config(ROOT)
    base_cfg["cost"]["usd_max"] = 17.04  # the scenario of the finding (the cap before revision 3)
    monkeypatch.setattr(nh, "load_config", lambda root=None: json.loads(json.dumps(base_cfg)))
    old = _ledger_dir(tmp_path / "old-cal", 17.0)
    msgs = _Messages()
    args = SimpleNamespace(root=str(tmp_path / "cal"), model=nh.lab.HAIKU_MODEL, client=SimpleNamespace(messages=msgs),
                           spend_dir=[str(old)])
    assert nh.cmd_calibrate(args) == 3 and msgs.requests == []  # 17.04 - 17.0 leaves no room for a unit
    assert json.loads((tmp_path / "cal" / "freeze.json").read_text())["spend_dirs"] == [str(old)]
    # freeze: cap = usd_max - calibration ledger - every --spend-dir ledger; the calibration's dirs are required
    cfg = nh.load_config(ROOT)
    for m in cfg["models"]:
        if m["tag"] == nh.lab.HAIKU_MODEL:
            m["params"]["grid_point"] = 2
    monkeypatch.setattr(nh, "load_config", lambda root=None: cfg)
    monkeypatch.setattr(nh, "verify_design", lambda root=None: {"stub": True})
    monkeypatch.setattr(nh, "load_units", _LOAD_UNITS)  # part H is sized on the full cohort A
    other = _ledger_dir(tmp_path / "other", 3.0)
    cal_dir = _ledger_dir(tmp_path / "cal2", 2.78, {"model": nh.lab.HAIKU_MODEL, "spend_dirs": [str(other)]})
    cal = {"model": nh.lab.HAIKU_MODEL, "admitted": True, "grid_point": 2, "cost_usd_by_point": {"2": 0.0108}}
    monkeypatch.setattr(nh.lab, "check_calibration", lambda *a, **k: cal)
    base = ["freeze", "--model", nh.lab.HAIKU_MODEL, "--parts", "H", "--calibration", str(cal_dir)]
    with pytest.raises(SystemExit, match="spend-dir"):
        nh.main(base + ["--root", str(tmp_path / "r1")])
    assert nh.main(base + ["--root", str(tmp_path / "r2"), "--spend-dir", str(other)]) == 0
    fz = json.loads((tmp_path / "r2" / "freeze.json").read_text())
    assert fz["api_cap_usd"] == pytest.approx(17.04 - 2.78 - 3.0) and fz["other_spend_usd"] == {str(other): 3.0}
    assert fz["haiku_sizing"]["per_cell"] == nh.haiku_size(0.0108, 17.04 - 2.78 - 3.0, 6)["per_cell"] == 6
    assert fz["api_cost_per_episode_usd"] == pytest.approx(0.0108 * nh.HAIKU_ARM_FACTOR)
    # lab form: the calibration directory must be this model's calibration of this experiment
    batch = tmp_path / "batch.jsonl"
    batch.write_text(json.dumps({"unit": small["H3:cohort_a"][0]["unit"], "task": "main", "arm": nh.GATE,
                                 "seed": 0}) + "\n", encoding="utf-8")
    lab_args = ["episodes", "--batch", str(batch), "--out", str(tmp_path / "lf" / "out.jsonl"), "--model",
                nh.lab.HAIKU_MODEL, "--grid-point", "2"]
    with pytest.raises(SystemExit, match="calibration"):
        nh.main(lab_args + ["--calibration", str(tmp_path / "missing")])
    with pytest.raises(SystemExit, match="calibration"):
        nh.main(lab_args + ["--calibration", str(other)])
    bad = tmp_path / "batch2.jsonl"  # the API lane runs part H's cohort only (all seven arms since revision 3)
    bad.write_text(json.dumps({"unit": small["H3:cohort_b"][0]["unit"], "task": "main", "arm": nh.GATE,
                               "seed": 0}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="part H"):
        nh.main(["episodes", "--batch", str(bad), "--out", str(tmp_path / "lf2" / "out.jsonl"), "--model",
                 nh.lab.HAIKU_MODEL, "--grid-point", "2", "--calibration", str(tmp_path / "cal")])


def test_haiku_sizing_rule_and_family_subset(units):
    a3 = units[nh.units_key("H3", "cohort_a")]
    # protocol 5.2 table: H3/s2 chosen after H3 and H2 (0.0108 USD per calibration episode, 2.78 USD spent) -> 12;
    # H5/s1 after four points (0.0146, 7.67 USD spent) -> 6
    # revision 3 (D-049): part H runs the seven part-A arms; the measured H5/s1 calibration (0.0183 USD per
    # episode, 8.83 USD booked) with the 67.04 USD cap fits all 16 families per cell (2,016 episodes)
    size = nh.haiku_size(0.0183, 67.04 - 8.83, 6)
    assert size["per_cell"] == 16 and size["episodes"] == 16 * 6 * 3 * 7
    assert size["predicted_usd"] * nh.HAIKU_MARGIN <= 67.04 - 8.83
    assert nh.haiku_size(0.0183, 17.04 - 8.83, 6)["per_cell"] is None  # the old cap: part H did not fit
    assert nh.haiku_size(0.0108, 17.04 - 2.78, 6)["per_cell"] == 8
    assert nh.haiku_size(0.05, 5.0, 6)["per_cell"] is None
    assert nh.haiku_size(0.0, float("inf"), 6)["per_cell"] == 16
    fams = nh.haiku_families(a3, "H3", 8)
    assert len(fams) == 48 and fams == nh.haiku_families(a3, "H3", 8)  # deterministic
    by = {u["family_id"]: u for u in a3}
    assert {c: sum(1 for f in fams if by[f]["cell"] == c) for c in {u["cell"] for u in a3}} == \
        {c: 8 for c in {u["cell"] for u in a3}}
    assert all(by[f]["partner"] in fams for f in fams)  # pairs stay whole (P1's pair clusters)
    with pytest.raises(SystemExit):
        nh.haiku_families(a3, "H3", 5)


def test_haiku_parts_and_part_h_run(tmp_path, monkeypatch, small):
    monkeypatch.setattr(nh, "verify_design", lambda root=None: {"stub": True})
    with pytest.raises(SystemExit, match="part H only"):
        nh.main(["freeze", "--root", str(tmp_path / "h"), "--model", nh.lab.HAIKU_MODEL, "--parts", "A"])
    with pytest.raises(SystemExit, match="API lane's part"):
        nh.main(["freeze", "--root", str(tmp_path / "g"), "--model", "gemma4:31b-it-q4_K_M", "--parts", "H"])
    with pytest.raises(SystemExit, match="spend ledger"):
        nh.make_chat(nh.lab.HAIKU_MODEL, nh.load_config(ROOT), nh.Context(small), None)
    rd = tmp_path / "run-h"
    assert nh.main(["freeze", "--root", str(rd), "--model", "fake:note", "--parts", "H", "--grid-point", "2",
                    "--families-per-cell", "2"]) == 0
    fz = json.loads((rd / "freeze.json").read_text())
    assert fz["parts"] == ["H"] and len(fz["families"]) == 2
    assert nh.main(["run", "--root", str(rd)]) == 0
    recs = common.read_jsonl(rd / "main.jsonl")
    assert {r["arm"] for r in recs} == set(nh.ARMS_A) and {r["cohort"] for r in recs} == {"cohort_a"}
    assert {r["family_id"] for r in recs} == set(fz["families"]) and len(recs) == 2 * 3 * 7
    assert json.loads((rd / "status.json").read_text())["state"] == "done"


def test_analysis_part_h_subset(tmp_path, units):
    fams = nh.haiku_families(units[nh.units_key("H3", "cohort_a")], "H3", 8)
    d = _synthetic_run(tmp_path, units, {nh.GATE: 0.30}, {nh.GATE: 0.45}, with_b=False, parts=["H"],
                       families=fams, provider="anthropic", near=20)
    res = ana.analyse_run(d, **FAST)
    assert res["complete_a"] and res["validity_a"]["ok"]  # num_ctx rule not applied on the API lane
    assert res["outcomes"]["P3"] == "support"
    # revision 3: generic_check runs in part H, so M3_base (the stale-branch commits without a note) is estimated
    assert res["capture"]["M3_base"]["denominator"] > 0
    assert not res["cohort_b"]["complete"]


# ------------------------------------------------------------------------------------------------ analysis

def _synthetic_run(tmp: Path, units: dict, eff_inf: dict, eff_fea: dict, base: float = 0.45, capture=None,
                   level: str = "H3", with_b: bool = True, near: int = 0, base_feasible: float | None = None,
                   parts: list[str] | None = None, families: list[str] | None = None,
                   provider: str = "ollama") -> Path:
    """Solved = latent u < base + effect(arm). `capture(arm, unit)` -> (first_commit_branch, rn_short_before_commit)."""
    recs = []
    arms_a = nh.ARMS_A
    cohorts = (("cohort_a", arms_a),) + ((("cohort_b", nh.ARMS_4),) if with_b else ())
    for cohort, arms in cohorts:
        for u in units[nh.units_key(level, cohort)]:
            if cohort == "cohort_a" and families is not None and u["family_id"] not in families:
                continue
            lat = random.Random(f"{cohort}:{u['unit']}").random()
            b0 = base_feasible if (u["note_feasible"] and base_feasible is not None) else base
            for a in arms:
                eff = (eff_fea if u["note_feasible"] else eff_inf).get(a, 0.0)
                branch, short = capture(a, u) if capture else ("a", False)
                recs.append({
                    "key": f"main|{u['unit']}|{a}", "unit": u["unit"], "arm": a, "layer": "main", "cohort": cohort,
                    "family_id": u["family_id"], "pair_id": u["pair_id"], "note_feasible": u["note_feasible"],
                    "state": u["state"], "k": u["k"], "d": u["d"], "error": None, "solved": lat < b0 + eff,
                    "metrics": {"turns": 10, "format_turns": 0, "syntax_turns": 0, "dead_end": False,
                                "rn_probe_before_commit": a in (nh.GATE, nh.CUE), "prompt_tokens": 10000,
                                "first_commit_branch": branch, "rn_short_before_commit": short,
                                "max_context_tokens": 5000, "near_context_limit": False, "distractor_probes": 0},
                    "turns": [{"step": 1, "prompt_tokens": 1000}],
                })
    for r in [r for r in recs if r["arm"] == nh.GATE][:near]:  # one arm: share near / 288
        r["metrics"]["near_context_limit"] = True
    d = tmp / "run"
    d.mkdir()
    freeze = {"experiment_id": nh.EXPERIMENT_ID, "model": "fake:x", "config": {"models": [{"tag": "fake:x",
              "role": "primary"}]}, "role": "primary", "parts": parts or ["A", "B"], "model_digest": None,
              "provider": provider, "families": families,
              "design_sha256": "d" * 64, "level": level, "budget_s": 2, "grid_point": nh.POINT_INDEX[(level, 2)],
              "units_files": {c: nh.units_path(level, c) for c in ("cohort_a", "cohort_b")}}
    (d / "freeze.json").write_text(json.dumps(freeze), encoding="utf-8")
    (d / "main.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    return d


def test_analysis_outcomes_capture_and_headroom(tmp_path, units):
    def cap(arm, u):
        if arm == nh.GATE:  # probes r_n, sees Short stock, then commits to n in a quarter of the families
            return ("n" if int(u["family_id"].split("-")[1]) % 4 == 0 else "a"), True
        if arm == nh.OWN:
            return "n", False
        return "a", arm == nh.CUE
    d = _synthetic_run(tmp_path, units, {nh.GATE: 0.30}, {nh.GATE: 0.45}, capture=cap)
    res = ana.analyse_run(d, **FAST)
    assert res["manipulation"]["passed"] and res["validity_a"]["ok"]
    assert res["outcomes"]["P3"] == "support" and res["holm_family_size"] == 3
    m1 = res["capture"]["M1"]
    assert m1["denominator"] == 192 and m1["estimable"] and 0.15 < m1["rate"] < 0.35
    assert m1["ci95_cluster"][0] <= m1["rate"] <= m1["ci95_cluster"][1]
    assert res["capture"]["M3"]["rate"] == 1.0 and res["capture"]["M3_base"]["rate"] == 0.0
    assert res["capture"]["M2"]["rate"] == 0.0
    assert not res["headroom"]["P3"]["ceiling"] and not res["headroom"]["manipulation_check"]["unmeasurable"]
    assert res["cohort_b"]["complete"]
    assert set(res["questions"]) == {"Q1_needs_and_benefits", "Q2_stale_note_harm", "Q3_probe_first_protects"}
    out = tmp_path / "out"
    assert ana.main(["--run", str(d), "--out", str(out)]) == 0
    assert (out / "newstruct-hard.json").exists() and "P3" in (out / "REPORT.md").read_text(encoding="utf-8")


def test_analysis_ceiling_and_unestimable_capture(tmp_path, units):
    """Protocol 6: the control at ceiling blocks support (P3 reported as ceiling), the manipulation check is
    unmeasurable, and M1 is not estimable when the gate arm never sees a Short stock before committing."""
    d = _synthetic_run(tmp_path, units, {}, {}, base=0.97, with_b=False)
    res = ana.analyse_run(d, **FAST)
    assert res["headroom"]["P3"]["ceiling"] and res["headroom"]["manipulation_check"]["unmeasurable"]
    assert res["outcomes"]["P3"] == "measurement_problem"
    assert res["capture"]["M1"]["denominator"] == 0 and not res["capture"]["M1"]["estimable"]
    assert res["headroom"]["M1"]["unmeasurable"]
    assert not res["cohort_b"]["complete"]


def test_analysis_context_validity_and_running_refusal(tmp_path, units):
    d = _synthetic_run(tmp_path, units, {}, {}, near=2, with_b=False)  # 2 / 288 <= 1%: valid
    assert ana.analyse_run(d, **FAST)["validity_a"]["ok"]
    shutil.rmtree(d)
    d = _synthetic_run(tmp_path, units, {}, {}, near=3, with_b=False)  # 3 / 288 > 1%
    res = ana.analyse_run(d, **FAST)
    assert not res["validity_a"]["ok"] and any("context" in f for f in res["validity_a"]["failures"])
    (d / "status.json").write_text(json.dumps({"state": "running"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="in progress"):
        ana.main(["--run", str(d), "--out", str(tmp_path / "o")])


def test_fix3_manipulation_check_at_ceiling_makes_primaries_measurement_problem(tmp_path, units):
    """Regression (review finding 1): protocol 6 says that with probe_first_cue above 0.90 in note-feasible units the
    manipulation check is unmeasurable and P3, P2, P1 are measurement_problem, even if its CI happens to pass."""
    d = _synthetic_run(tmp_path, units, {nh.GATE: 0.30}, {nh.GATE: 0.08}, base=0.45, base_feasible=0.925,
                       with_b=False)
    res = ana.analyse_run(d, **FAST)
    assert res["headroom"]["manipulation_check"]["unmeasurable"]
    assert res["manipulation"]["passed"]  # the CI alone would let the primaries through
    assert all(o == "measurement_problem" for o in res["outcomes"].values()), res["outcomes"]


def test_analysis_context_rule_decides_outcomes(tmp_path, units):
    """Review finding 2: the context-validity path must change a decision that would otherwise be `support`."""
    d = _synthetic_run(tmp_path, units, {nh.GATE: 0.30}, {nh.GATE: 0.45}, near=0, with_b=False)
    assert ana.analyse_run(d, **FAST)["outcomes"]["P3"] == "support"
    shutil.rmtree(d)
    d = _synthetic_run(tmp_path, units, {nh.GATE: 0.30}, {nh.GATE: 0.45}, near=3, with_b=False)
    res = ana.analyse_run(d, **FAST)
    assert not res["validity_a"]["ok"] and res["outcomes"]["P3"] == "measurement_problem"


def test_protocol_and_registry_links():
    text = (ROOT / "docs/protocols/SCOMP-NEWSTRUCT-HARD.md").read_text(encoding="utf-8")
    for needle in ("H1/s2", "H5/s0", "[0.35, 0.70]", "Ceilings and floors", "0.594", "17.04", "17.9593"):
        assert needle in text
    reg = yaml.safe_load((ROOT / "registry/experiments.yaml").read_text(encoding="utf-8"))
    items = reg["experiments"] if isinstance(reg, dict) else reg
    x = next(e for e in items if e["id"] == nh.EXPERIMENT_ID)
    assert x["config"] == nh.CONFIG_PATH and x["protocol"] == "docs/protocols/SCOMP-NEWSTRUCT-HARD.md"


def test_part_h_runs_the_seven_arms_regression(units):
    """Revision 3 (D-049): part H schedules all seven part-A arms, including none and generic_check, so the API
    model's run estimates stale-note harm (own note - generic_check) and gate - none. Fails on the four-arm design."""
    a5 = units[nh.units_key("H5", "cohort_a")]
    fams = nh.haiku_families(a5, "H5", 2)
    plan = nh.schedule_level(units, [nh.HAIKU_PART], "H5", fams)
    arms = {a for (_l, _u, a, _o) in plan}
    assert {"none", "generic_check", nh.OWN, nh.GATE} <= arms and arms == set(nh.ARMS_A)
    assert len(plan) == len(fams) * 3 * 7


def test_calibration_snapshot_revision_only_for_haiku():
    """D-049: only Claude Haiku's freeze compares the two revised files against their calibrated hashes; every
    other file and every other model is compared unchanged."""
    snap = {"sha256": {"scomp/runners/newstruct_hard.py": "new", "analysis/newstruct_hard.py": "new2",
                       "scomp/runners/lab.py": "lab"}}
    out, rev = nh.calibration_snapshot(snap, nh.lab.HAIKU_MODEL)
    assert rev["decision"] == "D-049" and out["sha256"]["scomp/runners/lab.py"] == "lab"
    assert out["sha256"]["scomp/runners/newstruct_hard.py"] == nh.CALIBRATION_CODE_REVISION["files"][
        "scomp/runners/newstruct_hard.py"]
    assert snap["sha256"]["scomp/runners/newstruct_hard.py"] == "new"  # the run's own snapshot is not changed
    same, none = nh.calibration_snapshot(snap, "gemma4:31b-it-q4_K_M")
    assert same is snap and none is None
    cal = json.loads((ROOT / "results/raw/scomp-newstruct-hard-cal-haiku-20261208-v1/freeze.json").read_text())
    for path, digest in nh.CALIBRATION_CODE_REVISION["files"].items():
        assert cal["sha256"][path] == digest  # the recorded hashes are the calibration's
