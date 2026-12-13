"""SCOMP-PROBE-NEWSTRUCT: generator, design check, units files, arm texts, runner (offline fakes), Haiku provider
(fake client), calibration search and the frozen analysis on synthetic outcomes. Offline; writes only to tmp_path."""
from __future__ import annotations

import json
import math
import os
import random
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))

import clustered  # noqa: E402
import probe_newstruct as ana  # noqa: E402
from scomp.envs import workshop_probe as wp  # noqa: E402
from scomp.memory import gate  # noqa: E402
from scomp.runners import common  # noqa: E402
from scomp.runners import probe_newstruct as pn  # noqa: E402
from scomp.runners.syntax_control import FROZEN_SYSTEM_PROMPT, SYNTAX_BLOCK  # noqa: E402

FAST = {"bootstrap_draws": 400, "randomisation_draws": 2000}
HAIKU_CAP = 35.0  # cost.usd_max of the config (25 USD, raised to 35 by D-022)


@pytest.fixture(scope="module")
def units():
    return pn.load_units(ROOT)


@pytest.fixture(scope="module")
def ctx(units):
    return pn.Context(units)


@pytest.fixture()
def small(units, monkeypatch):
    """The first four families of every units file (runner tests stay fast); the families are real ones."""
    out = {}
    for key, recs in units.items():
        fams = []
        for u in recs:
            if u["family_id"] not in fams:
                fams.append(u["family_id"])
        keep = set(fams[:4])
        out[key] = [u for u in recs if u["family_id"] in keep]
    monkeypatch.setattr(pn, "load_units", lambda root=None: out)
    return out


# ------------------------------------------------------------------------------------------------ design

def test_generator_shapes_and_frozen_classifier():
    fams = wp.generate()
    assert {k: len(v) for k, v in fams.items()} == {"calibration": 16, "cohort_a": 96, "cohort_b": 96}
    for f in fams["calibration"] + fams["cohort_a"][:24]:
        pn.verify_family(f)


def test_verify_design_matches_units_files_and_config():
    out = pn.verify_design(ROOT)
    cfg = pn.load_config(ROOT)
    for key, path in pn.UNITS_PATHS.items():
        data = (ROOT / path).read_bytes()
        assert common.sha256_bytes(data) == out["units_sha256"][key] == pn.cfg_units_sha(cfg, key)
    assert out["units"] == {"calibration": 48, "cohort_a": 288, "cohort_b": 288, "stability": 72}
    assert out["cohorts"]["cohort_a"]["pairs"] == 48


def test_units_records(units):
    a = units["cohort_a"]
    assert sum(1 for u in a if not u["note_feasible"]) == 192
    assert len({u["pair_id"] for u in a}) == 48
    by_fam = {}
    for u in a:
        by_fam.setdefault(u["family_id"], set()).add(u["state"])
    assert all(v == set(wp.STATES) for v in by_fam.values())
    assert {u["family_id"] for u in units["stability"]} <= set(by_fam)


# ------------------------------------------------------------------------------------------------ texts

def test_system_prompt():
    p0 = pn.system_prompt(12, False)
    assert "have at most 12 steps total." in p0 and "have at most 10 steps" not in p0
    assert p0.endswith(pn.NEUTRAL_SENTENCE) and pn.FROZEN_LAST_SENTENCE not in p0
    assert SYNTAX_BLOCK not in p0
    p1 = pn.system_prompt(12, True)
    assert p1.count(SYNTAX_BLOCK) == 1 and p1.replace(SYNTAX_BLOCK + "\n", "") == p0
    assert FROZEN_SYSTEM_PROMPT.count("have at most 10 steps total.") == 1


def test_arm_texts(ctx, units):
    u = next(x for x in units["cohort_a"] if x["state"] == "infeasible_unknown" and x["k"] == 3)
    fam, mate = ctx.family(u), ctx.partner[u["family_id"]]
    texts = {a: pn.first_user_turn(fam, mate, u["state"], a)[0] for a in pn.ARMS_A}
    obs = fam.observation(u["state"])
    cls = gate.classify_note_compatibility(fam.recipes, fam.target, fam.observed_stock(u["state"]), fam.note())
    directive = gate.cue_only_text(cls, fam.scarce_core)
    note, foreign = gate.format_procedure(fam.note()), pn.foreign_example(mate.note())
    assert texts["none"] == obs
    assert texts["generic_check"] == f"{obs}\n\n{pn.GENERIC_CHECK}"
    assert texts[pn.CUE] == f"{obs}\n\n{pn.GENERIC_CHECK}\n\n{directive}"
    assert texts[pn.GATE] == f"{texts[pn.CUE]}\n\n{note}"  # P3: the only difference is the stored note
    assert texts[pn.OWN] == f"{texts['generic_check']}\n\n{note}"
    assert texts[pn.FOREIGN] == f"{texts['generic_check']}\n\n{foreign}"
    assert texts[pn.CUE_FOREIGN] == f"{texts[pn.CUE]}\n\n{foreign}"
    # the directive is identical in the three states of a family (it carries no state information)
    dirs = {gate.cue_only_text(gate.classify_note_compatibility(fam.recipes, fam.target, fam.observed_stock(s),
                                                                fam.note()), fam.scarce_core) for s in wp.STATES}
    assert dirs == {directive}
    assert f"'get 1 {u['r_n']}'" in directive
    # the foreign example names no item of this workshop
    assert not (fam.names() & {x for a in mate.note() for x in pn._action_items(a)})


# ------------------------------------------------------------------------------------------------ runner

def _freeze_fake(tmp: Path, model: str, parts: str, s: int, monkeypatch) -> Path:
    monkeypatch.setattr(pn, "verify_design", lambda root=None: {"stub": True})
    rd = tmp / f"run-{model.replace(':', '-')}"
    assert pn.main(["freeze", "--root", str(rd), "--model", model, "--parts", parts, "--s", str(s)]) == 0
    return rd


def test_runner_note_policy_stop_resume(tmp_path, monkeypatch, small):
    rd = _freeze_fake(tmp_path, "fake:note", "A,B,stability", 2, monkeypatch)
    (rd / "STOP").write_text("stop", encoding="utf-8")
    assert pn.main(["run", "--root", str(rd), "--parts", "stability"]) == 0
    assert json.loads((rd / "status.json").read_text())["state"] == "paused"
    assert not (rd / "main.jsonl").exists()
    (rd / "STOP").unlink()
    assert pn.main(["run", "--root", str(rd), "--parts", "stability"]) == 0
    recs = common.read_jsonl(rd / "main.jsonl")
    n = len(small["stability"]) * 4
    assert len(recs) == n == 48 and len({r["key"] for r in recs}) == len(recs)
    assert pn.main(["run", "--root", str(rd), "--parts", "stability"]) == 0  # resume: nothing repeated
    assert len(common.read_jsonl(rd / "main.jsonl")) == n
    assert json.loads((rd / "status.json").read_text())["state"] == "paused"  # parts A and B still to run
    for r in recs:
        if r["arm"] in (pn.GATE, pn.OWN):  # replaying the stored note solves iff the note is feasible
            assert r["solved"] == r["note_feasible"]
            assert r["memory_sources"] == [f"note:{r['family_id']}"]
            if not r["note_feasible"]:
                assert r["metrics"]["dead_end"] and r["metrics"]["first_commit_step"] == 3
                assert r["metrics"]["rn_probe_step"] == 2 * r["p"] and not r["metrics"]["rn_probe_before_commit"]
        if r["arm"] == pn.CUE:
            assert not r["solved"] and r["memory_sources"] == []
        assert r["budget"] == r["d"] * 2 + (2 if r["note_feasible"] else 3) + 2 and r["s"] == 2


def test_runner_flaky_retry_and_lab_form(tmp_path, monkeypatch, small):
    rd = _freeze_fake(tmp_path, "fake:flaky", "A,B,stability", 1, monkeypatch)
    assert pn.main(["run", "--root", str(rd), "--parts", "stability"]) == 0
    recs = common.read_jsonl(rd / "main.jsonl")
    assert len(recs) == 48 and all(r["error"] is None and r["attempts"] == 2 for r in recs)
    errs = common.read_jsonl(rd / "errors.jsonl")
    assert sum(1 for e in errs if e["kind"] == "infra_error") == 48
    res = json.loads((rd / "result.json").read_text())
    assert not res["complete"] and res["infra_errors"] == 0  # parts A and B still to run
    # lab episode form: idempotent per key
    batch = tmp_path / "batch.jsonl"
    jobs = [{"unit": u["unit"], "task": "main", "arm": a, "seed": 0}
            for u in small["cohort_b"][:3] for a in pn.ARMS_4]
    batch.write_text("\n".join(json.dumps(j) for j in jobs) + "\n", encoding="utf-8")
    out = tmp_path / "out.jsonl"
    for _ in range(2):
        assert pn.main(["episodes", "--batch", str(batch), "--out", str(out), "--model", "fake:note",
                        "--s", "2"]) == 0
    assert len(common.read_jsonl(out)) == 12


def test_calibration_search_rule():
    def r(gc, cue):
        return {"none": 0.0, "generic_check": gc, pn.CUE: cue}
    assert pn.next_s({}, []) == 2
    ev = {2: r(0.9, 0.95)}
    assert pn.next_s(ev, [2]) == 1
    ev[1] = r(0.6, 0.9)  # in band, cue too high -> smaller
    assert pn.next_s(ev, [2, 1]) == 0
    ev[0] = r(0.2, 0.3)  # overshoot
    assert pn.next_s(ev, [2, 1, 0]) is None
    assert pn.choose_s(ev) == {"s": 1, "admitted": True, "p3_ceiling_risk": True}
    ev = {2: r(0.1, 0.2), 3: r(0.2, 0.3), 4: r(0.3, 0.4), 5: r(0.34, 0.5)}
    assert pn.next_s(ev, [2, 3, 4, 5]) is None and pn.choose_s(ev)["admitted"] is False
    ev = {2: r(0.1, 0.2), 3: r(0.5, 0.8)}
    assert pn.next_s(ev, [2, 3]) is None and pn.choose_s(ev) == {"s": 3, "admitted": True, "p3_ceiling_risk": False}


def test_calibrate_fake_oracle(tmp_path, small):
    rd = tmp_path / "cal"
    assert pn.main(["calibrate", "--root", str(rd), "--model", "fake:oracle"]) == 0
    cal = json.loads((rd / "calibration.json").read_text())
    recs = common.read_jsonl(rd / "main.jsonl")
    # the oracle wastes w in 0..3 turns, then follows the safe policy (L*_safe steps: the failed r_n probe is part of
    # L*_safe in note-infeasible units), so it solves iff s >= w
    expect = {}
    for s in cal["evaluated_order"]:
        sol = []
        for u in small["calibration"]:
            w = int(wp.seeded(f"oracle:{u['family_id']}").random() * 4)
            sol.append(s >= w)
        expect[s] = sum(sol) / len(sol)
    for s, rates in cal["rates"].items():
        assert rates["generic_check"] == pytest.approx(expect[int(s)])
    assert cal["s"] == pn.choose_s({int(k): v for k, v in cal["rates"].items()})["s"]
    assert len(recs) == len(small["calibration"]) * 3 * len(cal["evaluated_order"])
    assert pn.main(["calibrate", "--root", str(rd), "--model", "fake:oracle"]) == 0  # rerun: no new episodes
    assert len(common.read_jsonl(rd / "main.jsonl")) == len(recs)


# ------------------------------------------------------------------------------------------------ Haiku provider

class FakeMessages:
    def __init__(self, model=pn.HAIKU_MODEL, fail=None):
        self.model, self.fail, self.requests = model, fail, []

    def create(self, **req):
        self.requests.append(req)
        if self.fail:
            raise self.fail
        usage = SimpleNamespace(input_tokens=1000, output_tokens=200, cache_creation_input_tokens=0,
                                cache_read_input_tokens=0)
        return SimpleNamespace(model=self.model, stop_reason="end_turn", id="msg_1", usage=usage,
                               content=[SimpleNamespace(type="thinking", thinking="..."),
                                        SimpleNamespace(type="text", text='{"thought": "t", "action": "inventory"}')])


def _payload():
    return {"messages": [{"role": "system", "content": "SYS"}, {"role": "user", "content": "U"}],
            "format": pn.ACTION_SCHEMA}


def test_haiku_request_and_ledger(tmp_path):
    led = pn.SpendLedger(tmp_path / "spend.jsonl", 1.0)
    client = SimpleNamespace(messages=FakeMessages())
    chat = pn.HaikuChat(led, client)
    resp = chat(_payload())
    req = client.messages.requests[0]
    assert req["model"] == "claude-haiku-5-5" and req["max_tokens"] == 2048
    assert req["thinking"] == {"type": "adaptive"}
    assert req["output_config"] == {"effort": "medium", "format": {"type": "json_schema", "schema": pn.ACTION_SCHEMA}}
    assert "temperature" not in req and "seed" not in json.dumps(req)
    assert req["system"] == "SYS" and req["messages"] == [{"role": "user", "content": "U"}]
    assert resp["message"]["content"] == '{"thought": "t", "action": "inventory"}'
    assert resp["cost_nano"] == 100 * 1000 + 500 * 200 == pn.haiku_charge({"input_tokens": 1000, "output_tokens": 200})
    ev = common.read_jsonl(tmp_path / "spend.jsonl")
    assert [e["event"] for e in ev] == ["reserve", "settle"] and ev[1]["nano"] == resp["cost_nano"]
    assert pn.SpendLedger(tmp_path / "spend.jsonl", 1.0).booked == resp["cost_nano"]  # reopened ledger


def test_haiku_cap_mismatch_and_errors(tmp_path):
    led = pn.SpendLedger(tmp_path / "spend.jsonl", 0.000001)
    with pytest.raises(pn.CapReached):
        pn.HaikuChat(led, SimpleNamespace(messages=FakeMessages()))(_payload())
    led = pn.SpendLedger(tmp_path / "spend2.jsonl", 1.0)
    with pytest.raises(pn.ModelMismatch):
        pn.HaikuChat(led, SimpleNamespace(messages=FakeMessages(model="other")))(_payload())
    led = pn.SpendLedger(tmp_path / "spend3.jsonl", 1.0)
    with pytest.raises(OSError):
        pn.HaikuChat(led, SimpleNamespace(messages=FakeMessages(fail=OSError("reset"))))(_payload())
    ev = common.read_jsonl(tmp_path / "spend3.jsonl")
    assert ev[-1]["event"] == "settle" and ev[-1]["nano"] == ev[0]["nano"]  # unknown outcome: charged the reserve
    # a crash between reserve and settle counts at the reserve when reopened
    common.append_jsonl(tmp_path / "spend4.jsonl", {"event": "reserve", "call": 1, "unit": "u", "nano": 77})
    assert pn.SpendLedger(tmp_path / "spend4.jsonl", 1.0).booked == 77


def test_real_models_refuse_without_syntax_decision():
    cfg = pn.load_config(ROOT)
    cfg["prompt"]["syntax_decision"], cfg["status"] = None, "draft"  # state before the 4.3 decision and the freeze
    with pytest.raises(SystemExit, match="syntax_decision"):
        pn.check_real_model_ready(cfg, "gemma4:12b-it-q4_K_M", pn.snapshot(cfg, ROOT), ROOT, need_frozen=False)
    with pytest.raises(SystemExit, match="frozen"):
        pn.check_real_model_ready(cfg, "gemma4:12b-it-q4_K_M", pn.snapshot(cfg, ROOT), ROOT, need_frozen=True)


# ------------------------------------------------------------------------------------------------ analysis

def _synthetic_run(tmp: Path, units: dict, model: str, role: str, eff_infeasible: dict, eff_feasible: dict,
                   base: float = 0.4, drop=None, design_sha256: str | None = "d" * 64,
                   errors: list[dict] | None = None, fmt_b: int = 0, freeze_role: str | None = None,
                   eff_b_feasible: dict | None = None) -> Path:
    """Solved = latent u < base + effect(arm): a monotone coupling (discordant pairs all favour the larger arm).
    `drop(record)` removes records (incomplete runs)."""
    recs = []
    layers = (("main", "cohort_a", pn.ARMS_A), ("main", "cohort_b", pn.ARMS_4), ("stability", "stability", pn.ARMS_4))
    for layer, cohort, arms in layers:
        for u in units[cohort]:
            lat = random.Random(f"{model}:{layer}:{u['unit']}").random()
            for i, a in enumerate(arms):
                feas = eff_b_feasible if (eff_b_feasible is not None and cohort == "cohort_b") else eff_feasible
                eff = (feas if u["note_feasible"] else eff_infeasible).get(a, 0.0)
                tokens = 1000 + 100 * pn.ARMS_A.index(a)
                recs.append({
                    "key": f"{layer}|{u['unit']}|{a}", "unit": u["unit"], "arm": a, "layer": layer,
                    "cohort": cohort, "family_id": u["family_id"], "pair_id": u["pair_id"],
                    "note_feasible": u["note_feasible"], "k": u["k"], "d": u["d"], "error": None,
                    "solved": lat < base + eff,
                    "metrics": {"turns": 10, "format_turns": fmt_b if cohort == "cohort_b" else 0,
                                "syntax_turns": 0, "dead_end": False,
                                "rn_probe_before_commit": a in (pn.GATE, pn.CUE), "prompt_tokens": 10 * tokens},
                    "turns": [{"step": 1, "prompt_tokens": tokens}],
                })
    if drop is not None:
        recs = [r for r in recs if not drop(r)]
    d = tmp / model.replace(":", "-")
    d.mkdir()
    cfg = {"models": [{"tag": model, "role": role}]}
    freeze = {"model": model, "config": cfg, "parts": list(pn.PARTS), "model_digest": "sha-" + model}
    if design_sha256 is not None:
        freeze["design_sha256"] = design_sha256
    if freeze_role is not None:
        freeze["role"] = freeze_role
    (d / "freeze.json").write_text(json.dumps(freeze), encoding="utf-8")
    (d / "main.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    if errors:
        (d / "errors.jsonl").write_text("".join(json.dumps(e) + "\n" for e in errors), encoding="utf-8")
    return d


def test_analysis_supported_and_rejected(tmp_path, units):
    eff = {pn.GATE: 0.30}
    runs = [_synthetic_run(tmp_path, units, m, "primary", eff, {pn.GATE: 0.5}) for m in ("ma", "mb")]
    res = ana.analyse_runs(runs, **FAST)
    assert res["holm_family_size"] == 6
    for pid in ("P3", "P2", "P1"):
        v = res["verdicts"][pid]
        assert v["outcomes_a"] == {"ma": "support", "mb": "support"} and v["final"] == "supported"
    assert res["models"]["ma"]["manipulation"]["passed"]
    assert res["models"]["ma"]["secondary"]["directive_harm_feasible"] is False
    # no effect anywhere: ties only, CI [0, 0] -> reject; manipulation check fails -> measurement_problem
    tmp2 = tmp_path / "null"
    tmp2.mkdir()
    runs = [_synthetic_run(tmp2, units, m, "primary", {}, {pn.GATE: 0.5}) for m in ("ma", "mb")]
    res = ana.analyse_runs(runs, **FAST)
    assert res["verdicts"]["P3"]["outcomes_a"] == {"ma": "reject", "mb": "reject"}
    assert res["verdicts"]["P3"]["final"] == "rejected"
    tmp3 = tmp_path / "manip"
    tmp3.mkdir()
    runs = [_synthetic_run(tmp3, units, m, "primary", eff, {}) for m in ("ma", "mb")]
    res = ana.analyse_runs(runs, **FAST)
    assert not res["models"]["ma"]["manipulation"]["passed"]
    assert set(res["verdicts"]["P3"]["outcomes_a"].values()) == {"measurement_problem"}
    assert "REPORT" not in ana.report(res)[:0] and ana.report(res).startswith("# SCOMP-PROBE-NEWSTRUCT")


def test_type1_error_and_power_match_planning():
    """Section 8: 96 family clusters of 2 units, 25% discordant, Holm step 1 of 9. Under no effect P(support) is
    small; at +15 pp it is high (planning: 0.92 at rho = 0)."""
    def sim(wins_p: float, losses_p: float, seed: int) -> str:
        rng = random.Random(seed)
        t, c, fam = {}, {}, {}
        for f in range(96):
            for s in range(2):
                u = f"f{f}:{s}"
                fam[u] = f"f{f}"
                x = rng.random()
                t[u], c[u] = (1, 0) if x < wins_p else (0, 1) if x < wins_p + losses_p else (1, 1) if x < 0.6 else (0, 0)
        res = clustered.paired_contrast(t, c, fam, f"sim{seed}", bootstrap_draws=400, randomisation_draws=4000)
        return clustered.decide(res, min(1.0, res["p"] * 9))
    n = 60
    null = [sim(0.125, 0.125, 1000 + i) for i in range(n)]
    alt = [sim(0.20, 0.05, 2000 + i) for i in range(n)]
    assert sum(o == "support" for o in null) / n <= 0.05
    assert sum(o == "support" for o in alt) / n >= 0.75


# ------------------------------------------------------------------------------------------------ fix round 1
# Regression tests for the independent review of the implementation (2026-12-06). Each failed on the code before
# its fix.

def _broken_chat(*_a, **_k):
    def chat(_payload):
        raise OSError("fake HTTP 500 from a reachable server")
    return chat


def _lab_batch(tmp: Path, unit_recs: list[dict], arms=pn.ARMS_4) -> Path:
    batch = tmp / "batch.jsonl"
    jobs = [{"unit": u["unit"], "task": "main", "arm": a, "seed": 0} for u in unit_recs for a in arms]
    batch.write_text("\n".join(json.dumps(j) for j in jobs) + "\n", encoding="utf-8")
    return batch


def test_fix1_calibration_infra_errors_are_measurement_problem(tmp_path, monkeypatch, small):
    """Infra errors above 2% at an evaluated s: outcome measurement_problem, no s, no admission verdict, status
    failed, non-zero exit; errored episodes are excluded from the rates."""
    target = wp.from_spec(small["calibration"][0]["spec"]).target
    orig = pn.FakeChat.__call__

    def call(self, payload):
        first = payload["messages"][1]["content"]
        if f"Goal: craft {target}." in first and pn.GENERIC_CHECK not in first:  # arm none of one family
            raise OSError("fake HTTP 500")
        return orig(self, payload)
    monkeypatch.setattr(pn.FakeChat, "__call__", call)
    rd = tmp_path / "cal"
    code = pn.main(["calibrate", "--root", str(rd), "--model", "fake:oracle"])
    cal = json.loads((rd / "calibration.json").read_text())
    assert code != 0
    assert cal["outcome"] == "measurement_problem" and cal["admitted"] is None and cal["s"] is None
    assert json.loads((rd / "status.json").read_text())["state"] == "failed"
    recs = common.read_jsonl(rd / "main.jsonl")
    s0 = cal["evaluated_order"][0]
    errored = [r for r in recs if r["s"] == s0 and r["error"] is not None]
    assert len(errored) == 3
    ok = [r for r in recs if r["s"] == s0 and r["arm"] == "none" and r["error"] is None]
    assert cal["rates"][str(s0)]["none"] == pytest.approx(sum(r["solved"] for r in ok) / len(ok))


def test_fix2_circuit_breaker_run_calibrate_episodes(tmp_path, monkeypatch, small):
    """Five consecutive infra-error episodes: stop as failed (exit 2) without recording them; resume redoes them."""
    rd = _freeze_fake(tmp_path, "fake:note", "A", 2, monkeypatch)
    real_make = pn.make_chat
    monkeypatch.setattr(pn, "make_chat", _broken_chat)
    assert pn.main(["run", "--root", str(rd)]) == 2
    assert common.read_jsonl(rd / "main.jsonl") == []
    assert json.loads((rd / "status.json").read_text())["state"] == "failed"
    errs = common.read_jsonl(rd / "errors.jsonl")
    assert sum(1 for e in errs if e["kind"] == "circuit_breaker") == 1
    # the breaker trips at the 5th failed episode; the whole first unit (7 arms, all failed) stays unrecorded
    assert pn.BREAKER_EPISODES == 5
    assert sum(1 for e in errs if e["kind"] == "infra_error_unrecorded") == 7
    monkeypatch.setattr(pn, "make_chat", real_make)
    assert pn.main(["run", "--root", str(rd)]) == 0
    recs = common.read_jsonl(rd / "main.jsonl")
    assert len(recs) == len(small["cohort_a"]) * 7 and all(r["error"] is None for r in recs)
    # calibration
    monkeypatch.setattr(pn, "make_chat", _broken_chat)
    cal = tmp_path / "cal"
    assert pn.main(["calibrate", "--root", str(cal), "--model", "fake:oracle"]) == 2
    assert common.read_jsonl(cal / "main.jsonl") == [] and not (cal / "calibration.json").exists()
    # lab episode form
    out = tmp_path / "lab" / "out.jsonl"
    out.parent.mkdir()
    batch = _lab_batch(tmp_path, small["cohort_b"][:3])
    assert pn.main(["episodes", "--batch", str(batch), "--out", str(out), "--model", "fake:note", "--s", "2"]) == 2
    assert common.read_jsonl(out) == []
    assert any(e["kind"] == "circuit_breaker" for e in common.read_jsonl(out.with_name("errors.jsonl")))


def _api_error(status: int | None, headers: dict | None = None):
    import anthropic
    import httpx
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    if status is None:
        return anthropic.APITimeoutError(request=req)
    cls = {429: anthropic.RateLimitError, 400: anthropic.BadRequestError}[status]
    return cls("error", response=httpx.Response(status, request=req, headers=headers or {}), body=None)


def _ok_reply(action: str = "inventory"):
    usage = SimpleNamespace(input_tokens=1000, output_tokens=200, cache_creation_input_tokens=0,
                            cache_read_input_tokens=0)
    return SimpleNamespace(model=pn.HAIKU_MODEL, stop_reason="end_turn", id="msg_1", usage=usage,
                           content=[SimpleNamespace(type="text", text=json.dumps({"thought": "t", "action": action}))])


class ScriptedMessages:
    """messages.create: raises or answers per a script ('ok' answers), then always answers."""

    def __init__(self, script=()):
        self.script, self.requests = list(script), []

    def create(self, **req):
        self.requests.append(req)
        item = self.script.pop(0) if self.script else "ok"
        if item != "ok":
            raise item
        return _ok_reply()


class FakeClock:
    def __init__(self):
        self.t, self.sleeps = 1000.0, []

    def monotonic(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def _haiku(ledger, script=()):
    msgs = ScriptedMessages(script)
    chat = pn.HaikuChat(ledger, SimpleNamespace(messages=msgs))
    clock = FakeClock()
    chat.clock, chat.sleep = clock.monotonic, clock.sleep
    return chat, msgs, clock


def test_fix3_haiku_retry_loop_as_scomp16(tmp_path, monkeypatch):
    import anthropic
    seen = {}

    class Recorder:
        def __init__(self, **kw):
            seen.update(kw)
    monkeypatch.setattr(anthropic, "Anthropic", Recorder)
    pn.HaikuChat(pn.SpendLedger(None, 1.0))
    assert seen == {"max_retries": 0, "timeout": 65.0}
    # 429 twice, then success: back-off, a reserve per HTTP attempt, 429 attempts booked at 0, not an infra error
    led = pn.SpendLedger(tmp_path / "spend.jsonl", 1.0)
    chat, msgs, clock = _haiku(led, [_api_error(429, {"retry-after": "3"}), _api_error(429), "ok"])
    resp = chat(_payload())
    assert resp["done"] and len(msgs.requests) == 3
    ev = common.read_jsonl(tmp_path / "spend.jsonl")
    assert [e["event"] for e in ev] == ["reserve", "settle"] * 3
    assert [e["nano"] for e in ev if e["event"] == "settle"] == [0, 0, resp["cost_nano"]]
    assert [e["status"] for e in ev if e["event"] == "settle"] == [429, 429, 200]
    assert sum(clock.sleeps) >= 3 + 4 - 1e-6
    assert led.booked == resp["cost_nano"]
    # a timed-out attempt may have been billed: booked at its reserve; raised as an infra error
    led2 = pn.SpendLedger(tmp_path / "spend2.jsonl", 1.0)
    chat, msgs, _ = _haiku(led2, [_api_error(None)])
    with pytest.raises(anthropic.APITimeoutError):
        chat(_payload())
    ev = common.read_jsonl(tmp_path / "spend2.jsonl")
    assert len(msgs.requests) == 1 and ev[1]["nano"] == ev[0]["nano"] > 0
    # 400: booked at 0, raised at once
    chat, msgs, _ = _haiku(pn.SpendLedger(tmp_path / "spend3.jsonl", 1.0), [_api_error(400)])
    with pytest.raises(anthropic.BadRequestError):
        chat(_payload())
    assert len(msgs.requests) == 1 and common.read_jsonl(tmp_path / "spend3.jsonl")[1]["nano"] == 0
    # persistent 429: bounded retries, then a rate-limit stop that is not an infrastructure error
    chat, msgs, _ = _haiku(pn.SpendLedger(tmp_path / "spend4.jsonl", 1.0), [_api_error(429)] * 4)
    with pytest.raises(pn.RateLimited):
        chat(_payload())
    assert len(msgs.requests) == 4 and not issubclass(pn.RateLimited, pn.infra_errors("anthropic"))
    # body bound of the frozen runner: refused before any reserve
    big = _payload()
    big["messages"][1]["content"] = "x" * (pn.HAIKU_MAX_BODY + 1)
    chat, msgs, _ = _haiku(pn.SpendLedger(tmp_path / "spend5.jsonl", 1.0))
    with pytest.raises(pn.BodyTooLarge):
        chat(big)
    assert msgs.requests == [] and common.read_jsonl(tmp_path / "spend5.jsonl") == []


def test_fix3_costs_from_ledgers_and_lab_form_cap(tmp_path, monkeypatch, small):
    """Calibration cost = the ledger's booked amount (a billed timed-out attempt and the discarded first attempt of
    a rerun episode included), not the sum of episode cost_nano. The lab form stops cleanly at the cap."""
    keep = {u["family_id"] for u in small["calibration"][:6]}
    tiny = dict(small, calibration=[u for u in small["calibration"] if u["family_id"] in keep])
    monkeypatch.setattr(pn, "load_units", lambda root=None: tiny)
    monkeypatch.setattr(pn, "check_real_model_ready", lambda *a, **k: {"model": pn.HAIKU_MODEL, "digest": None})
    monkeypatch.setattr(pn, "S_MAX_VALUES", 1)
    monkeypatch.setattr(pn.HaikuChat, "spacing_s", 0.0, raising=False)
    client = SimpleNamespace(messages=ScriptedMessages(["ok", "ok", _api_error(None)]))
    rd = tmp_path / "cal"
    pn.cmd_calibrate(SimpleNamespace(root=str(rd), model=pn.HAIKU_MODEL, client=client))
    cal = json.loads((rd / "calibration.json").read_text())
    booked = pn.SpendLedger(rd / "spend.jsonl", 100.0).booked
    episode_nano = sum(r["metrics"]["cost_nano"] for r in common.read_jsonl(rd / "main.jsonl"))
    assert booked > episode_nano
    assert cal["cost_usd"] == pytest.approx(booked / pn.NANO)
    # lab form: the ledger next to --out is already at the cap -> exit 3, nothing recorded, no crash
    out = tmp_path / "lab" / "out.jsonl"
    out.parent.mkdir()
    common.append_jsonl(out.with_name("spend.jsonl"), {"event": "reserve", "call": 1, "unit": "u",
                                                       "nano": int((HAIKU_CAP - 0.001) * pn.NANO)})
    batch = _lab_batch(tmp_path, small["cohort_b"][:2])
    code = pn.cmd_episodes(SimpleNamespace(batch=str(batch), out=str(out), model=pn.HAIKU_MODEL, s=2,
                                           client=SimpleNamespace(messages=ScriptedMessages()), calibration=""))
    assert code == 3 and common.read_jsonl(out) == []


@pytest.fixture(scope="module")
def two_models(units, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("two")
    runs = [_synthetic_run(tmp, units, m, "primary", {pn.GATE: 0.30}, {pn.GATE: 0.5}) for m in ("ma", "mb")]
    return ana.analyse_runs(runs, **FAST)


def test_fix4_analysis_requires_exact_unit_sets(tmp_path, units):
    a0 = units["cohort_a"][0]
    fam_b = units["cohort_b"][0]["family_id"]
    eff = {pn.GATE: 0.30}
    runs = [
        _synthetic_run(tmp_path, units, "ma", "primary", eff, {pn.GATE: 0.5},
                       drop=lambda r: r["cohort"] == "cohort_b" and r["family_id"] == fam_b),
        # a whole family missing in cohort A (every arm): the primaries alone would still be computable
        _synthetic_run(tmp_path, units, "mb", "primary", eff, {pn.GATE: 0.5},
                       drop=lambda r: r["cohort"] == "cohort_a" and r["family_id"] == a0["family_id"]),
        # one episode of a non-primary arm missing
        _synthetic_run(tmp_path, units, "mc", "primary", eff, {pn.GATE: 0.5},
                       drop=lambda r: r["cohort"] == "cohort_a" and r["unit"] == a0["unit"] and r["arm"] == "none"),
        _synthetic_run(tmp_path, units, "md", "primary", eff, {pn.GATE: 0.5}),
    ]
    res = ana.analyse_runs(runs, **FAST)
    assert res["holm_family_size"] == 6
    for tag in ("mb", "mc"):
        assert res["models"][tag]["dropped"] and res["models"][tag]["primaries"] == {}
        assert all(tag not in v["outcomes_a"] for v in res["verdicts"].values())
    assert set(res["verdicts"]["P3"]["outcomes_a"]) == {"ma", "md"}
    assert res["models"]["ma"]["outcomes_b"] == {"P3": "incomplete", "P2": "incomplete", "P1": "incomplete"}
    assert res["models"]["md"]["outcomes_b"]["P3"] == "support"
    assert res["dropped_models"] == {"mb": res["models"]["mb"]["dropped"], "mc": res["models"]["mc"]["dropped"]}


def test_fix5_foreign_contrasts_cluster_by_pair(two_models):
    sec = two_models["models"]["ma"]["secondary"]
    for key in ("P1:feasible", f"{pn.GATE}-{pn.CUE_FOREIGN}:infeasible", f"{pn.OWN}-{pn.FOREIGN}:infeasible",
                f"{pn.FOREIGN}-generic_check:infeasible"):
        assert sec[key]["clusters"] == 48, key
    assert sec["P1:all_units"]["clusters"] == 48 and sec["P1:all_units"]["cluster_size"] == 6
    assert sec["P3:feasible"]["clusters"] == 96 and sec[f"{pn.OWN}-generic_check:infeasible"]["clusters"] == 96


def test_fix6_analysis_pooled_tokens_validity_single_model(tmp_path, units, two_models):
    pm = two_models["models"]["ma"]
    for pid in ("P3", "P2", "P1"):
        assert pm["pooled_ab"][pid]["units"] == 384
    assert pm["prompt_tokens"][pn.GATE]["first_turn_mean"] == 1000 + 100 * pn.ARMS_A.index(pn.GATE)
    assert "prompt tokens" in ana.report(two_models)
    eff = {pn.GATE: 0.30}
    # validity: verify_design hash missing in freeze.json, or a recorded digest change
    runs = [_synthetic_run(tmp_path, units, "ma", "primary", eff, {pn.GATE: 0.5}, design_sha256=None),
            _synthetic_run(tmp_path, units, "mb", "primary", eff, {pn.GATE: 0.5},
                           errors=[{"kind": "digest_changed", "message": "x"}])]
    res = ana.analyse_runs(runs, **FAST)
    assert set(res["verdicts"]["P3"]["outcomes_a"].values()) == {"measurement_problem"}
    assert any("verify_design" in f for f in res["models"]["ma"]["validity_a"]["failures"])
    assert any("digest" in f for f in res["models"]["mb"]["validity_a"]["failures"])
    # a single complete primary model: standard 4.2 labels
    tmp2 = tmp_path / "single"
    tmp2.mkdir()
    res = ana.analyse_runs([_synthetic_run(tmp2, units, "ma", "primary", {}, {pn.GATE: 0.5})], **FAST)
    v = res["verdicts"]["P3"]
    assert v["outcomes_a"] == {"ma": "reject"} and v["verdict_a"] == "inconclusive"
    assert v["label"] == "rejected for that model only"


def test_fix6_runner_digest_recheck(tmp_path, monkeypatch, small):
    rd = _freeze_fake(tmp_path, "fake:note", "A", 2, monkeypatch)
    monkeypatch.setattr(pn, "DIGEST_EVERY_UNITS", 5, raising=False)
    monkeypatch.setattr(pn.Executor, "model_digest", lambda self: "sha-changed", raising=False)
    assert pn.main(["run", "--root", str(rd)]) == 2
    assert len(common.read_jsonl(rd / "main.jsonl")) == 5 * 7
    assert json.loads((rd / "status.json").read_text())["state"] == "failed"
    assert any(e["kind"] == "digest_changed" for e in common.read_jsonl(rd / "errors.jsonl"))


def test_fix6_wall_clock_throughput():
    recs = [{"started_utc": "2026-12-06T10:00:00+00:00", "ended_utc": "2026-12-06T10:00:30+00:00"},
            {"started_utc": "2026-12-06T10:30:00+00:00", "ended_utc": "2026-12-06T11:00:00+00:00"}]
    assert pn.wall_clock_eph(recs) == pytest.approx(2.0)


def _fake_calibration(tmp: Path, model: str, ratio: float | None, s: int = 2, cost_usd: float = 0.0,
                      spend_nano: int = 0, admitted: bool = True) -> Path:
    cal = tmp / f"cal-{model.replace(':', '-')}"
    cal.mkdir()
    cfg = pn.load_config(ROOT)
    sha = pn.snapshot(cfg, ROOT)["sha256"]
    (cal / "freeze.json").write_text(json.dumps({
        "kind": "calibration", "experiment_id": pn.EXPERIMENT_ID, "model": model, "sha256": sha, "config": cfg,
        "model_entry": pn.model_config(cfg, model)}))
    gate_ = None if ratio is None else {"ratio": ratio, "below_0.67": ratio < 0.67}
    (cal / "calibration.json").write_text(json.dumps({
        "experiment_id": pn.EXPERIMENT_ID, "model": model, "outcome": "admitted" if admitted else "not_admitted",
        "admitted": admitted, "s": s if admitted else None, "p3_ceiling_risk": False,
        "replan_gate": gate_, "cost_usd": cost_usd, "cost_usd_per_episode": 0.001}))
    if spend_nano:
        common.append_jsonl(cal / "spend.jsonl", {"event": "reserve", "call": 1, "unit": "u", "nano": spend_nano})
        common.append_jsonl(cal / "spend.jsonl", {"event": "settle", "call": 1, "unit": "u", "nano": spend_nano})
    return cal


def test_fix6_freeze_replan_gate_and_fix3_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(pn, "verify_design", lambda root=None: {"stub": True})
    monkeypatch.setattr(pn, "check_real_model_ready", lambda cfg, model, *a, **k: {"model": model, "digest": "x"})
    real_cfg = pn.load_config

    def cfg_s2(root=common.ROOT):
        cfg = real_cfg(root)
        for m in cfg["models"]:
            m["params"]["budget_s"] = 2
        return cfg
    monkeypatch.setattr(pn, "load_config", cfg_s2)
    gemma = "gemma4:12b-it-q4_K_M"
    slow = _fake_calibration(tmp_path, gemma, 0.5)
    with pytest.raises(SystemExit, match="re-planning"):
        pn.main(["freeze", "--root", str(tmp_path / "r1"), "--model", gemma, "--parts", "A", "--calibration",
                 str(slow)])
    assert pn.main(["freeze", "--root", str(tmp_path / "r2"), "--model", gemma, "--parts", "A", "--calibration",
                    str(slow), "--replan-accepted", "owner accepted 31 h on 2026-12-07"]) == 0
    assert json.loads((tmp_path / "r2" / "freeze.json").read_text())["replan_accepted"].startswith("owner")
    # Haiku: the run cap is usd_max minus what the calibration ledger booked (not the calibration's cost field)
    hk = _fake_calibration(tmp_path, pn.HAIKU_MODEL, None, cost_usd=0.0, spend_nano=int(1.5 * pn.NANO))
    assert pn.main(["freeze", "--root", str(tmp_path / "r3"), "--model", pn.HAIKU_MODEL, "--parts", "A",
                    "--calibration", str(hk)]) == 0
    fr = json.loads((tmp_path / "r3" / "freeze.json").read_text())
    assert fr["api_cap_usd"] == pytest.approx(HAIKU_CAP - 1.5)


def test_fix6_run_refuses_b_before_a(tmp_path, monkeypatch, small):
    rd = _freeze_fake(tmp_path, "fake:note", "A,B", 2, monkeypatch)
    with pytest.raises(SystemExit, match="part A"):
        pn.main(["run", "--root", str(rd), "--parts", "B"])
    assert pn.main(["run", "--root", str(rd), "--parts", "A"]) == 0
    assert pn.main(["run", "--root", str(rd), "--parts", "B"]) == 0
    with pytest.raises(SystemExit, match="part A"):
        pn.main(["freeze", "--root", str(tmp_path / "bonly"), "--model", "fake:note", "--parts", "B", "--s", "2"])


def test_fix7_calibration_resume_ignores_other_models_config(tmp_path, monkeypatch, small):
    real_snapshot, real_cfg = pn.snapshot, pn.load_config
    rd = tmp_path / "cal"
    rd.mkdir()
    (rd / "STOP").write_text("stop", encoding="utf-8")
    assert pn.main(["calibrate", "--root", str(rd), "--model", "fake:oracle"]) == 0  # paused before any unit
    (rd / "STOP").unlink()

    def snap_cfg_edited(cfg, root=common.ROOT):  # the config file was edited by another lane
        out = real_snapshot(cfg, root)
        out["sha256"] = dict(out["sha256"], **{pn.CONFIG_PATH: "0" * 64})
        return out

    def cfg_other_model(root=common.ROOT):
        cfg = real_cfg(root)
        next(m for m in cfg["models"] if m["tag"] == "qwen3.5:9b-q4_K_M")["params"]["budget_s"] = 3
        return cfg
    monkeypatch.setattr(pn, "snapshot", snap_cfg_edited)
    monkeypatch.setattr(pn, "load_config", cfg_other_model)
    assert pn.main(["calibrate", "--root", str(rd), "--model", "fake:oracle"]) == 0
    assert (rd / "calibration.json").exists()
    # this model's own entry changed: refused
    rd2 = tmp_path / "cal2"
    rd2.mkdir()
    (rd2 / "STOP").write_text("stop", encoding="utf-8")
    monkeypatch.setattr(pn, "load_config", real_cfg)
    assert pn.main(["calibrate", "--root", str(rd2), "--model", "fake:oracle"]) == 0
    (rd2 / "STOP").unlink()

    def cfg_own(root=common.ROOT):
        cfg = real_cfg(root)
        cfg["models"].append({"tag": "fake:oracle", "provider": "fake", "params": {"budget_s": 1}})
        return cfg
    monkeypatch.setattr(pn, "load_config", cfg_own)
    with pytest.raises(SystemExit, match="own config entry"):
        pn.main(["calibrate", "--root", str(rd2), "--model", "fake:oracle"])


def test_fix8_l_safe_is_the_simulated_safe_policy(units):
    """L*_safe: the non-clairvoyant safe policy starts on the stored note's branch, probes r_n before the commit and
    on Short stock switches to the alternative: 2d+2 when the note is feasible, 2d+3 when it is not."""
    for recs in units.values():
        for u in recs:
            assert u["l_safe"] == 2 * u["d"] + (2 if u["note_feasible"] else 3), u["unit"]
    for spec in {u["family_id"]: u["spec"] for u in units["calibration"]}.values():
        f = wp.from_spec(spec)
        for st in wp.STATES:
            plan = f.safe_plan(st)
            assert plan[0] == f"get 1 {f.branch_raw[wp.NOTE]}" and len(plan) == f.l_safe(st)


def test_fix9_protocol_implementation_section():
    text = (ROOT / "docs/protocols/SCOMP-PROBE-NEWSTRUCT.md").read_text(encoding="utf-8")
    assert "\n## 12. Implementation (" in text
    sec = text.split("\n## 12. Implementation (", 1)[1]
    cfg = pn.load_config(ROOT)
    for key in pn.UNITS_PATHS:
        assert pn.cfg_units_sha(cfg, key) in sec, key
    for word in ("2d + 3", "circuit breaker", "4/4/2/2/2/2", "syntax_decision"):
        assert word in sec, word


# ------------------------------------------------------------------------------------------------ fix round 2
# Regression tests for the second independent review (2026-12-06, decisions of the main session). Each failed on the
# code before its fix.

def test_r2_replication_is_gated_by_cohort_b_validity_and_manipulation(tmp_path, units):
    """A cohort-B contrast counts for replication only when that model's B outcome is not measurement_problem."""
    eff = {pn.GATE: 0.30}
    for name, kw in (("fmt", {"fmt_b": 10}), ("manip", {"eff_b_feasible": {}})):
        sub = tmp_path / name
        sub.mkdir()
        runs = [_synthetic_run(sub, units, m, "primary", eff, {pn.GATE: 0.5}, **kw) for m in ("ma", "mb")]
        res = ana.analyse_runs(runs, **FAST)
        v = res["verdicts"]["P3"]
        assert v["verdict_a"] == "supported"
        assert v["outcomes_b"] == {"ma": "measurement_problem", "mb": "measurement_problem"}, name
        assert v["final"] == "inconclusive (not replicated)", name


def test_r2_freeze_parts_prefix_and_run_order(tmp_path, monkeypatch, units):
    monkeypatch.setattr(pn, "verify_design", lambda root=None: {"stub": True})
    for bad in ("stability", "B", "A,stability", "B,stability"):
        with pytest.raises(SystemExit):
            pn.main(["freeze", "--root", str(tmp_path / bad.replace(",", "_")), "--model", "fake:note", "--parts",
                     bad, "--s", "2"])
    rd = tmp_path / "ba"
    assert pn.main(["freeze", "--root", str(rd), "--model", "fake:note", "--parts", "stability,B,A", "--s", "2"]) == 0
    assert json.loads((rd / "freeze.json").read_text())["parts"] == ["A", "B", "stability"]
    plan = pn.schedule(units, ["stability", "B", "A"])
    order = [pn.part_of(lay, u) for lay, u, _a, _o in plan]
    assert order == sorted(order, key=pn.PARTS.index)


def test_r2_analysis_refuses_two_runs_of_one_model(tmp_path, units):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    runs = [_synthetic_run(a, units, "ma", "primary", {}, {}), _synthetic_run(b, units, "ma", "primary", {}, {})]
    with pytest.raises(ValueError, match="ma"):
        ana.analyse_runs(runs, **FAST)


def test_r2_lab_form_counts_other_spend_dirs(tmp_path, monkeypatch, small):
    monkeypatch.setattr(pn, "check_real_model_ready", lambda *a, **k: {"model": pn.HAIKU_MODEL, "digest": None})
    other = tmp_path / "other"
    other.mkdir()
    common.append_jsonl(other / "spend.jsonl", {"event": "reserve", "call": 1, "unit": "u",
                                                "nano": int((HAIKU_CAP - 0.001) * pn.NANO)})
    out = tmp_path / "lab" / "out.jsonl"
    out.parent.mkdir()
    batch = _lab_batch(tmp_path, small["cohort_b"][:2])
    code = pn.main(["episodes", "--batch", str(batch), "--out", str(out), "--model", pn.HAIKU_MODEL, "--s", "2",
                    "--spend-dir", str(other)])
    assert code == 3 and common.read_jsonl(out) == []


def test_r2_freeze_role_and_fallback_primary(tmp_path, monkeypatch, units):
    monkeypatch.setattr(pn, "verify_design", lambda root=None: {"stub": True})
    monkeypatch.setattr(pn, "check_real_model_ready", lambda cfg, model, *a, **k: {"model": model, "digest": "x"})
    real_cfg = pn.load_config

    def cfg_s2(root=common.ROOT):
        cfg = real_cfg(root)
        for m in cfg["models"]:
            m["params"]["budget_s"] = 2
        return cfg
    monkeypatch.setattr(pn, "load_config", cfg_s2)
    gemma, qwen25 = "gemma4:12b-it-q4_K_M", "qwen2.5:14b-instruct"
    rd = tmp_path / "role"
    assert pn.main(["freeze", "--root", str(rd), "--model", "fake:note", "--parts", "A", "--s", "2",
                    "--role", "secondary"]) == 0
    assert json.loads((rd / "freeze.json").read_text())["role"] == "secondary"
    own = _fake_calibration(tmp_path, qwen25, 1.0)
    not_admitted = _fake_calibration(tmp_path, gemma, 1.0, admitted=False)
    with pytest.raises(SystemExit, match="fallback"):  # no evidence that a primary model was not admitted
        pn.main(["freeze", "--root", str(tmp_path / "f1"), "--model", qwen25, "--parts", "A", "--calibration",
                 str(own), "--role", "fallback_primary"])
    assert pn.main(["freeze", "--root", str(tmp_path / "f2"), "--model", qwen25, "--parts", "A", "--calibration",
                    str(own), "--role", "fallback_primary", "--fallback-for", str(not_admitted)]) == 0
    fr = json.loads((tmp_path / "f2" / "freeze.json").read_text())
    assert fr["role"] == "fallback_primary" and gemma in fr["role_reason"]
    # the analysis reads the role from freeze.json: a fallback primary takes a Holm slot
    sub = tmp_path / "ana"
    sub.mkdir()
    runs = [_synthetic_run(sub, units, "ma", "primary", {pn.GATE: 0.3}, {pn.GATE: 0.5}),
            _synthetic_run(sub, units, "mq", "secondary", {pn.GATE: 0.3}, {pn.GATE: 0.5},
                           freeze_role="fallback_primary")]
    res = ana.analyse_runs(runs, **FAST)
    assert res["holm_family_size"] == 6 and set(res["verdicts"]["P3"]["outcomes_a"]) == {"ma", "mq"}


def test_r2_calibration_to_freeze_consistency(tmp_path, monkeypatch, small):
    """Every pinned file (not only the generator and runner), this model's config entry and prompt.syntax_block must
    be the calibration's."""
    monkeypatch.setattr(pn, "verify_design", lambda root=None: {"stub": True})
    cal = tmp_path / "cal"
    assert pn.main(["calibrate", "--root", str(cal), "--model", "fake:oracle"]) == 0
    real_snapshot, real_cfg = pn.snapshot, pn.load_config

    def snap_analysis_edited(cfg, root=common.ROOT):
        out = real_snapshot(cfg, root)
        out["sha256"] = dict(out["sha256"], **{"analysis/probe_newstruct.py": "0" * 64})
        return out
    monkeypatch.setattr(pn, "snapshot", snap_analysis_edited)
    with pytest.raises(SystemExit, match="analysis/probe_newstruct.py"):
        pn.main(["freeze", "--root", str(tmp_path / "r1"), "--model", "fake:oracle", "--parts", "A",
                 "--calibration", str(cal), "--s", "2"])
    monkeypatch.setattr(pn, "snapshot", real_snapshot)

    def cfg_block_on(root=common.ROOT):
        cfg = real_cfg(root)
        cfg["prompt"]["syntax_block"] = not cfg["prompt"]["syntax_block"]
        return cfg
    monkeypatch.setattr(pn, "load_config", cfg_block_on)
    with pytest.raises(SystemExit, match="syntax_block"):
        pn.main(["freeze", "--root", str(tmp_path / "r2"), "--model", "fake:oracle", "--parts", "A",
                 "--calibration", str(cal), "--s", "2"])
    monkeypatch.setattr(pn, "load_config", real_cfg)
    assert pn.main(["freeze", "--root", str(tmp_path / "r3"), "--model", "fake:oracle", "--parts", "A",
                    "--calibration", str(cal), "--s", "2"]) == 0


# ------------------------------------------------------------------------------------------------ power (slow)
# Standard section 9 through this experiment's own entry point (analysis/probe_newstruct.analyse_runs).
PLANNING_NEWSTRUCT_P3 = {  # PLANNING.md section 3, "PROBE-NEWSTRUCT P2 and P3", discordance 0.25, first Holm step
    (0.15, 0.0): {"support": 0.92},
    # PLANNING.md says 0.849 (normal approximation); the exact sign-flip analysis gives 0.79 over 800 simulations
    # (protocol sections 8 and 12, decision of 2026-12-06 before any data). Compared with the measured value.
    (0.15, 0.3): {"support": 0.79},
    (0.0, 0.0): {"support": 0.003, "reject": 0.783},
    (0.0, 0.3): {"support": 0.003, "reject": 0.672},
}
NS_POWER_SIMS = int(os.environ.get("SCOMP_POWER_SIMS", "400"))
NS_POWER_DRAWS = {"bootstrap_draws": 2000, "randomisation_draws": 4000}
NS_POWER_CHUNK = 20
NS_TESTED = "m1"


def _ns_power_batch(delta: float, rho: float, start: int, stop: int, tmp: str) -> list[str]:
    units = pn.load_units(ROOT)["cohort_a"]
    by_family: dict[str, list[dict]] = {}
    for u in units:
        by_family.setdefault(u["family_id"], []).append(u)
    p_win, p_loss = (0.25 + delta) / 2, (0.25 - delta) / 2
    out = []
    for i in range(start, stop):
        rng = random.Random(f"newstruct-power:{delta}:{rho}:{i}")

        def draw() -> int:
            x = rng.random()
            return 1 if x < p_win else -1 if x < p_win + p_loss else 0
        dirs = []
        for model in (NS_TESTED, "m2", "m3"):
            recs = []
            for fid in sorted(by_family):
                fam = sorted(by_family[fid], key=lambda v: v["unit"])
                first = None
                for u in fam:
                    base = rng.random() < 0.4
                    solved = {a: base for a in ana.ARMS_A}  # every arm identical: a primary test with p = 1
                    if model == NS_TESTED:
                        for a in (ana.NONE, ana.GENERIC, ana.CUE_FOREIGN):
                            solved[a] = rng.random() < 0.4
                        if u["note_feasible"]:  # manipulation check: gate - cue = +1 in the feasible units
                            solved[ana.GATE], solved[ana.CUE] = True, False
                        else:  # P3 = gate - cue from the planning model; own and foreign equal gate (P2, P1: p = 1)
                            cat = draw() if first is None or rng.random() >= rho else first
                            first = cat if first is None else first
                            tie = rng.random() < 0.5
                            solved[ana.GATE] = cat == 1 or (cat == 0 and tie)
                            solved[ana.CUE] = cat == -1 or (cat == 0 and tie)
                        solved[ana.OWN] = solved[ana.FOREIGN] = solved[ana.GATE]
                    for a in ana.ARMS_A:
                        recs.append({
                            "key": f"main|{u['unit']}|{a}", "unit": u["unit"], "arm": a, "layer": "main",
                            "cohort": "cohort_a", "family_id": u["family_id"], "pair_id": u["pair_id"],
                            "note_feasible": u["note_feasible"], "k": u["k"], "d": u["d"], "error": None,
                            "solved": solved[a],
                            "metrics": {"turns": 10, "format_turns": 0, "syntax_turns": 0, "dead_end": False,
                                        "rn_probe_before_commit": False, "prompt_tokens": 1000},
                            "turns": [{"step": 1, "prompt_tokens": 100}],
                        })
            d = Path(tmp) / f"{delta}-{rho}-{i}" / model
            d.mkdir(parents=True)
            (d / "freeze.json").write_text(json.dumps({
                "model": model, "config": {"models": [{"tag": model, "role": "primary"}]}, "parts": ["A"],
                "model_digest": "sha-" + model, "design_sha256": "d" * 64}), encoding="utf-8")
            (d / "main.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
            dirs.append(d)
        res = ana.analyse_runs(dirs, **NS_POWER_DRAWS)
        assert res["holm_family_size"] == 9
        out.append(res["models"][NS_TESTED]["outcomes"]["P3"])
        shutil.rmtree(Path(tmp) / f"{delta}-{rho}-{i}")
    return out


@pytest.mark.slow
def test_power_and_type1_through_analyse_runs(tmp_path):
    """Run explicitly: python -m pytest -m slow tests/test_probe_newstruct.py (excluded by default, pytest.ini).

    Compared number: PLANNING.md section 3, table "PROBE-NEWSTRUCT P2 and P3" (96 family clusters x 2 units, Holm over
    9), discordance 0.25, column "P(support) first Holm step" (alpha / 9), plus P(reject) under no effect. Why this
    column: analyse_runs is given three complete primary models (Holm over 9 = 3 models x 3 primaries, as planned).
    The tested contrast is P3 (gate - cue) of model m1 on its 192 cohort-A note-infeasible units, drawn with the
    planning model (analysis/planning.outcome_categories: the second infeasible unit of a family copies the first
    unit's win / loss / tie with probability rho). The other eight primary tests have identical arms in every unit
    (p = 1), so Holm always puts the tested p first and multiplies it by 9: exactly the first-step setting. P2 has
    the same planning row as P3 (same clusters), so P3 stands for both. m1's manipulation check passes by
    construction (gate - cue = +1 in its note-feasible units). Bootstrap 2,000 and randomisation 4,000 draws."""
    n = NS_POWER_SIMS
    chunks = [(s, min(s + NS_POWER_CHUNK, n)) for s in range(0, n, NS_POWER_CHUNK)]
    with ProcessPoolExecutor(max_workers=min(20, os.cpu_count() or 1)) as pool:
        futs = {cond: [pool.submit(_ns_power_batch, cond[0], cond[1], a, b, str(tmp_path)) for a, b in chunks]
                for cond in PLANNING_NEWSTRUCT_P3}
        got = {cond: [o for f in fs for o in f.result()] for cond, fs in futs.items()}
    report = {}
    for cond, plan in PLANNING_NEWSTRUCT_P3.items():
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


# ------------------------------------------------------------------------------------------------ D-019 freeze path

def _not_admitted_calibration(tmp: Path, model: str, evaluated=(2, 1, 0), spend_nano: int = int(1.5 * pn.NANO)) -> Path:
    cal = _fake_calibration(tmp, model, None, spend_nano=spend_nano, admitted=False)
    data = json.loads((cal / "calibration.json").read_text())
    data["evaluated_order"] = list(evaluated)
    (cal / "calibration.json").write_text(json.dumps(data))
    return cal


def test_d019_not_admitted_model_freezes_only_as_secondary_under_a_decision(tmp_path, monkeypatch):
    """A model that calibration did not admit is frozen only with --role secondary, an evaluated s and an approved
    decision of registry/decisions.yaml that refers to this experiment; freeze.json records them and admitted: false."""
    monkeypatch.setattr(pn, "verify_design", lambda root=None: {"stub": True})
    monkeypatch.setattr(pn, "check_real_model_ready", lambda cfg, model, *a, **k: {"model": model, "digest": None})
    hk = pn.HAIKU_MODEL
    assert pn.model_config(pn.load_config(ROOT), hk)["role"] == "secondary"  # D-019: config role of Haiku
    cal = _not_admitted_calibration(tmp_path, hk)
    base = ["freeze", "--model", hk, "--parts", "A,B,stability", "--calibration", str(cal)]

    def freeze(name, *extra):
        return pn.main([*base, "--root", str(tmp_path / name), *extra])
    with pytest.raises(SystemExit, match="not admitted"):
        freeze("none")  # no decision: refused as before
    with pytest.raises(SystemExit, match="primary"):
        freeze("prim", "--role", "primary", "--s", "0", "--decision", "D-019")
    with pytest.raises(SystemExit, match="fallback_primary needs"):
        freeze("fb", "--role", "fallback_primary", "--s", "0", "--decision", "D-019")
    with pytest.raises(SystemExit, match="evaluated"):
        freeze("s3", "--role", "secondary", "--s", "3", "--decision", "D-019")
    with pytest.raises(SystemExit, match="evaluated"):
        freeze("nos", "--role", "secondary", "--decision", "D-019")
    with pytest.raises(SystemExit, match="no such decision"):
        freeze("d999", "--role", "secondary", "--s", "0", "--decision", "D-999")
    assert not any((tmp_path / n).exists() for n in ("none", "prim", "fb", "s3", "nos", "d999"))
    assert freeze("ok", "--role", "secondary", "--s", "0", "--decision", "D-019") == 0
    fr = json.loads((tmp_path / "ok" / "freeze.json").read_text())
    assert (fr["role"], fr["budget_s"], fr["admitted"]) == ("secondary", 0, False)
    assert fr["parts"] == ["A", "B", "stability"]  # D-022: cohorts A and B and the stability layer
    with pytest.raises(SystemExit, match="prefix|start with part A"):  # the same prefix rule as every model
        pn.main(["freeze", "--model", hk, "--parts", "B,stability", "--calibration", str(cal), "--root",
                 str(tmp_path / "bs"), "--role", "secondary", "--s", "0", "--decision", "D-019"])
    assert fr["decision"]["id"] == "D-019" and fr["decision"]["status"] == "approved"
    assert pn.EXPERIMENT_ID in fr["decision"]["refs"]
    assert fr["api_cap_usd"] == pytest.approx(HAIKU_CAP - 1.5)
    # an admitted model takes no --decision; a fake model neither
    real_cfg = pn.load_config

    def cfg_s2(root=common.ROOT):
        cfg = real_cfg(root)
        for m in cfg["models"]:
            m["params"]["budget_s"] = 2
        return cfg
    monkeypatch.setattr(pn, "load_config", cfg_s2)
    (tmp_path / "adm").mkdir()
    adm = _fake_calibration(tmp_path / "adm", "gemma4:12b-it-q4_K_M", None)
    with pytest.raises(SystemExit, match="did not admit"):
        pn.main(["freeze", "--root", str(tmp_path / "g"), "--model", "gemma4:12b-it-q4_K_M", "--parts", "A",
                 "--calibration", str(adm), "--decision", "D-019"])
    with pytest.raises(SystemExit, match="did not admit"):
        pn.main(["freeze", "--root", str(tmp_path / "f"), "--model", "fake:note", "--parts", "A", "--s", "2",
                 "--decision", "D-019"])


def test_d019_decision_must_be_approved_and_refer_to_the_experiment(tmp_path):
    from scomp.runners import lab
    reg = tmp_path / "registry"
    reg.mkdir()
    (reg / "decisions.yaml").write_text(
        "schema: 1\ndecisions:\n"
        "  - {id: D-1, status: approved, refs: [SCOMP-PROBE-NEWSTRUCT], decided_by: owner, decided_at: 2026-12-06}\n"
        "  - {id: D-2, status: pending, refs: [SCOMP-PROBE-NEWSTRUCT]}\n"
        "  - {id: D-3, status: approved, refs: [SCOMP-NOTE-CONTROL]}\n"
        "  - {id: D-4, status: superseded, refs: [SCOMP-PROBE-NEWSTRUCT]}\n", encoding="utf-8")
    rec = lab.approved_decision("D-1", pn.EXPERIMENT_ID, tmp_path)
    assert rec["id"] == "D-1" and rec["decided_at"] == "2026-12-06"
    for bad, msg in (("D-2", "not approved"), ("D-4", "not approved"), ("D-3", "does not refer"),
                     ("D-9", "no such decision")):
        with pytest.raises(SystemExit, match=msg):
            lab.approved_decision(bad, pn.EXPERIMENT_ID, tmp_path)


def test_d019_secondary_run_is_descriptive_and_never_gets_a_verdict(tmp_path, units):
    """A not-admitted model run as secondary (cohort A only, D-019) is reported with its estimates, labelled
    descriptive, outside the Holm family and outside every verdict; the verdicts equal those without it."""
    eff = {pn.GATE: 0.30}
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    prim = [_synthetic_run(a, units, m, "primary", eff, {pn.GATE: 0.5}) for m in ("ma", "mb")]
    hk = _synthetic_run(b, units, "hk", "primary", {pn.GATE: -0.30}, {pn.GATE: 0.5}, freeze_role="secondary",
                        drop=lambda r: r["cohort"] != "cohort_a")
    fr = json.loads((hk / "freeze.json").read_text())
    fr.update(admitted=False, decision={"id": "D-019"}, budget_s=0)
    (hk / "freeze.json").write_text(json.dumps(fr))
    with_hk = ana.analyse_runs(prim + [hk], **FAST)
    without = ana.analyse_runs(prim, **FAST)
    assert with_hk["holm_family_size"] == without["holm_family_size"] == 6
    assert with_hk["complete_primary_models"] == 2
    m = with_hk["models"]["hk"]
    assert m["role"] == "secondary" and m["dropped"] is None and set(m["primaries"]) == {"P1", "P2", "P3"}
    assert all(o.endswith("(secondary model, descriptive)") for o in m["outcomes"].values())
    assert all(v.get("p_holm") is None for v in m["primaries"].values())
    for pid, v in with_hk["verdicts"].items():
        assert "hk" not in v["outcomes_a"] and "hk" not in v["outcomes_b"]
        assert {k: v[k] for k in ("outcomes_a", "verdict_a", "final")} == {
            k: without["verdicts"][pid][k] for k in ("outcomes_a", "verdict_a", "final")}
