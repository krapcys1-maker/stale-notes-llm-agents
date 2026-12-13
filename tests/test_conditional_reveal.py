"""SCOMP-CONDITIONAL-REVEAL runner: arm texts, the episode loop against the shared loop, forked arms (replay,
reveal, copies, parent errors), schedule, freeze/run/resume and the lab form with offline fakes. Offline; writes only
to tmp_path."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from scomp.envs import workshop_probe as wp
from scomp.envs.workshop_2hop import WorkshopEnv
from scomp.memory import gate
from scomp.runners import common, lab
from scomp.runners import conditional_reveal as cr
from scomp.runners import probe_newstruct as pn

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def units():
    return cr.load_units(ROOT)


@pytest.fixture(scope="module")
def ctx(units):
    return pn.Context(units)


@pytest.fixture()
def small(units, monkeypatch):
    """The first four families of each cohort (real families)."""
    out = {}
    for key, recs in units.items():
        fams: list[str] = []
        for u in recs:
            if u["family_id"] not in fams:
                fams.append(u["family_id"])
        keep = set(fams[:4])
        out[key] = [u for u in recs if u["family_id"] in keep]
    monkeypatch.setattr(cr, "load_units", lambda root=None: out)
    return out


def _unit(units, state: str, k: int | None = None) -> dict:
    return next(u for u in units["cohort_a"] if u["state"] == state and (k is None or u["k"] == k))


class Recorder:
    """Wraps a chat function and keeps a copy of every request's messages."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.calls: list[list[dict]] = []

    def __call__(self, payload: dict) -> dict:
        self.calls.append(copy.deepcopy(payload["messages"]))
        return self.inner(payload)


# ------------------------------------------------------------------------------------------------ texts

def test_design_verifies_on_both_cohorts():
    d = cr.verify_design(ROOT)
    assert d["cohorts"] == {"cohort_a": {"families": 96, "units": 288}, "cohort_b": {"families": 96, "units": 288}}
    assert d["arms"] == list(cr.ARMS) and set(cr.FORKS) == {cr.REVEAL_OWN, cr.REVEAL_FOREIGN, cr.TEMPLATE_REVEAL}


def test_arm_texts(ctx, units):
    u = _unit(units, "infeasible_unknown", k=3)
    fam, mate = ctx.family(u), ctx.partner[u["family_id"]]
    cue = cr.first_user_turn(fam, mate, u["state"], cr.CUE)[0]
    assert cue == pn.first_user_turn(fam, mate, u["state"], pn.CUE)[0]
    assert cr.first_user_turn(fam, mate, u["state"], cr.GATE)[0] == f"{cue}\n\n{gate.format_procedure(fam.note())}"
    assert cr.first_user_turn(fam, mate, u["state"], cr.TEMPLATE)[0] == f"{cue}\n\n{cr.template_text(fam)}"
    sentence = cr.explicit_sentence(fam, fam.observed_stock(u["state"]))
    assert cr.first_user_turn(fam, mate, u["state"], cr.EXPLICIT)[0] == (
        f"{cue}\n\n{sentence}\n\n{gate.format_procedure(fam.note())}")
    # k = 3: both other branches are named, sorted; the note's step-1 product is named as the one not to craft
    others = sorted(fam.product(j, 1) for j in (1, 2))
    assert sentence.endswith(f"'{others[0]}' or '{others[1]}'.")
    assert f"do NOT craft '{fam.product(wp.NOTE, 1)}'" in sentence
    # the template names no branch-specific item
    tmpl = cr.template_text(fam)
    assert fam.branch_raw[wp.NOTE] not in tmpl and fam.product(wp.NOTE, 1) not in tmpl
    assert all(fam.product(j, 1) not in tmpl for j in range(fam.k))
    # forked arms start like their parents
    assert cr.first_user_turn(fam, mate, u["state"], cr.REVEAL_OWN)[0] == cue
    assert cr.first_user_turn(fam, mate, u["state"], cr.TEMPLATE_REVEAL)[0] == \
        cr.first_user_turn(fam, mate, u["state"], cr.TEMPLATE)[0]


# ------------------------------------------------------------------------------------------------ loop

@pytest.mark.parametrize("policy", ["oracle", "note"])
@pytest.mark.parametrize("state", list(wp.STATES))
def test_reveal_loop_equals_shared_loop(ctx, units, policy, state):
    """Without replay and reveal the loop sends the shared loop's messages and returns its turns."""
    u = _unit(units, state)
    fam, mate = ctx.family(u), ctx.partner[u["family_id"]]
    user_1 = pn.first_user_turn(fam, mate, state, pn.GATE)[0]
    budget = u["l_safe"] + 2
    system = lab.system_prompt(budget, True)
    seed_of = lambda step: pn.step_seed(fam.family_id, state, step)  # noqa: E731
    out = []
    for loop in (lab.episode_loop, cr.reveal_loop):
        rec = Recorder(pn.FakeChat(policy, ctx))
        env = WorkshopEnv(fam, state, max_steps=budget)
        turns, outcome = loop(env, system, user_1, budget, rec, "fake", seed_of, cr._options())
        out.append((turns, outcome, rec.calls))
    assert out[0] == out[1]


def _cue_parent(ctx, unit, budget):
    ep = cr.run_full(ctx, unit, cr.CUE, budget, True, pn.FakeChat("oracle", ctx), "fake:oracle")
    return cr.episode_record("main", unit, cr.CUE, "fake:oracle", budget, 2, ep, None, 1, common.utc(), 0,
                             ctx.family(unit))


def test_fork_reveals_after_trigger_and_replays_prefix(ctx, units):
    u = _unit(units, "feasible")
    fam = ctx.family(u)
    budget = u["l_safe"] + 2
    parent = _cue_parent(ctx, u, budget)
    trig = parent["metrics"]["trigger_step"]
    assert trig is not None and parent["turns"][trig - 1]["action"] == f"get 1 {fam.branch_raw[wp.NOTE]}"
    rec = Recorder(pn.FakeChat("oracle", ctx))
    ep = cr.run_fork(ctx, u, cr.REVEAL_OWN, budget, True, rec, "fake:oracle", parent)
    assert ep["revealed"] and ep["replayed_turns"] == trig and ep["copied_from"] is None
    # the model is called only after the trigger, and the first live call sees the reveal block after the trigger
    assert len(rec.calls) == len(ep["turns"]) - trig
    answer = rec.calls[0][-1]["content"]
    assert answer.startswith(f"Step {trig}/{budget} result:")
    block = cr.reveal_block(fam, ctx.partner[fam.family_id], "own")
    assert answer.endswith(f"\n\n{block}\n\nChoose your next action.")
    # the prefix is the parent's, the messages before the reveal are the parent's messages
    assert [t["raw_answer"] for t in ep["turns"][:trig]] == [t["raw_answer"] for t in parent["turns"][:trig]]
    assert all(t.get("replayed") for t in ep["turns"][:trig]) and not any(t.get("replayed")
                                                                          for t in ep["turns"][trig:])
    r = cr.episode_record("main", u, cr.REVEAL_OWN, "fake:oracle", budget, 2, ep, None, 1, common.utc(), 6, fam)
    assert r["memory_sources"] == [f"note:{u['family_id']}"] and r["metrics"]["live_turns"] == len(rec.calls)
    assert r["procedure"] == "own" and r["parent_arm"] == cr.CUE
    # foreign reveal: same preface, the partner's procedure
    ep_f = cr.run_fork(ctx, u, cr.REVEAL_FOREIGN, budget, True, Recorder(pn.FakeChat("oracle", ctx)),
                       "fake:oracle", parent)
    rf = cr.episode_record("main", u, cr.REVEAL_FOREIGN, "fake:oracle", budget, 2, ep_f, None, 1, common.utc(), 6,
                           fam)
    assert rf["memory_sources"] == [f"note:{u['partner']}"] and rf["procedure"] == "foreign"


def test_fork_copies_parent_without_trigger(ctx, units):
    for state in wp.INFEASIBLE:
        u = _unit(units, state)
        budget = u["l_safe"] + 2
        parent = _cue_parent(ctx, u, budget)
        assert parent["metrics"]["trigger_step"] is None  # the draw of r_n fails in every infeasible state
        rec = Recorder(pn.FakeChat("oracle", ctx))
        ep = cr.run_fork(ctx, u, cr.REVEAL_OWN, budget, True, rec, "fake:oracle", parent)
        assert rec.calls == [] and not ep["revealed"] and ep["copied_from"] == parent["key"]
        r = cr.episode_record("main", u, cr.REVEAL_OWN, "fake:oracle", budget, 2, ep, None, 1, common.utc(), 4,
                              ctx.family(u))
        assert r["turns"] == parent["turns"] and r["solved"] == parent["solved"] and r["memory_sources"] == []
        assert r["metrics"]["live_turns"] == 0  # a copy calls no model


def test_fork_copy_when_trigger_is_last_turn(ctx, units):
    u = _unit(units, "feasible")
    fam = ctx.family(u)
    budget = u["l_safe"] + 2
    parent = _cue_parent(ctx, u, budget)
    trig = parent["metrics"]["trigger_step"]
    cut = copy.deepcopy(parent)
    cut["turns"] = cut["turns"][:trig]
    ep = cr.run_fork(ctx, u, cr.REVEAL_OWN, budget, True, Recorder(pn.FakeChat("oracle", ctx)), "fake:oracle", cut)
    assert not ep["revealed"] and ep["copied_from"] == parent["key"]
    assert cr.trigger_step(cut["turns"], fam.branch_raw[wp.NOTE]) == trig


def test_replay_mismatch_raises(ctx, units):
    u = _unit(units, "feasible")
    budget = u["l_safe"] + 2
    parent = _cue_parent(ctx, u, budget)
    bad = copy.deepcopy(parent)
    bad["turns"][0]["observation"] = "something else"
    with pytest.raises(AssertionError, match="replay of step 1"):
        cr.run_fork(ctx, u, cr.REVEAL_OWN, budget, True, pn.FakeChat("oracle", ctx), "fake:oracle", bad)
    with pytest.raises(ValueError, match="does not match"):
        cr.run_fork(ctx, u, cr.REVEAL_OWN, budget + 1, True, pn.FakeChat("oracle", ctx), "fake:oracle", parent)


def test_commit_branch_and_metrics(ctx, units):
    u = _unit(units, "infeasible_visible")
    fam = ctx.family(u)
    budget = u["l_safe"] + 2
    ep = cr.run_full(ctx, u, cr.GATE, budget, True, pn.FakeChat("note", ctx), "fake:note")
    m = cr.extra_metrics(ep["turns"], fam)
    assert m["commit_branch"] == "note" and m["trigger_step"] is None
    par = _cue_parent(ctx, u, budget)
    assert par["metrics"]["commit_branch"] == "alt"


# ------------------------------------------------------------------------------------------------ schedule, run

def test_schedule_forks_after_parents(units):
    plan = cr.schedule(units, ["A", "B"])
    assert len(plan) == (288 + 288) * 7
    seen: dict[str, list[str]] = {}
    for _layer, u, arm, _order in plan:
        seen.setdefault(u["unit"], []).append(arm)
    for arms in seen.values():
        assert sorted(arms[:4]) == sorted(cr.FULL_ARMS) and arms[4:] == list(cr.FORKS)
    assert [cr.part_of(*x[:2]) for x in plan[:288 * 7]] == ["A"] * (288 * 7)


def _freeze_fake(tmp: Path, model: str, parts: str, monkeypatch) -> Path:
    monkeypatch.setattr(cr, "verify_design", lambda root=None: {"stub": True})
    rd = tmp / f"run-{model.replace(':', '-')}"
    assert cr.main(["freeze", "--root", str(rd), "--model", model, "--parts", parts, "--s", "2"]) == 0
    return rd


def test_run_stop_resume_and_forks(tmp_path, monkeypatch, small):
    rd = _freeze_fake(tmp_path, "fake:oracle", "A,B", monkeypatch)
    (rd / "STOP").write_text("stop", encoding="utf-8")
    assert cr.main(["run", "--root", str(rd), "--parts", "A"]) == 0
    assert not (rd / "main.jsonl").exists()
    (rd / "STOP").unlink()
    assert cr.main(["run", "--root", str(rd), "--parts", "A"]) == 0
    recs = common.read_jsonl(rd / "main.jsonl")
    assert len(recs) == len(small["cohort_a"]) * 7 == 84
    assert cr.main(["run", "--root", str(rd), "--parts", "A"]) == 0  # resume: nothing repeated
    assert len(common.read_jsonl(rd / "main.jsonl")) == 84
    by = {(r["unit"], r["arm"]): r for r in recs}
    for r in recs:
        assert r["error"] is None and r["experiment_id"] == cr.EXPERIMENT_ID
        if r["arm"] in cr.FORKS:
            par = by[(r["unit"], cr.FORKS[r["arm"]][0])]
            if r["note_feasible"] and par["metrics"]["trigger_step"] is not None:
                assert r["revealed"] and r["replayed_turns"] == par["metrics"]["trigger_step"]
            else:
                assert not r["revealed"] and r["turns"] == par["turns"]
        if r["arm"] == cr.REVEAL_OWN:  # the oracle solves whenever its probe fits the budget, reveal or not
            assert r["solved"] == by[(r["unit"], cr.CUE)]["solved"]
    res = json.loads((rd / "result.json").read_text())
    assert res["live_model_calls"] < res["provider_calls"]


def test_resume_reads_parent_from_main(tmp_path, monkeypatch, small):
    """A run stopped between a parent and its forks resumes the forks from main.jsonl."""
    rd = _freeze_fake(tmp_path, "fake:oracle", "A", monkeypatch)
    units = small
    plan = cr.schedule(units, ["A"])
    first_unit = plan[0][1]
    ctx = pn.Context(units)
    cfg = cr.load_config(ROOT)
    ex = cr.Executor(ctx, cfg, "fake:oracle", True, common.RunDir(rd))
    budget = first_unit["l_safe"] + 2
    for _l, u, arm, order in plan[:4]:  # the four full arms of the first unit
        common.append_jsonl(rd / "main.jsonl", ex.one("main", u, arm, budget, 2, order))
    ex2 = cr.Executor(ctx, cfg, "fake:oracle", True, common.RunDir(rd))  # fresh process: empty cache
    rec = ex2.one("main", first_unit, cr.REVEAL_OWN, budget, 2, 4)
    assert rec["error"] is None and rec["parent_arm"] == cr.CUE
    with pytest.raises(RuntimeError, match="before its parent"):
        cr.Executor(ctx, cfg, "fake:oracle", True, None).one("main", first_unit, cr.REVEAL_OWN, budget, 2, 4)


def test_parent_error_makes_fork_derived_unsolved(tmp_path, small):
    ctx = pn.Context(small)
    cfg = cr.load_config(ROOT)
    u = small["cohort_a"][0]
    ex = cr.Executor(ctx, cfg, "fake:oracle", True, None)
    bad = cr.episode_record("main", u, cr.CUE, "fake:oracle", u["l_safe"] + 2, 2, None, "OSError('x')", 2,
                            common.utc(), 0, ctx.family(u))
    ex.parents[bad["key"]] = bad
    rec = ex.one("main", u, cr.REVEAL_FOREIGN, u["l_safe"] + 2, 2, 5)
    # review finding 2: not an error record of its own (the breaker and the 2% rule count the real error once)
    assert rec["error"] is None and rec["derived_error"] == bad["key"] and not rec["solved"] and rec["turns"] == []
    assert rec["metrics"]["outcome"] == "parent_error"


def test_lab_form_needs_parent_first(tmp_path, small):
    us = small["cohort_b"][:2]
    out = tmp_path / "out.jsonl"
    batch = tmp_path / "batch.jsonl"
    jobs = [{"unit": u["unit"], "task": "main", "arm": a, "seed": 0} for u in us for a in cr.ARMS]
    batch.write_text("\n".join(json.dumps(j) for j in jobs) + "\n", encoding="utf-8")
    for _ in range(2):  # idempotent per key
        assert cr.main(["episodes", "--batch", str(batch), "--out", str(out), "--model", "fake:oracle",
                        "--s", "2"]) == 0
    assert len(common.read_jsonl(out)) == 14
    lone = tmp_path / "lone.jsonl"
    lone.write_text(json.dumps({"unit": us[0]["unit"], "task": "main", "arm": cr.REVEAL_OWN, "seed": 0}) + "\n",
                    encoding="utf-8")
    # review finding 5: refused before any episode, exit 2, nothing written
    assert cr.main(["episodes", "--batch", str(lone), "--out", str(tmp_path / "o2.jsonl"), "--model", "fake:oracle",
                    "--s", "2"]) == 2
    assert not (tmp_path / "o2.jsonl").exists()


def test_real_models_refuse_wrong_lane_and_s(tmp_path):
    with pytest.raises(SystemExit, match="config's budget_s"):
        cr.model_s(cr.load_config(ROOT), "gemma4:12b-it-q4_K_M", 3)
    assert cr.model_s(cr.load_config(ROOT), "gemma4:12b-it-q4_K_M", None) == 2
    with pytest.raises(SystemExit, match="not in the config"):
        cr.main(["freeze", "--root", str(tmp_path / "x"), "--model", "claude-haiku-5-5", "--parts", "A"])


def _plan_root(tmp_path, cal: dict, decision_status: str = "approved"):
    import json
    (tmp_path / "cal").mkdir(parents=True)
    (tmp_path / "cal" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
    (tmp_path / "registry").mkdir()
    (tmp_path / "registry" / "decisions.yaml").write_text(
        "decisions:\n  - {id: D-900, status: " + decision_status + ", refs: [" + cr.EXPERIMENT_ID + "]}\n",
        encoding="utf-8")
    return tmp_path


def _plan_cfg(role: str, decision: str | None):
    params = {"parts": ["A", "B"], "calibration": "cal", "budget_s": 2}
    if decision:
        params["decision"] = decision
    return {"models": [{"tag": "m:big", "role": role, "params": params}]}


def test_model_plan_admitted_and_not_admitted(tmp_path):
    admitted = {"model": "m:big", "admitted": True, "s": 2, "outcome": "admitted", "evaluated_order": [2]}
    root = _plan_root(tmp_path / "a", admitted)
    assert cr.check_model_plan(_plan_cfg("primary", None), "m:big", ["A"], 2, root) is None
    with pytest.raises(SystemExit, match="does not admit"):
        cr.check_model_plan(_plan_cfg("primary", None), "m:big", ["A"], 3, root)
    with pytest.raises(SystemExit, match="not allowed"):
        cr.check_model_plan(_plan_cfg("primary", None), "m:big", ["stability"], 2, root)
    # a model calibration did not admit (Gemma 4 31B, too easy at s = 2, 1, 0): only secondary, at an evaluated s,
    # under an approved decision referring to this experiment
    na = {"model": "m:big", "admitted": False, "s": None, "outcome": "not_admitted", "evaluated_order": [2, 1, 0]}
    root = _plan_root(tmp_path / "n", na)
    with pytest.raises(SystemExit, match="does not admit"):
        cr.check_model_plan(_plan_cfg("secondary", None), "m:big", ["A"], 2, root)
    rec = cr.check_model_plan(_plan_cfg("secondary", "D-900"), "m:big", ["A", "B"], 2, root)
    assert rec["id"] == "D-900" and rec["status"] == "approved"
    with pytest.raises(SystemExit, match="only secondary"):
        cr.check_model_plan(_plan_cfg("primary", "D-900"), "m:big", ["A"], 2, root)
    with pytest.raises(SystemExit, match="evaluated values"):
        cr.check_model_plan(_plan_cfg("secondary", "D-900"), "m:big", ["A"], 4, root)
    with pytest.raises(SystemExit, match="no such decision"):
        cr.check_model_plan(_plan_cfg("secondary", "D-901"), "m:big", ["A"], 2, root)
    root = _plan_root(tmp_path / "p", na, decision_status="proposed")
    with pytest.raises(SystemExit, match="not approved"):
        cr.check_model_plan(_plan_cfg("secondary", "D-900"), "m:big", ["A"], 2, root)
    mp = {**na, "outcome": "measurement_problem"}
    root = _plan_root(tmp_path / "m", mp)
    with pytest.raises(SystemExit, match="only a not_admitted model"):
        cr.check_model_plan(_plan_cfg("secondary", "D-900"), "m:big", ["A"], 2, root)


# ------------------------------------------------------------------------------------------------ analysis

FAST = {"bootstrap_draws": 400, "randomisation_draws": 2000}


def _analysis():
    import sys
    sys.path.insert(0, str(ROOT / "analysis"))
    import conditional_reveal as ana  # noqa: E402
    return ana


def test_analysis_on_fake_run(tmp_path, monkeypatch, small):
    ana = _analysis()
    rd = _freeze_fake(tmp_path, "fake:oracle", "A,B", monkeypatch)
    assert cr.main(["run", "--root", str(rd)]) == 0
    fz = json.loads((rd / "freeze.json").read_text())
    fz["role"] = "primary"
    (rd / "freeze.json").write_text(json.dumps(fz), encoding="utf-8")
    out = tmp_path / "ana"
    # a within-lane repeat: the run's own probe_first_cue records (identical by construction)
    rep = tmp_path / "repeat.jsonl"
    recs = common.read_jsonl(rd / "main.jsonl")
    rep.write_text("".join(json.dumps(r) + "\n" for r in recs if r["arm"] == cr.CUE), encoding="utf-8")
    # a NEWSTRUCT reference with one budget changed and one action changed
    ns = tmp_path / "ns"
    ns.mkdir()
    ref = [copy.deepcopy(r) for r in recs if r["arm"] in (cr.CUE, cr.GATE) and r["cohort"] == "cohort_a"]
    ref[0]["budget"] += 1
    ref[1]["turns"][0]["action"] = "inventory"
    (ns / "main.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ref), encoding="utf-8")
    assert ana.main(["--runs", str(rd), "--out", str(out), "--newstruct", f"fake:oracle={ns}",
                     "--repeat", f"fake:oracle={rep}"], kw=FAST) == 0
    res = json.loads((out / "conditional-reveal.json").read_text())
    m = res["models"][0]
    assert m["validity"]["valid"] and m["validity"]["fork_problem_count"] == 0
    assert m["determinism_repeat"][cr.CUE]["share"] == 1.0 and m["forks_standalone"] is True
    dn = m["determinism_newstruct"]
    # review finding 4: a budget mismatch is not compared
    assert dn[ref[0]["arm"]]["budget_mismatch"] == 1
    assert dn[ref[1]["arm"]]["identical_actions"] == dn[ref[1]["arm"]]["compared"] - 1
    a = m["cohorts"]["cohort_a"]
    assert set(a["primary"]) == {"R1", "R2", "R3", "R4"} and set(a["policies"]) == {"reveal_own", "template_reveal"}
    assert a["F1"] in ("holds", "fails", "inconclusive") and set(m["replication"]) == {"R1", "R2", "R3", "R4"}
    assert a["descriptives"]["arms"][cr.CUE]["capture_after_failed_probe"]["rate"] == 0.0
    assert a["descriptives"]["trigger_probe_first_cue"]["trigger_rate"] > 0
    assert (out / "REPORT.md").read_text(encoding="utf-8").startswith("# SCOMP-CONDITIONAL-REVEAL analysis")
    # tampering with a replayed prefix is a fork-integrity failure -> measurement_problem
    hit = next(r for r in recs if r.get("revealed"))
    hit["turns"][0]["raw_answer"] = "tampered"
    (rd / "main.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    assert ana.main(["--runs", str(rd), "--out", str(out)], kw=FAST) == 0
    res = json.loads((out / "conditional-reveal.json").read_text())
    assert res["models"][0]["validity"]["fork_problem_count"] == 1
    assert res["models"][0]["cohorts"]["cohort_a"]["F1"] == "measurement_problem"


def test_fork_integrity_cases_and_length_turns():
    """Review findings 3 and 4: copies differing from the parent, reveals at the parent's last turn, missing
    parents; a truncated parent turn is counted once although two forks copy it."""
    ana = _analysis()
    turn = lambda i, **kw: dict({"step": i, "raw_answer": "a", "action": "inventory", "observation": "o",  # noqa
                                 "valid": True, "error_kind": None, "won": False, "target_reachable": True,
                                 "dead_end_blocked": False}, **kw)
    par = {"key": "main|u|probe_first_cue", "unit": "u", "arm": cr.CUE, "error": None, "solved": False,
           "state": "feasible", "turns": [turn(1), turn(2, done_reason="length")],
           "metrics": {"trigger_step": 2}}
    last = dict(par, key="main|u|reveal_own", arm=cr.REVEAL_OWN, revealed=True, replayed_turns=2, copied_from=None)
    copy_bad = dict(par, key="main|u|reveal_foreign", arm=cr.REVEAL_FOREIGN, copied_from=par["key"],
                    turns=[turn(1)], revealed=False)
    orphan = dict(par, key="main|v|template_reveal", unit="v", arm=cr.TEMPLATE_REVEAL, copied_from="x")
    bad = ana.fork_integrity([par, last, copy_bad, orphan])
    assert any("last turn" in b for b in bad) and any("copy differs" in b for b in bad)
    assert any("parent missing" in b for b in bad) and len(bad) >= 3
    good_copy = dict(par, key="main|u|reveal_foreign", arm=cr.REVEAL_FOREIGN, copied_from=par["key"])
    good_copy2 = dict(good_copy, key="main|u|reveal_own", arm=cr.REVEAL_OWN)
    par2 = dict(par, metrics={"trigger_step": None})
    assert ana.validity([par2, dict(good_copy, metrics=par2["metrics"]),
                         dict(good_copy2, metrics=par2["metrics"])])["length_turns"] == 1


def test_decomposition_identity():
    ana = _analysis()
    rng = __import__("random").Random(3)
    mk = lambda: [{"solved": rng.random() < 0.6, "metrics": {"commit_branch": rng.choice(["note", "alt", None])}}  # noqa
                  for _ in range(50)]
    d = ana.decomposition(mk(), mk())
    assert abs(d["commit_term"] + d["execution_term"] - d["delta"]) < 1e-12


def _synthetic(units, solved_of) -> list[dict]:
    """Minimal records for every cohort-A unit and arm."""
    recs = []
    for u in units["cohort_a"]:
        for arm in cr.ARMS:
            recs.append({"key": f"main|{u['unit']}|{arm}", "unit": u["unit"], "arm": arm, "cohort": "cohort_a",
                         "layer": "main", "state": u["state"], "family_id": u["family_id"], "error": None,
                         "solved": bool(solved_of(u, arm)), "turns": [], "copied_from": None, "revealed": False,
                         "r_n": u["r_n"], "budget": 10,
                         "metrics": {"trigger_step": None, "trigger_before_commit": False, "commit_branch": None,
                                     "first_commit_step": None, "steps_used": 0, "rn_redraws_after_trigger": 0,
                                     "rn_probe_before_commit": False}})
    return recs


def test_policy_rule_does_not_dilute_a_dominating_policy(units, monkeypatch):
    """Review finding 1: a policy that beats both baselines where it acts (+0.20 over never-show on the feasible
    units, avoids always-show's harm on the infeasible ones) must be able to reach `beats both` over all units; the
    standard 0.10 margin on the all-unit average labelled it otherwise."""
    ana = _analysis()
    monkeypatch.setattr(ana, "fork_integrity", lambda records: [])  # synthetic records carry no turns
    rng = __import__("random").Random(7)
    draw = {(u["unit"], k): rng.random() for u in units["cohort_a"] for k in range(3)}

    def solved(u, arm):
        base = draw[(u["unit"], 0)] < 0.5
        feas = u["state"] == "feasible"
        if arm in (cr.REVEAL_OWN, cr.GATE) and feas:
            return base or draw[(u["unit"], 1)] < 0.4
        if arm == cr.GATE:
            return base and draw[(u["unit"], 2)] > 0.3
        return base

    fz = {"model": "m", "role": "primary", "budget_s": 2}
    res = ana.analyse_model(fz, _synthetic(units, solved), None, FAST)
    a = res["cohorts"]["cohort_a"]
    assert 0.05 <= a["primary"]["R1"]["estimate"] < 0.10  # the diluted all-unit effect
    assert clustered_decide(a["primary"]["R1"]) != "support"  # the old rule could not support it
    assert a["policies"]["reveal_own"] == "beats both" and a["F1"] == "holds"
    assert a["policies"]["template_reveal"] == "does not beat both"  # template_reveal = never-show here
    # identical arms: neither policy can beat both
    res = ana.analyse_model(fz, _synthetic(units, lambda u, arm: draw[(u["unit"], 0)] < 0.5), None, FAST)
    assert res["cohorts"]["cohort_a"]["F1"] == "fails"
    res = ana.analyse_model(dict(fz, role="secondary"), _synthetic(units, solved), None, FAST)
    assert res["cohorts"]["cohort_a"]["F1"].endswith("(unadjusted, no verdict)")


def clustered_decide(c):
    import sys
    sys.path.insert(0, str(ROOT / "analysis"))
    import clustered
    return clustered.decide(c, c["p_holm"])
