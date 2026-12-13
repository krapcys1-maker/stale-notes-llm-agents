"""SCOMP-NEWSTRUCT-BUDGET runner and analysis: budget levels, arm texts, the episode loop against NEWSTRUCT's,
forks (reveal_own, reveal_none), decision outcomes, schedule and parts, freeze/run/STOP/resume, the lab form, the
no-call calibrate command, the Claude Haiku lane on the HARD H5 units (fake Anthropic client, spend ledger and cap),
and the frozen decision rules of the analysis. Offline; writes only to tmp_path."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scomp.envs import workshop_probe as wp
from scomp.memory import gate
from scomp.runners import common
from scomp.runners import conditional_reveal as cr
from scomp.runners import newstruct_budget as nb
from scomp.runners import newstruct_hard as nh
from scomp.runners import probe_newstruct as pn

ROOT = Path(__file__).resolve().parent.parent
FAST = {"bootstrap_draws": 400, "randomisation_draws": 2000}


@pytest.fixture(scope="module")
def units():
    return nb.load_units(ROOT)


@pytest.fixture(scope="module")
def ctx(units):
    return nb.Context(units)


@pytest.fixture()
def small(units, monkeypatch):
    """The first four families of NEWSTRUCT cohort A (real families, 12 units); the Haiku subset of the HARD units cut
    to its first two families (6 units)."""
    fams: list[str] = []
    for u in units["cohort_a"]:
        if u["family_id"] not in fams:
            fams.append(u["family_id"])
    keep = set(fams[:4])
    out = {"cohort_a": [u for u in units["cohort_a"] if u["family_id"] in keep], "hard_h5": units["hard_h5"]}
    monkeypatch.setattr(nb, "load_units", lambda root=None: out)
    orig = nb.hard_families
    monkeypatch.setattr(nb, "hard_families", lambda us, per_cell: orig(us, per_cell)[:2])
    return out


def _unit(units, state: str, k: int | None = None, level: str = nb.CAL) -> dict:
    u = next(u for u in units["cohort_a"] if u["state"] == state and (k is None or u["k"] == k))
    return nb.leveled(u, level)


class Recorder:
    def __init__(self, inner) -> None:
        self.inner = inner
        self.payloads: list[dict] = []

    def __call__(self, payload: dict) -> dict:
        self.payloads.append(copy.deepcopy(payload))
        return self.inner(payload)


class Script:
    """A chat function that answers a fixed action list, then `inventory`."""

    def __init__(self, actions: list[str]) -> None:
        self.actions = actions

    def __call__(self, payload: dict) -> dict:
        n = sum(1 for m in payload["messages"] if m["role"] == "assistant")
        act = self.actions[n] if n < len(self.actions) else "inventory"
        return {"done": True, "message": {"content": json.dumps({"thought": "s", "action": act})},
                "prompt_eval_count": 0, "eval_count": 0, "done_reason": "stop", "total_duration": 0}


OPTS = {"num_ctx": pn.NUM_CTX, "num_predict": pn.NUM_PREDICT, "temperature": pn.TEMPERATURE}


# ------------------------------------------------------------------------------------------------ design and texts

def test_design_verifies():
    d = nb.verify_design(ROOT)
    ns, hard = d["unit_sets"]["cohort_a"], d["unit_sets"]["hard_h5"]
    assert (ns["families"], ns["units"]) == (96, 288)
    assert ns["records"] == {"C": 3456, "M": 1152} and d["arms"] == list(nb.ARMS)
    assert (hard["families"], hard["units"]) == (96, 288)
    assert hard["records"] == {"G": 288 * 9}  # all 96 families; Haiku runs a subset sized at freeze
    assert hard["haiku_body_estimate_max"] <= nb.lab.HAIKU_MAX_BODY
    assert set(nb.HAIKU_FULL) == set(pn.ARMS_A) and len(nb.HAIKU_FULL) == 7  # the HARD part-H arms


def test_budget_levels_equal_across_states_and_keep_the_frozen_stale_budget(units):
    by_fam: dict[str, list[dict]] = {}
    for u in units["cohort_a"]:
        by_fam.setdefault(u["family_id"], []).append(u)
    for fam_units in by_fam.values():
        for level, s in ((nb.CAL, 2), (nb.GEN, 2)):
            budgets = {nb.budget_of(nb.leveled(u, level), s) for u in fam_units}
            assert len(budgets) == 1  # no state information in the budget
        for u in fam_units:
            assert nb.budget_of(nb.leveled(u, nb.GEN), 2) == 2 * u["d"] + 11
            if u["state"] != "feasible":
                assert nb.budget_of(nb.leveled(u, nb.CAL), 2) == u["l_safe"] + 2  # NEWSTRUCT's frozen budget
            else:
                assert nb.budget_of(nb.leveled(u, nb.CAL), 2) == u["l_safe"] + 3  # one step more than NEWSTRUCT
    assert nb.budget_table(units["cohort_a"], 2) == {"cal": {"d3": 11, "d4": 13, "d5": 15},
                                                     "gen": {"d3": 17, "d4": 19, "d5": 21}}


def test_hard_budgets_equal_across_states_and_keep_the_calibrated_budget_of_the_longest_state(units):
    """HARD H5 (Claude Haiku, s_cal = 1): L_max = 2d + 3 + dead_unknown (infeasible, alternative unknown, worst probe
    order); cal = L_max + 1 equals HARD's calibrated budget of that state; gen = L_max + 8."""
    pool = nb.run_units(units, nb.HARD_SET, nb.hard_families(units["hard_h5"], 5))
    assert len(pool) == 90 and len({u["family_id"] for u in pool}) == 30
    assert {c: sum(1 for u in pool if u["cell"] == c) // 3 for c in {u["cell"] for u in pool}} == {
        c: 5 for c in ("k5d9", "k5d10", "k5d11", "k6d9", "k6d10", "k6d11")}
    for u in pool:
        assert nb.is_hard(u) and nb.l_equal(u) == 2 * u["d"] + 3 + u["dead_unknown"] == 2 * u["d"] + 5
        assert nb.budget_of(nb.leveled(u, nb.CAL), 1) == 2 * u["d"] + 6
        assert nb.budget_of(nb.leveled(u, nb.GEN), 1) == 2 * u["d"] + 13
        if u["state"] == "infeasible_unknown":
            assert nb.budget_of(nb.leveled(u, nb.CAL), 1) == u["l_safe"] + 1  # HARD's calibrated H5/s1 budget
    assert nb.budget_table(pool, 1) == {"cal": {"d9": 24, "d10": 26, "d11": 28}, "gen": {"d9": 31, "d10": 33,
                                                                                         "d11": 35}}
    assert nb.hard_families(units["hard_h5"], 5) == nb.hard_families(list(reversed(units["hard_h5"])), 5)
    assert set(nb.hard_families(units["hard_h5"], 4)) < set(nb.hard_families(units["hard_h5"], 5))  # a prefix


def test_arm_texts(ctx, units):
    u = _unit(units, "infeasible_unknown", k=3)
    fam, mate = ctx.family(u), ctx.partner[u["family_id"]]
    for arm in nb.CORE_FULL + (nb.OWN_NOTE,):
        assert nb.first_user_turn(fam, mate, u["state"], arm) == pn.first_user_turn(fam, mate, u["state"], arm)
    explicit = cr.first_user_turn(fam, mate, u["state"], cr.EXPLICIT)[0]
    assert nb.first_user_turn(fam, mate, u["state"], nb.EXPLICIT)[0] == explicit
    cue_x = nb.first_user_turn(fam, mate, u["state"], nb.CUE_EXPLICIT)[0]
    assert explicit == f"{cue_x}\n\n{gate.format_procedure(fam.note())}"
    sym = nb.first_user_turn(fam, mate, u["state"], nb.SYMMETRIC)[0]
    assert sym.endswith(nb.symmetric_text(fam)) and "Retrieved past procedure" not in sym
    assert nb.first_user_turn(fam, mate, u["state"], nb.REVEAL_NONE) == nb.first_user_turn(fam, mate, u["state"],
                                                                                          nb.NONE)
    with pytest.raises(ValueError):
        nb.first_user_turn(fam, mate, u["state"], "nonsense")


def test_symmetric_directive_carries_no_memory(ctx, units):
    """Regression target: the text depends only on the set of branch raw items, not on which branch is the note's."""
    u = _unit(units, "feasible", k=3)
    fam = ctx.family(u)
    raws = list(fam.branch_raw)
    texts = {nb.symmetric_text(SimpleNamespace(scarce_core=fam.scarce_core, branch_raw=tuple(p)))
             for p in (raws, raws[::-1], raws[1:] + raws[:1])}
    assert len(texts) == 1
    text = texts.pop()
    assert all(f"'{r}'" in text for r in raws) and not any(p in text for p in fam.product_names())
    assert fam.branch_raw[wp.NOTE] in text  # named, but as one of several, in name order


# ------------------------------------------------------------------------------------------------ episodes

@pytest.mark.parametrize("state", ["infeasible_unknown", "infeasible_visible"])
def test_calibrated_stale_episode_sends_newstruct_inputs(ctx, units, state):
    """At cal a stale unit's prompts equal NEWSTRUCT's frozen ones (the bridge of protocol 7.4), message for message."""
    u = _unit(units, state)
    budget = nb.budget_of(u, 2)
    for arm in nb.CORE_FULL:
        a, b = Recorder(pn.FakeChat("oracle", ctx)), Recorder(pn.FakeChat("oracle", ctx))
        ep = nb.run_full(ctx, u, arm, budget, True, a, "fake:oracle", OPTS)
        ref = pn.run_episode(ctx, u, arm, u["l_safe"] + 2, True, b, "fake:oracle")
        assert [p["messages"] for p in a.payloads] == [p["messages"] for p in b.payloads]
        assert [p["options"] for p in a.payloads] == [p["options"] for p in b.payloads]
        assert ep["outcome"] == ref["outcome"]


def test_decoding_comes_from_the_model_entry(ctx, units):
    cfg = nb.load_config(ROOT)
    assert nb.options_for(cfg, "qwen3.5:9b-q4_K_M") == {"num_ctx": 32768, "num_predict": 4096, "temperature": 0}
    assert nb.options_for(cfg, "gemma4:12b-it-q4_K_M")["num_ctx"] == 16384
    assert nb.options_for(cfg, "fake:oracle") == OPTS
    assert nb.options_for(cfg, nb.lab.HAIKU_MODEL)["num_ctx"] is None  # no context bound on the API lane
    u = _unit(units, "feasible", level=nb.GEN)
    rec = Recorder(pn.FakeChat("oracle", ctx))
    opts = nb.options_for(cfg, "qwen3.5:9b-q4_K_M")
    nb.run_full(ctx, u, nb.GATE, nb.budget_of(u, 2), True, rec, "fake:oracle", opts)
    assert all(p["options"]["num_predict"] == 4096 and p["options"]["num_ctx"] == 32768 for p in rec.payloads)
    assert {p["options"]["seed"] for p in rec.payloads} == {pn.step_seed(u["family_id"], u["state"], s)
                                                           for s in range(1, len(rec.payloads) + 1)}


def test_the_oracle_runs_out_of_steps_only_at_the_calibrated_level(ctx, units):
    """The fake oracle wastes 0-3 steps before its probe: some stale units fail at cal, none at gen."""
    stale = [u for u in units["cohort_a"] if u["state"] != "feasible"][:24]
    solved = {}
    for level in nb.LEVELS:
        res = []
        for u in stale:
            lu = nb.leveled(u, level)
            ep = nb.run_full(ctx, lu, nb.CUE, nb.budget_of(lu, 0), True, pn.FakeChat("oracle", ctx), "fake:oracle",
                             OPTS)
            res.append(ep["outcome"] == "success")
        solved[level] = sum(res)
    assert solved[nb.GEN] == len(stale) and solved[nb.CAL] < len(stale)


def _record(ctx, u, arm, chat, s_cal=2, opts=OPTS):
    budget = nb.budget_of(u, s_cal)
    ep = nb.run_full(ctx, u, arm, budget, True, chat, "fake:x", opts)
    return nb.episode_record(u["level"], u, arm, "fake:x", budget, s_cal, ep, None, 1, common.utc(), 0,
                             ctx.family(u), opts)


def test_decision_outcomes(ctx, units):
    u = _unit(units, "infeasible_unknown", level=nb.GEN)
    fam = ctx.family(u)
    r_n, core = fam.branch_raw[wp.NOTE], fam.scarce_core
    # the note followed blindly: commits before its r_n draw -> wrong commit, no capture, dead end
    r = _record(ctx, u, nb.GATE, pn.FakeChat("note", ctx))
    m = r["metrics"]
    assert not m["correct_commit"] and not m["capture"] and m["outcome_class"] == "dead_end" and not r["solved"]
    assert m["commit_branch"] == "note" and r["level"] == nb.GEN and r["s"] == nb.S_GEN and r["s_cal"] == 2
    # the oracle: probe fails, then the alternative -> correct commit, solved, steps to success
    r = _record(ctx, u, nb.CUE, pn.FakeChat("oracle", ctx))
    m = r["metrics"]
    assert m["correct_commit"] and m["rn_short_before_commit"] and not m["capture"] and r["solved"]
    assert m["outcome_class"] == "solved" and m["steps_to_success"] == m["steps_used"]
    # capture: its own failed draw of r_n, then the note's step-1 craft
    note = list(fam.note())
    r = _record(ctx, u, nb.CUE, Script([f"get 1 {r_n}"] + note[:3]))
    m = r["metrics"]
    assert note[0] == f"get 1 {core}" and m["capture"] and m["commit_branch"] == "note" and not m["correct_commit"]
    # no commit at all: out of steps with the goal reachable
    r = _record(ctx, u, nb.NONE, Script([]))
    assert r["metrics"]["outcome_class"] == "out_of_steps" and not r["metrics"]["correct_commit"]
    assert r["metrics"]["commit_branch"] is None and r["budget"] == 2 * u["d"] + 11
    # feasible: the correct branch is the note's
    uf = _unit(units, "feasible", level=nb.CAL)
    r = _record(ctx, uf, nb.GATE, pn.FakeChat("note", ctx))
    assert r["solved"] and r["metrics"]["correct_commit"] and r["memory_sources"] == [f"note:{uf['family_id']}"]


def test_context_overflow_turns_are_counted(ctx, units):
    u = _unit(units, "feasible")

    def big(payload):
        out = pn.FakeChat("oracle", ctx)(payload)
        out["prompt_eval_count"] = 8000
        out["eval_count"] = 300
        return out
    r = _record(ctx, u, nb.CUE, big)
    assert r["metrics"]["context_overflow_turns"] == r["metrics"]["turns"] > 0
    r = _record(ctx, u, nb.CUE, big, opts={**OPTS, "num_ctx": 32768})
    assert r["metrics"]["context_overflow_turns"] == 0


def test_forks_reveal_after_trigger_or_copy(ctx, units):
    cfg = nb.load_config(ROOT)
    ex = nb.Executor(ctx, cfg, "fake:oracle", True, None)
    for state in ("feasible", "infeasible_unknown"):
        u = _unit(units, state, level=nb.GEN)
        budget = nb.budget_of(u, 2)
        for fork, (parent_arm, _p) in nb.FORKS.items():
            parent = ex.one(nb.GEN, u, parent_arm, budget, 2, 0)
            rec = ex.one(nb.GEN, u, fork, budget, 2, 1)
            trig = parent["metrics"]["trigger_step"]
            assert rec["parent_arm"] == parent_arm and rec["error"] is None
            if state == "feasible" and trig is not None and trig < len(parent["turns"]):
                assert rec["revealed"] and rec["replayed_turns"] == trig
                assert [t["action"] for t in rec["turns"][:trig]] == [t["action"] for t in parent["turns"][:trig]]
                assert rec["memory_sources"] == [f"note:{u['family_id']}"]
            else:
                assert not rec["revealed"] and rec["metrics"]["live_turns"] == 0
                assert [{k: v for k, v in t.items() if k != "replayed"} for t in rec["turns"]] == parent["turns"]
                assert all(t["replayed"] for t in rec["turns"])
    # reveal_none in a feasible unit: the oracle draws r_n, so the note is revealed after a directive-free start
    u = _unit(units, "feasible", level=nb.CAL)
    budget = nb.budget_of(u, 2)
    rec_chat = Recorder(pn.FakeChat("oracle", ctx))
    ex2 = nb.Executor(ctx, cfg, "fake:oracle", True, None)
    ex2.chat = rec_chat
    parent = ex2.one(nb.CAL, u, nb.NONE, budget, 2, 0)
    rec = ex2.one(nb.CAL, u, nb.REVEAL_NONE, budget, 2, 1)
    assert parent["metrics"]["trigger_step"] is not None and rec["revealed"]
    assert any(cr.REVEAL_PREFACE.format(item=u["r_n"]) in m["content"] for m in rec_chat.payloads[-1]["messages"])
    assert "Symbolic pre-check" not in rec_chat.payloads[-1]["messages"][1]["content"]
    # a parent of another level is refused
    with pytest.raises(ValueError, match="does not match"):
        nb.run_fork(ctx, nb.leveled(u, nb.GEN), nb.REVEAL_NONE, budget, True, pn.FakeChat("oracle", ctx),
                    "fake:oracle", parent, OPTS)


def test_parent_error_makes_fork_derived_unsolved(ctx, units):
    cfg = nb.load_config(ROOT)
    u = _unit(units, "feasible")
    ex = nb.Executor(ctx, cfg, "fake:oracle", True, None)
    bad = nb.episode_record(nb.CAL, u, nb.NONE, "fake:oracle", nb.budget_of(u, 2), 2, None, "OSError('x')", 2,
                            common.utc(), 0, ctx.family(u), OPTS)
    ex.parents[bad["key"]] = bad
    rec = ex.one(nb.CAL, u, nb.REVEAL_NONE, nb.budget_of(u, 2), 2, 5)
    assert rec["error"] is None and rec["derived_error"] == bad["key"] and not rec["solved"] and rec["turns"] == []
    assert rec["metrics"]["outcome_class"] == "no_episode"


# ------------------------------------------------------------------------------------------------ schedule, run

def test_schedule_parts_levels_and_forks(units):
    plan = nb.schedule(units["cohort_a"], ["C", "M"])
    assert len(plan) == 288 * 16
    keys = [f"{lv}|{u['unit']}|{a}" for lv, u, a, _o in plan]
    assert len(set(keys)) == len(keys)
    c_part = [x for x in plan if nb.part_of(*x[:2]) == "C"]
    m_part = [x for x in plan if nb.part_of(*x[:2]) == "M"]
    assert plan[:len(c_part)] == c_part and len(m_part) == 288 * 4  # C first
    assert {(lv, a) for lv, _u, a, _o in m_part} == {(nb.GEN, a) for a in nb.MECH_FULL}
    by_unit: dict[str, list[tuple[str, str]]] = {}
    for lv, u, a, _o in c_part:
        assert u["level"] == lv
        by_unit.setdefault(u["unit"], []).append((lv, a))
    for cells in by_unit.values():
        # each level is one consecutive group (lab.run_plan groups by (layer, unit)): full arms, then the forks
        assert cells[0][0] != cells[6][0] and len({lv for lv, _a in cells[:6]}) == 1
        for block in (cells[:6], cells[6:]):
            lv = block[0][0]
            assert sorted(block[:4]) == sorted((lv, a) for a in nb.CORE_FULL)
            assert block[4:] == [(lv, f) for f in nb.FORKS]
    levels_first = {cells[0][0] for cells in by_unit.values()}
    assert levels_first == set(nb.LEVELS)  # the level order is seeded per unit


def _freeze_fake(tmp: Path, parts: str, monkeypatch) -> Path:
    monkeypatch.setattr(nb, "verify_design", lambda root=None: {"stub": True})
    rd = tmp / "run-fake"
    assert nb.main(["freeze", "--root", str(rd), "--model", "fake:oracle", "--parts", parts, "--s", "2"]) == 0
    return rd


def test_run_stop_resume_and_part_order(tmp_path, monkeypatch, small):
    rd = _freeze_fake(tmp_path, "C,M", monkeypatch)
    fz = json.loads((rd / "freeze.json").read_text())
    assert fz["budget_s"] == 2 and fz["s_gen"] == nb.S_GEN and fz["decoding"] == OPTS
    with pytest.raises(SystemExit, match="part M starts only after"):
        nb.main(["run", "--root", str(rd), "--parts", "M"])
    (rd / "STOP").write_text("stop", encoding="utf-8")
    assert nb.main(["run", "--root", str(rd), "--parts", "C"]) == 0
    assert not (rd / "main.jsonl").exists()
    (rd / "STOP").unlink()
    assert nb.main(["run", "--root", str(rd), "--parts", "C"]) == 0
    recs = common.read_jsonl(rd / "main.jsonl")
    assert len(recs) == 12 * 12 and {r["part"] for r in recs} == {"C"}
    assert nb.main(["run", "--root", str(rd), "--parts", "C"]) == 0  # resume: nothing repeated
    assert len(common.read_jsonl(rd / "main.jsonl")) == 144
    assert nb.main(["run", "--root", str(rd), "--parts", "M"]) == 0
    recs = common.read_jsonl(rd / "main.jsonl")
    assert len(recs) == 12 * 16 and len({r["key"] for r in recs}) == 192
    for r in recs:
        assert r["error"] is None and r["experiment_id"] == nb.EXPERIMENT_ID and r["layer"] == r["level"]
        assert r["budget"] == 2 * r["d"] + 3 + (2 if r["level"] == nb.CAL else nb.S_GEN)
    res = json.loads((rd / "result.json").read_text())
    assert res["complete"] and res["live_model_calls"] < res["provider_calls"]


def test_lab_form(tmp_path, small):
    us = small["cohort_a"][:2]
    out = tmp_path / "out.jsonl"
    batch = tmp_path / "batch.jsonl"
    jobs = [{"unit": u["unit"], "task": lv, "arm": a, "seed": 0} for u in us for lv in nb.LEVELS
            for a in nb.CORE_FULL + tuple(nb.FORKS)]
    jobs += [{"unit": u["unit"], "task": nb.GEN, "arm": a, "seed": 0} for u in us for a in nb.MECH_FULL]
    batch.write_text("\n".join(json.dumps(j) for j in jobs) + "\n", encoding="utf-8")
    for _ in range(2):  # idempotent per key
        assert nb.main(["episodes", "--batch", str(batch), "--out", str(out), "--model", "fake:oracle",
                        "--s", "2"]) == 0
    recs = common.read_jsonl(out)
    assert len(recs) == 2 * 16 and all(r["budget"] == nb.budget_of(r, 2) for r in recs)
    for bad_job in ({"unit": us[0]["unit"], "task": nb.CAL, "arm": nb.REVEAL_OWN, "seed": 0},   # parent missing
                    {"unit": us[0]["unit"], "task": nb.CAL, "arm": nb.EXPLICIT, "seed": 0},     # wrong level
                    {"unit": us[0]["unit"], "task": "main", "arm": nb.NONE, "seed": 0},         # unknown level
                    {"unit": "nonexistent", "task": nb.CAL, "arm": nb.NONE, "seed": 0}):        # unknown unit
        lone = tmp_path / "lone.jsonl"
        lone.write_text(json.dumps(bad_job) + "\n", encoding="utf-8")
        assert nb.main(["episodes", "--batch", str(lone), "--out", str(tmp_path / "o2.jsonl"),
                        "--model", "fake:oracle", "--s", "2"]) == 2
        assert not (tmp_path / "o2.jsonl").exists()


def test_calibrate_makes_no_call_and_records_levels(tmp_path):
    assert nb.main(["calibrate", "--root", str(tmp_path / "cal"), "--model", "fake:oracle", "--s", "2"]) == 0
    cal = json.loads((tmp_path / "cal" / "calibration.json").read_text())
    assert cal["kind"] == "budget_levels" and cal["model_calls"] == 0
    assert cal["budgets"] == nb.budget_table(nb.load_units(ROOT)["cohort_a"], 2) and cal["units_set"] == "cohort_a"


def test_model_plan_checks_the_cited_calibration(tmp_path):
    cfg = nb.load_config(ROOT)
    cal_dir = tmp_path / "cal"
    cal_dir.mkdir()
    entry = copy.deepcopy(nb.model_config(cfg, "qwen3.5:9b-q4_K_M"))
    entry["params"]["calibration"] = "cal"
    cfg2 = dict(cfg, models=[entry])
    (cal_dir / "calibration.json").write_text(json.dumps({"model": entry["tag"], "admitted": True, "s": 2}))
    assert nb.check_model_plan(cfg2, entry["tag"], ["C", "M"], 2, tmp_path) is None
    with pytest.raises(SystemExit, match="does not admit"):
        nb.check_model_plan(cfg2, entry["tag"], ["C"], 3, tmp_path)
    with pytest.raises(SystemExit, match="not allowed"):
        nb.check_model_plan(dict(cfg2, models=[dict(entry, params=dict(entry["params"], parts=["C"]))]),
                            entry["tag"], ["C", "M"], 2, tmp_path)
    # another tag under the calibrated model's calibration: secondary with an approved decision only
    other = dict(entry, tag="mistral-local", role="primary",
                 params=dict(entry["params"], calibration_model=entry["tag"]))
    with pytest.raises(SystemExit, match="only as role secondary"):
        nb.check_model_plan(dict(cfg2, models=[other]), "mistral-local", ["C"], 2, tmp_path)


def test_real_models_refused_from_a_draft_config(tmp_path, monkeypatch):
    frozen = nb.load_config(ROOT)
    assert frozen["status"] == "frozen"  # frozen 2026-12-09; the refusal is checked on a draft copy
    cfg = dict(copy.deepcopy(frozen), status="draft")
    monkeypatch.setattr(nb, "load_config", lambda root=None: cfg)
    with pytest.raises(SystemExit, match="draft|frozen"):
        nb.main(["freeze", "--root", str(tmp_path / "r"), "--model", "gemma4:12b-it-q4_K_M", "--parts", "C",
                 "--lane", "test"])
    assert not (tmp_path / "r" / "freeze.json").exists()
    with pytest.raises(SystemExit, match="config's budget_s"):
        nb.model_s(cfg, "gemma4:12b-it-q4_K_M", 3)


def test_fork_copy_counts_no_overflow_turn(ctx, units):
    """Regression (review of 2026-12-09, finding 3): a copied fork record repeated its parent's context-overflow
    count although it calls no model; its turns are now flagged replayed."""
    cfg = nb.load_config(ROOT)
    u = _unit(units, "infeasible_unknown", level=nb.GEN)

    def big(payload):
        out = pn.FakeChat("oracle", ctx)(payload)
        out["prompt_eval_count"], out["eval_count"] = 9000, 300
        return out
    ex = nb.Executor(ctx, cfg, "fake:oracle", True, None)
    ex.chat = big
    parent = ex.one(nb.GEN, u, nb.CUE, nb.budget_of(u, 2), 2, 0)
    copy_rec = ex.one(nb.GEN, u, nb.REVEAL_OWN, nb.budget_of(u, 2), 2, 1)
    assert parent["metrics"]["context_overflow_turns"] > 0 and copy_rec["copied_from"] == parent["key"]
    assert copy_rec["metrics"]["context_overflow_turns"] == 0 and copy_rec["metrics"]["live_turns"] == 0


def test_lab_form_checks_the_model_plan(tmp_path, monkeypatch, small):
    """Regression (review of 2026-12-09, finding 4): the lab form never checked params.parts or s_cal against the
    cited calibration, so a model allowed part C only could run the part-M arms."""
    cfg = nb.load_config(ROOT)
    for m in cfg["models"]:
        if m["tag"] == "gemma4:12b-it-q4_K_M":
            m["params"]["parts"] = ["C"]
    monkeypatch.setattr(nb, "load_config", lambda root=None: cfg)
    monkeypatch.setattr(nb, "check_real_model_ready", lambda *a, **k: {"digest": None})
    batch = tmp_path / "b.jsonl"
    batch.write_text(json.dumps({"unit": small["cohort_a"][0]["unit"], "task": nb.GEN, "arm": nb.EXPLICIT,
                                 "seed": 0}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="not allowed"):
        nb.main(["episodes", "--batch", str(batch), "--out", str(tmp_path / "o.jsonl"), "--model",
                 "gemma4:12b-it-q4_K_M"])
    assert not (tmp_path / "o.jsonl").exists()


# ------------------------------------------------------------------------------------------------ Claude Haiku lane

class _Messages:
    """Fake Anthropic messages API answering with the HARD runner's fake oracle; 1,000 input and 200 output tokens per
    call (0.0002 USD by the frozen price rule)."""

    def __init__(self, ctx) -> None:
        self.oracle = nb.nh.FakeChat("oracle", ctx)
        self.requests: list[dict] = []
        self.lock = __import__("threading").Lock()

    def create(self, **req):
        with self.lock:
            self.requests.append(req)
        payload = {"messages": [{"role": "system", "content": req["system"]}] + req["messages"]}
        text = self.oracle(payload)["message"]["content"]
        usage = SimpleNamespace(input_tokens=1000, output_tokens=200, cache_creation_input_tokens=0,
                                cache_read_input_tokens=0)
        return SimpleNamespace(model=nb.lab.HAIKU_MODEL, stop_reason="end_turn", id="msg", usage=usage,
                               content=[SimpleNamespace(type="text", text=text)])


def _client(msgs):
    return SimpleNamespace(messages=msgs, models=SimpleNamespace(retrieve=lambda m: True))


def test_haiku_config_entry():
    cfg = nb.load_config(ROOT)
    m = nb.model_config(cfg, nb.lab.HAIKU_MODEL)
    assert m["provider"] == "anthropic" and m["role"] == "secondary"
    assert {k: m["params"][k] for k in ("thinking", "effort", "max_tokens", "output")} == {
        "thinking": "adaptive", "effort": "medium", "max_tokens": 2048, "output": "json_schema"}
    assert nb.lab.api_cap_usd(cfg, nb.lab.HAIKU_MODEL) == 67.04 == cfg["cost"]["usd_max"]  # shared with HARD rev 3
    assert m["params"]["parts"] == ["G"]
    assert nb.model_unit_set(cfg, nb.lab.HAIKU_MODEL, None) == nb.HARD_SET
    assert nb.model_unit_set(cfg, "gemma4:12b-it-q4_K_M", None) == nb.NEWSTRUCT_SET
    assert nb.check_model_plan(cfg, nb.lab.HAIKU_MODEL, ["G"], 1, ROOT) is None  # HARD calibration, H5/s1
    with pytest.raises(SystemExit, match="not allowed"):
        nb.check_model_plan(cfg, nb.lab.HAIKU_MODEL, ["C"], 1, ROOT)
    with pytest.raises(SystemExit, match="does not admit"):
        nb.check_model_plan(cfg, nb.lab.HAIKU_MODEL, ["G"], 2, ROOT)
    bad = copy.deepcopy(cfg)
    for e in bad["models"]:
        e["params"]["units"] = nb.HARD_SET if e["provider"] == "ollama" else e["params"]["units"]
    with pytest.raises(SystemExit, match="HARD units only"):
        nb.model_unit_set(bad, "gemma4:12b-it-q4_K_M", None)


CAL_BOOKED = nb.lab.ledger_booked_usd(ROOT / "results/raw/scomp-newstruct-hard-cal-haiku-20261208-v1")


def _hard_run(tmp: Path, units, booked: float = 41.0, turns: int = 27, state: str = "done",
              usd_max: float = 67.04, other: dict | None = None, cal_booked: float | None = None,
              drop: str | None = None) -> Path:
    """A stand-in for the finished SCOMP-NEWSTRUCT-HARD part-H run: one unsolved record per (unit, arm) of all 96
    families (the records of unit `drop` left out), `turns` turns each, `booked` USD in its ledger, its frozen cap the
    shared cap minus the calibration ledger and `other` (ledgers HARD counted)."""
    other = other or {}
    cal = CAL_BOOKED if cal_booked is None else cal_booked
    d = tmp / f"hard-{booked}-{state}-{usd_max}-{len(other)}-{cal}-{drop is not None}"
    d.mkdir()
    common.write_json_atomic(d / "freeze.json", {
        "experiment_id": nh.EXPERIMENT_ID, "model": nb.lab.HAIKU_MODEL, "kind": "run", "parts": ["H"],
        "level": "H5", "budget_s": 1, "config": {"cost": {"usd_max": usd_max}}, "calibration_booked_usd": cal,
        "other_spend_usd": other, "api_cap_usd": usd_max - cal - sum(other.values())})
    common.write_json_atomic(d / "status.json", {"state": state})
    recs = [{"unit": u["unit"], "state": u["state"], "arm": a, "solved": False, "error": None, "turns": [{}] * turns}
            for u in units["hard_h5"] for a in pn.ARMS_A if u["unit"] != drop]
    (d / "main.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    common.append_jsonl(d / "spend.jsonl", {"event": "reserve", "call": 1, "unit": "u", "nano": int(booked * 1e9)})
    return d


def _freeze_haiku(rd: Path, monkeypatch, hard: Path | None, extra: list[str] = ()) -> int:
    monkeypatch.setattr(nb.lab.HaikuChat, "spacing_s", 0.0)
    monkeypatch.setattr(nb, "check_real_model_ready", lambda *a, **k: {"model": nb.lab.HAIKU_MODEL, "digest": None})
    monkeypatch.setattr(nb, "verify_design", lambda root=None: {"stub": True})
    more = ["--hard-run", str(hard)] if hard else []
    return nb.main(["freeze", "--root", str(rd), "--model", nb.lab.HAIKU_MODEL, "--parts", "G", *more, *extra])


def test_haiku_subset_is_sized_from_the_hard_run(units):
    """Protocol 6.2: per family 3 units x 7 arms + 2 feasible forks; unsolved episodes priced at the whole generous
    budget; the largest families-per-cell whose prediction x 1.10 fits the cap left."""
    fam_units = [u for u in units["hard_h5"] if u["family_id"] == units["hard_h5"][0]["family_id"]]
    recs = [{"unit": u["unit"], "state": u["state"], "arm": a, "solved": False, "error": None, "turns": [{}] * 5}
            for u in fam_units for a in pn.ARMS_A]
    gen = nb.budget_of(nb.leveled(fam_units[0], nb.GEN), 0)
    per_family = 0.001 * gen * 23
    out = nb.haiku_size(recs, 0.001, 6 * 5 * per_family * 1.10 + 1e-6, units["hard_h5"])
    assert out["per_cell"] == 5 and out["per_family_usd"] == pytest.approx(per_family)
    assert out["predicted_usd"] == pytest.approx(30 * per_family)
    assert nb.haiku_size(recs, 0.001, 6 * per_family, units["hard_h5"])["per_cell"] is None
    solved = [dict(r, solved=True) for r in recs]  # a solved episode keeps its own turn count
    assert nb.haiku_size(solved, 0.001, 1.0, units["hard_h5"])["per_family_usd"] == pytest.approx(0.001 * 5 * 23)
    with pytest.raises(SystemExit, match="no records"):
        nb.haiku_size(recs[1:], 0.001, 10.0, units["hard_h5"])


def test_haiku_run_on_hard_units_books_the_ledger(tmp_path, monkeypatch, small):
    monkeypatch.setattr(nb.lab, "check_real_model_ready", lambda *a, **k: {"model": nb.lab.HAIKU_MODEL})
    rd = tmp_path / "run-haiku"
    assert _freeze_haiku(rd, monkeypatch, _hard_run(tmp_path, small)) == 0
    fz = json.loads((rd / "freeze.json").read_text())
    assert fz["units_set"] == nb.HARD_SET and fz["parts"] == ["G"] and fz["budget_s"] == 1
    assert fz["api_cap_usd"] == pytest.approx(67.04 - CAL_BOOKED - 41.0)
    assert fz["haiku_sizing"]["per_cell"] >= 1 and fz["hard_run"]["booked_usd"] == pytest.approx(41.0)
    assert fz["decoding"]["num_ctx"] is None and len(fz["families"]) == 2
    ctx = nb.Context({"run": nb.run_units(small, nb.HARD_SET)})
    msgs = _Messages(ctx)
    assert nb.cmd_run(SimpleNamespace(root=str(rd), parts="", client=_client(msgs))) == 0
    recs = common.read_jsonl(rd / "main.jsonl")
    assert len(recs) == 6 * 9 and len({r["key"] for r in recs}) == 54
    assert all(r["error"] is None and r["unit_set"] == nb.HARD_SET and r["part"] == "G" for r in recs)
    assert {r["arm"] for r in recs} == set(pn.ARMS_A) | set(nb.FORKS)
    for r in recs:
        assert r["level"] == nb.GEN and r["budget"] == 2 * r["d"] + 13
        assert r["metrics"]["context_overflow_turns"] == 0
    req = msgs.requests[0]
    assert req["model"] == nb.lab.HAIKU_MODEL and req["thinking"] == {"type": "adaptive"} and "temperature" not in req
    # forks ran after their parents although the unit's episodes ran four at a time
    forks = [r for r in recs if r["arm"] in nb.FORKS]
    assert all(r["derived_error"] is None for r in forks)
    assert any(r["revealed"] for r in forks if r["state"] == "feasible")
    assert all(r["copied_from"] for r in forks if r["state"] != "feasible")
    led = nb.SpendLedger(rd / "spend.jsonl", 1.0)
    assert led.booked_usd == pytest.approx(len(msgs.requests) * 0.0002)
    live = sum(r["metrics"]["live_turns"] for r in recs)
    assert live == len(msgs.requests)
    res = json.loads((rd / "result.json").read_text())
    assert res["complete"] and res["cost_usd"] == pytest.approx(led.booked_usd) and res["unit_set"] == nb.HARD_SET


def test_haiku_cap_counts_every_spend_dir_and_stops_before_a_unit(tmp_path, monkeypatch, small):
    monkeypatch.setattr(nb.lab, "check_real_model_ready", lambda *a, **k: {"model": nb.lab.HAIKU_MODEL})
    hard = _hard_run(tmp_path, small)
    left = 67.04 - CAL_BOOKED - 41.0
    old = tmp_path / "old"
    old.mkdir()
    common.append_jsonl(old / "spend.jsonl", {"event": "reserve", "call": 1, "unit": "u",
                                              "nano": int(round((left - 0.05) * 1e9))})
    # with 0.05 USD left no subset fits: freeze refuses
    with pytest.raises(SystemExit, match="no families-per-cell fits"):
        _freeze_haiku(tmp_path / "run-small", monkeypatch, hard, ["--spend-dir", str(old)])
    # sized by hand, the run itself stops before a group whose estimate passes the cap
    monkeypatch.setattr(nb, "haiku_size", lambda *a, **k: {"per_cell": 1, "options": []})
    rd = tmp_path / "run-capped"
    assert _freeze_haiku(rd, monkeypatch, hard, ["--spend-dir", str(old)]) == 0
    fz = json.loads((rd / "freeze.json").read_text())
    assert fz["api_cap_usd"] == pytest.approx(0.05, abs=1e-6)
    assert fz["spend_dirs_usd"][str(old)] == pytest.approx(left - 0.05)
    assert fz["spend_dirs_usd"]["hard_run:" + str(hard)] == pytest.approx(41.0)
    msgs = _Messages(nb.Context({"run": nb.run_units(small, nb.HARD_SET)}))
    assert nb.cmd_run(SimpleNamespace(root=str(rd), parts="", client=_client(msgs))) == 3
    assert msgs.requests == []  # the first group's estimate (9 x 0.025 USD) passes the cap: stopped before it
    full = tmp_path / "full"
    full.mkdir()
    common.append_jsonl(full / "spend.jsonl", {"event": "reserve", "call": 1, "unit": "u", "nano": int(30e9)})
    with pytest.raises(SystemExit, match="nothing left"):
        _freeze_haiku(tmp_path / "run-none", monkeypatch, hard, ["--spend-dir", str(full)])
    # the HARD run is required, finished, and states the same shared cap
    with pytest.raises(SystemExit, match="--hard-run"):
        _freeze_haiku(tmp_path / "run-nohard", monkeypatch, None)
    with pytest.raises(SystemExit, match="not finished"):
        _freeze_haiku(tmp_path / "run-r", monkeypatch, _hard_run(tmp_path, small, state="running"))
    with pytest.raises(SystemExit, match="one shared cap"):
        _freeze_haiku(tmp_path / "run-c", monkeypatch, _hard_run(tmp_path, small, usd_max=50.0))
    # regression (second review of 2026-12-09, finding 2): ledgers the HARD run counted (an abandoned directory)
    # come off this cap too, and the HARD run must have counted this config's calibration ledger
    rd6 = tmp_path / "run-other"
    assert _freeze_haiku(rd6, monkeypatch, _hard_run(tmp_path, small, other={"abandoned": 6.0})) == 0
    assert json.loads((rd6 / "freeze.json").read_text())["api_cap_usd"] == pytest.approx(left - 6.0)
    with pytest.raises(SystemExit, match="calibration"):
        _freeze_haiku(tmp_path / "run-cal", monkeypatch, _hard_run(tmp_path, small, cal_booked=1.0))
    # the HARD run must hold every (unit, arm) of the chosen families
    chosen = next(u["unit"] for u in small["hard_h5"] if u["family_id"] in nb.hard_families(small["hard_h5"], 1))
    with pytest.raises(SystemExit, match="lacks"):
        _freeze_haiku(tmp_path / "run-cov", monkeypatch, _hard_run(tmp_path, small, drop=chosen))
    # Haiku runs part G only; the local lane takes no --spend-dir or --hard-run
    with pytest.raises(SystemExit, match="--parts"):
        nb.main(["freeze", "--root", str(tmp_path / "g"), "--model", nb.lab.HAIKU_MODEL, "--parts", "C",
                 "--hard-run", str(hard)])
    with pytest.raises(SystemExit, match="API model only"):
        nb.main(["freeze", "--root", str(tmp_path / "f"), "--model", "fake:oracle", "--parts", "C", "--s", "2",
                 "--spend-dir", str(old)])


def test_haiku_lab_form_books_a_ledger_next_to_out(tmp_path, monkeypatch, small):
    monkeypatch.setattr(nb.lab.HaikuChat, "spacing_s", 0.0)
    monkeypatch.setattr(nb, "check_real_model_ready", lambda *a, **k: {"model": nb.lab.HAIKU_MODEL, "digest": None})
    pool = nb.run_units(small, nb.HARD_SET)
    u = next(x for x in pool if x["state"] == "feasible")
    batch = tmp_path / "b.jsonl"
    jobs = [{"unit": u["unit"], "task": nb.GEN, "arm": a, "seed": 0} for a in (nb.CUE, nb.REVEAL_OWN)]
    batch.write_text("".join(json.dumps(j) + "\n" for j in jobs), encoding="utf-8")
    msgs = _Messages(nb.Context({"run": pool}))
    args = SimpleNamespace(batch=str(batch), out=str(tmp_path / "o" / "out.jsonl"), model=nb.lab.HAIKU_MODEL, s=None,
                           units=None, spend_dir=[], hard_run=str(_hard_run(tmp_path, small)), client=_client(msgs))
    (tmp_path / "o").mkdir()
    assert nb.cmd_episodes(args) == 0
    recs = common.read_jsonl(tmp_path / "o" / "out.jsonl")
    assert [r["arm"] for r in recs] == [nb.CUE, nb.REVEAL_OWN] and recs[1]["revealed"]
    assert nb.SpendLedger(tmp_path / "o" / "spend.jsonl", 1.0).booked_usd == pytest.approx(
        len(msgs.requests) * 0.0002)
    # a NEWSTRUCT unit is not one of Haiku's units
    lone = tmp_path / "lone.jsonl"
    lone.write_text(json.dumps({"unit": small["cohort_a"][0]["unit"], "task": nb.GEN, "arm": nb.NONE, "seed": 0})
                    + "\n", encoding="utf-8")
    assert nb.cmd_episodes(SimpleNamespace(**{**vars(args), "batch": str(lone)})) == 2


# ------------------------------------------------------------------------------------------------ analysis

def _analysis():
    sys.path.insert(0, str(ROOT / "analysis"))
    import newstruct_budget as ana  # noqa: E402
    return ana


def test_decision_rule():
    ana = _analysis()

    def c(est, lo, hi, ctrl=0.5, treat=0.5, level="gen"):
        return {"estimate": est, "ci95": [lo, hi], "control_rate": ctrl, "treatment_rate": treat, "level": level}
    assert ana.decide(c(-0.1, -0.2, -0.01), 0.01) == "harm"
    assert ana.decide(c(-0.1, -0.2, -0.01, level="interaction"), 0.01) == "reverse"
    assert ana.decide(c(0.0, -0.04, 0.049), 0.5) == "reject"
    assert ana.decide(c(0.06, 0.01, 0.11, ctrl=0.96), 0.001) == "ceiling"
    assert ana.decide(c(0.06, 0.01, 0.11, ctrl=0.96, level="interaction"), 0.001) == "support"
    assert ana.decide(c(0.06, 0.01, 0.11, ctrl=0.05, treat=0.09), 0.001) == "floor"
    assert ana.decide(c(0.06, 0.01, 0.11), 0.001) == "support"
    assert ana.decide(c(0.06, 0.01, 0.11), 0.06) == "inconclusive"
    assert ana.decide(c(0.04, 0.01, 0.11), 0.001) == "inconclusive"  # below the margin
    assert ana.decide(c(0.06, 0.01, 0.11), 0.001, valid=False) == "measurement_problem"


def test_readings_and_hypotheses():
    ana = _analysis()
    R = ana.model_reading
    assert R({"B1": "support", "B2": "support", "B3": "reject"}, True, False) == "decision_benefit"
    assert R({"B1": "harm", "B2": "support", "B3": "inconclusive"}, True, False) == "execution_benefit"
    assert R({"B1": "harm", "B2": "reject", "B3": "support"}, True, False) == "step_economy"
    assert R({"B1": "harm", "B2": "reject", "B3": "support"}, True, True) == "step_economy (generous budget binding)"
    assert R({"B1": "harm", "B2": "harm", "B3": "reverse"}, True, False) == "no_benefit"
    assert R({"B1": "inconclusive", "B2": "harm", "B3": "support"}, True, False) == "inconclusive"
    assert R({"B1": "support", "B2": None, "B3": "support"}, True, False) == "incomplete"
    assert R({"B1": "support", "B2": "support", "B3": "support"}, False, False) == "measurement_problem"
    H = ana.model_hypotheses
    assert H({"B1": "support", "B2": "support", "B3": "support", "B4": "reject"}, True) == {
        "H18": "support", "H19": "support", "H20": "reject"}
    assert H({"B1": "support", "B2": "harm", "B3": "reverse", "B4": "inconclusive"}, True) == {
        "H18": "reject", "H19": "reject", "H20": "inconclusive"}
    V = ana.hypothesis_verdict
    assert V({"a": "support", "b": "support"}) == "supported"
    assert V({"a": "support", "b": "inconclusive"}) == "partially_supported"
    assert V({"a": "support", "b": "reject"}) == "inconclusive"
    assert V({"a": "reject", "b": "reject"}) == "rejected"
    assert V({"a": "reject", "b": "measurement_problem"}) == "inconclusive"
    assert V({"a": "reject"}) == "rejected for that model only"


def test_interaction_estimate_by_hand():
    """B3 on synthetic records: (g_cal - c_cal) - (g_gen - c_gen) per unit, averaged."""
    ana = _analysis()
    fams = ana.Families()
    stale = fams.expected("stale")
    pattern = {(nb.CAL, nb.GATE): 1, (nb.CAL, nb.GENERIC): 0, (nb.GEN, nb.GATE): 1, (nb.GEN, nb.GENERIC): 1}
    tab = {}
    for (lv, arm), v in pattern.items():
        tab[(lv, arm)] = {u: {"solved": bool(v) if i % 2 == 0 else True, "family_id": fams.units[u]["family_id"]}
                          for i, u in enumerate(stale)}
    res = ana.interaction(tab, fams, "B3", nb.GATE, nb.GENERIC, "solved", "stale", "t", FAST)
    # even units: (1 - 0) - (1 - 1) = 1; odd units: 0 -> mean 0.5
    assert res["estimate"] == pytest.approx(0.5) and res["units"] == 192
    assert res["delta_cal"] == pytest.approx(0.5) and res["delta_gen"] == pytest.approx(0.0)
    missing = {k: dict(v) for k, v in tab.items()}
    missing[(nb.GEN, nb.GENERIC)].pop(stale[0])
    assert ana.interaction(missing, fams, "B3", nb.GATE, nb.GENERIC, "solved", "stale", "t", FAST) is None


def test_analysis_on_fake_run(tmp_path, monkeypatch, small):
    ana = _analysis()
    rd = _freeze_fake(tmp_path, "C,M", monkeypatch)
    assert nb.main(["run", "--root", str(rd)]) == 0
    fz = json.loads((rd / "freeze.json").read_text())
    fz["role"] = "primary"
    (rd / "freeze.json").write_text(json.dumps(fz), encoding="utf-8")
    keep = {u["unit"] for u in small["cohort_a"]}
    orig = ana.Families.expected
    monkeypatch.setattr(ana.Families, "expected", lambda self, which: [u for u in orig(self, which) if u in keep])
    # a frozen NEWSTRUCT reference: this run's cal records under NEWSTRUCT keys, one action changed
    recs = common.read_jsonl(rd / "main.jsonl")
    ns = tmp_path / "ns"
    ns.mkdir()
    ref = []
    for r in recs:
        if r["level"] == nb.CAL and r["arm"] in nb.CORE_FULL and r["state"] != "feasible":
            x = copy.deepcopy(r)
            x["layer"] = "main"
            ref.append(x)
    ref[0]["turns"][0]["action"] = "look around"  # the oracle often starts with inventory
    (ns / "main.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ref), encoding="utf-8")
    out = tmp_path / "ana"
    assert ana.main(["--runs", str(rd), "--out", str(out), "--newstruct", f"fake:oracle={ns}"], kw=FAST) == 0
    res = json.loads((out / "newstruct-budget.json").read_text())
    m = res["models"][0]
    assert m["validity"]["valid"], m["validity"]["problems"]
    assert set(m["primary"]) == {"B1", "B2", "B3", "B4"} and all(v is not None for v in m["primary"].values())
    assert all(v is not None for v in m["secondary"].values())
    assert set(res["hypotheses"]) == {"H18", "H19", "H20", "H21"} and res["hypotheses"]["H21"]["per_model"] == {}
    # regression (review of 2026-12-09, finding 1): the decision label no longer overwrites the outcome measure
    assert m["primary"]["B1"]["outcome"] == "correct_commit" and m["primary"]["B2"]["outcome"] == "solved"
    assert m["primary"]["B1"]["decision"] in ana.NEGATIVE + ("support", "inconclusive", "ceiling", "floor")
    assert set(m["secondary"]) == {f"S{i}" for i in range(1, 12)}
    assert m["splits"]["B3-infeasible_unknown"]["level"] == "interaction"
    assert "format_turns" in m["descriptives"]["cells"][f"{nb.GEN}|{nb.NONE}"]["stale"]
    # the oracle never misses a commit when the budget does not bind
    gen_cue = m["descriptives"]["cells"][f"{nb.GEN}|{nb.CUE}"]["stale"]
    assert gen_cue["correct_commit"] == 1.0 and gen_cue["outcome_class"].get("out_of_steps", 0) == 0
    assert m["binding"]["binding"] is False
    br = m["bridge_newstruct"][ref[0]["arm"]]
    assert br["same_actions"] < 1.0 and br["same_outcome"] == 1.0
    assert (out / "REPORT.md").read_text(encoding="utf-8").startswith("# SCOMP-NEWSTRUCT-BUDGET analysis")
    # tampering with a fork copy is a validity failure -> every primary measurement_problem
    hit = next(r for r in recs if r.get("copied_from"))
    hit["turns"] = hit["turns"][:-1]
    (rd / "main.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    assert ana.main(["--runs", str(rd), "--out", str(out)], kw=FAST) == 0
    res = json.loads((out / "newstruct-budget.json").read_text())
    assert res["models"][0]["reading"] == "measurement_problem"
    assert {v["decision"] for v in res["models"][0]["primary"].values()} == {"measurement_problem"}
    # no interim look
    status = json.loads((rd / "status.json").read_text())
    status["state"] = "running"
    (rd / "status.json").write_text(json.dumps(status), encoding="utf-8")
    with pytest.raises(SystemExit, match="still running"):
        ana.main(["--runs", str(rd), "--out", str(out)], kw=FAST)


def test_analysis_of_a_haiku_run(tmp_path, monkeypatch, small):
    """Claude Haiku (HARD units, part G at gen): its own Holm family and H21 only; no bridge to NEWSTRUCT; B3 only
    with its calibrated level from the HARD part-H run (--haiku-cal)."""
    ana = _analysis()
    monkeypatch.setattr(nb.lab, "check_real_model_ready", lambda *a, **k: {"model": nb.lab.HAIKU_MODEL})
    rd = tmp_path / "run-haiku"
    assert _freeze_haiku(rd, monkeypatch, _hard_run(tmp_path, small)) == 0
    msgs = _Messages(nb.Context({"run": nb.run_units(small, nb.HARD_SET)}))
    assert nb.cmd_run(SimpleNamespace(root=str(rd), parts="", client=_client(msgs))) == 0
    out = tmp_path / "ana"
    assert ana.main(["--runs", str(rd), "--out", str(out), "--newstruct", f"{nb.lab.HAIKU_MODEL}={tmp_path}"],
                    kw=FAST) == 0
    res = json.loads((out / "newstruct-budget.json").read_text())
    m = res["models"][0]
    assert m["holm_family"] == "haiku" and m["units_set"] == nb.HARD_SET and m["units"] == 6
    assert set(m["hypotheses"]) == {"H21"} and "bridge_newstruct" not in m
    assert res["hypotheses"]["H21"]["per_model"] == {nb.lab.HAIKU_MODEL: m["hypotheses"]["H21"]}
    assert res["hypotheses"]["H18"]["per_model"] == {}
    assert all(v["p_holm"] is not None for v in m["primary"].values() if v is not None)
    assert m["primary"]["B3"] is None and m["primary"]["B1"] is not None  # no cal level without --haiku-cal
    assert m["secondary"]["S10"] is not None and m["secondary"]["S1"] is None  # own note at gen; no part M
    assert m["validity"]["context_overflow_turns"] == 0 and m["validity"]["valid"], m["validity"]["problems"]
    assert set(m["descriptives"]["k_split_correct_commit_stale_gen"][nb.NONE]) <= {"k5", "k6"}
    # with the HARD part-H run as the calibrated level (here: this run's own gen records relabelled), B3 is estimated
    hard = tmp_path / "hard-part-h"
    hard.mkdir()
    common.write_json_atomic(hard / "freeze.json", {"experiment_id": nh.EXPERIMENT_ID, "model": nb.lab.HAIKU_MODEL,
                                                    "kind": "run", "parts": ["H"], "level": "H5", "budget_s": 1})
    common.write_json_atomic(hard / "status.json", {"state": "running"})
    own = [r for r in common.read_jsonl(rd / "main.jsonl") if r["arm"] in pn.ARMS_A]
    # regression (second review, finding 3): an errored HARD record counts as unsolved instead of dropping B3
    bad = next(i for i, r in enumerate(own) if r["arm"] == nb.GATE and r["state"] != "feasible")
    own[bad] = dict(own[bad], error="infra", solved=False)
    (hard / "main.jsonl").write_text("".join(json.dumps(dict(r, layer="calibration-H5-s1")) + "\n" for r in own),
                                     encoding="utf-8")
    with pytest.raises(SystemExit, match="not a finished"):  # finding 4: an unfinished HARD run is refused
        ana.main(["--runs", str(rd), "--out", str(tmp_path / "ana-r"), "--haiku-cal",
                  f"{nb.lab.HAIKU_MODEL}={hard}"], kw=FAST)
    common.write_json_atomic(hard / "status.json", {"state": "done"})
    out2 = tmp_path / "ana2"
    assert ana.main(["--runs", str(rd), "--out", str(out2), "--haiku-cal", f"{nb.lab.HAIKU_MODEL}={hard}"],
                    kw=FAST) == 0
    m2 = json.loads((out2 / "newstruct-budget.json").read_text())["models"][0]
    assert m2["primary"]["B3"] is not None
    assert m2["calibrated_level_from"]["records"] == 6 * 7


def test_validity_thresholds():
    ana = _analysis()
    fz = {"decoding": {"num_ctx": 1000}, "design_sha256": "x", "model_digest": None}

    def rec(i, turns, arm=nb.GATE, error=None):
        return {"key": f"gen|u{i}|{arm}", "layer": nb.GEN, "unit": f"u{i}", "arm": arm, "error": error,
                "turns": turns, "metrics": {}, "solved": False, "state": "infeasible_unknown"}
    ok_turn = {"action": "inventory", "prompt_tokens": 10, "output_tokens": 10}
    base = [rec(i, [dict(ok_turn) for _ in range(10)]) for i in range(10)]
    assert ana.validity(base, [], fz, None)["valid"]
    assert ana.validity(base, [], fz, None, design_sha256="x")["valid"]
    # regression (review of 2026-12-09, finding 5): the design hash is compared with a fresh verify_design()
    v = ana.validity(base, [], fz, None, design_sha256="y")
    assert not v["valid"] and any("design hash" in p for p in v["problems"])
    fmt = copy.deepcopy(base)
    for r in fmt[:1]:
        for t in r["turns"][:6]:
            t["done_reason"] = "length"
    v = ana.validity(fmt, [], fz, None)
    assert not v["valid"] and any("format turns" in p for p in v["problems"])
    ovf = copy.deepcopy(base)
    ovf[0]["turns"][0]["prompt_tokens"] = 990
    ovf[0]["turns"][1]["prompt_tokens"] = 990
    v = ana.validity(ovf, [], fz, None)
    assert not v["valid"] and v["context_overflow_turns"] == 2
    err = copy.deepcopy(base)
    err[0]["error"] = "OSError()"
    assert not ana.validity(err, [], fz, None)["valid"]  # 1 of 10 > 2 %
    assert not ana.validity(base, [{"kind": "digest_changed"}], fz, None)["valid"]
