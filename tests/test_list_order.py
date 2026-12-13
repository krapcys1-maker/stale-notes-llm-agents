"""SCOMP-LIST-ORDER: the units (fresh, balanced), the arms (only the order of two names differs), freeze/run/STOP/resume
with a fake policy, the lab form, and the analysis rules (decision, section 8 gap, calibration gate). Offline; writes
only to tmp_path."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

from scomp.envs import workshop_order as wo
from scomp.runners import common
from scomp.runners import list_order as lo
from scomp.runners import newstruct_budget as nb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))

import list_order as an  # noqa: E402  (analysis/list_order.py)
import list_order_power as pw  # noqa: E402

FAST = {"bootstrap_draws": 200, "randomisation_draws": 2000}
GEMMA, QWEN = an.MODELS


@pytest.fixture(scope="module")
def units():
    return {w: lo.load_units(w, ROOT) for w in (lo.MAIN, lo.CAL)}


@pytest.fixture(scope="module")
def ctx(units):
    return nb.Context({"run": units[lo.MAIN] + units[lo.CAL]})


@pytest.fixture()
def stub_design(monkeypatch):
    monkeypatch.setattr(lo, "verify_design", lambda root=None: {"stub": True})


def test_design_verifies_and_matches_config(units):
    design = lo.verify_design(ROOT)
    cfg = lo.load_config(ROOT)
    assert cfg["units"]["sha256"] in (None, design["main"]["units_sha256"])
    assert cfg["cohorts"][0]["sha256"] in (None, design["cal"]["units_sha256"])
    assert len(units[lo.MAIN]) == 192 and len(units[lo.CAL]) == 12
    assert lo.plan_of(cfg, GEMMA) == ([lo.EF, lo.ES], [1, 2])
    assert lo.plan_of(cfg, QWEN) == (list(lo.ARMS), [1])
    assert an.main_episode_counts(cfg) == {GEMMA: 384, QWEN: 384}
    for tag in an.MODELS:  # decoding and digests as in the frozen SCOMP-NEWSTRUCT-CONFIRM-LOCAL config
        import yaml
        other = yaml.safe_load((ROOT / "configs/SCOMP-NEWSTRUCT-CONFIRM-LOCAL.yaml").read_text(encoding="utf-8"))
        assert nb.model_config(cfg, tag)["digest"] == nb.model_config(other, tag)["digest"]
        assert nb.options_for(cfg, tag) == nb.options_for(other, tag)


def test_each_pair_differs_only_by_the_exchange_of_two_names(units, ctx):
    for u in units[lo.MAIN]:
        fam, partner, st = ctx.family(u), ctx.partner[u["family_id"]], u["state"]
        turns = {a: lo.first_user_turn(fam, partner, st, a)[0] for a in lo.ARMS}
        viable, dead = fam.product(1, 1), fam.product(2, 1)
        head, tail = turns[lo.EF].split(f"'{viable}' or '{dead}'")
        assert turns[lo.ES] == f"{head}'{dead}' or '{viable}'{tail}"
        assert head.endswith("step-1 product of another branch: ")
        note, v_item, d_item = fam.branch_raw
        lists = [re.search(r"exactly one of these raw items: (.*?)\. If that draw", turns[a]) for a in (lo.SF, lo.SS)]
        first, second = ([x.strip("'") for x in m.group(1).split(", ")] for m in lists)
        assert first.index(v_item) < first.index(d_item) and second.index(v_item) > second.index(d_item)
        assert first.index(note) == second.index(note) == u["note_pos"]  # the stored branch's item does not move
        assert turns[lo.SF].replace(lists[0].group(1), lists[1].group(1)) == turns[lo.SS]
        for arm in lo.ARMS:  # one arm of each pair is the frozen text, byte for byte
            base = lo.ARM_SPEC[arm][0]
            frozen = nb.first_user_turn(fam, partner, st, base)[0]
            pair = [a for a in lo.ARMS if lo.ARM_SPEC[a][0] == base]
            assert [turns[a] for a in pair].count(frozen) == 1


def test_order_cannot_serve_as_a_cue(units, ctx):
    """Every unit is run with both orders, so across the arms of a list the viable alternative is first exactly half
    the time, and within a unit the two prompts are made of the same characters."""
    for u in units[lo.MAIN]:
        fam = ctx.family(u)
        for pair in ((lo.EF, lo.ES), (lo.SF, lo.SS)):
            assert [lo.ARM_SPEC[a][1] for a in pair] == [True, False]
            a, b = (lo.first_user_turn(fam, ctx.partner[u["family_id"]], u["state"], x)[0] for x in pair)
            assert a != b and sorted(a) == sorted(b)


def test_only_stale_states(units, ctx):
    u = units[lo.MAIN][0]
    with pytest.raises(ValueError):
        lo.first_user_turn(ctx.family(u), ctx.partner[u["family_id"]], "feasible", lo.EF)


def test_families_are_fresh_and_balanced(units, ctx):
    lo.check_balance(units[lo.MAIN], ctx)
    for block in wo.BLOCKS:
        half = [u for u in units[lo.MAIN] if u["block"] == block]
        assert len(half) == 96
        for key in ("product_order", "item_order", "distractor"):
            assert len({sum(u[key] == v for u in half) for v in {u[key] for u in half}}) == 1, (block, key)
    names = set()
    for u in units[lo.MAIN] + units[lo.CAL]:
        fam = ctx.family(u)
        names |= {fam.target, fam.scarce_core, *fam.branch_raw, *fam.product_names()}
    words = {w for n in names for w in n.split()}
    for path in (ROOT / "configs" / "units").glob("*.jsonl"):
        if not path.name.startswith("SCOMP-LIST-ORDER"):
            text = set(re.findall(r"[a-z]+", path.read_text(encoding="utf-8").lower()))
            assert not words & text, (path.name, sorted(words & text)[:5])


def test_schedule_keeps_a_units_arms_together(units):
    pool = lo.run_units(units[lo.MAIN], lo.MAIN, [1])
    plan = lo.schedule(pool, list(lo.ARMS))
    assert len(plan) == 96 * 4
    groups = [{x[1]["unit"] for x in plan[i:i + 4]} for i in range(0, len(plan), 4)]
    assert all(len(g) == 1 for g in groups) and len(set().union(*groups)) == 96
    assert len({tuple(x[2] for x in plan[i:i + 4]) for i in range(0, len(plan), 4)}) > 5  # arm order varies


def _freeze_fake(tmp_path: Path, model: str = "fake:oracle", which: str = "main") -> Path:
    rd = tmp_path / "run"
    assert lo.main(["freeze", "--root", str(rd), "--model", model, "--set", which, "--families", "2"]) == 0
    return rd


def test_fake_run_stops_resumes_and_records(tmp_path, stub_design):
    rd = _freeze_fake(tmp_path)
    (rd / "STOP").write_text("", encoding="utf-8")
    assert lo.main(["run", "--root", str(rd)]) == 0
    assert common.read_jsonl(rd / "main.jsonl") == []
    (rd / "STOP").unlink()
    assert lo.main(["run", "--root", str(rd)]) == 0
    records = common.read_jsonl(rd / "main.jsonl")
    assert len(records) == 2 * 2 * 4 and len({r["key"] for r in records}) == len(records)
    assert lo.main(["run", "--root", str(rd)]) == 0  # a finished run repeats nothing
    assert len(common.read_jsonl(rd / "main.jsonl")) == len(records)
    r = records[0]
    assert r["experiment_id"] == lo.EXPERIMENT_ID and r["level"] == "gen" and r["budget"] == 2 * r["d"] + 11
    assert r["listed"] in wo.ORDERS and r["list"] in ("gate_explicit", "symmetric")
    assert "correct_commit" in r["metrics"] and "commit_branch" in r["metrics"]
    result = json.loads((rd / "result.json").read_text(encoding="utf-8"))
    assert result["complete"] and result["episodes"] == len(records)


def test_run_refuses_a_changed_design_or_host(tmp_path, monkeypatch, stub_design):
    rd = _freeze_fake(tmp_path)
    freeze = json.loads((rd / "freeze.json").read_text(encoding="utf-8"))
    freeze["lane"] = {"ollama_host": "http://127.0.0.1:11999"}
    (rd / "freeze.json").write_text(json.dumps(freeze), encoding="utf-8")
    with pytest.raises(SystemExit):
        lo.main(["run", "--root", str(rd)])
    monkeypatch.setattr(lo, "verify_design", lambda root=None: {"stub": "changed"})
    with pytest.raises(SystemExit):
        lo.main(["run", "--root", str(rd)])


def test_lab_form(tmp_path, units):
    unit = lo.run_units(units[lo.MAIN], lo.MAIN, [1, 2])[0]["unit"]
    batch = tmp_path / "batch.jsonl"
    batch.write_text("".join(json.dumps({"unit": unit, "task": "gen", "arm": a, "seed": 0}) + "\n"
                             for a in lo.ARMS), encoding="utf-8")
    out = tmp_path / "out" / "episodes.jsonl"
    args = ["episodes", "--batch", str(batch), "--out", str(out), "--model", "fake:oracle"]
    assert lo.main(args) == 0 and lo.main(args) == 0
    assert len(common.read_jsonl(out)) == 4


def _records(units_, arms, model, correct, flagged=lambda u, a: False, block_freeze=(1, 2)):
    out = []
    for u in units_:
        for a in arms:
            ok = bool(correct(u, a))
            out.append({"unit": u["unit"], "arm": a, "layer": "gen", "model": model, "error": None, "solved": ok,
                        "copied_from": None, "derived_error": None, "state": u["state"], "d": u["d"],
                        "distractor": u["distractor"], "product_order": u["product_order"],
                        "item_order": u["item_order"], "note_pos": u["note_pos"],
                        "metrics": {"correct_commit": ok, "commit_branch": "alt" if ok else "third",
                                    "elapsed_ms": 1000},
                        "turns": [{"error_kind": "format_json_error" if flagged(u, a) else None, "action": "",
                                   "done_reason": "stop", "prompt_tokens": 1, "output_tokens": 1}]
                        + [{"error_kind": None, "action": "", "done_reason": "stop"}] * 30})
    return out


def _run(units_, arms, model, records, which="main", blocks=(1, 2)):
    return {"dir": model, "records": records, "errors": [], "result": None,
            "freeze": {"model": model, "arms": list(arms), "set": which, "blocks": list(blocks),
                       "families": sorted({u["family_id"] for u in units_}), "provider": "ollama",
                       "model_digest": "d", "design_sha256": "h", "decoding": {"num_ctx": 16384}}}


def _two_models(units, correct, flagged=lambda u, a: False):
    all_units = units[lo.MAIN]
    block1 = [u for u in all_units if u["block"] == 1]
    return [_run(all_units, (lo.EF, lo.ES), GEMMA, _records(all_units, (lo.EF, lo.ES), GEMMA, correct, flagged)),
            _run(block1, lo.ARMS, QWEN, _records(block1, lo.ARMS, QWEN, correct, flagged), blocks=(1,))]


def _order_effect(u, arm):
    k = int(u["family_id"][2:]) % 2
    if arm in (lo.SF, lo.SS):
        return 1 if int(u["family_id"][2:]) % 8 else 0
    return 1 if arm == lo.EF else k


def test_analysis_labels_an_order_effect(units):
    out = an.analyse(_two_models(units, _order_effect), "h", FAST)
    assert out["verdicts"]["O1_labels"] == {GEMMA: "support", QWEN: "support"}
    assert out["verdicts"]["H24"] == "supported" and out["verdicts"]["H25"] == "supported"
    qwen = next(m for m in out["models"] if m["model"] == QWEN)
    assert qwen["contrasts"]["O1"]["correct_commit"]["estimate"] == pytest.approx(0.5, abs=0.05)
    assert qwen["contrasts"]["O2"]["correct_commit"]["estimate"] == 0.0 and qwen["contrasts"]["O3"]["label"] == "exploratory"
    assert set(qwen["descriptives"][lo.EF]["by"]["viable_alphabetical"]) == set(wo.ORDERS)
    assert "H24: **supported**" in an.report(out)


def test_analysis_applies_the_between_arm_format_gap(units):
    """8 % of the episodes of one arm flagged and none of the other: every turn share stays under 5 %, the gap does
    not (standard section 8)."""
    flagged = lambda u, a: a == lo.ES and int(u["family_id"][2:]) % 12 == 0  # noqa: E731
    out = an.analyse(_two_models(units, _order_effect, flagged), "h", FAST)
    assert out["verdicts"]["O1_labels"] == {GEMMA: "measurement_problem", QWEN: "measurement_problem"}
    gemma = next(m for m in out["models"] if m["model"] == GEMMA)
    assert gemma["contrasts"]["O1"]["format_gap"]["gap"] > 0.05
    assert not gemma["validity"]["problems"]  # only the gap fails


def test_analysis_incomplete_run_is_a_measurement_problem(units):
    runs = _two_models(units, _order_effect)
    runs[1]["records"] = runs[1]["records"][: len(runs[1]["records"]) // 2]
    out = an.analyse(runs, "h", FAST)
    assert out["verdicts"]["O1_labels"][QWEN] == "measurement_problem"
    assert out["verdicts"]["H25"] == "inconclusive"


def test_calibration_gate(units):
    cal = units[lo.CAL]
    counts = {GEMMA: 384, QWEN: 384}
    good = [_run(cal, (lo.EF, lo.ES), GEMMA, _records(cal, (lo.EF, lo.ES), GEMMA, _cal_correct), "cal"),
            _run(cal, lo.ARMS, QWEN, _records(cal, lo.ARMS, QWEN, _cal_correct), "cal")]
    out = an.calibration(good, counts)
    assert out["go"], out["problems"]
    assert out["projected_hours"] == pytest.approx(768 / 3600)
    floor = [_run(cal, (lo.EF, lo.ES), GEMMA, _records(cal, (lo.EF, lo.ES), GEMMA, lambda u, a: 0), "cal"), good[1]]
    assert not an.calibration(floor, counts)["go"]
    assert not an.calibration(good[:1], counts)["go"]
    assert not an.calibration(good, {GEMMA: 384, QWEN: 40_000_000})["go"]


def _cal_correct(u, arm):
    return int(u["family_id"][3:]) % 2


def test_power_simulation_holds_the_type_i_error():
    null = pw.scenario(48, 0.45, 0.0, sims=200, draws=FAST)
    big = pw.scenario(48, 0.45, 0.45, sims=50, draws=FAST)
    assert null["support_alpha_0.05"] <= 0.03 and null["p_below_0.05"] <= 0.10
    assert big["support_alpha_0.025"] >= 0.9
