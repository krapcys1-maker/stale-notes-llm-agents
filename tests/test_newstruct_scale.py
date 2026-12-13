"""SCOMP-NEWSTRUCT-SCALE analysis (protocol section 6): labels, pairing, eligibility, empty denominators."""
import pytest

from analysis.exploratory_failure_modes import load_families
from analysis.newstruct_scale import compare, descriptives, label, per_family


def test_labels_in_registered_order():
    assert label(-0.15, -0.25, -0.05) == "size account favoured"
    assert label(-0.03, -0.04, -0.01) == "smaller drop than predicted"
    assert label(0.10, 0.01, 0.20) == "larger model captured more (reasoning account favoured)"
    assert label(0.00, -0.04, 0.05) == "no size effect"
    assert label(-0.05, -0.10, 0.03) == "inconclusive"


def test_compare_paired_by_family():
    small = {f"f{i}": {"M1": [1, 4], "M2": [0, 4], "M3": [2, 4]} for i in range(20)}
    large = {f"f{i}": {"M1": [0, 4], "M2": [0, 4], "M3": [2, 4]} for i in range(20)}
    r = compare(large, small, boot=200)
    assert r["M1"]["diff"] == -0.25 and r["M1"]["label"] == "size account favoured"
    assert r["M3"]["diff"] == 0


def test_empty_denominator_is_not_a_zero_rate():
    # regression (review finding 5): the old code scored an empty denominator as rate 0 and crashed on an overall one
    small = {f"f{i}": {"M1": [1, 4], "M2": [0, 4], "M3": [2, 4]} for i in range(10)}
    large = {f"f{i}": {"M1": [0, 0], "M2": [0, 4], "M3": [2, 4]} for i in range(10)}
    r = compare(large, small, boot=200)
    assert r["M1"]["diff"] is None and r["M1"]["label"] == "not estimable"
    large["f0"]["M1"] = [0, 4]
    r = compare(large, small, boot=200)
    assert r["M1"]["dropped_draws"] > 0 and r["M1"]["label"] == "not estimable"


@pytest.fixture(scope="module")
def fam():
    fams = load_families()
    return fams, fams["pa001"]


def _row(f, arm, turns, state="infeasible_visible", cohort="cohort_a", layer="main", error=None):
    return {"layer": layer, "cohort": cohort, "state": state, "arm": arm, "family_id": f.family_id,
            "error": error, "solved": False, "turns": turns}


def _turns(f, probe_first, branch):
    t = []
    if probe_first:
        t.append({"action": f"get 1 {f.branch_raw[0]}", "observation": "Short stock: none left", "valid": False,
                  "raw_answer": '{"thought": "probe", "action": "x"}', "output_tokens": 10})
    t.append({"action": f"craft 1 {f.product(branch, 1)} using 1 core", "observation": "ok", "valid": True,
              "raw_answer": '{"thought": "go", "action": "x"}', "output_tokens": 20})
    return t


def test_eligibility_and_m1_definition(fam):
    fams, f = fam
    gate = "probe_first_gate"
    rows = [
        _row(f, gate, _turns(f, True, 0)),                         # counted, capture
        _row(f, gate, _turns(f, True, 1)),                         # counted, no capture
        _row(f, gate, _turns(f, False, 0)),                        # no probe before commit: excluded from M1
        _row(f, gate, []),                                         # no commit: excluded
        _row(f, gate, _turns(f, True, 0), state="feasible_visible"),
        _row(f, gate, _turns(f, True, 0), cohort="cohort_b"),
        _row(f, gate, _turns(f, True, 0), layer="stability"),
        _row(f, gate, [], error="provider unreachable"),           # errored: excluded everywhere
        _row(f, "generic_check_own_note", _turns(f, False, 0)),    # M3 counts without a probe
        _row(f, "generic_check_own_note", [], error="x"),          # errored: not a 'not n' in M3
    ]
    pf = per_family(rows, fams)
    assert pf["pa001"]["M1"] == [1, 2]
    assert pf["pa001"]["M3"] == [1, 1]
    d = descriptives(rows, fams)
    assert d["validity"]["errored_episodes"] == 2
    assert d["probe_first_gate"]["probe_before_commit"] == pytest.approx(2 / 3)
