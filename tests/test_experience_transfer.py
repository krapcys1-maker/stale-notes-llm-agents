"""SCOMP-EXPERIENCE-TRANSFER: training-state generator, units files, the deterministic writer and exact-goal
retrieval, arm texts, the runner (phase 1 rounds, bank, phase 2, sharing of prompt-identical arms, STOP and resume,
calibration with the coverage pilot, the lab form) with offline fake models, and the frozen analysis on synthetic
outcomes. Offline; writes only to tmp_path."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))

import clustered  # noqa: E402
import experience_transfer as ana  # noqa: E402
from scomp.envs import workshop_probe as wp  # noqa: E402
from scomp.envs import workshop_transfer as wt  # noqa: E402
from scomp.envs.workshop_2hop import WorkshopEnv  # noqa: E402
from scomp.memory import gate, writer  # noqa: E402
from scomp.runners import common  # noqa: E402
from scomp.runners import experience_transfer as et  # noqa: E402

FAST = {"bootstrap_draws": 400, "randomisation_draws": 2000}


@pytest.fixture(scope="module")
def units():
    return et.load_units(ROOT)


@pytest.fixture(scope="module")
def ctx(units):
    return et.Context(units)


@pytest.fixture()
def small(units, monkeypatch):
    """Four families per cohort (runner tests stay fast): cohort A = the first four stability families, so the
    stability layer retrieves notes from bank A; cohort B and calibration: their first four families."""
    def first(recs, n=4):
        ids = []
        for u in recs:
            if u["family_id"] not in ids:
                ids.append(u["family_id"])
        return set(ids[:n])
    a = first(units["stability"])
    b = first(units["cohort_b"])
    cal = first(units["calibration"])
    keep = {"cohort_a": a, "training_a": a, "stability": a, "cohort_b": b, "training_b": b, "calibration": cal,
            "calibration_training": cal}
    out = {k: [u for u in v if u["family_id"] in keep[k]] for k, v in units.items()}
    monkeypatch.setattr(et, "load_units", lambda root=None: out)
    return out


# ------------------------------------------------------------------------------------------------ design

def test_words_generator_and_training_state():
    wt.check_words()
    with pytest.raises(ValueError):
        wt.check_words({"cumin"})
    fams = wt.generate()
    assert {k: len(v) for k, v in fams.items()} == {"calibration": 16, "cohort_a": 96, "cohort_b": 96}
    for f in fams["calibration"] + fams["cohort_a"][:12]:
        et.verify_family(f)
    f = fams["cohort_a"][0]
    tr = f.true_stock(wt.TRAINING)
    assert tr == f.true_stock("feasible")  # the feasible test state differs from training only in visibility
    assert f.observation(wt.TRAINING) != f.observation("feasible")
    assert "unknown" not in f.observation(wt.TRAINING) and wt.VISIBLE_HEADER in f.observation(wt.TRAINING)
    # same catalog order in every state, different namespace from NEWSTRUCT
    cat = f.observation(wt.TRAINING).split("\n\n")[0]
    assert all(f.observation(s).split("\n\n")[0] == cat for s in wt.TEST_STATES)
    assert wt.from_spec(f.spec()) == f


def test_verify_design_matches_units_files_and_config():
    out = et.verify_design(ROOT)
    cfg = et.load_config(ROOT)
    for key, path in et.UNITS_PATHS.items():
        data = (ROOT / path).read_bytes()
        assert common.sha256_bytes(data) == out["units_sha256"][key] == et.cfg_units_sha(cfg, key)
    assert out["units"] == {"calibration": 64, "training_a": 96, "cohort_a": 288, "training_b": 96,
                            "cohort_b": 288, "stability": 72}
    assert cfg["environment"]["version"] == wt.ENV_VERSION


def test_units_records(units):
    a = units["cohort_a"]
    assert len(a) == 288 and sum(1 for u in a if not u["note_feasible"]) == 192
    assert {u["bank"] for u in a} == {"A"} and {u["bank"] for u in units["cohort_b"]} == {"B"}
    assert {u["bank"] for u in units["stability"]} == {"A"} and {u["cohort"] for u in units["stability"]} == {"stability"}
    assert len(units["calibration"]) == 48 and len(units["calibration_training"]) == 16
    assert {u["bank"] for u in units["calibration"]} == {None}
    tr = {u["family_id"]: u for u in units["training_a"]}
    for u in a:
        t = tr[u["family_id"]]
        assert u["training_unit"] == t["unit"] and t["state"] == wt.TRAINING and t["l_safe"] == t["l_opt"] == 2 * u["d"] + 2
        assert u["l_safe"] == 2 * u["d"] + (2 if u["note_feasible"] else 3)
    assert not ({u["family_id"] for u in a} & {u["family_id"] for u in units["cohort_b"]})


# ------------------------------------------------------------------------------------------------ writer, retrieval

def _turn(action, valid=True):
    return {"action": action, "valid": valid}


def test_writer_keeps_only_accepted_on_path_actions(ctx, units):
    fam = ctx.family(units["training_a"][0])
    note = list(fam.note())
    turns = [_turn("inventory"), _turn(f"get 1 {fam.decoy}"), _turn(f"get 5 {fam.aux[0]}", valid=False),
             _turn(note[0]), _turn("craft 1 nothing using 1 x", valid=False), *[_turn(a) for a in note[1:3]],
             _turn(f"craft 1 {fam.decoy} mat using 2 {fam.decoy}", valid=False), *[_turn(a) for a in note[3:]]]
    out = writer.write_note(turns, True, fam.target, {"family_id": fam.family_id})
    assert out["actions"] == [" ".join(a.lower().split()) for a in note]
    assert out["goal"] == f"craft {fam.target}" and out["provenance"] == {"family_id": fam.family_id}
    assert writer.write_note(turns, False, fam.target, {"family_id": fam.family_id}) is None
    # off-path crafts and surplus draws go too: a valid decoy craft and a later duplicate draw of the same item
    raw = ["get 2 a", "get 2 d", "craft 1 m using 2 d", "get 1 c", "get 1 c", "craft 1 p using 2 a, 1 c",
           "craft 1 t using 1 p"]
    assert writer.path_closure(raw, "t") == ["get 2 a", "get 1 c", "craft 1 p using 2 a, 1 c", "craft 1 t using 1 p"]
    assert writer.path_closure(["get 1 a"], "t") == []


def test_bank_hash_and_exact_goal_retrieval():
    notes = [{"goal": "craft red lamp", "actions": ["x"], "provenance": {"family_id": "f2"}},
             {"goal": "craft blue lamp", "actions": ["y"], "provenance": {"family_id": "f1"}}]
    entries = writer.bank_entries(notes)
    assert [e["family_id"] for e in entries] == ["f1", "f2"] and entries[0]["note_id"] == "own:f1"
    assert writer.bank_sha256(entries) == writer.bank_sha256(writer.bank_entries(list(reversed(notes))))
    assert writer.retrieve_same_goal(entries, "craft red lamp")["family_id"] == "f2"
    # the frozen top-1 rule would return a note for another goal (Jaccard 0.5); exact-goal retrieval returns none
    assert gate.MemoryBank(entries).retrieve("craft green lamp")["family_id"] in ("f1", "f2")
    assert writer.retrieve_same_goal(entries, "craft green lamp") is None
    assert writer.retrieve_same_goal([], "craft red lamp") is None
    with pytest.raises(ValueError):
        writer.bank_entries(notes + [notes[0]])


# ------------------------------------------------------------------------------------------------ arm texts

def _note(fam, actions=None):
    return {"note_id": f"own:{fam.family_id}", "family_id": fam.family_id, "goal": fam.goal(),
            "actions": list(actions if actions is not None else fam.note())}


def test_arm_texts(ctx, units):
    u = next(x for x in units["cohort_a"] if x["state"] == "infeasible_unknown" and x["k"] == 3)
    fam = ctx.family(u)
    note = _note(fam)
    texts = {a: et.first_user_turn(fam, u["state"], a, note)[0] for a in et.ARMS_A}
    obs = fam.observation(u["state"])
    cls = gate.classify_note_compatibility(fam.recipes, fam.target, fam.observed_stock(u["state"]), fam.note())
    directive = gate.cue_only_text(cls, fam.scarce_core)
    proc = gate.format_procedure(fam.note())
    assert texts[et.GENERIC] == f"{obs}\n\n{et.GENERIC_CHECK}"
    assert texts[et.CUE] == f"{texts[et.GENERIC]}\n\n{directive}"
    assert texts[et.SCOMP] == f"{texts[et.CUE]}\n\n{proc}"  # P3: only the procedure block differs
    assert texts[et.UNFILTERED] == f"{texts[et.GENERIC]}\n\n{proc}"  # P2: only the directive differs
    assert texts[et.GOLD] == texts[et.SCOMP]  # own note identical to the gold note here
    # uncovered family: every memory arm equals generic_check; the gold reference still shows the gold note
    t0 = {a: et.first_user_turn(fam, u["state"], a, None) for a in et.ARMS_A}
    assert {t0[a][0] for a in (et.GENERIC, et.UNFILTERED, et.CUE, et.SCOMP)} == {texts[et.GENERIC]}
    assert t0[et.GOLD][0] == texts[et.SCOMP] and t0[et.SCOMP][1]["covered"] is False
    # abstention: an own note the classifier does not map to the single r_n probe -> no directive in any arm
    odd = [a for a in fam.note() if not a.startswith(f"get 1 {u['r_n']}")]
    odd.insert(0, f"get 1 {u['r_n']}")
    odd.insert(1, f"get 1 {fam.distractor_item()}")  # an unknown distractor draw adds a second probe
    t1 = {a: et.first_user_turn(fam, u["state"], a, _note(fam, odd)) for a in et.ARMS_A}
    assert t1[et.CUE][1]["abstained"] is True and t1[et.CUE][0] == texts[et.GENERIC]
    assert t1[et.SCOMP][0] == t1[et.UNFILTERED][0] and not t1[et.SCOMP][1]["directive_shown"]
    assert t1[et.GOLD][0] == texts[et.GOLD]


def test_seeds_and_temperature_per_attempt(ctx, units):
    u = units["training_a"][0]
    seen = []

    def chat(payload):
        seen.append(payload["options"])
        return {"done": True, "message": {"content": json.dumps({"thought": "t", "action": "inventory"})}}
    for attempt in (1, 2, 3):
        seen.clear()
        unit = et.layered(et.phase1_layer(attempt), u, attempt=attempt)
        et.run_episode(ctx, et.phase1_layer(attempt), unit, et.GENERIC, 3, True, chat, "m")
        if attempt == 1:
            assert all(o["temperature"] == 0 for o in seen)
            assert [o["seed"] for o in seen] == [et.step_seed(u["family_id"], wt.TRAINING, s) for s in (1, 2, 3)]
        else:
            assert all(o["temperature"] == et.RETRY_TEMPERATURE for o in seen)
            assert [o["seed"] for o in seen] == [et.retry_seed(u["family_id"], attempt, s) for s in (1, 2, 3)]
    assert len({et.retry_seed(u["family_id"], a, 1) for a in (2, 3)} | {et.step_seed(u["family_id"], "training", 1)}) == 3


# ------------------------------------------------------------------------------------------------ runner

def _freeze_fake(tmp: Path, model: str, parts: str, s: int, monkeypatch) -> Path:
    monkeypatch.setattr(et, "verify_design", lambda root=None: {"stub": True})
    rd = tmp / f"run-{model.replace(':', '-')}"
    assert et.main(["freeze", "--root", str(rd), "--model", model, "--parts", parts, "--s", str(s)]) == 0
    return rd


def test_runner_phases_bank_sharing_stop_resume(tmp_path, monkeypatch, small):
    rd = _freeze_fake(tmp_path, "fake:learner", "A,B,stability", 2, monkeypatch)
    for part in ("B", "stability"):  # refused before this model's part A is complete
        with pytest.raises(SystemExit):
            et.main(["run", "--root", str(rd), "--parts", part])
    with pytest.raises(SystemExit):  # not a frozen part
        et.main(["run", "--root", str(rd), "--parts", "C"])
    (rd / "STOP").write_text("stop", encoding="utf-8")
    assert et.main(["run", "--root", str(rd)]) == 0
    assert json.loads((rd / "status.json").read_text())["state"] == "paused"
    (rd / "STOP").unlink()
    assert et.main(["run", "--root", str(rd), "--stage", "phase1"]) == 0
    recs = common.read_jsonl(rd / "main.jsonl")
    assert recs and all(r["phase"] == 1 for r in recs)
    # part B (its phase 1 included) starts only after part A is complete (standard section 5)
    assert {r["cohort"] for r in recs} == {"training_a"} and not (rd / "bank-B.json").exists()
    bank_a = json.loads((rd / "bank-A.json").read_text())
    assert bank_a["bank_sha256"] == writer.bank_sha256(bank_a["entries"])
    # rounds: attempt k only after k-1 failed; temperature 0 then 0.7
    by = {}
    for r in recs:
        by.setdefault((r["cohort"], r["family_id"]), {})[r["attempt"]] = r
    for att in by.values():
        a = sorted(att)
        assert a == list(range(1, len(a) + 1)) and all(not att[x]["solved"] for x in a[:-1])
        assert len(a) == 3 or att[a[-1]]["solved"]
        assert all(att[x]["temperature"] == (0 if x == 1 else 0.7) for x in a)
    covered = {e["family_id"] for e in bank_a["entries"]}
    assert covered == {f for (c, f), att in by.items() if c == "training_a" and any(r["solved"] for r in att.values())}
    for e in bank_a["entries"]:  # the learner's off-path decoy draw is not in its note
        fam = et.Context(small).fam[e["family_id"]]
        assert e["actions"] == [" ".join(a.lower().split()) for a in fam.note()]
        assert e["provenance"]["episode"].startswith("phase1-a")
    assert et.main(["run", "--root", str(rd)]) == 0
    recs = common.read_jsonl(rd / "main.jsonl")
    res = json.loads((rd / "result.json").read_text())
    assert res["complete"] and res["episodes"] == len(recs) == len({r["key"] for r in recs})
    p2 = [r for r in recs if r["phase"] == 2]
    assert len(p2) == len(small["cohort_a"]) * 5 + len(small["cohort_b"]) * 4 + len(small["stability"]) * 4
    assert res["episodes_shared"] == sum(1 for r in p2 if r["shared_from"]) > 0
    keys = {r["key"]: r for r in recs}
    for r in p2:
        assert r["bank_sha256"] == json.loads((rd / f"bank-{r['bank']}.json").read_text())["bank_sha256"]
        assert r["covered"] == (r["family_id"] in {e["family_id"] for e in json.loads(
            (rd / f"bank-{r['bank']}.json").read_text())["entries"]})
        if r["shared_from"]:
            src = keys[r["shared_from"]]
            assert src["unit"] == r["unit"] and src["layer"] == r["layer"] and src["prompt_sha256"] == r["prompt_sha256"]
            assert src["solved"] == r["solved"] and src["turns"] == r["turns"] and src["arm"] != r["arm"]
        if not r["covered"] and r["arm"] != et.GOLD:
            assert r["procedure"] is None and not r["directive_shown"]
    # resume: nothing repeated; phase 2 wrote no memory (bank unchanged)
    assert et.main(["run", "--root", str(rd)]) == 0
    assert len(common.read_jsonl(rd / "main.jsonl")) == len(recs)
    assert json.loads((rd / "bank-A.json").read_text()) == bank_a
    # a tampered bank is detected on resume (the writer re-run must reproduce it)
    bank_a["entries"][0]["actions"] = bank_a["entries"][0]["actions"][1:]
    common.write_json_atomic(rd / "bank-A.json", bank_a)
    assert et.main(["run", "--root", str(rd)]) == 2
    assert any(e["kind"] == "bank_mismatch" for e in common.read_jsonl(rd / "errors.jsonl"))


def test_runner_staged_order(tmp_path, monkeypatch, small):
    """Stages run in the protocol's order: A phase 1, A phase 2, B phase 1, then B phase 2 and the stability layer."""
    rd = _freeze_fake(tmp_path, "fake:learner", "A,B,stability", 2, monkeypatch)

    def cohorts():
        return {(r["cohort"], r["phase"]) for r in common.read_jsonl(rd / "main.jsonl")}
    assert et.main(["run", "--root", str(rd), "--stage", "phase1"]) == 0
    assert cohorts() == {("training_a", 1)}
    assert et.main(["run", "--root", str(rd), "--stage", "phase2"]) == 0  # A phase 2; B waits for its phase 1
    assert cohorts() == {("training_a", 1), ("cohort_a", 2)} and not (rd / "bank-B.json").exists()
    with pytest.raises(SystemExit):  # named explicitly: refused
        et.main(["run", "--root", str(rd), "--parts", "B", "--stage", "phase2"])
    assert et.main(["run", "--root", str(rd), "--stage", "phase1"]) == 0
    assert cohorts() == {("training_a", 1), ("cohort_a", 2), ("training_b", 1)}
    assert et.main(["run", "--root", str(rd), "--stage", "phase2"]) == 0
    assert json.loads((rd / "result.json").read_text())["complete"]
    assert cohorts() == {("training_a", 1), ("cohort_a", 2), ("training_b", 1), ("cohort_b", 2), ("stability", 2)}


def test_runner_flaky_retry_and_errors_not_shared(tmp_path, monkeypatch, small):
    rd = _freeze_fake(tmp_path, "fake:flaky", "A", 2, monkeypatch)
    assert et.main(["run", "--root", str(rd)]) == 0
    recs = common.read_jsonl(rd / "main.jsonl")
    # the note policy replays shown procedures only; in phase 1 nothing is solved -> no bank entries
    assert all(r["error"] is None for r in recs)
    assert json.loads((rd / "bank-A.json").read_text())["entries"] == []
    assert sum(1 for r in recs if r["phase"] == 1) == len(small["training_a"]) * 3
    p2 = [r for r in recs if r["phase"] == 2]
    executed = [r for r in p2 if not r["shared_from"]]
    # uncovered: generic, unfiltered, cue and scomp share one episode per unit; the gold reference runs itself
    assert len(executed) == 2 * len(small["cohort_a"]) and all(r["attempts"] == 2 for r in executed)


def test_calibrate_with_coverage_pilot(tmp_path, small):
    rd = tmp_path / "cal"
    assert et.main(["calibrate", "--root", str(rd), "--model", "fake:learner"]) == 0
    cal = json.loads((rd / "calibration.json").read_text())
    assert cal["outcome"] in ("admitted", "not_admitted")
    recs = common.read_jsonl(rd / "main.jsonl")
    assert len(recs) == len(small["calibration"]) * len(cal["evaluated_order"]) and {r["arm"] for r in recs} == {et.GENERIC}
    if cal["admitted"]:
        pilot = cal["coverage_pilot"]
        assert pilot["families"] == len(small["calibration_training"]) and pilot["s"] == cal["s"]
        prec = common.read_jsonl(rd / "coverage-pilot" / "main.jsonl")
        assert pilot["episodes"] == len(prec) and all(r["phase"] == 1 for r in prec)
        assert all(r["procedure"] is None for r in prec)  # no arm that shows a procedure
    n = len(recs)
    assert et.main(["calibrate", "--root", str(rd), "--model", "fake:learner"]) == 0  # rerun: nothing repeated
    assert len(common.read_jsonl(rd / "main.jsonl")) == n
    assert json.loads((rd / "calibration.json").read_text()).get("coverage_pilot") == cal.get("coverage_pilot")


def test_calibration_search_rule():
    def r(gc):
        return {et.GENERIC: gc}
    assert et.next_s({}, []) == 2
    assert et.next_s({2: r(0.9)}, [2]) == 1
    assert et.next_s({2: r(0.9), 1: r(0.2)}, [2, 1]) is None  # overshoot
    assert et.choose_s({2: r(0.9), 1: r(0.2)}) == {"s": None, "admitted": False}
    assert et.next_s({2: r(0.1)}, [2]) == 3
    ev = {2: r(0.1), 3: r(0.2), 4: r(0.3), 5: r(0.34)}
    assert et.next_s(ev, [2, 3, 4, 5]) is None and not et.choose_s(ev)["admitted"]
    assert et.choose_s({2: r(0.1), 3: r(0.5)}) == {"s": 3, "admitted": True}
    assert et.choose_s({1: r(0.5), 3: r(0.5)}) == {"s": 1, "admitted": True}  # tie: smaller


def test_lab_form_phase1_bank_and_phase2(tmp_path, small):
    out = tmp_path / "out" / "raw.jsonl"
    out.parent.mkdir()
    batch = tmp_path / "b1.jsonl"
    jobs = [{"unit": u["unit"], "task": "phase1-a1", "arm": et.GENERIC, "seed": 1} for u in small["training_a"]]
    batch.write_text("\n".join(json.dumps(j) for j in jobs) + "\n", encoding="utf-8")
    assert et.main(["episodes", "--batch", str(batch), "--out", str(out), "--model", "fake:oracle", "--s", "3"]) == 0
    assert all(r["solved"] for r in common.read_jsonl(out))  # the oracle solves every training state at s = 3
    bank = tmp_path / "bank-A.json"
    assert et.main(["bank", "--records", str(out), "--part", "A", "--model", "fake:oracle", "--out", str(bank)]) == 0
    b2 = tmp_path / "b2.jsonl"
    jobs = [{"unit": u["unit"], "task": "main", "arm": a, "seed": 0} for u in small["cohort_a"][:3] for a in et.ARMS_A]
    b2.write_text("\n".join(json.dumps(j) for j in jobs) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):  # phase-2 units need the bank
        et.main(["episodes", "--batch", str(b2), "--out", str(out), "--model", "fake:oracle", "--s", "3"])
    for _ in range(2):
        assert et.main(["episodes", "--batch", str(b2), "--out", str(out), "--model", "fake:oracle", "--s", "3",
                        "--bank", str(bank)]) == 0
    recs = common.read_jsonl(out)
    assert len(recs) == len(small["training_a"]) + 15 and len({r["key"] for r in recs}) == len(recs)
    assert all(r["covered"] for r in recs if r["phase"] == 2)
    # each model uses only its own bank
    with pytest.raises(SystemExit):
        et.main(["episodes", "--batch", str(b2), "--out", str(tmp_path / "other.jsonl"), "--model", "fake:learner",
                 "--s", "3", "--bank", str(bank)])


# ------------------------------------------------------------------------------------------------ analysis

def _synthetic_run(tmp: Path, units: dict, model: str, role: str, eff: dict, coverage: float = 1.0,
                   abstain: float = 0.0, base: float = 0.45, cohorts=("cohort_a", "cohort_b", "stability"),
                   design_sha256: str | None = "d" * 64, drop=None) -> Path:
    """Phase-1 records whose first success replays the gold note (writer note = gold note), a bank written from
    them, and phase-2 records with solved = latent < base + eff[arm] (covered families only; uncovered families:
    every arm but the reference equals generic_check)."""
    recs, banks = [], {}
    t0 = "2026-12-07T10:00:00+00:00"
    t1 = "2026-12-07T11:00:00+00:00"
    ctx = et.Context(units)
    for part, tkey in (("A", "training_a"), ("B", "training_b")):
        if part == "B" and "cohort_b" not in cohorts:
            continue
        notes = []
        for u in units[tkey]:
            fam = ctx.family(u)
            win = random.Random(f"{model}:cov:{u['family_id']}").random() < coverage
            for a in (1,) if win else (1, 2, 3):
                r = {"key": f"phase1-a{a}|{u['unit']}|generic_check", "unit": u["unit"], "arm": et.GENERIC,
                     "layer": f"phase1-a{a}", "phase": 1, "attempt": a, "cohort": tkey, "family_id": u["family_id"],
                     "error": None, "solved": win, "started_utc": t0, "ended_utc": t0,
                     "turns": [{"action": x, "valid": True} for x in fam.note()] if win else [],
                     "metrics": {"turns": 1, "format_turns": 0, "syntax_turns": 0}}
                recs.append(r)
            if win:
                notes.append(writer.write_note(r["turns"], True, fam.target, {
                    "model": model, "cohort": tkey, "family_id": u["family_id"], "attempt": 1, "episode": r["key"]}))
        entries = writer.bank_entries(notes)
        banks[part] = {"bank_id": part, "entries": entries, "bank_sha256": writer.bank_sha256(entries), "hashed_utc": t0}
    own = {p: {e["family_id"] for e in b["entries"]} for p, b in banks.items()}
    for cohort in cohorts:
        layer = "stability" if cohort == "stability" else "main"
        arms = et.ARMS_A if cohort == "cohort_a" else et.ARMS_4
        bank = "B" if cohort == "cohort_b" else "A"
        for u in units[cohort]:
            cov = u["family_id"] in own[bank]
            ab = cov and random.Random(f"{model}:abs:{u['unit']}").random() < abstain
            lat = random.Random(f"{model}:{layer}:{u['unit']}").random()
            for a in arms:
                e = eff.get(a, 0.0) if (cov or a == et.GOLD) else 0.0
                recs.append({
                    "key": f"{layer}|{u['unit']}|{a}", "unit": u["unit"], "arm": a, "layer": layer, "phase": 2,
                    "cohort": cohort, "family_id": u["family_id"], "note_feasible": u["note_feasible"], "k": u["k"],
                    "d": u["d"], "error": None, "solved": lat < base + e, "covered": cov,
                    "note_id": f"own:{u['family_id']}" if cov else None, "abstained": ab if cov else None,
                    "bank_sha256": banks[bank]["bank_sha256"], "started_utc": t1, "ended_utc": t1,
                    "shared_from": None,
                    "metrics": {"turns": 10, "format_turns": 0, "syntax_turns": 0, "dead_end": False,
                                "rn_probe_before_commit": False, "prompt_tokens": 1000},
                    "turns": [{"step": 1, "prompt_tokens": 100}]})
    if drop is not None:
        recs = [r for r in recs if not drop(r)]
    d = tmp / model.replace(":", "-")
    d.mkdir(parents=True)
    freeze = {"model": model, "config": {"models": [{"tag": model, "role": role}]}, "parts": list(et.PARTS),
              "model_digest": "sha-" + model, "role": role}
    if design_sha256:
        freeze["design_sha256"] = design_sha256
    (d / "freeze.json").write_text(json.dumps(freeze), encoding="utf-8")
    (d / "main.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    for p, b in banks.items():
        (d / f"bank-{p}.json").write_text(json.dumps(b), encoding="utf-8")
    return d


def test_analysis_supported_rejected_and_itt(tmp_path, units):
    eff = {et.SCOMP: 0.35, et.GOLD: 0.35}
    runs = [_synthetic_run(tmp_path / "s", units, m, "primary", eff, coverage=0.8) for m in ("ma", "mb")]
    res = ana.analyse_runs(runs, **FAST)
    assert res["holm_family_size"] == 6
    for pid in ("P1", "P2", "P3"):
        v = res["verdicts"][pid]
        assert v["outcomes_a"] == {"ma": "support", "mb": "support"} and v["final"] == "supported"
    pm = res["models"]["ma"]
    assert pm["validity_a"]["ok"] and pm["reading"].startswith("self-acquired memory with SCOMP beats")
    cov = pm["coverage_a"]["coverage"]
    assert 0.6 < cov < 0.95 and pm["primaries"]["P1"]["coverage"] == cov
    # ITT dilution: the per-protocol estimate (covered families) exceeds the ITT estimate
    assert pm["secondary"]["P1:per_protocol"]["estimate"] > pm["primaries"]["P1"]["estimate"]
    assert pm["primaries"]["P1"]["units"] == 288 and pm["primaries"]["P1"]["cluster_size"] == 3
    # no effect: every unit tied -> reject
    runs = [_synthetic_run(tmp_path / "n", units, m, "primary", {}) for m in ("ma", "mb")]
    res = ana.analyse_runs(runs, **FAST)
    assert res["verdicts"]["P1"]["outcomes_a"] == {"ma": "reject", "mb": "reject"}
    assert res["verdicts"]["P1"]["final"] == "rejected"
    assert ana.report(res).startswith("# SCOMP-EXPERIENCE-TRANSFER")


def test_analysis_abstention_gates_p2_p3_only(tmp_path, units):
    eff = {et.SCOMP: 0.35}
    runs = [_synthetic_run(tmp_path, units, m, "primary", eff, abstain=0.3) for m in ("ma", "mb")]
    res = ana.analyse_runs(runs, **FAST)
    pm = res["models"]["ma"]
    assert pm["abstention_a"]["above_max"] and pm["abstention_a"]["rate"] > 0.1
    assert pm["outcomes"]["P1"] == "support"
    assert pm["outcomes"]["P2"] == pm["outcomes"]["P3"] == "measurement_problem"


def test_analysis_bank_checks_and_completeness(tmp_path, units):
    eff = {et.SCOMP: 0.35}
    # a bank that the writer re-run does not reproduce -> measurement_problem for every primary
    d = _synthetic_run(tmp_path / "t", units, "ma", "primary", eff)
    b = json.loads((d / "bank-A.json").read_text())
    b["entries"] = b["entries"][1:]
    b["bank_sha256"] = writer.bank_sha256(b["entries"])
    (d / "bank-A.json").write_text(json.dumps(b))
    res = ana.analyse_runs([d], **FAST)
    assert not res["models"]["ma"]["validity_a"]["ok"]
    assert set(res["models"]["ma"]["outcomes"].values()) == {"measurement_problem"}
    # phase 2 before the bank hash -> measurement_problem
    d = _synthetic_run(tmp_path / "h", units, "ma", "primary", eff)
    b = json.loads((d / "bank-A.json").read_text())
    b["hashed_utc"] = "2026-12-07T12:00:00+00:00"
    (d / "bank-A.json").write_text(json.dumps(b))
    res = ana.analyse_runs([d], **FAST)
    assert any("before bank-A was hashed" in f for f in res["models"]["ma"]["validity_a"]["failures"])
    # stability records are checked against bank A too
    d = _synthetic_run(tmp_path / "st", units, "ma", "primary", eff)
    recs = common.read_jsonl(d / "main.jsonl")
    for r in recs:
        if r["cohort"] == "stability":
            r["bank_sha256"] = "0" * 64
    (d / "main.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    res = ana.analyse_runs([d], **FAST)
    assert any(f.startswith("stability") for f in res["models"]["ma"]["validity_a"]["failures"])
    # incomplete cohort A -> dropped, no Holm slot
    d = _synthetic_run(tmp_path / "i", units, "ma", "primary", eff,
                       drop=lambda r: r["layer"] == "main" and r["cohort"] == "cohort_a" and r["arm"] == et.GOLD
                       and r["unit"].endswith("feasible") and r["family_id"] == "ta001")
    res = ana.analyse_runs([d], **FAST)
    assert res["dropped_models"] and res["holm_family_size"] == 0
    # a family that attempted again after a success -> phase 1 invalid
    d = _synthetic_run(tmp_path / "p", units, "ma", "primary", eff)
    recs = common.read_jsonl(d / "main.jsonl")
    first = next(r for r in recs if r["phase"] == 1 and r["solved"])
    recs.append(dict(first, key=first["key"].replace("phase1-a1", "phase1-a2"), attempt=2, layer="phase1-a2"))
    (d / "main.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    res = ana.analyse_runs([d], **FAST)
    assert any("phase 1 of" in f for f in res["models"]["ma"]["validity_a"]["failures"])


def test_analysis_reading_table():
    assert ana.reading({"P1": "support", "P2": "support", "P3": "support"}).startswith("self-acquired")
    assert ana.reading({"P1": "support", "P2": "reject", "P3": "support"}).startswith("the memory content helps")
    assert ana.reading({"P1": "support", "P2": "support", "P3": "inconclusive"}).startswith("the gain comes from")
    assert ana.reading({"P1": "ceiling", "P2": "support", "P3": "support"}).startswith("no evidence")


def test_type1_error_and_power_match_planning():
    """Protocol 8 / PLANNING.md "EXPERIENCE-TRANSFER": 96 family clusters of 3 units, 25% discordant, Holm step 1 of 9.
    Under no effect P(support) is small; at +15 pp it is high (planning: 0.966 at rho = 0)."""
    def sim(wins_p, losses_p, seed):
        rng = random.Random(seed)
        t, c, fam = {}, {}, {}
        for f in range(96):
            for s in range(3):
                u = f"f{f}:{s}"
                fam[u] = f"f{f}"
                x = rng.random()
                t[u], c[u] = (1, 0) if x < wins_p else (0, 1) if x < wins_p + losses_p else (1, 1) if x < 0.6 else (0, 0)
        res = clustered.paired_contrast(t, c, fam, f"sim{seed}", bootstrap_draws=400, randomisation_draws=4000)
        return clustered.decide(res, min(1.0, res["p"] * 9))
    n = 60
    null = [sim(0.125, 0.125, 3000 + i) for i in range(n)]
    alt = [sim(0.20, 0.05, 4000 + i) for i in range(n)]
    assert sum(o == "support" for o in null) / n <= 0.05
    assert sum(o == "support" for o in alt) / n >= 0.85
