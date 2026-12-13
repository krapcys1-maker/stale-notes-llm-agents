"""SCOMP-SYNTAX-CONTROL: units files, prompts, vocabulary, the offline runner (stop/resume/retry) and the analysis."""
import json
import sys
from pathlib import Path

import pytest

from scomp.envs import vocab_2hop
from scomp.runners import common
from scomp.runners import syntax_control as sc

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import syntax_control as an  # noqa: E402


@pytest.fixture(scope="module")
def built_units():
    return sc.build_units(ROOT)


def test_units_files_match_generator(built_units):
    for key, path in sc.UNITS_PATHS.items():
        assert (ROOT / path).read_bytes() == sc.units_bytes(built_units[key]), path


def test_units_hashes_match_config():
    import yaml
    cfg = yaml.safe_load((ROOT / sc.CONFIG_PATH).read_text(encoding="utf-8"))
    for key, path in sc.UNITS_PATHS.items():
        want = sc.cfg_units_sha(cfg, key)
        if want is not None:  # draft configs leave hashes empty until the freeze
            assert want == common.sha256_file(ROOT / path)


def test_verify_design():
    d = sc.verify_design(ROOT)
    assert d["units"] == {"main": 108, "part_c": 72, "stability": 18}


def test_syntax_prompt():
    p = sc.SYNTAX_RULE_PROMPT
    assert p.count(sc.SYNTAX_BLOCK) == 1
    assert p.index(sc.SYNTAX_BLOCK) == p.index(sc.EXAMPLE_SENTENCE) + len(sc.EXAMPLE_SENTENCE)
    assert p.replace(sc.SYNTAX_BLOCK + "\n", "") == sc.FROZEN_SYSTEM_PROMPT
    proto = (ROOT / "docs/protocols/SCOMP-SYNTAX-CONTROL.md").read_text(encoding="utf-8")
    block_in_protocol = " ".join(l.lstrip("> ").strip() for l in proto.splitlines() if l.startswith("> "))
    assert block_in_protocol == sc.SYNTAX_BLOCK


def test_vocab_parts_are_independent_of_later_parts(monkeypatch):
    forbidden = frozenset({"river resonator"})
    base = vocab_2hop.generate_specs(forbidden)
    monkeypatch.setattr(vocab_2hop, "PARTS", (("syntax_c", "sc", 36), ("note_calibration", "nk", 10)))
    smaller = vocab_2hop.generate_specs(forbidden)
    assert smaller["syntax_c"] == base["syntax_c"]
    assert all(s[2] != "river resonator" for s in base["syntax_c"])


def test_vocab_pools_disjoint():
    vocab_2hop.check_pools()


def _fake_run(tmp_path: Path, model: str, parts: str):
    root = tmp_path / "run"
    assert sc.main(["freeze", "--root", str(root), "--model", model, "--parts", parts]) == 0
    return root


def test_runner_stop_resume_and_retry(tmp_path):
    root = _fake_run(tmp_path, "fake:flaky", "A")
    (root / "STOP").write_text("", encoding="utf-8")
    assert sc.main(["run", "--root", str(root)]) == 0
    assert json.loads((root / "status.json").read_text(encoding="utf-8"))["state"] == "paused"
    assert not (root / "main.jsonl").exists()
    (root / "STOP").unlink()
    assert sc.main(["run", "--root", str(root)]) == 0
    recs = common.read_jsonl(root / "main.jsonl")
    assert len(recs) == 576 and len({r["key"] for r in recs}) == 576
    assert all(r["attempts"] == 2 and r["error"] is None for r in recs)  # first call of each episode failed once
    errors = common.read_jsonl(root / "errors.jsonl")
    assert len([e for e in errors if e["kind"] == "infra_error"]) == 576
    status = json.loads((root / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "done" and status["done"] == status["total"] == 576
    assert not (root / "active.lock").exists()
    # A finished run is idempotent: nothing is repeated.
    assert sc.main(["run", "--root", str(root)]) == 0
    assert len(common.read_jsonl(root / "main.jsonl")) == 576


def test_episodes_form_is_idempotent(tmp_path):
    batch = tmp_path / "batch.jsonl"
    lines = [{"unit": "A:iv01_steam_governor:s0", "task": "main", "arm": "integrated_3way_gate@syntax_rule", "seed": 0},
             {"unit": "B:wd01_electrophoresis:s1", "task": "main", "arm": "filter_drop@frozen", "seed": 0}]
    batch.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    out = tmp_path / "out.jsonl"
    for _ in range(2):
        assert sc.main(["episodes", "--batch", str(batch), "--out", str(out), "--model", "fake:note"]) == 0
    recs = common.read_jsonl(out)
    assert [r["unit"] for r in recs] == [x["unit"] for x in lines]
    assert recs[0]["solved"] is True and recs[1]["solved"] is False


# ------------------------------------------------------------------------------------------ analysis on synthetic data

def _synthetic_run(tmp_path: Path, name: str, role: str, outcome, syntax=lambda arm, prompt, unit: 0) -> Path:
    """`outcome(arm, prompt, unit_index) -> 0/1` for Parts A and C of the 36-family design."""
    d = tmp_path / name
    d.mkdir()
    tag = f"fake:{name}"
    (d / "freeze.json").write_text(json.dumps({"model": tag, "parts": ["A", "C"],
                                               "config": {"models": [{"tag": tag, "role": role}]}}), encoding="utf-8")
    recs = []
    for part, prefix in (("A", "f"), ("C", "c")):
        for i in range(72):
            fam = f"{prefix}{i // 2:02d}"
            unit = f"{part}:{fam}:s{i % 2}"
            for arm in sc.ARMS_AC:
                for prompt in sc.PROMPTS:
                    recs.append({"layer": "main", "part": part, "unit": unit, "family_id": fam, "base_arm": arm,
                                 "prompt": prompt, "solved": bool(outcome(arm, prompt, i)), "error": None,
                                 "metrics": {"turns": 8, "syntax_turns": syntax(arm, prompt, i), "format_turns": 0}})
    (d / "main.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    return d


KW = {"bootstrap_draws": 2000, "randomisation_draws": 2000}


def _syn(arm, prompt, i):
    return 3 if prompt == "frozen" and arm in (an.NONE, an.CUE) else 0


def test_analysis_supported_when_syntax_explains_the_effect(tmp_path):
    # Frozen: gate solves all, cue solves 1/4. Syntax rule: both solve all (E_s = 0).
    def out(arm, prompt, i):
        if arm == an.GATE or prompt == "syntax_rule":
            return 1
        return int(i % 4 == 0)
    d = _synthetic_run(tmp_path, "p", "primary", out, _syn)
    res = an.analyse_runs([d], **KW)
    assert res["H11"]["part_A"]["decision"] == "supported"
    assert res["H11"]["final"] == {"verdict": "supported", "replicated": True, "note": None}


def test_analysis_rejected_when_effect_survives(tmp_path):
    def out(arm, prompt, i):
        return 1 if arm == an.GATE else int(i % 4 == 0)
    d = _synthetic_run(tmp_path, "p", "primary", out, _syn)
    res = an.analyse_runs([d], **KW)
    assert res["H11"]["part_A"]["decision"] == "rejected"
    assert res["H11"]["final"]["verdict"] == "rejected"


def test_analysis_manipulation_failure(tmp_path):
    d = _synthetic_run(tmp_path, "p", "primary", lambda a, p, i: int(a == an.GATE), lambda a, p, i: 1)
    res = an.analyse_runs([d], **KW)
    assert res["H11"]["part_A"]["decision"] == "measurement_problem"


def test_analysis_replication_failure(tmp_path):
    def out(arm, prompt, i):
        return 1 if arm == an.GATE or prompt == "syntax_rule" else int(i % 4 == 0)
    d = _synthetic_run(tmp_path, "p", "primary", out, _syn)
    # Part C: the frozen effect does not appear (E_f = 0) -> the Part A verdict does not replicate.
    lines = [json.loads(x) for x in (d / "main.jsonl").read_text(encoding="utf-8").splitlines()]
    for r in lines:
        if r["part"] == "C":
            r["solved"] = True
    (d / "main.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    res = an.analyse_runs([d], **KW)
    assert res["H11"]["part_A"]["decision"] == "supported"
    assert res["H11"]["final"]["verdict"] == "inconclusive" and res["H11"]["final"]["replicated"] is False


def test_adoption_rule(tmp_path):
    ok = _synthetic_run(tmp_path, "gemma4x", "secondary", lambda a, p, i: 1)
    bad = _synthetic_run(tmp_path, "qwen3.5x", "secondary", lambda a, p, i: 1,
                         lambda a, p, i: 1 if p == "syntax_rule" and a == an.NONE else 0)
    for d in (ok, bad):  # model tags must start with the later experiments' model names
        f = json.loads((d / "freeze.json").read_text(encoding="utf-8"))
        tag = d.name
        f["model"] = tag
        f["config"]["models"][0]["tag"] = tag
        (d / "freeze.json").write_text(json.dumps(f), encoding="utf-8")
    res = an.analyse_runs([ok, bad], **KW)
    u = res["syntax_block_use"]
    assert u["models"]["gemma4x"]["passed"] is True and u["models"]["qwen3.5x"]["passed"] is False
    assert u["adopt_syntax_block"] is False


def test_runner_runs_selected_parts_first(tmp_path):
    root = _fake_run(tmp_path, "fake:note", "A,B")
    assert sc.main(["run", "--root", str(root), "--parts", "B"]) == 0
    recs = common.read_jsonl(root / "main.jsonl")
    assert len(recs) == 216 and {r["part"] for r in recs} == {"B"}
    assert json.loads((root / "status.json").read_text(encoding="utf-8"))["state"] == "paused"
    assert sc.main(["run", "--root", str(root)]) == 0
    assert len(common.read_jsonl(root / "main.jsonl")) == 792
    assert json.loads((root / "status.json").read_text(encoding="utf-8"))["state"] == "done"


def test_runner_stops_without_recording_when_server_is_down(tmp_path, monkeypatch):
    root = _fake_run(tmp_path, "fake:note", "B")

    def down(_payload):
        raise OSError("connection refused")

    monkeypatch.setattr(sc, "is_fake", lambda tag: False)
    monkeypatch.setattr(common, "ollama_metadata", lambda tag: {"digest": None})
    monkeypatch.setattr(sc, "make_chat", lambda tag: down)
    monkeypatch.setattr(sc, "server_alive", lambda: False)
    assert sc.main(["run", "--root", str(root)]) == 2
    assert common.read_jsonl(root / "main.jsonl") == []
    assert json.loads((root / "status.json").read_text(encoding="utf-8"))["state"] == "failed"
    kinds = [e["kind"] for e in common.read_jsonl(root / "errors.jsonl")]
    assert kinds.count("infra_error") == 2 and "server_down" in kinds
