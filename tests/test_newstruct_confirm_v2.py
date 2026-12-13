"""SCOMP-NEWSTRUCT-CONFIRM-V2: the cached Haiku request (byte-identical prompt text, 8192-token limit, ledger reserve),
the freeze (v1's family subset and design hash, cap, calibration), freeze/run/STOP/resume, the lab form, and the
complete ANALYSIS-STANDARD section 8 validity (the episode format-failure gap that the v1 analysis dropped).
Offline; writes only to tmp_path."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scomp.runners import common, haiku_cached
from scomp.runners import newstruct_budget as nb
from scomp.runners import newstruct_confirm as nc
from scomp.runners import newstruct_confirm_v2 as nc2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
FAST = {"bootstrap_draws": 200, "randomisation_draws": 1000}
HAIKU = nb.lab.HAIKU_MODEL
lab = nb.lab


class _CachingMessages:
    """Fake Anthropic messages API: answers with the HARD fake oracle and reports cache usage (100 fresh, 200 written,
    700 read input tokens and 200 output tokens per call = 157,000 nano-USD by the frozen price rule)."""

    def __init__(self, ctx, stop_reason: str = "end_turn") -> None:
        self.oracle = nb.nh.FakeChat("oracle", ctx)
        self.requests: list[dict] = []
        self.lock = __import__("threading").Lock()
        self.stop_reason = stop_reason

    @staticmethod
    def text(content) -> str:
        return content if isinstance(content, str) else "".join(b["text"] for b in content)

    def create(self, **req):
        with self.lock:
            self.requests.append(req)
        payload = {"messages": [{"role": "system", "content": self.text(req["system"])}]
                   + [{"role": m["role"], "content": self.text(m["content"])} for m in req["messages"]]}
        text = self.oracle(payload)["message"]["content"]
        usage = SimpleNamespace(input_tokens=100, output_tokens=200, cache_creation_input_tokens=200,
                                cache_read_input_tokens=700)
        return SimpleNamespace(model=lab.HAIKU_MODEL, stop_reason=self.stop_reason, id="msg", usage=usage,
                               content=[SimpleNamespace(type="text", text=text)])


def _client(msgs):
    return SimpleNamespace(messages=msgs, models=SimpleNamespace(retrieve=lambda m: True))


PRICE = 100 * (100 + 2 * 200) + 10 * 700 + 500 * 200  # nano-USD per fake call


@pytest.fixture(scope="module")
def units():
    return nc.load_units(ROOT)


@pytest.fixture()
def one_family(monkeypatch):
    """Every freeze selects only the first family of the seeded subset (3 units, 30 episodes)."""
    orig = nc.select_families
    monkeypatch.setattr(nc, "select_families", lambda us, per_cell: orig(us, per_cell)[:1])
    monkeypatch.setattr(nc2, "verify_design", lambda root=None: {"stub": True})
    monkeypatch.setattr(nc2, "v1_families", lambda root=None: orig(nc.load_units(ROOT), nc2.PER_CELL)[:1])
    monkeypatch.setattr(nc2, "CALIBRATION_EXTRA", ())


def _freeze_haiku(rd: Path, monkeypatch, extra: list[str] = ()) -> int:
    monkeypatch.setattr(lab.HaikuChat, "spacing_s", 0.0)
    monkeypatch.setattr(nc2.lab, "check_real_model_ready", lambda *a, **k: {"model": HAIKU, "digest": None})
    return nc2.main(["freeze", "--root", str(rd), "--model", HAIKU, *extra])


# ------------------------------------------------------------------------------------------------ the request

def _payload(system: str = "SYSTEM TEXT", turns=("first user turn", "an answer", "second user turn")) -> dict:
    roles = ("user", "assistant")
    return {"model": HAIKU, "stream": False, "format": {"type": "object", "properties": {}},
            "messages": [{"role": "system", "content": system}]
            + [{"role": roles[i % 2], "content": t} for i, t in enumerate(turns)]}


def _strip(node):
    """Remove every `cache_control` key and fold one-block text lists back to strings."""
    if isinstance(node, dict):
        return {k: _strip(v) for k, v in node.items() if k != "cache_control"}
    if isinstance(node, list):
        if len(node) == 1 and isinstance(node[0], dict) and set(node[0]) <= {"type", "text", "cache_control"} \
                and node[0].get("type") == "text":
            return node[0]["text"]
        return [_strip(x) for x in node]
    return node


def test_cached_request_differs_from_v1_only_by_cache_control_and_the_output_limit():
    payload = _payload()
    v1 = lab.HaikuChat.request(payload)
    v2 = haiku_cached.HaikuChatV2.request(payload)
    assert v1["max_tokens"] == 2048 and v2["max_tokens"] == 8192
    assert _strip(v2) == dict(v1, max_tokens=8192)
    assert haiku_cached.uncached(v2) == v1
    assert common.canonical_json(haiku_cached.uncached(v2)) == common.canonical_json(v1)  # byte-identical
    # exactly two breakpoints: the system block and the last block of the last message
    assert v2["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert v2["messages"][-1]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert all(isinstance(m["content"], str) for m in v2["messages"][:-1])
    assert json.dumps(v2).count("cache_control") == 2
    # every other request setting is v1's: model, adaptive thinking, effort, schema output; no sampling parameters
    for key in ("model", "thinking", "output_config"):
        assert v2[key] == v1[key]
    assert "temperature" not in v2 and "top_p" not in v2 and "top_k" not in v2 and "seed" not in v2
    assert v2["thinking"] == {"type": "adaptive"} and v2["output_config"]["effort"] == "medium"
    before = copy.deepcopy(v1)
    haiku_cached.cached(v1)
    assert v1 == before  # the input is not modified


def test_every_request_of_a_run_is_byte_identical_to_the_v1_request(tmp_path, monkeypatch, one_family):
    """Whole fake-Haiku run of one family (30 episodes, all arms and levels): each request the SDK client receives is
    v1's request for the same payload apart from `cache_control` and the output limit."""
    rd = tmp_path / "run"
    assert _freeze_haiku(rd, monkeypatch) == 0
    fz = json.loads((rd / "freeze.json").read_text())
    pool = nc.run_units(nc.load_units(ROOT), fz["families"])
    msgs = _CachingMessages(nb.Context({"run": pool}))
    seen: list[dict] = []
    orig = haiku_cached.HaikuChatV2.request

    def spy(payload):
        seen.append(copy.deepcopy(payload))  # the episode loop appends to this list afterwards
        return orig(payload)

    monkeypatch.setattr(haiku_cached.HaikuChatV2, "request", staticmethod(spy))
    assert nc2.cmd_run(SimpleNamespace(root=str(rd), parts="", client=_client(msgs))) == 0
    assert len(seen) == len(msgs.requests) > 300
    import collections
    v1s = [lab.HaikuChat.request(p) for p in seen]
    assert collections.Counter(common.canonical_json(haiku_cached.uncached(r)) for r in msgs.requests) ==         collections.Counter(common.canonical_json(r) for r in v1s)  # byte-identical once the changes are undone
    assert collections.Counter(common.canonical_json(r) for r in msgs.requests) ==         collections.Counter(common.canonical_json(haiku_cached.cached(r)) for r in v1s)
    for sent in msgs.requests:
        assert json.dumps(sent).count("cache_control") == 2 and sent["max_tokens"] == 8192
        assert sent["system"][0]["text"] == _strip(sent)["system"]
    # cache usage reaches the turn records and the ledger prices it with the frozen rule
    recs = common.read_jsonl(rd / "main.jsonl")
    assert len(recs) == 30 and all(t["cached_prompt_tokens"] == 700 for r in recs for t in r["turns"])
    assert all(t["prompt_tokens"] == 1000 and t["cost_nano"] == PRICE for r in recs for t in r["turns"])
    led = lab.SpendLedger(rd / "spend.jsonl", 45.0)
    assert led.booked == len(msgs.requests) * PRICE
    reserves = [r for r in common.read_jsonl(rd / "spend.jsonl") if r["event"] == "reserve"]
    assert all(r["nano"] >= 2_500 * 8192 for r in reserves)  # reserved for the new output limit
    settles = [r for r in common.read_jsonl(rd / "spend.jsonl") if r["event"] == "settle"]
    assert len(settles) == len(reserves) and all(r["error"] is None and r["nano"] == PRICE for r in settles)
    assert recs[0]["decoding"]["max_tokens"] == 8192 and recs[0]["decoding"]["prompt_caching"] is True
    assert recs[0]["decoding"]["temperature"] is None and recs[0]["experiment_id"] == nc2.EXPERIMENT_ID


def test_body_bound_is_checked_on_the_v1_request_and_the_cap_stops_before_a_call():
    big = _payload(turns=("x" * (lab.HAIKU_MAX_BODY + 10),))
    chat = haiku_cached.HaikuChatV2(lab.SpendLedger(None, 45.0), _client(_CachingMessages(None)))
    with pytest.raises(lab.BodyTooLarge):
        chat(big)
    msgs = _CachingMessages(None)
    chat = haiku_cached.HaikuChatV2(lab.SpendLedger(None, 0.02), _client(msgs))  # one reserve is about 0.027 USD here
    with pytest.raises(lab.CapReached):
        chat(_payload())
    assert msgs.requests == []


def test_a_cut_turn_is_reported_as_length_and_booked(tmp_path):
    msgs = _CachingMessages(None)
    msgs.oracle = lambda payload: {"message": {"content": '{"thought": "cut'}}
    led = lab.SpendLedger(tmp_path / "spend.jsonl", 45.0)
    chat = haiku_cached.HaikuChatV2(led, _client(msgs))
    msgs.stop_reason = "max_tokens"
    out = chat(_payload())
    assert out["done_reason"] == "length" and out["cost_nano"] == PRICE and out["prompt_eval_cached_count"] == 700
    assert led.booked == PRICE


# ------------------------------------------------------------------------------------------------ design and freeze

def test_design_and_family_subset_are_v1s():
    d = nc2.verify_design(ROOT)
    v1 = json.loads((ROOT / nc2.V1_RUN / "freeze.json").read_text(encoding="utf-8"))
    assert common.sha256_bytes(common.canonical_json(d)) == v1["design_sha256"]
    assert nc.select_families(nc.load_units(ROOT), nc2.PER_CELL) == v1["families"] == nc2.v1_families(ROOT)
    assert len(v1["families"]) == 78
    assert nc2.SEED_PREFIX == nc.SEED_PREFIX and nc2.ARMS == nc.ARMS and nc2.LEVELS == nc.LEVELS


def test_config_changes_only_the_three_things_and_matches_v1_otherwise():
    c2, c1 = nc2.load_config(ROOT), nc.load_config(ROOT)
    assert c2["id"] == nc2.EXPERIMENT_ID and c2["status"] in ("draft", "frozen") and c2["hypotheses"] == ["H22"]
    for key in ("environment", "arms", "batch_size", "timeout_s", "retries"):
        assert c2[key] == c1[key], key
    assert {k: c2["units"][k] for k in ("file", "sha256", "count")} == {k: c1["units"][k] for k in ("file", "sha256", "count")}
    assert c2["prompt"]["syntax_block"] is True and c2["prompt"]["syntax_decision"] == c1["prompt"]["syntax_decision"]
    assert c2["budget"]["max_steps"] == c1["budget"]["max_steps"] is None
    assert c2["analysis"]["primary"] == c1["analysis"]["primary"]
    d2, d1 = dict(c2["analysis"]["decision"]), dict(c1["analysis"]["decision"])
    assert "5 percentage points" in d2.pop("measurement_problem") and d1.pop("measurement_problem")
    assert d2 == d1 and c2["analysis"]["alpha"] == 0.05  # only the measurement_problem wording gains the gap rule
    m2, m1 = c2["models"][0], c1["models"][0]
    assert m2["tag"] == m1["tag"] == HAIKU
    p2, p1 = dict(m2["params"]), dict(m1["params"])
    for key in ("thinking", "effort", "output", "max_in_flight", "budget_s", "calibration"):
        assert p2.pop(key) == p1.pop(key), key
    assert (p1.pop("max_tokens"), p2.pop("max_tokens")) == (2048, 8192)
    assert p2.pop("prompt_caching") is True and p2.pop("timeout_s") == 150
    assert c2["cost"]["usd_max"] == 45.0
    assert "temperature" not in m2["params"] and "seed" not in m2["params"]


def test_full_freeze_cap_and_calibration_freeze(tmp_path, monkeypatch, one_family):
    cal = tmp_path / "cal"
    assert _freeze_haiku(cal, monkeypatch, ["--calibration"]) == 0
    fz = json.loads((cal / "freeze.json").read_text())
    assert fz["purpose"] == "calibration" and fz["api_cap_usd"] == pytest.approx(5.0) and len(fz["families"]) == 1
    # the calibration's spend counts against the 45 USD of the full run
    led = lab.SpendLedger(cal / "spend.jsonl", 5.0)
    led.settle(led.reserve("u", 10_000_000), "u", 2_000_000_000, None, None)  # 2 USD booked
    full = tmp_path / "full"
    assert _freeze_haiku(full, monkeypatch, ["--spend-dir", str(cal)]) == 0
    fz = json.loads((full / "freeze.json").read_text())
    assert fz["purpose"] == "confirmatory" and fz["api_cap_usd"] == pytest.approx(43.0)
    assert fz["decoding"]["max_tokens"] == 8192 and fz["decoding"]["temperature"] is None
    assert fz["sizing"]["basis"] == nc2.V1_RUN and fz["sizing"]["v1_booked_usd"] > 37.0
    with pytest.raises(SystemExit, match="exists"):
        _freeze_haiku(full, monkeypatch)
    with pytest.raises(SystemExit, match="fake models only"):
        _freeze_haiku(tmp_path / "x", monkeypatch, ["--per-cell", "3"])
    spent = tmp_path / "spent"
    spent.mkdir()
    big = lab.SpendLedger(spent / "spend.jsonl", 100.0)
    big.settle(big.reserve("u", 10), "u", 45_000_000_000, None, None)
    with pytest.raises(SystemExit, match="nothing left"):
        _freeze_haiku(tmp_path / "y", monkeypatch, ["--spend-dir", str(spent)])


def test_freeze_refuses_a_family_subset_other_than_v1s(tmp_path, monkeypatch, one_family):
    monkeypatch.setattr(nc2, "v1_families", lambda root=None: ["hb5-999"])
    with pytest.raises(SystemExit, match="differs from"):
        _freeze_haiku(tmp_path / "z", monkeypatch)


def test_calibration_families_are_one_per_cell_plus_the_refusal_family(units):
    fams = nc2.calibration_families(units)
    assert "hb5-078" in fams and len(fams) in (len({u["cell"] for u in units}), len({u["cell"] for u in units}) + 1)
    assert set(fams) <= set(nc2.v1_families(ROOT))


def test_fake_run_stops_and_resumes_without_repeating(tmp_path, one_family):
    rd = tmp_path / "run-fake"
    assert nc2.main(["freeze", "--root", str(rd), "--model", "fake:oracle", "--s", "1", "--per-cell", "1"]) == 0
    (rd / "STOP").write_text("stop", encoding="utf-8")
    assert nc2.main(["run", "--root", str(rd)]) == 0
    assert not (rd / "main.jsonl").exists()
    (rd / "STOP").unlink()
    assert nc2.main(["run", "--root", str(rd)]) == 0
    assert len(common.read_jsonl(rd / "main.jsonl")) == 30
    assert nc2.main(["run", "--root", str(rd)]) == 0
    assert len(common.read_jsonl(rd / "main.jsonl")) == 30
    recs = common.read_jsonl(rd / "main.jsonl")
    assert {r["experiment_id"] for r in recs} == {nc2.EXPERIMENT_ID}
    with pytest.raises(SystemExit, match="not in the config|Claude Haiku only"):
        nc2.main(["freeze", "--root", str(tmp_path / "x"), "--model", "gemma4:12b-it-q4_K_M"])


def test_lab_form(tmp_path, units, monkeypatch):
    u = units[0]
    batch = tmp_path / "batch.jsonl"
    lines = [{"unit": u["unit"], "task": lv, "arm": a, "seed": 0} for lv in nc2.LEVELS for a in (nc2.NONE, nc2.GATE)]
    batch.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    out = tmp_path / "out" / "episodes.jsonl"
    out.parent.mkdir()
    args = ["episodes", "--batch", str(batch), "--out", str(out), "--model", "fake:oracle", "--s", "1"]
    assert nc2.main(args) == 0
    recs = common.read_jsonl(out)
    assert len(recs) == 4 and all(r["experiment_id"] == nc2.EXPERIMENT_ID for r in recs)
    assert nc2.main(args) == 0 and len(common.read_jsonl(out)) == 4
    monkeypatch.setattr(nc2.lab, "check_real_model_ready", lambda *a, **k: {"model": HAIKU, "digest": None})
    msgs = _CachingMessages(nb.Context({"run": units}))
    ns = SimpleNamespace(batch=str(batch), out=str(tmp_path / "o" / "e.jsonl"), model=HAIKU, s=None, spend_dir=[],
                         client=_client(msgs))
    (tmp_path / "o").mkdir()
    with pytest.raises(SystemExit, match="--spend-dir"):
        nc2.cmd_episodes(ns)
    assert msgs.requests == []


# ------------------------------------------------------------------------------------------------ validity (section 8)

def _turn(fmt: str | None = None) -> dict:
    t = {"action": "get 1 x", "error_kind": None, "done_reason": "end_turn", "step": 1}
    if fmt == "length":
        t.update(error_kind="format_json_error", done_reason="length", action=None)
    elif fmt == "refusal":
        t.update(error_kind="format_json_error", done_reason="refusal", action=None)
    elif fmt == "json":
        t.update(error_kind="format_json_error", action=None)
    return t


def _records(units, n_fam: int, failures: dict[str, float], experiment_id: str, n_turns: int = 20):
    """Records of every (level, arm) of the first n_fam families, as in the v1 test's `_synthetic` (feasible units
    correct, stale units correct except the own-note arm), with 20 live turns each; in an arm named in `failures`
    that share of the episodes (the first ones, by unit order) has one format turn of the given cause."""
    fams = sorted({u["family_id"] for u in units})[:n_fam]
    pool = nc.run_units(units, fams)
    recs = []
    for i, u in enumerate(pool):
        stale = u["state"] != "feasible"
        for lv in nc.LEVELS:
            for a in nc.ARMS:
                good = not stale or a != nc.OWN_NOTE
                turns = [_turn() for _ in range(n_turns)]
                share = failures.get(f"{lv}|{a}", 0.0)
                if i < round(share * len(pool)):
                    turns[3] = _turn("length")
                recs.append({"unit": u["unit"], "layer": lv, "level": lv, "arm": a, "cohort": "cohort_b",
                             "experiment_id": experiment_id, "key": nb.episode_key(lv, u["unit"], a),
                             "solved": good, "error": None, "turns": turns, "copied_from": None, "model": HAIKU,
                             "budget": 30, "metrics": {"outcome": "solved" if good else "dead_end",
                                                       "live_turns": n_turns, "steps_used": 20, "probes": 1},
                             "_dec": {"correct_commit": good, "capture": False, "rn_short_before_commit": False,
                                      "context_overflow_turns": 0, "outcome_class": "solved" if good else "dead_end",
                                      "steps_to_success": 20 if good else None, "success": good}})
    freeze = {"model": HAIKU, "provider": "anthropic", "families": fams, "design_sha256": "x", "model_digest": None,
              "model_meta": {"model": HAIKU, "anthropic_version_header": "2023-06-01"}, "purpose": "confirmatory"}
    return freeze, recs


GAP_FAILURES = {f"{lv}|{nc.GENERIC}": 0.30 for lv in nc.LEVELS}  # 30 % of generic_check's episodes, 1.5 % of its turns


def _run_analysis(module: str, monkeypatch, units, failures):
    import newstruct_confirm as anc1
    import newstruct_confirm_v2 as anc2
    mod, eid = (anc1, nc.EXPERIMENT_ID) if module == "v1" else (anc2, nc2.EXPERIMENT_ID)
    freeze, recs = _records(units, 12, failures, eid)
    monkeypatch.setattr(anc1.Families, "outcomes", lambda self, r: r["_dec"])
    return mod.analyse(freeze, recs, [], None, FAST, None)


def test_old_validity_is_blind_to_the_episode_format_failure_gap(monkeypatch, units):
    """The v1 analysis passes records whose cells are all under 5 % of turns although one arm of C3 and C4 has 30 % of
    its episodes with a format failure and the other none (the v1 run's situation): the bug the V2 analysis fixes."""
    out = _run_analysis("v1", monkeypatch, units, GAP_FAILURES)
    cell = out["validity"]["cells"][f"{nc.GEN}|{nc.GENERIC}"]
    assert cell["format_share"] == pytest.approx(0.0153, abs=1e-3) and out["validity"]["valid"] is True
    assert out["labels"]["C4"] == "support"  # a measured label, although the arms' format failures differ by 30 pp


@pytest.mark.parametrize("module", [
    pytest.param("v1", marks=pytest.mark.xfail(strict=True, reason="the v1 analysis has no gap rule")), "v2"])
def test_regression_gap_above_five_points_makes_the_contrast_a_measurement_problem(module, monkeypatch, units):
    """Regression test: fails on the old validity (`nab.validity`, the v1 analysis), passes on the new one."""
    out = _run_analysis(module, monkeypatch, units, GAP_FAILURES)
    assert out["labels"]["C3"] == "measurement_problem" and out["labels"]["C4"] == "measurement_problem"
    assert out["hypotheses"]["H22"] == "measurement_problem"
    assert out["labels"]["C1"] != "measurement_problem"  # none and the gate are not the failing arm
    assert out["labels"]["C5"] != "measurement_problem"


def test_gap_rule_boundary_levels_and_causes(monkeypatch, units):
    import validity_standard as vs
    cell = lambda n, share: {"episodes": n, "share": share}  # noqa: E731
    assert vs.format_gap({"gen|a": cell(20, 0.05), "gen|b": cell(20, 0.0)}, "a", "b", "gen")["ok"]  # exactly 5 pp
    assert not vs.format_gap({"gen|a": cell(20, 0.0501), "gen|b": cell(20, 0.0)}, "a", "b", "gen")["ok"]
    both = {"cal|a": cell(9, 0.0), "cal|b": cell(9, 0.0), "gen|a": cell(9, 0.0), "gen|b": cell(9, 0.2)}
    assert vs.format_gap(both, "a", "b", "cal")["ok"] and not vs.format_gap(both, "a", "b", "interaction")["ok"]
    out = _run_analysis("v2", monkeypatch, units, {f"gen|{nc.GENERIC}": 0.05})
    gap = out["primary"]["C4"]["format_gap"]
    assert gap["gap"] == pytest.approx(2 / 36) and gap["own_units_gap"] is not None  # the stale units' own gap
    over = {f"gen|{nc.GENERIC}": 0.0, f"cal|{nc.GENERIC}": 0.30}  # the failing arm only at the calibrated level
    out = _run_analysis("v2", monkeypatch, units, over)
    assert out["labels"]["C4"] != "measurement_problem"  # primary contrasts are at the generous level
    assert out["secondary"]["C4-cal"]["outcome_exploratory"] == "measurement_problem"
    assert out["secondary"]["S4"]["outcome_exploratory"] != "measurement_problem"  # gate and none are clean
    assert vs.format_gap({}, nc.GATE, nc.NONE, nc.GEN)["ok"] is False  # missing cells never pass silently
    mixed = [_turn("length"), _turn("refusal"), _turn("json"), _turn()]
    assert [vs.turn_cause(t) for t in mixed] == ["length", "refusal", "other_json", None]
    assert vs.episode_causes({"turns": mixed, "copied_from": None}) == {"length", "refusal", "other_json"}


def test_model_id_and_api_version_must_be_recorded(monkeypatch, units):
    import validity_standard as vs
    freeze, recs = _records(units, 2, {}, nc2.EXPERIMENT_ID)
    assert vs.model_problems(recs, freeze) == []
    assert vs.model_problems(recs, dict(freeze, model_meta={"model": HAIKU}))
    assert vs.model_problems(recs[:1] and [dict(recs[0], model="other")], freeze)


def test_analysis_refuses_calibration_and_running_directories(tmp_path):
    import newstruct_confirm_v2 as anc2
    rd = tmp_path / "cal"
    rd.mkdir()
    fz = {"experiment_id": nc2.EXPERIMENT_ID, "purpose": "calibration", "families": []}
    (rd / "freeze.json").write_text(json.dumps(fz), encoding="utf-8")
    with pytest.raises(SystemExit, match="calibration run"):
        anc2.main(["--run", str(rd), "--out", str(tmp_path / "o")])
    fz["purpose"] = "confirmatory"
    (rd / "freeze.json").write_text(json.dumps(fz), encoding="utf-8")
    (rd / "status.json").write_text(json.dumps({"state": "running"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="still running"):
        anc2.main(["--run", str(rd), "--out", str(tmp_path / "o")])


def test_v1_gaps_are_reproduced_by_the_new_rule_on_the_frozen_v1_data():
    """The new rule on the v1 run (read-only): every primary and secondary contrast fails the 5 pp bound by 18-38 pp,
    the range the independent audits found (docs/audits/astra-attack-2026-12-12/REPORT.md part A)."""
    import newstruct_budget as nab
    import newstruct_confirm as anc1
    import validity_standard as vs
    recs = nab.read_jsonl(ROOT / nc2.V1_RUN / "main.jsonl")
    shares = vs.episode_shares(recs)
    gaps = {cid: vs.format_gap(shares, t, c, lv) for cid, t, c, _o, _w, lv in anc1.PRIMARY + anc1.SECONDARY[:5]}
    assert all(not g["ok"] for g in gaps.values())
    assert 0.18 <= min(g["gap"] for g in gaps.values()) and max(g["gap"] for g in gaps.values()) <= 0.381
