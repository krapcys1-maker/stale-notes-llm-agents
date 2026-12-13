"""OpenRouter provider (approval table: Mistral Nemo, D-018; Mistral Small 3.2, D-020; both DeepInfra fp8): request
body, cost booking, retries, credit and cap stops, provider pinning, the shared OpenRouter cap. Offline: a fake HTTP
transport, no key, no network."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scomp.runners import lab
from scomp.runners import openrouter as orr
from scomp.runners import probe_newstruct as pn

ROOT = Path(__file__).resolve().parent.parent
ACTION = json.dumps({"thought": "look", "action": "inventory"})
SMALL = "mistralai/mistral-small-3.2-24b-instruct"


def pinned_cost(model, prompt=3000, completion=40):
    m = orr.MODELS[model]
    return m.price_in_nano * prompt + m.price_out_nano * completion


def ok_body(cost=0.000123, provider="DeepInfra", model=orr.NEMO_MODEL, finish="stop", content=ACTION) -> bytes:
    usage = {"prompt_tokens": 3000, "completion_tokens": 40, "prompt_tokens_details": {"cached_tokens": 0}}
    if cost is not None:
        usage["cost"] = cost
    return json.dumps({"id": "gen-1", "model": model, "provider": provider, "usage": usage,
                       "choices": [{"finish_reason": finish, "message": {"role": "assistant",
                                                                         "content": content}}]}).encode()


class FakeTransport:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, method, url, headers, body, timeout):
        self.calls.append({"method": method, "url": url, "headers": headers,
                           "body": None if body is None else json.loads(body), "timeout": timeout})
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def chat(tmp_path, replies, cap=5.0, model=orr.NEMO_MODEL):
    ledger = lab.SpendLedger(tmp_path / "spend.jsonl", cap)
    c = orr.OpenRouterChat(model, ledger, FakeTransport(replies), api_key="sk-or-test")
    now = [0.0]
    c.clock = lambda: now[0]
    c.sleep = lambda s: now.__setitem__(0, now[0] + s)  # a fake clock: sleeping advances it
    return c, ledger


def settles(ledger):
    return [r for r in lab.read_jsonl(ledger.path) if r["event"] == "settle"]


@pytest.fixture(scope="module")
def unit():
    units = pn.load_units(ROOT)
    return units["cohort_a"][0], pn.Context(units)


def test_request_body_and_seed_equal_to_ollama(tmp_path, unit):
    u, ctx = unit
    ollama_payloads = []

    def ollama_like(payload):
        ollama_payloads.append(json.loads(json.dumps(payload)))
        return {"done": True, "message": {"content": ACTION}, "done_reason": "stop"}
    pn.run_episode(ctx, u, pn.GATE, 4, False, ollama_like, "gemma4:12b-it-q4_K_M")
    c, _ledger = chat(tmp_path, [(200, {}, ok_body())] * 4)
    pn.run_episode(ctx, u, pn.GATE, 4, False, c, orr.NEMO_MODEL)
    bodies = [x["body"] for x in c.transport.calls]
    assert len(bodies) == len(ollama_payloads) == 4
    for step, (b, o) in enumerate(zip(bodies, ollama_payloads), start=1):
        assert b["seed"] == o["options"]["seed"] == pn.step_seed(u["family_id"], u["state"], step)
        assert b["messages"] == o["messages"]
        assert b == {
            "model": "mistralai/mistral-nemo", "messages": o["messages"], "temperature": 0,
            "seed": o["options"]["seed"], "max_tokens": 1024,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "action", "strict": True, "schema": o["format"]}},
            "provider": {"order": ["DeepInfra"], "only": ["DeepInfra"], "quantizations": ["fp8"],
                         "allow_fallbacks": False, "require_parameters": True},
            "usage": {"include": True},
        }
    call = c.transport.calls[0]
    assert call["method"] == "POST" and call["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer sk-or-test" and call["timeout"] == 65.0
    assert "sk-or-test" not in repr(c)


def test_cost_booking_and_response_fields(tmp_path):
    c, ledger = chat(tmp_path, [(200, {}, ok_body(cost=0.000123)), (200, {}, ok_body(cost=None, finish="length"))])
    payload = {"model": orr.NEMO_MODEL, "messages": [{"role": "system", "content": "s"}], "format": {},
               "options": {"temperature": 0, "seed": 7, "num_predict": 1024}}
    r1 = c(payload)
    assert r1["cost_nano"] == 123_000 and r1["prompt_eval_count"] == 3000 and r1["eval_count"] == 40
    assert r1["done_reason"] == "stop" and r1["served_by"] == "DeepInfra" and r1["message"]["content"] == ACTION
    r2 = c(payload)
    assert r2["cost_nano"] == 29 * 3000 + 30 * 40 and r2["done_reason"] == "length"
    s = settles(ledger)
    assert [x["usage"]["cost_source"] for x in s] == ["usage.cost", "pinned_prices"]
    assert ledger.booked == 123_000 + 29 * 3000 + 30 * 40


def _payload(model=orr.NEMO_MODEL):
    return {"model": model, "messages": [{"role": "system", "content": "s"}], "format": {},
            "options": {"temperature": 0, "seed": 1, "num_predict": 1024}}


def _reserve(model=orr.NEMO_MODEL):
    return orr.reserve_nano(model, json.dumps(orr.request(_payload(model))).encode(), 1024)


def test_retries_429_503_then_rate_limited(tmp_path):
    c, ledger = chat(tmp_path, [(429, {"retry-after": "3"}, b"busy"), (503, {}, b"down"), (200, {}, ok_body())])
    assert c(_payload())["cost_nano"] == 123_000
    s = settles(ledger)
    reserve = _reserve()
    assert [x["status"] for x in s] == [429, 503, 200] and [x["nano"] for x in s] == [0, reserve, 123_000]
    c, _ = chat(tmp_path / "b", [(502, {}, b"")] + [(429, {}, b"")] * 3)
    with pytest.raises(lab.RateLimited):
        c(_payload())
    assert len(c.transport.calls) == 4


def test_402_stops_like_the_cap_and_other_errors(tmp_path):
    c, ledger = chat(tmp_path, [(402, {}, b'{"error": "credit"}')])
    with pytest.raises(orr.CreditExhausted) as err:
        c(_payload())
    assert isinstance(err.value, lab.CapReached) and len(c.transport.calls) == 1 and settles(ledger)[0]["nano"] == 0
    c, ledger = chat(tmp_path / "b", [(400, {}, b"bad")])
    with pytest.raises(lab.ProviderError):
        c(_payload())
    assert settles(ledger)[0]["nano"] == 0 and len(c.transport.calls) == 1
    c, ledger = chat(tmp_path / "c", [TimeoutError("timed out")])
    with pytest.raises(lab.ProviderError):
        c(_payload())
    assert settles(ledger)[0]["nano"] > 0  # a timed-out attempt is booked at its reserve


def test_200_without_usage_or_object_is_booked_at_the_reserve(tmp_path):
    no_usage = json.dumps({"id": "g", "model": orr.NEMO_MODEL, "provider": "DeepInfra",
                           "choices": [{"finish_reason": "stop", "message": {"content": ACTION}}]}).encode()
    for i, raw in enumerate((no_usage, b"[1, 2]")):
        c, ledger = chat(tmp_path / str(i), [(200, {}, raw)])
        with pytest.raises(lab.ProviderError):
            c(_payload())
        assert settles(ledger)[0]["nano"] == _reserve()


def test_provider_or_model_mismatch_stops(tmp_path):
    for body in (ok_body(provider="Together"), ok_body(model="mistralai/mistral-nemo-2")):
        c, _ = chat(tmp_path / str(len(body)), [(200, {}, body)])
        with pytest.raises(lab.ModelMismatch):
            c(_payload())


def test_cap_checked_before_any_http_call(tmp_path):
    c, ledger = chat(tmp_path, [(200, {}, ok_body())], cap=0.0001)
    with pytest.raises(lab.CapReached):
        c(_payload())
    assert c.transport.calls == []


def test_alive_does_not_spend_and_key_required(tmp_path, monkeypatch):
    c, ledger = chat(tmp_path, [(200, {}, b"{}")])
    assert c.alive() and ledger.booked == 0
    assert c.transport.calls[0]["method"] == "GET" and c.transport.calls[0]["url"].endswith(
        "/models/mistralai/mistral-nemo/endpoints")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY"):
        orr.OpenRouterChat(orr.NEMO_MODEL, lab.SpendLedger(None, 1.0))


def test_model_table_mistral_small_d020(tmp_path):
    """Approval table (D-020): Small 3.2 pinned to DeepInfra fp8, its own fallback prices and endpoints URL; Nemo
    (D-018) kept; any other model refused before a key or an HTTP call is needed."""
    assert set(orr.MODELS) == {orr.NEMO_MODEL, SMALL}
    small = orr.MODELS[SMALL]
    assert (small.provider, small.quantization, small.price_in_nano, small.price_out_nano, small.decision) == (
        "DeepInfra", "fp8", 75, 200, "D-020")
    assert orr.MODELS[orr.NEMO_MODEL].decision == "D-018"
    assert small.endpoints_url == f"https://openrouter.ai/api/v1/models/{SMALL}/endpoints"
    assert orr.model_meta(SMALL)["decision"] == "D-020" and orr.model_meta(SMALL)["prices_nano_per_token"] == {
        "input": 75, "output": 200}
    body = orr.request(_payload(SMALL))
    assert body["model"] == SMALL and body["provider"] == {
        "order": ["DeepInfra"], "only": ["DeepInfra"], "quantizations": ["fp8"], "allow_fallbacks": False,
        "require_parameters": True}
    c, ledger = chat(tmp_path, [(200, {}, ok_body(cost=None, model=SMALL)), (200, {}, ok_body(cost=0.0002, model=SMALL)),
                                (200, {}, ok_body(model=orr.NEMO_MODEL)), (200, {}, b"{}")], model=SMALL)
    assert c(_payload(SMALL))["cost_nano"] == 75 * 3000 + 200 * 40  # pinned fallback prices of Small
    assert c(_payload(SMALL))["cost_nano"] == 200_000  # usage.cost (e.g. the cheaper flex variant) is what is booked
    with pytest.raises(lab.ModelMismatch):  # a Nemo answer to a Small request
        c(_payload(SMALL))
    assert c.alive() and c.transport.calls[-1]["url"] == small.endpoints_url
    with pytest.raises(ValueError):  # a payload for another model than this chat's
        c(_payload(orr.NEMO_MODEL))
    with pytest.raises(SystemExit, match="not approved"):
        orr.OpenRouterChat("mistralai/mistral-large", ledger, FakeTransport([]), api_key="k")


# ------------------------------------------------------------------------------------------------ wiring (end to end)

class OracleTransport:
    """OpenRouter over a fake HTTP transport: every answer is the runner's offline `oracle` policy (the scripted
    agent of the fake-model tests), served by DeepInfra at the pinned prices. `fail_after` calls, it answers
    `fail_status`. Any real network access fails the test (urlopen is patched in `offline`)."""

    def __init__(self, ctx, fail_after=None, fail_status=402):
        self.policy = pn.FakeChat("oracle", ctx)
        self.posts, self.gets = [], 0
        self.fail_after, self.fail_status = fail_after, fail_status

    def __call__(self, method, url, headers, body, timeout):
        if method == "GET":
            self.gets += 1
            return 200, {}, b"{}"
        req = json.loads(body)
        self.posts.append(req)
        if self.fail_after is not None and len(self.posts) > self.fail_after:
            return self.fail_status, {}, b'{"error": "scripted"}'
        content = self.policy({"messages": req["messages"]})["message"]["content"]
        return 200, {}, ok_body(cost=None, content=content, model=req["model"])


@pytest.fixture()
def offline(monkeypatch):
    """No key, no network (every socket connect fails, so no request reaches OpenRouter or a local Ollama server), no
    request spacing; the OpenRouter entries of the real config."""
    import socket
    import urllib.request

    def no_network(*a, **k):
        raise AssertionError("network access in an offline test")
    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket.socket, "connect_ex", no_network)
    monkeypatch.setattr(lab.common, "ollama_request", no_network)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setattr(orr.OpenRouterChat, "spacing_s", 0.0)
    monkeypatch.setattr(pn, "check_real_model_ready", lambda cfg, model, *a, **k: orr.model_meta(model))
    monkeypatch.setattr(pn, "verify_design", lambda root=None: {"stub": True})


@pytest.fixture()
def small_units(monkeypatch):
    """Four real families of every units file (the runs stay fast). Calibration: pk001, pk002, pk003 and pk008, where
    the oracle wastes 0, 3, 1 and 3 turns, so it solves half of them at s = 2 and calibration admits the model."""
    out = {}
    for key, recs in pn.load_units(ROOT).items():
        fams = list(dict.fromkeys(u["family_id"] for u in recs))[:4]
        if key == "calibration":
            fams = ["pk001", "pk002", "pk003", "pk008"]
        out[key] = [u for u in recs if u["family_id"] in set(fams)]
    monkeypatch.setattr(pn, "load_units", lambda root=None: out)
    return out


def test_lab_routes_and_caps_the_openrouter_model(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    cfg = pn.load_config(ROOT)
    nemo = lab.model_config(cfg, orr.NEMO_MODEL)
    assert nemo["provider"] == "openrouter" and nemo["lane"] == "api" and nemo["role"] == "primary"
    assert nemo["params"]["budget_s"] is None and "D-018" in nemo["inclusion"]
    assert lab.is_api("openrouter") and lab.is_api("anthropic") and not lab.is_api("ollama")
    assert lab.api_cap_usd(cfg, orr.NEMO_MODEL) == 5.0 and lab.api_cap_usd(cfg, pn.HAIKU_MODEL) == 35.0  # D-022
    ledger = lab.SpendLedger(None, 5.0)
    chat = lab.make_chat(orr.NEMO_MODEL, cfg, None, ledger, FakeTransport([]))
    assert isinstance(chat, orr.OpenRouterChat) and chat.ledger is ledger
    other = json.loads(json.dumps(cfg))
    other["models"].append(dict(nemo, tag="mistralai/other"))
    with pytest.raises(SystemExit, match="not approved"):
        lab.make_chat("mistralai/other", other, None, ledger, FakeTransport([]))
    small = lab.model_config(cfg, SMALL)  # D-020: Small 3.2 on the same lane, role primary, own 5 USD cap
    assert (small["provider"], small["lane"], small["role"]) == ("openrouter", "api", "primary")
    assert small["params"]["budget_s"] in (None, 4) and "D-020" in small["inclusion"]  # 4: calibrated (D-024)
    assert lab.api_cap_usd(cfg, SMALL) == 5.0 and "not admitted" in nemo["inclusion"]
    chat = lab.make_chat(SMALL, cfg, None, ledger, FakeTransport([]))
    assert isinstance(chat, orr.OpenRouterChat) and chat.spec is orr.MODELS[SMALL]
    no_cap = json.loads(json.dumps(cfg))
    del lab.model_config(no_cap, orr.NEMO_MODEL)["params"]["usd_max"]
    with pytest.raises(SystemExit, match="usd_max"):
        lab.api_cap_usd(no_cap, orr.NEMO_MODEL)
    odd = json.loads(json.dumps(cfg))
    lab.model_config(odd, orr.NEMO_MODEL)["provider"] = "elsewhere"
    with pytest.raises(SystemExit, match="not supported"):
        lab.make_chat(orr.NEMO_MODEL, odd, None, ledger, None)
    assert lab.infra_errors("openrouter") == tuple(lab.common.INFRA_ERRORS) + (lab.ProviderError,)


@pytest.mark.parametrize("model", [orr.NEMO_MODEL, SMALL])
def test_openrouter_calibrate_freeze_run_and_episodes_end_to_end(tmp_path, monkeypatch, offline, small_units, model):
    """Both approved models end to end. For Small (D-020) the earlier Nemo calibration ledger shares the 5 USD cap:
    passed with --spend-dir, it is subtracted at calibrate and at freeze (recorded in freeze.json)."""
    from types import SimpleNamespace
    ctx = pn.Context(small_units)
    per_call = pinned_cost(model)
    nemo_cal = tmp_path / "nemo-cal-ledger"  # stands for results/raw/scomp-probe-newstruct-cal-nemo-20261206-v2
    nemo_cal.mkdir()
    lab.common.append_jsonl(nemo_cal / "spend.jsonl", {"event": "reserve", "call": 1, "unit": "u",
                                                       "nano": int(0.2456 * lab.NANO)})
    shared = ["--spend-dir", str(nemo_cal)] if model == SMALL else []
    # calibration: the same outcome as the fake oracle model (the episode loop is provider-blind), booked costs
    ref = tmp_path / "cal-fake"
    assert pn.main(["calibrate", "--root", str(ref), "--model", "fake:oracle"]) == 0
    cal_dir = tmp_path / "cal-or"
    if model == SMALL:  # other ledgers at the shared cap: calibration stops before the first unit, no HTTP call
        full = tmp_path / "full-ledger"
        full.mkdir()
        lab.common.append_jsonl(full / "spend.jsonl", {"event": "reserve", "call": 1, "unit": "u",
                                                       "nano": int(4.999 * lab.NANO)})
        idle = OracleTransport(ctx)
        assert pn.cmd_calibrate(SimpleNamespace(root=str(tmp_path / "cal-full"), model=model, client=idle,
                                                spend_dir=[str(nemo_cal), str(full)])) == 3
        assert idle.posts == []
    transport = OracleTransport(ctx)
    assert pn.cmd_calibrate(SimpleNamespace(root=str(cal_dir), model=model, client=transport,
                                            spend_dir=shared[1:])) == 0
    cal = json.loads((cal_dir / "calibration.json").read_text())
    want = json.loads((ref / "calibration.json").read_text())
    assert cal["admitted"] is True and (cal["rates"], cal["s"]) == (want["rates"], want["s"])
    booked = lab.SpendLedger(cal_dir / "spend.jsonl", 100.0).booked
    assert booked == len(transport.posts) * per_call and transport.gets == 0
    assert cal["cost_usd"] == pytest.approx(booked / lab.NANO)
    seeds = {(r["unit"], r["arm"]) for r in lab.read_jsonl(cal_dir / "main.jsonl")}
    assert len(seeds) == len(small_units["calibration"]) * 3
    # freeze: the cap is the model's own 5 USD minus the calibration ledger (not the Haiku cost.usd_max), minus the
    # Nemo calibration ledger for Small (shared OpenRouter cap, D-020)
    real_cfg = pn.load_config

    def cfg_s(root=ROOT):
        cfg = real_cfg(root)
        lab.model_config(cfg, model)["params"]["budget_s"] = cal["s"]
        return cfg
    monkeypatch.setattr(pn, "load_config", cfg_s)
    rd = tmp_path / "run-or"
    assert json.loads((cal_dir / "freeze.json").read_text())["spend_dirs"] == shared[1:]
    if model == SMALL:  # the calibration counted the Nemo ledger: freeze must name it too
        with pytest.raises(SystemExit, match="freeze must pass"):
            pn.main(["freeze", "--root", str(rd), "--model", model, "--parts", "A", "--calibration", str(cal_dir)])
    with pytest.raises(SystemExit, match="no spend.jsonl"):
        pn.main(["freeze", "--root", str(rd), "--model", model, "--parts", "A", "--calibration", str(cal_dir),
                 *shared, "--spend-dir", str(tmp_path / "missing")])
    assert pn.main(["freeze", "--root", str(rd), "--model", model, "--parts", "A",
                    "--calibration", str(cal_dir), *shared]) == 0
    fr = json.loads((rd / "freeze.json").read_text())
    assert fr["provider"] == "openrouter" and fr["model_meta"]["decision"] == orr.MODELS[model].decision
    other_usd = 0.2456 if model == SMALL else 0.0
    assert fr["api_cap_usd"] == pytest.approx(5.0 - booked / lab.NANO - other_usd)
    assert fr["other_spend_usd"] == ({str(nemo_cal): pytest.approx(0.2456)} if model == SMALL else {})
    # run: 402 after 30 calls stops cleanly like the cap (exit 3, nothing failed); resume completes part A
    stopper = OracleTransport(ctx, fail_after=30)
    assert pn.cmd_run(SimpleNamespace(root=str(rd), parts="A", client=stopper)) == 3
    status = json.loads((rd / "status.json").read_text())
    errors = lab.read_jsonl(rd / "errors.jsonl")
    assert status["state"] == "paused" and len(stopper.posts) >= 31
    assert any(e["kind"] == "cap_reached" and "CreditExhausted" in e["message"] for e in errors)
    run_t = OracleTransport(ctx)
    assert pn.cmd_run(SimpleNamespace(root=str(rd), parts="A", client=run_t)) == 0
    recs = lab.read_jsonl(rd / "main.jsonl")
    assert len(recs) == len(small_units["cohort_a"]) * len(pn.ARMS_A)
    assert all(r["error"] is None for r in recs)
    assert all(b["provider"] == orr.MODELS[model].provider_pin and b["model"] == model for b in run_t.posts)
    # the same oracle as a fake model gives the same outcomes: nothing provider-specific leaks into the episode
    fake_rd = tmp_path / "run-fake"
    assert pn.main(["freeze", "--root", str(fake_rd), "--model", "fake:oracle", "--parts", "A", "--s",
                    str(cal["s"])]) == 0
    with pytest.raises(SystemExit, match="API models only"):
        pn.main(["freeze", "--root", str(tmp_path / "fake2"), "--model", "fake:oracle", "--parts", "A", "--s", "2",
                 "--spend-dir", str(nemo_cal)])
    assert pn.main(["run", "--root", str(fake_rd)]) == 0

    def outcomes(rs):
        return {r["key"]: (r["solved"], r["metrics"]["outcome"], r["metrics"]["steps_used"]) for r in rs}
    assert outcomes(recs) == outcomes(lab.read_jsonl(fake_rd / "main.jsonl"))
    # lab episode form: other ledgers near 5 USD -> exit 3 before the first unit, no record, no HTTP call
    other = tmp_path / "other"
    other.mkdir()
    lab.common.append_jsonl(other / "spend.jsonl", {"event": "reserve", "call": 1, "unit": "u",
                                                    "nano": int(4.999 * lab.NANO)})
    out = tmp_path / "lab" / "out.jsonl"
    out.parent.mkdir()
    batch = tmp_path / "batch.jsonl"
    batch.write_text("".join(json.dumps({"unit": u["unit"], "task": "main", "arm": a, "seed": 0}) + "\n"
                             for u in small_units["cohort_b"][:2] for a in pn.ARMS_4), encoding="utf-8")
    lab_t = OracleTransport(ctx)
    code = pn.cmd_episodes(SimpleNamespace(batch=str(batch), out=str(out), model=model, s=cal["s"],
                                           client=lab_t, calibration=str(cal_dir), spend_dir=[str(other)]))
    assert code == 3 and lab.read_jsonl(out) == [] and lab_t.posts == []
    # without them the batch runs and books its own ledger next to --out
    code = pn.cmd_episodes(SimpleNamespace(batch=str(batch), out=str(out), model=model, s=cal["s"],
                                           client=lab_t, calibration=str(cal_dir), spend_dir=[]))
    assert code == 0 and len(lab.read_jsonl(out)) == 2 * len(pn.ARMS_4)
    assert lab.SpendLedger(out.with_name("spend.jsonl"), 5.0).booked == len(lab_t.posts) * per_call


def test_calibration_records_its_spend_dirs_and_resumes_with_them(tmp_path, offline, small_units):
    """The --spend-dir list is recorded at the first start; a resume uses it (none given = recorded; another list is
    refused), so the shared cap cannot be lost by resuming without the argument."""
    from types import SimpleNamespace
    ctx = pn.Context(small_units)
    full, other = tmp_path / "full", tmp_path / "other"
    for d, usd in ((full, 4.999), (other, 0.1)):
        d.mkdir()
        lab.common.append_jsonl(d / "spend.jsonl", {"event": "reserve", "call": 1, "unit": "u",
                                                    "nano": int(usd * lab.NANO)})
    cal = tmp_path / "cal"
    cal.mkdir()
    (cal / "STOP").write_text("stop", encoding="utf-8")
    t = OracleTransport(ctx)

    def calibrate(dirs):
        return pn.cmd_calibrate(SimpleNamespace(root=str(cal), model=SMALL, client=t, spend_dir=dirs))
    assert calibrate([str(full)]) == 0  # paused before any unit; the list is recorded
    assert json.loads((cal / "freeze.json").read_text())["spend_dirs"] == [str(full)]
    with pytest.raises(SystemExit, match="differs"):
        calibrate([str(other)])
    with pytest.raises(SystemExit, match="differs"):
        calibrate([str(full), str(other)])
    (cal / "STOP").unlink()
    assert calibrate([]) == 3 and t.posts == []  # the recorded ledger still counts: stopped at the cap
    assert calibrate([str(full)]) == 3 and t.posts == []
    with pytest.raises(SystemExit, match="no spend.jsonl"):  # checked before anything is written
        pn.cmd_calibrate(SimpleNamespace(root=str(tmp_path / "cal2"), model=SMALL, client=t,
                                         spend_dir=[str(tmp_path / "missing")]))
    assert not (tmp_path / "cal2").exists()
    with pytest.raises(SystemExit, match="API models only"):
        pn.main(["calibrate", "--root", str(tmp_path / "cal3"), "--model", "fake:oracle", "--spend-dir", str(full)])
