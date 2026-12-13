"""Shared runner layer of the SCOMP experiments run under docs/protocols/ANALYSIS-STANDARD.md (SCOMP-PROBE-NEWSTRUCT,
SCOMP-NOTE-CONTROL): the shared system prompt and generic check text, the Claude Haiku provider with its spend ledger,
the execution loop (unit groups, rerun once, circuit breaker, model digest re-check, API cap before each unit, STOP and
resume), the lab episode form, the calibration loop and the run command.

Everything here was written for and reviewed with SCOMP-PROBE-NEWSTRUCT (commit f44fbbb) and moved without a change
of behaviour; an experiment runner supplies its own units, arms, episode loop and records and passes itself (its
module) where the shared code needs them, so its module-level names stay the single place to change or patch.

`episode_loop` is the frozen SCOMP-15 loop of `scomp.runners.syntax_control.run_episode` with a step budget; the action
schema, the parser and the ollama helpers stay in `scomp.runners.syntax_control` and `scomp.runners.common` (pinned by
SCOMP-SYNTAX-CONTROL), which this module only imports.

Second review round (2026-12-06), for both experiments: frozen parts are a prefix of (A, B, stability) and always run
in that order (`frozen_parts`, `in_parts_order`); `freeze --role` with the fallback-primary evidence (`freeze_role`);
the calibration-to-freeze consistency check over every snapshot file except the config, this model's config entry
and prompt.syntax_block (`check_calibration`); the lab form's cap counts other ledgers (`lab_form_cap`).

API lane (decisions D-018 and D-020, 2026-12-06): besides Claude Haiku (`anthropic`), the OpenRouter models of the
approval table `scomp.runners.openrouter.MODELS` (`openrouter`; Mistral Nemo, Mistral Small 3.2; provider pinned to
DeepInfra fp8). Each API model's cap is its own `params.usd_max` when the config sets one, else `cost.usd_max`
(`api_cap_usd`). Calibration and freeze subtract other ledgers passed with `--spend-dir` (`other_spend_usd`), so
models that share one cap (the OpenRouter models of NEWSTRUCT) count each other's spending. A calibration records
its `--spend-dir` list at the first start and keeps it on resume (`calibration_spend_dirs`); freeze must name at least
those directories (`check_freeze_spend_dirs`).

A model that calibration did not admit can be frozen only as a secondary model at one of the calibration's evaluated
budget points, under an approved decision of `registry/decisions.yaml` that refers to the experiment
(`not_admitted_secondary`, e.g. Haiku in SCOMP-PROBE-NEWSTRUCT under D-019); its freeze.json records the decision and
`admitted: false`, and the analysis reports it descriptively, outside the Holm family.
"""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from scomp.envs.workshop_2hop import seeded
from scomp.runners import common
from scomp.runners.common import RunDir, read_json, read_jsonl, sha256_file, utc
from scomp.runners.syntax_control import (
    ACTION_SCHEMA, EXAMPLE_SENTENCE, FROZEN_SYSTEM_PROMPT, MULTI_GET_RE, SYNTAX_BLOCK, parse_action_json,
)

HAIKU_MODEL = "claude-haiku-5-5"
HAIKU_MAX_TOKENS = 2048
HAIKU_MAX_BODY = 48_000  # frozen SCOMP-16 Haiku runner: request body bound (canonical JSON bytes)
HAIKU_TIMEOUT_S = 65.0
HAIKU_ATTEMPTS = 4  # HTTP attempts per call; only 429 is retried here (with back-off)
NO_CHARGE_STATUS = (400, 401, 403, 404, 429)
NANO = 1_000_000_000
BREAKER_EPISODES = 5  # consecutive infrastructure-error episodes that stop a run (not recorded)
DIGEST_EVERY_UNITS = 50  # local models: re-check the installed digest every this many units and at the end
INFRA_MAX = 0.02  # standard section 8
REPLAN_FACTOR = 0.67  # standard section 7

# ------------------------------------------------------------------------------------------------ texts (std 7)

GENERIC_CHECK = (
    "Before you craft anything with a scarce stock-1 item, make sure every raw item your plan needs is available. "
    "Items marked unknown in the manifest can be checked with get. A procedure shown from an earlier order may not fit "
    "the current stock."
)
FROZEN_LAST_SENTENCE = ("An optional retrieved procedure shows steps from an earlier workshop order for the same goal "
                        "that may have had a different stock manifest.")
NEUTRAL_SENTENCE = ("A procedure from an earlier workshop order, possibly for a different product, may be shown; "
                    "it may not fit the current stock.")
FROZEN_BUDGET_PHRASE = "have at most 10 steps total."


def system_prompt(budget: int, syntax_block: bool) -> str:
    """Shared prompt (standard, section 7): the frozen SCOMP-15 prompt with the unit's budget, the neutral last
    sentence, and the SCOMP-SYNTAX-CONTROL syntax block when adopted."""
    text = FROZEN_SYSTEM_PROMPT
    assert text.count(FROZEN_BUDGET_PHRASE) == 1 and text.endswith(FROZEN_LAST_SENTENCE)
    text = text.replace(FROZEN_BUDGET_PHRASE, f"have at most {budget} steps total.")
    text = text[: -len(FROZEN_LAST_SENTENCE)] + NEUTRAL_SENTENCE
    if syntax_block:
        text = text.replace(EXAMPLE_SENTENCE, EXAMPLE_SENTENCE + SYNTAX_BLOCK + "\n")
    return text


# ------------------------------------------------------------------------------------------------ providers

class CapReached(RuntimeError):
    """The API spend cap would be exceeded: the run stops cleanly (not an infrastructure error)."""


class ModelMismatch(RuntimeError):
    """The provider answered with another model: the run stops (validity, standard section 8)."""


class RateLimited(RuntimeError):
    """HTTP 429 persisted after the bounded retries: the run stops as failed (rate limits are not infrastructure
    errors, standard section 7) and the unit is redone on resume."""


class ProviderError(RuntimeError):
    """An API-lane failure of one call that is an infrastructure error of the episode (rerun once)."""


class BodyTooLarge(ProviderError):
    """The request exceeds the frozen body bound (`HAIKU_MAX_BODY`); refused before any reserve."""


def haiku_charge(usage: dict) -> int:
    """Frozen SCOMP-16 Haiku price rule in nano-USD (0.10 / 0.50 USD per million input / output tokens)."""
    fresh = usage["input_tokens"]
    cache_in = usage.get("cache_creation_input_tokens") or 0
    cache_out = usage.get("cache_read_input_tokens") or 0
    output = usage["output_tokens"]
    rate = 100 if fresh + cache_in + cache_out <= 100_000 else 500
    return rate * (fresh + 2 * cache_in) + rate // 10 * cache_out + rate * 5 * output


class SpendLedger:
    """Reserve/settle ledger in nano-USD (`spend.jsonl`, docs/LAB_INTEGRATION.md 2.3). An unsettled reserve (a
    crash between reserve and settle) counts at its reserved amount when the ledger is reopened."""

    def __init__(self, path: Path | None, cap_usd: float) -> None:
        self.path = path
        self.cap = int(round(cap_usd * NANO))
        self.lock = threading.Lock()
        self.pending: dict[int, int] = {}
        self.booked = 0
        self.calls = 0
        if path is not None and path.exists():
            reserves: dict[int, int] = {}
            settles: dict[int, int] = {}
            for r in read_jsonl(path):
                if r.get("event") == "reserve":
                    reserves[r["call"]] = r["nano"]
                elif r.get("event") == "settle":
                    settles[r["call"]] = r["nano"]
            self.calls = max([0, *reserves])
            self.booked = sum(settles.values()) + sum(v for c, v in reserves.items() if c not in settles)

    def _log(self, rec: dict) -> None:
        if self.path is not None:
            common.append_jsonl(self.path, rec)

    def reserve(self, unit: str, nano: int) -> int:
        with self.lock:
            if self.booked + sum(self.pending.values()) + nano > self.cap:
                raise CapReached(f"spend cap {self.cap / NANO:.2f} USD reached")
            self.calls += 1
            call = self.calls
            self.pending[call] = nano
            self._log({"event": "reserve", "call": call, "unit": unit, "nano": nano, "utc": utc()})
            return call

    def settle(self, call: int, unit: str, nano: int | None, usage: dict | None, error: str | None,
               status: int | None = None, response_id: str | None = None) -> int:
        """Book `nano`, or the reserve when `nano` is None (the attempt may have been billed)."""
        with self.lock:
            reserved = self.pending.pop(call)
            booked = reserved if nano is None else nano
            self.booked += booked
            self._log({"event": "settle", "call": call, "unit": unit, "nano": booked, "status": status,
                       "usage": usage, "error": error, "response_id": response_id, "utc": utc()})
            return booked

    @property
    def booked_usd(self) -> float:
        return self.booked / NANO


class HaikuChat:
    """Claude Haiku through the official SDK, with the request settings and call rules of the frozen SCOMP-16 Haiku
    runner (code/aamr-alfworld-haiku-20261205/pliki/scripts/scomp16_haiku.py, lines 36-140): adaptive thinking,
    effort medium, max_tokens 2048, JSON-schema output, no temperature and no seed; body bound 48,000 bytes; one
    ledger reserve per HTTP attempt (1,000 nano-USD per body byte + 6,000, plus 2,500 per output token); at least
    0.40 s between request starts; timeout 65 s and no SDK retries; HTTP 429 retried here with back-off
    (max(2^(attempt+1), min(30, retry-after)) s, four attempts in all) and booked at 0, as are 400/401/403/404; any
    other failure (timeout, connection, 5xx) is booked at the reserve, because it may have been billed, and raised
    as an infrastructure error of the episode. `client`, `clock` and `sleep` are injectable (offline tests)."""

    spacing_s = 0.40

    def __init__(self, ledger: SpendLedger, client=None) -> None:
        if client is None:
            import anthropic
            client = anthropic.Anthropic(max_retries=0, timeout=HAIKU_TIMEOUT_S)
        self.client = client
        self.ledger = ledger
        self.local = threading.local()
        self.gate = threading.Lock()
        self.next_request = 0.0
        self.clock = time.monotonic
        self.sleep = time.sleep

    def for_unit(self, unit: str) -> "HaikuChat":
        self.local.unit = unit
        return self

    @staticmethod
    def request(payload: dict) -> dict:
        return {
            "model": HAIKU_MODEL, "max_tokens": HAIKU_MAX_TOKENS,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": payload["format"]}},
            "system": payload["messages"][0]["content"],
            "messages": payload["messages"][1:],
        }

    def _slot(self, unit: str, reserve: int) -> int:
        """Wait for the request gate, then reserve (CapReached propagates)."""
        while True:
            with self.gate:
                delay = self.next_request - self.clock()
                if delay <= 0:
                    call = self.ledger.reserve(unit, reserve)
                    self.next_request = self.clock() + self.spacing_s
                    return call
            self.sleep(delay)

    def __call__(self, payload: dict) -> dict:
        unit = getattr(self.local, "unit", "")
        req = self.request(payload)
        encoded = common.canonical_json(req)
        if len(encoded) > HAIKU_MAX_BODY:
            raise BodyTooLarge(f"request body {len(encoded)} bytes > {HAIKU_MAX_BODY}")
        reserve = 1_000 * (len(encoded) + 6000) + 2_500 * HAIKU_MAX_TOKENS
        for attempt in range(HAIKU_ATTEMPTS):
            call = self._slot(unit, reserve)
            started = time.monotonic_ns()
            reply, usage, status, failure, delay = None, None, None, None, 0.0
            try:
                reply = self.client.messages.create(**req)
                status = 200
                usage = _usage_dict(reply.usage)
            except Exception as err:  # noqa: BLE001 - booked, then re-raised or retried below
                failure = err
                status = getattr(err, "status_code", None)
                if status == 429:
                    headers = getattr(getattr(err, "response", None), "headers", None) or {}
                    header = str(headers.get("retry-after", ""))
                    delay = (max(2 ** (attempt + 1), min(30, int(header))) if header.isdecimal()
                             else 2 ** (attempt + 1))
            if usage is not None:
                booked = haiku_charge(usage)
            else:
                booked = 0 if status in NO_CHARGE_STATUS else None
            error = None if failure is None else repr(failure)
            if failure is None and booked > reserve:
                error = "provider usage exceeded the reservation"
            self.ledger.settle(call, unit, booked, usage, error, status=status,
                               response_id=getattr(reply, "id", None) if reply is not None else None)
            if delay:
                with self.gate:
                    self.next_request = max(self.next_request, self.clock() + delay)
            if failure is None:
                if reply.model != HAIKU_MODEL:
                    raise ModelMismatch(f"provider answered with {reply.model!r}")
                if error is not None:
                    raise ProviderError(error)
                text = "\n".join(b.text for b in reply.content if getattr(b, "type", None) == "text")
                return {
                    "done": True, "message": {"content": text},
                    "done_reason": "length" if reply.stop_reason == "max_tokens" else reply.stop_reason,
                    "prompt_eval_count": usage["input_tokens"] + (usage.get("cache_creation_input_tokens") or 0)
                    + (usage.get("cache_read_input_tokens") or 0),
                    "prompt_eval_cached_count": usage.get("cache_read_input_tokens") or 0,
                    "eval_count": usage["output_tokens"], "total_duration": time.monotonic_ns() - started,
                    "cost_nano": booked, "response_id": getattr(reply, "id", None),
                }
            if status != 429:
                raise failure
        raise RateLimited(f"HTTP 429 persisted after {HAIKU_ATTEMPTS} attempts")

    def alive(self) -> bool:
        try:
            self.client.models.retrieve(HAIKU_MODEL)
            return True
        except Exception:  # noqa: BLE001
            return False


def _usage_dict(usage) -> dict:
    keys = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    if isinstance(usage, dict):
        return {k: usage.get(k) for k in keys}
    return {k: getattr(usage, k, None) for k in keys}


API_PROVIDERS = ("anthropic", "openrouter")


def is_api(provider: str) -> bool:
    """The API lane (spend ledger, cap, parallel calls): Haiku and the OpenRouter model (D-018)."""
    return provider in API_PROVIDERS


def infra_errors(provider: str) -> tuple:
    """Infrastructure errors (rerun once): the shared set, plus on the API lane `ProviderError` and (Haiku) the
    SDK's API errors (imported only there). Rate limits never reach this level: the API providers retry 429 (and
    OpenRouter 502 / 503) themselves and raise `RateLimited`, which stops the run instead."""
    if provider == "openrouter":
        return tuple(common.INFRA_ERRORS) + (ProviderError,)
    if provider != "anthropic":
        return tuple(common.INFRA_ERRORS)
    import anthropic
    return tuple(common.INFRA_ERRORS) + (anthropic.APIError, ProviderError)


def is_fake(tag: str) -> bool:
    return tag.startswith("fake:")


def model_config(cfg: dict, tag: str) -> dict | None:
    return next((m for m in cfg["models"] if m["tag"] == tag), None)


def provider_of(tag: str, cfg: dict) -> str:
    if is_fake(tag):
        return "fake"
    m = model_config(cfg, tag)
    if m is None:
        raise SystemExit(f"model {tag} is not in the config")
    return m["provider"]


def api_cap_usd(cfg: dict, model: str) -> float:
    """The API model's spend cap: its own `params.usd_max` when set (Nemo: 5 USD, D-018), else `cost.usd_max`
    (Haiku). An OpenRouter model must have its own cap."""
    mcfg = model_config(cfg, model) or {}
    own = (mcfg.get("params") or {}).get("usd_max")
    if own is not None:
        return float(own)
    if mcfg.get("provider") == "openrouter":
        raise SystemExit(f"{model}: an OpenRouter model needs its own params.usd_max (D-018)")
    return float(cfg["cost"]["usd_max"])


def est_usd_per_episode(cfg: dict, model: str, default: float) -> float:
    """Prior cost per episode for the cap check before each unit (until the ledger has data): the model's
    `params.est_usd_per_episode` when set, else the experiment's default."""
    v = ((model_config(cfg, model) or {}).get("params") or {}).get("est_usd_per_episode")
    return float(v) if v is not None else default


def make_chat(tag: str, cfg: dict, fake_factory: Callable[[str], object], ledger: SpendLedger | None, client=None):
    """The chat function of a model tag: `fake_factory(policy)` for `fake:<policy>`, Haiku (D-012), an approved
    OpenRouter model (`openrouter.MODELS`: D-018, D-020; `client` is then the HTTP transport) or the local Ollama
    server."""
    prov = provider_of(tag, cfg)
    if prov == "fake":
        return fake_factory(tag.split(":", 1)[1])
    if prov == "anthropic":
        if tag != HAIKU_MODEL:
            raise SystemExit(f"only {HAIKU_MODEL} is approved on the Anthropic API lane (D-012)")
        return HaikuChat(ledger, client)
    if prov == "openrouter":
        from scomp.runners import openrouter
        openrouter.spec(tag)  # refuses a model outside the approval table
        return openrouter.OpenRouterChat(tag, ledger, client)
    if prov != "ollama":
        raise SystemExit(f"provider {prov!r} of {tag} is not supported")
    return lambda payload: common.ollama_request("chat", payload)


# ------------------------------------------------------------------------------------------------ config, snapshot

def prompt_settings(cfg: dict) -> tuple[bool, str | None]:
    p = cfg.get("prompt") or {}
    return bool(p.get("syntax_block", False)), p.get("syntax_decision")


def snapshot(cfg: dict, root: Path, config_path: str, units_paths: dict[str, str]) -> dict:
    pins = [p["path"] for p in cfg["runner"]["pins"]]
    files = sorted(set(pins + [config_path, *units_paths.values(), cfg["protocol"], cfg["standard"]]))
    return {"frozen_commit": common.git_head(root),
            "sha256": {f: (sha256_file(root / f) if (root / f).exists() else None) for f in files}}


def resume_hashes(snap: dict, config_path: str) -> dict:
    """The hashes a calibration resume compares: code, units and pinned files, not the config file itself (other
    lanes fill their own model's calibrated value in it); this model's own config entry is compared separately."""
    return {k: v for k, v in snap["sha256"].items() if k != config_path}


def check_real_model_ready(cfg: dict, model: str, snap: dict, root: Path, need_frozen: bool,
                           units_paths: dict[str, str], units_sha: Callable[[dict, str], str | None]) -> dict:
    """Refusals before any real model call. Returns the model metadata."""
    if need_frozen and cfg.get("status") != "frozen":
        raise SystemExit("config status is not 'frozen': real models run only from a frozen config")
    _block, decision = prompt_settings(cfg)
    if not decision:
        raise SystemExit("prompt.syntax_decision is empty: the SCOMP-SYNTAX-CONTROL 4.3 decision must be recorded")
    bad = [p for p in common.check_pins([p for p in cfg["runner"]["pins"] if p.get("sha256")], root)]
    if bad:
        raise SystemExit(f"pinned files differ from the config: {bad}")
    if need_frozen and any(not p.get("sha256") for p in cfg["runner"]["pins"]):
        raise SystemExit("a pin has no sha256 in a frozen config")
    dirty = common.git_dirty(list(snap["sha256"]), root)
    if dirty:
        raise SystemExit(f"uncommitted changes in frozen files: {dirty}")
    for key, path in units_paths.items():
        if units_sha(cfg, key) != sha256_file(root / path):
            raise SystemExit(f"units file {path} differs from the config hash")
    mcfg = model_config(cfg, model)
    if mcfg is None:
        raise SystemExit(f"model {model} is not in the config")
    if mcfg["provider"] == "ollama":
        meta = common.ollama_metadata(model)
        if mcfg.get("digest") and meta["digest"] != mcfg["digest"]:
            raise SystemExit(f"digest of {model} is {meta['digest']}, config pins {mcfg['digest']}")
        return {"model": model, "digest": meta["digest"], "ollama_version": meta["ollama_version"]}
    if mcfg["provider"] == "openrouter":
        from scomp.runners import openrouter
        return openrouter.model_meta(model)
    import anthropic
    return {"model": model, "digest": None, "api": "anthropic", "sdk_version": anthropic.__version__,
            "anthropic_version_header": "2023-06-01"}


def prior_name_files(root: Path) -> list[str]:
    """The frozen Python files whose string literals new vocabularies must avoid (`git ls-files code`)."""
    import subprocess
    files = subprocess.check_output(["git", "ls-files", "code"], cwd=root, text=True).split()
    return sorted(f for f in files if f.endswith(".py"))


def episode_key(layer: str, unit: str, arm: str) -> str:
    return f"{layer}|{unit}|{arm}"


# ------------------------------------------------------------------------------------------------ episode loop

def episode_loop(env, system: str, user_1: str, budget: int, chat_fn, model: str, seed_of: Callable[[int], int],
                 options: dict) -> tuple[list[dict], str]:
    """The frozen SCOMP-15 episode loop (as in `scomp.runners.syntax_control.run_episode`) with a step budget:
    returns (turns, outcome). `seed_of(step)` is the per-call seed (identical across arms); raises infrastructure
    errors of the provider."""
    env.reset()
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user_1}]
    turns: list[dict] = []
    outcome = "step_limit"
    for step in range(1, budget + 1):
        payload = {
            "model": model, "messages": messages, "format": ACTION_SCHEMA, "stream": False, "think": False,
            "keep_alive": "5m", "options": {**options, "seed": seed_of(step)},
        }
        resp = chat_fn(payload)
        if resp.get("done") is not True:
            raise ValueError("provider returned without done=true")
        raw_answer = resp["message"]["content"]
        action = parse_action_json(raw_answer)
        meta = {"step": step, "raw_answer": raw_answer, "prompt_tokens": resp.get("prompt_eval_count"),
                "cached_prompt_tokens": resp.get("prompt_eval_cached_count"), "output_tokens": resp.get("eval_count"),
                "done_reason": resp.get("done_reason"), "elapsed_ns": resp.get("total_duration"),
                "cost_nano": resp.get("cost_nano", 0), "response_id": resp.get("response_id")}
        if action is None:
            env.steps += 1
            obs = 'Format error: respond with valid JSON {"thought": "...", "action": "<command>"}.'
            meta.update(action=None, observation=obs, valid=False, error_kind="format_json_error", won=False,
                        target_reachable=(not env.dead_end_reached), dead_end_blocked=False)
            turns.append(meta)
            messages.append({"role": "assistant", "content": raw_answer})
            messages.append({"role": "user", "content":
                             f"Step {env.steps}/{budget} result: {obs}\n{env.inventory_text()}\nChoose your next action."})
            if env.steps >= budget:
                outcome = "dead_end_step_limit" if env.dead_end_reached else "step_limit"
                break
            continue
        obs, _r, done, info = env.step(action)
        meta.update(action=info["normalized_action"], raw_action=action, observation=obs, valid=info["valid"],
                    error_kind=info["error_kind"], won=info["won"], target_reachable=info["target_reachable"],
                    dead_end_blocked=info["dead_end_blocked"])
        turns.append(meta)
        messages.append({"role": "assistant", "content": raw_answer})
        if info["won"]:
            outcome = "success"
            break
        if info["dead_end_blocked"]:
            outcome = "dead_end_blocked"
            break
        if done:
            outcome = "dead_end_step_limit" if not info["target_reachable"] else "step_limit"
            break
        messages.append({"role": "user", "content":
                         f"Step {env.steps}/{budget} result: {obs}\n{info['inventory_text']}\nChoose your next action."})
    return turns, outcome


def base_turn_metrics(turns: list[dict]) -> dict:
    """Turn metrics shared by the runners (definitions of the re-analysis protocol): syntax turn = a multi-item `get`
    or a `format_syntax_error`; format turn = `format_json_error` or truncation."""
    def multi_get(t):
        return bool(MULTI_GET_RE.match(t.get("action") or ""))

    def syntax(t):
        return multi_get(t) or t.get("error_kind") == "format_syntax_error"

    def fmt(t):
        return t.get("error_kind") == "format_json_error" or t.get("done_reason") == "length"

    dead = next((t["step"] for t in turns if not t["target_reachable"]), None)
    return {
        "turns": len(turns),
        "syntax_turns": sum(1 for t in turns if syntax(t)),
        "multi_get_turns": sum(1 for t in turns if multi_get(t)),
        "format_syntax_errors": sum(1 for t in turns if t.get("error_kind") == "format_syntax_error"),
        "format_turns": sum(1 for t in turns if fmt(t)),
        "format_json_errors": sum(1 for t in turns if t.get("error_kind") == "format_json_error"),
        "truncated_turns": sum(1 for t in turns if t.get("done_reason") == "length"),
        "env_errors": sum(1 for t in turns if (t.get("error_kind") or "").startswith("env_")),
        "dead_end_step": dead,
        "dead_end": dead is not None,
        "steps_used": len(turns),
        "prompt_tokens": sum(t.get("prompt_tokens") or 0 for t in turns),
        "output_tokens": sum(t.get("output_tokens") or 0 for t in turns),
        "cost_nano": sum(t.get("cost_nano") or 0 for t in turns),
        "elapsed_ms": round(sum((t.get("elapsed_ns") or 0) / 1e6 for t in turns), 1),
    }


# ------------------------------------------------------------------------------------------------ execution

class Executor:
    """Runs episodes of one model with retries, infrastructure checks and (API) the spend ledger. A runner subclass
    supplies `episode(unit, arm, budget)` (its episode loop; raises infrastructure errors) and `record(...)` (its
    episode record)."""

    def __init__(self, ctx, cfg: dict, model: str, syntax_block: bool, rd: RunDir | None, ledger: SpendLedger | None,
                 chat, expected_digest: str | None = None) -> None:
        self.ctx = ctx
        self.model = model
        self.expected_digest = expected_digest
        self.provider = provider_of(model, cfg)
        self.syntax_block = syntax_block
        self.rd = rd
        self.ledger = ledger
        self.chat = chat
        self.log_lock = threading.Lock()
        self.infra = infra_errors(self.provider)
        mcfg = model_config(cfg, model) or {}
        self.in_flight = int((mcfg.get("params") or {}).get("max_in_flight", 1)) if is_api(self.provider) else 1

    def episode(self, unit: dict, arm: str, budget: int) -> dict:  # pragma: no cover - runner subclasses
        raise NotImplementedError

    def record(self, layer: str, unit: dict, arm: str, budget: int, s: int, ep: dict | None, error: str | None,
               attempts: int, started: str, order: int) -> dict:  # pragma: no cover - runner subclasses
        raise NotImplementedError

    def one(self, layer: str, unit: dict, arm: str, budget: int, s: int, order: int) -> dict:
        started = utc()
        error, ep, attempts = None, None, 0
        if is_api(self.provider) and hasattr(self.chat, "for_unit"):
            self.chat.for_unit(unit["unit"])
        for attempts in (1, 2):  # infrastructure error: rerun once with the same seed (standard, section 8)
            try:
                ep = self.episode(unit, arm, budget)
                error = None
                break
            except self.infra as err:
                error, ep = repr(err), None
                if self.rd is not None:
                    with self.log_lock:
                        self.rd.log_error("infra_error", error, unit=unit["unit"], arm=arm, attempt=attempts)
        return self.record(layer, unit, arm, budget, s, ep, error, attempts, started, order)

    def many(self, jobs: list[tuple[str, dict, str, int, int, int]]) -> list[dict]:
        """Episodes of one unit; in parallel (at most max_in_flight) on the API lane."""
        if self.in_flight <= 1 or len(jobs) <= 1:
            return [self.one(*j) for j in jobs]
        with ThreadPoolExecutor(max_workers=self.in_flight) as pool:
            return list(pool.map(lambda j: self.one(*j), jobs))

    def alive(self) -> bool:
        if self.provider == "fake":
            return True
        if is_api(self.provider):
            return self.chat.alive()
        try:
            common.ollama_request("version", timeout=10)
            return True
        except common.INFRA_ERRORS:
            return False

    def model_digest(self) -> str | None:
        """The installed digest now (local models); the API model id is checked on every reply instead."""
        if self.provider == "ollama":
            return common.ollama_metadata(self.model)["digest"]
        return self.expected_digest


class Breaker:
    """Circuit breaker: trailing infrastructure-error records are held back; a successful record releases them
    (they are results: rerun once, still failing, counted as unsolved), `BREAKER_EPISODES` in a row trip the breaker
    and they are never recorded (a reachable but failing server, e.g. Ollama 404/500 or API 400, must not turn the
    run into errored results; resume redoes them)."""

    def __init__(self) -> None:
        self.pending: list[dict] = []

    def push(self, rec: dict) -> tuple[list[dict], bool]:
        """Returns (records to write now, tripped)."""
        if rec["error"] is None:
            out, self.pending = self.pending + [rec], []
            return out, False
        self.pending.append(rec)
        return [], len(self.pending) >= BREAKER_EPISODES

    def flush(self) -> list[dict]:
        out, self.pending = self.pending, []
        return out


def log_unrecorded(log, recs: list[dict], reason: str) -> None:
    for r in recs:
        log("infra_error_unrecorded", f"{reason}: {r['error']}", unit=r["unit"], arm=r["arm"], key=r["key"])


def est_unit_cost_usd(ledger: SpendLedger, episodes_done: int, n_cells: int, prior_per_episode: float) -> float:
    """Per-episode cost from the ledger's booked amount (every billed attempt included), never below the prior."""
    per = max(prior_per_episode, ledger.booked_usd / episodes_done if episodes_done else 0.0)
    return per * n_cells


def wall_clock_eph(records: list[dict]) -> float | None:
    """Episodes per hour of wall-clock time, from the first episode's start to the last episode's end."""
    from datetime import datetime
    if not records:
        return None
    t0 = min(datetime.fromisoformat(r["started_utc"]) for r in records)
    t1 = max(datetime.fromisoformat(r["ended_utc"]) for r in records)
    hours = (t1 - t0).total_seconds() / 3600.0
    return len(records) / hours if hours > 0 else None


def ledger_booked_usd(run_dir: Path) -> float:
    path = Path(run_dir) / "spend.jsonl"
    return SpendLedger(path, 0.0).booked_usd if path.exists() else 0.0


def _dir_key(d: str) -> str:
    return os.path.normcase(os.path.abspath(str(d)))


def calibration_spend_dirs(recorded: list[str] | None, given: list[str] | None) -> list[str]:
    """The `--spend-dir` list of a calibration: recorded at the first start; a resume uses the recorded list (none
    given = the recorded one; a different list is refused)."""
    recorded, given = list(recorded or []), list(given or [])
    if given and {_dir_key(d) for d in given} != {_dir_key(d) for d in recorded}:
        raise SystemExit(f"--spend-dir {given} differs from the list recorded when this calibration started "
                         f"({recorded}); resume with the same list or none")
    return recorded


def check_freeze_spend_dirs(cal_dir: Path, given: list[str] | None) -> None:
    """Freeze must name every `--spend-dir` the calibration recorded (they share this model's cap)."""
    recorded = read_json(Path(cal_dir) / "freeze.json").get("spend_dirs") or []
    have = {_dir_key(d) for d in given or []}
    missing = [d for d in recorded if _dir_key(d) not in have]
    if missing:
        raise SystemExit(f"the calibration counted --spend-dir {missing} against this model's cap; freeze must pass "
                         "them too")


def other_spend_usd(spend_dirs: list[str] | None) -> dict[str, float]:
    """Booked USD of each `--spend-dir` ledger (calibration and freeze: other models that share this model's cap,
    e.g. the earlier OpenRouter model's calibration, D-020). A directory without spend.jsonl is refused."""
    out: dict[str, float] = {}
    for d in spend_dirs or []:
        if not (Path(d) / "spend.jsonl").is_file():
            raise SystemExit(f"--spend-dir {d}: no spend.jsonl there")
        out[str(d)] = ledger_booked_usd(Path(d))
    return out


def run_plan(rd: RunDir, ex: Executor, plan: list[tuple[str, dict, str, int]], budget_of, s: int, total: int,
             cap_usd: float | None, prior_per_episode: float, status_extra: dict,
             digest_every: int = DIGEST_EVERY_UNITS) -> tuple[str, int]:
    """Run the plan (grouped by unit) into rd.main; resume-safe. Returns (state, exit code): complete 0, paused 0,
    cap_reached 3, failed 2 (provider unreachable, circuit breaker, persistent rate limit, digest changed)."""
    done_keys = {r["key"] for r in read_jsonl(rd.main)}
    errors = sum(1 for r in read_jsonl(rd.main) if r["error"] is not None)
    started, done0 = time.time(), len(done_keys)
    rd.write_status("running", len(done_keys), total, errors, started, done0, **status_extra)
    groups: list[list[tuple[str, dict, str, int]]] = []
    for item in plan:
        if groups and groups[-1][0][1]["unit"] == item[1]["unit"] and groups[-1][0][0] == item[0]:
            groups[-1].append(item)
        else:
            groups.append([item])
    breaker = Breaker()

    def write(recs: list[dict]) -> None:
        nonlocal errors
        for rec in recs:
            common.append_jsonl(rd.main, rec)
            done_keys.add(rec["key"])
            errors += int(rec["error"] is not None)

    def stop(state: str, code: int, kind: str | None, message: str, unit: str | None, keep_pending: bool,
             **extra) -> tuple[str, int]:
        if keep_pending:
            write(breaker.flush())
        else:
            log_unrecorded(rd.log_error, breaker.flush(), kind or state)
        if kind:
            rd.log_error(kind, message, unit=unit)
        rd.write_status("paused" if state in ("paused", "cap_reached") else state, len(done_keys), total, errors,
                        started, done0, **extra, **status_extra)
        print(f"{state}: {message}", flush=True)
        return state, code

    def digest_ok() -> bool:
        try:
            now = ex.model_digest()
        except common.INFRA_ERRORS as err:
            rd.log_error("server_down", f"digest check failed: {err!r}")
            return False
        if now != ex.expected_digest:
            rd.log_error("digest_changed", f"model digest {now} != {ex.expected_digest}")
            return False
        return True

    stability_count = 0
    units_run = 0
    for group in groups:
        todo = [g for g in group if episode_key(g[0], g[1]["unit"], g[2]) not in done_keys]
        if not todo:
            continue
        unit = todo[0][1]["unit"]
        if rd.stop_requested():
            return stop("paused", 0, None, f"STOP file found at {len(done_keys)}/{total}", unit, True)
        if cap_usd is not None and ex.ledger is not None:
            need = est_unit_cost_usd(ex.ledger, len(done_keys), len(todo), prior_per_episode)
            if ex.ledger.booked_usd + need > cap_usd:
                return stop("cap_reached", 3, "cap_reached", f"booked {ex.ledger.booked_usd:.4f} USD + unit "
                            f"estimate {need:.4f} > cap {cap_usd:.2f} USD; stopped before unit", unit, True,
                            reason="cap_reached")
        if todo[0][0] == "stability" and ex.provider == "ollama":
            for _ in todo:
                if stability_count % 24 == 0:
                    common.ollama_unload(ex.model)  # fresh calls without cached prompt state
                stability_count += 1
        jobs = [(layer, u, arm, budget_of(u), s, order) for layer, u, arm, order in todo]
        try:
            recs = ex.many(jobs)
        except CapReached as err:
            return stop("cap_reached", 3, "cap_reached", repr(err), unit, True, reason="cap_reached")
        except RateLimited as err:
            return stop("failed", 2, "rate_limited", f"{err!r}; unit not recorded", unit, True, error=repr(err))
        if any(r["error"] is not None for r in recs) and not ex.alive():
            log_unrecorded(rd.log_error, [r for r in recs if r["error"] is not None], "provider unreachable")
            return stop("failed", 2, "server_down", "provider unreachable after a failed episode; unit not "
                        "recorded; resume with the same command", unit, False, error="provider unreachable")
        for i, rec in enumerate(recs):
            out, tripped = breaker.push(rec)
            write(out)
            if tripped:
                log_unrecorded(rd.log_error, recs[i + 1:], "circuit breaker")
                return stop("failed", 2, "circuit_breaker", f"{BREAKER_EPISODES} consecutive episodes ended in an "
                            "infrastructure error; not recorded; resume with the same command", unit, False,
                            error="circuit breaker")
        units_run += 1
        rd.write_status("running", len(done_keys), total, errors, started, done0, last=recs[-1]["key"],
                        **status_extra)
        if len(done_keys) % 24 < len(recs) or len(done_keys) == total:
            print(f"[{len(done_keys)}/{total}] errors={errors}", flush=True)
        if units_run % digest_every == 0 and not digest_ok():
            return stop("failed", 2, None, "model digest check failed (errors.jsonl)", unit, True,
                        error="digest check failed")
    write(breaker.flush())
    if units_run and not digest_ok():
        return stop("failed", 2, None, "model digest check failed (errors.jsonl)", None, True,
                    error="digest check failed")
    return "complete", 0


def summarize(records: list[dict]) -> dict:
    cells: dict[str, dict] = {}
    for r in records:
        k = f"{r['layer']}|{r['cohort']}|{r['arm']}"
        c = cells.setdefault(k, {"episodes": 0, "turns": 0, "syntax_turns": 0, "format_turns": 0, "infra_errors": 0})
        c["episodes"] += 1
        c["turns"] += r["metrics"]["turns"]
        c["syntax_turns"] += r["metrics"]["syntax_turns"]
        c["format_turns"] += r["metrics"]["format_turns"]
        c["infra_errors"] += int(r["error"] is not None)
    return dict(sorted(cells.items()))


def write_result(rd: RunDir, freeze: dict, records: list[dict], total: int, ledger: SpendLedger | None,
                 experiment_id: str, extra: dict, decision_note: str) -> dict:
    result = {
        "experiment_id": experiment_id, "model": freeze["model"], "model_digest": freeze.get("model_digest"),
        "parts": freeze["parts"], **extra, "episodes": len(records),
        "expected_episodes": total, "complete": len(records) == total,
        "provider_calls": sum(r["metrics"]["turns"] for r in records),
        "turns": sum(r["metrics"]["turns"] for r in records),
        "malformed": sum(r["metrics"]["format_turns"] for r in records),
        "invalid": sum(r["metrics"]["env_errors"] for r in records),
        "syntax_turns": sum(r["metrics"]["syntax_turns"] for r in records),
        "infra_errors": sum(1 for r in records if r["error"] is not None),
        "cost_usd": ledger.booked_usd if ledger else 0.0,
        "cells": summarize(records),
        "decision": None,
        "decision_note": decision_note,
        "hashes": {"main.jsonl": sha256_file(rd.main) if rd.main.exists() else None,
                   "spend.jsonl": sha256_file(rd.root / "spend.jsonl") if (rd.root / "spend.jsonl").exists()
                   else None},
    }
    common.write_json_atomic(rd.result, result)
    return result


# ------------------------------------------------------------------------------------------------ calibration

def solved_rate(records: list[dict], point_field: str, point: int, arm: str) -> float:
    """Solved share of the episodes that ended without an infrastructure error (errored ones are not unsolved)."""
    xs = [int(r["solved"]) for r in records if r[point_field] == point and r["arm"] == arm and r["error"] is None]
    return sum(xs) / len(xs) if xs else float("nan")


def infra_rate(records: list[dict], point_field: str, point: int) -> float:
    xs = [r for r in records if r[point_field] == point]
    return sum(1 for r in xs if r["error"] is not None) / len(xs) if xs else 0.0


@dataclass
class CalibrationSpec:
    """What an experiment's calibration evaluates. A *point* is one evaluated budget setting (NEWSTRUCT: the slack s;
    NOTE-CONTROL: the step budget); `point_field` is the record field that holds it."""
    experiment_id: str
    seed_prefix: str
    arms: tuple[str, ...]
    point_key: str  # result and status key of the chosen point ("s", "budget")
    point_field: str  # record field holding the evaluated point
    max_points: int
    next_point: Callable[[dict, list], int | None]
    choose: Callable[[dict], dict]  # -> {point_key: ..., "admitted": bool, ...}
    budget_of: Callable[[dict, int], int]
    layer_of: Callable[[int], str]
    rule: str
    prior_per_episode: float
    print_keys: tuple[str, ...]
    freeze_extra: dict = field(default_factory=dict)


def calibrate(args, mod, spec: CalibrationSpec) -> int:
    """The calibration loop shared by the runners. `mod` is the runner module: its `load_units`, `Context`,
    `load_config`, `snapshot`, `check_real_model_ready`, `Executor`, `run_plan` and `CONFIG_PATH` are looked up at
    call time.
    Exit 0: calibration.json written (outcome admitted / not_admitted); 2: failed (infrastructure errors above 2% at
    an evaluated point -> outcome measurement_problem; or run_plan stopped as failed); 3: API cap."""
    root = common.ROOT
    rd = RunDir(Path(args.root))
    units = mod.load_units(root)
    ctx = mod.Context(units)
    given_dirs = list(getattr(args, "spend_dir", None) or [])
    if not rd.freeze.exists():
        cfg = mod.load_config(root)
        snap = mod.snapshot(cfg, root)
        if is_fake(args.model):
            meta = {"model": args.model, "digest": None}
        else:
            meta = mod.check_real_model_ready(cfg, args.model, snap, root, need_frozen=False)
        if given_dirs and not is_api(provider_of(args.model, cfg)):
            raise SystemExit("--spend-dir applies to API models only")
        other_spend_usd(given_dirs)  # refuses a directory without spend.jsonl before anything is written
        rd.root.mkdir(parents=True, exist_ok=True)
        common.write_json_atomic(rd.freeze, {
            **snap, "kind": "calibration", "experiment_id": spec.experiment_id, "frozen_utc": utc(), "config": cfg,
            "model": args.model, "model_entry": model_config(cfg, args.model), "model_meta": meta,
            "seed_prefix": spec.seed_prefix, "arms": list(spec.arms), "spend_dirs": given_dirs, **spec.freeze_extra,
        })
    freeze = read_json(rd.freeze)
    cfg, model = freeze["config"], freeze["model"]
    if freeze.get("kind") != "calibration" or model != args.model:
        raise SystemExit(f"{rd.root} is not a calibration directory of {args.model}")
    current = mod.snapshot(cfg, root)
    if resume_hashes(current, mod.CONFIG_PATH) != resume_hashes(freeze, mod.CONFIG_PATH):
        changed = [k for k in resume_hashes(freeze, mod.CONFIG_PATH) if freeze["sha256"][k] != current["sha256"].get(k)]
        raise SystemExit(f"files changed since the calibration started: {changed}")
    if model_config(mod.load_config(root), model) != freeze.get("model_entry"):
        raise SystemExit(f"this model's own config entry changed since the calibration started ({model})")
    syntax_block, _ = prompt_settings(cfg)
    ledger = None
    cap = None
    if is_api(provider_of(model, cfg)):
        # the model's cap minus other ledgers that share it (--spend-dir); this ledger books the calibration
        spend_dirs = calibration_spend_dirs(freeze.get("spend_dirs"), given_dirs)
        cap = api_cap_usd(cfg, model) - sum(other_spend_usd(spend_dirs).values())
        ledger = SpendLedger(rd.root / "spend.jsonl", cap)
    ex = mod.Executor(ctx, cfg, model, syntax_block, rd, ledger, getattr(args, "client", None),
                      expected_digest=(freeze.get("model_meta") or {}).get("digest"))
    cal_units = units["calibration"]
    per_point = len(cal_units) * len(spec.arms)
    pf = spec.point_field
    rd.acquire()
    try:
        history: list[int] = []
        evaluated: dict[int, dict] = {}
        infra: dict[int, float] = {}
        while True:
            recs = read_jsonl(rd.main)
            for p in sorted({r[pf] for r in recs}, key=lambda x: [r[pf] for r in recs].index(x)):
                if p not in history and sum(1 for r in recs if r[pf] == p) == per_point:
                    history.append(p)
                    evaluated[p] = {a: solved_rate(recs, pf, p, a) for a in spec.arms}
                    infra[p] = infra_rate(recs, pf, p)
            if any(v > INFRA_MAX for v in infra.values()):
                break  # measurement problem: no admission verdict on these data
            p = spec.next_point(evaluated, history)
            if p is None:
                break
            plan = []
            pool = sorted(cal_units, key=lambda u: u["unit"])
            seeded(f"{spec.seed_prefix}:order:calibration").shuffle(pool)
            for u in pool:
                cells = list(spec.arms)
                seeded(f"{spec.seed_prefix}:cells:calibration:{u['unit']}").shuffle(cells)
                plan.extend((spec.layer_of(p), u, a, i) for i, a in enumerate(cells))
            state, code = mod.run_plan(rd, ex, plan, lambda u, p=p: spec.budget_of(u, p), p,
                                       len(plan) * spec.max_points, cap,
                                       est_usd_per_episode(cfg, model, spec.prior_per_episode),
                                       {"model": model, "phase": f"calibration {spec.point_key}={p}"})
            if state != "complete":
                return code
        recs = read_jsonl(rd.main)
        problem = {p: v for p, v in infra.items() if v > INFRA_MAX}
        if problem:
            choice = {"outcome": "measurement_problem",
                      **{k: None for k in spec.choose({}) if k != "outcome"}}
        else:
            choice = spec.choose(evaluated)
            choice = {"outcome": "admitted" if choice["admitted"] else "not_admitted", **choice}
        eph = wall_clock_eph(recs)
        mcfg = model_config(cfg, model) or {}
        planned = (mcfg.get("params") or {}).get("planned_episodes_per_hour")
        booked = ledger.booked_usd if ledger is not None else 0.0
        result = {
            "experiment_id": spec.experiment_id, "model": model, "evaluated_order": history,
            "rates": {str(p): evaluated[p] for p in history}, **choice,
            "infra_error_rate": {str(p): infra[p] for p in history},
            "rule": spec.rule,
            "episodes": len(recs), "infra_errors": sum(1 for r in recs if r["error"] is not None),
            "episodes_per_hour_wall_clock": eph, "planned_episodes_per_hour": planned,
            "replan_gate": (None if (eph is None or not planned) else
                            {"basis": "wall clock, first episode start to last episode end", "ratio": eph / planned,
                             "below_0.67": eph < REPLAN_FACTOR * planned}),
            "cost_usd": booked, "cost_usd_per_episode": booked / len(recs) if recs else 0.0,
            "cost_basis": "spend.jsonl booked amount (every billed attempt)" if ledger is not None else "local model",
            "main_sha256": sha256_file(rd.main) if rd.main.exists() else None, "utc": utc(),
        }
        common.write_json_atomic(rd.root / "calibration.json", result)
        if problem:
            rd.log_error("measurement_problem",
                         f"infrastructure errors above {INFRA_MAX:.0%} at {spec.point_key} = {problem}")
            rd.write_status("failed", len(recs), len(recs), result["infra_errors"], time.time(), 0, model=model,
                            outcome="measurement_problem", error="infrastructure errors above 2%")
            print(json.dumps({k: result[k] for k in ("model", "evaluated_order", "outcome", "infra_error_rate")}))
            return 2
        rd.write_status("done", len(recs), len(recs), result["infra_errors"], time.time(), 0, model=model,
                        outcome=result["outcome"], admitted=result["admitted"],
                        **{spec.point_key: result[spec.point_key]})
        print(json.dumps({k: result[k] for k in spec.print_keys}))
        return 0
    except KeyboardInterrupt:
        rd.write_status("paused", len(read_jsonl(rd.main)), 0, -1, time.time(), 0, model=model)
        return 130
    except Exception as err:  # noqa: BLE001 - recorded, then re-raised
        rd.log_error("runner_failure", repr(err))
        rd.write_status("failed", len(read_jsonl(rd.main)), 0, -1, time.time(), 0, model=model, error=repr(err))
        raise
    finally:
        rd.release()


def replan_refusal(cal: dict, planned, replan_note: str | None) -> str | None:
    """Standard section 7 re-planning gate at freeze: the refusal message, or None."""
    gate_ = cal.get("replan_gate")
    if planned and (gate_ is None or gate_["ratio"] < REPLAN_FACTOR) and not replan_note:
        return (f"re-planning gate (standard section 7): calibration throughput ratio "
                f"{None if gate_ is None else round(gate_['ratio'], 3)} < {REPLAN_FACTOR}; the owner "
                "decides on the new estimate; record it with --replan-accepted \"<note>\"")
    return None


# ------------------------------------------------------------------------------------------------ freeze checks

ROLES = ("primary", "secondary", "fallback_primary")


def frozen_parts(parts_arg: str, all_parts: tuple[str, ...]) -> list[str]:
    """The parts of one run directory, in the experiment's order. One directory per (experiment, model) holds all
    its parts, so the frozen set is a prefix of `all_parts` (A; A,B; A,B,stability): it always starts with A, whose
    completion gates B (standard section 5); the order given on the command line does not matter."""
    given = [p.strip() for p in parts_arg.split(",") if p.strip()]
    if not given or any(p not in all_parts for p in given) or len(set(given)) != len(given):
        raise SystemExit(f"--parts must name distinct parts of {all_parts}")
    parts = sorted(given, key=all_parts.index)
    if parts != list(all_parts[:len(parts)]):
        raise SystemExit(f"--parts {given}: one run directory per (experiment, model) holds all its parts, so the "
                         f"frozen parts start with part A and follow {all_parts} without gaps (standard section 5); "
                         "run them incrementally with `run --parts`")
    return parts


def in_parts_order(parts, all_parts: tuple[str, ...]) -> list[str]:
    """`parts` in the experiment's order (A, B, stability), whatever order they were given in."""
    return sorted(parts, key=all_parts.index)


def freeze_role(cfg: dict, model: str, role_arg: str | None, cal: dict | None, fallback_dirs: list[str],
                experiment_id: str) -> tuple[str, str]:
    """(role, reason) recorded in freeze.json; the analysis reads the role from there (standard section 7).
    Default: the config role (fakes: primary). `fallback_primary` (qwen2.5 when fewer than two primary models are
    admitted) needs this model's own calibration to show admission and at least one `--fallback-for` calibration
    directory of the same experiment in which a primary model was not admitted."""
    mcfg = model_config(cfg, model)
    cfg_role = (mcfg or {}).get("role") or ("primary" if is_fake(model) else None)
    role = role_arg or cfg_role
    if role not in ROLES:
        raise SystemExit(f"role {role!r} of {model} is not one of {ROLES}")
    if role == "primary" and cfg_role != "primary":
        raise SystemExit(f"{model} has config role {cfg_role}; it can be frozen as primary only as fallback_primary")
    if role != "fallback_primary":
        return role, ("config role" if role == cfg_role else f"--role {role} (config role {cfg_role})")
    if cfg_role == "primary" and not is_fake(model):
        raise SystemExit(f"{model} is a primary model; fallback_primary is for a secondary model")
    if cal is None or cal.get("admitted") is not True:
        raise SystemExit(f"fallback_primary needs this model's own calibration (--calibration) to show admission; "
                         f"got outcome {None if cal is None else cal.get('outcome')}")
    not_admitted = []
    for d in fallback_dirs:
        other = read_json(Path(d) / "calibration.json")
        ofreeze = read_json(Path(d) / "freeze.json")
        if other.get("experiment_id") != experiment_id or ofreeze.get("experiment_id") != experiment_id:
            raise SystemExit(f"--fallback-for {d} is not a calibration of {experiment_id}")
        otag = other["model"]
        orole = (model_config(cfg, otag) or {}).get("role") or ("primary" if is_fake(otag) else None)
        if orole != "primary":
            raise SystemExit(f"--fallback-for {d}: {otag} is not a primary model (config role {orole})")
        if other.get("outcome") != "not_admitted":
            raise SystemExit(f"--fallback-for {d}: {otag} has calibration outcome {other.get('outcome')}, not "
                             "not_admitted")
        not_admitted.append(otag)
    if not not_admitted:
        raise SystemExit("fallback_primary needs --fallback-for <calibration dir> of a primary model that was not "
                         "admitted (standard section 7)")
    return role, (f"fallback primary (standard section 7): primary model(s) {', '.join(sorted(not_admitted))} not "
                  f"admitted by calibration; {model} admitted")


DECISIONS_PATH = "registry/decisions.yaml"


def approved_decision(decision_id: str, experiment_id: str, root: Path) -> dict:
    """The record of an approved decision of `registry/decisions.yaml` whose refs include `experiment_id`."""
    import yaml
    data = yaml.safe_load((Path(root) / DECISIONS_PATH).read_text(encoding="utf-8")) or {}
    rec = next((d for d in data.get("decisions") or [] if d.get("id") == decision_id), None)
    if rec is None:
        raise SystemExit(f"--decision {decision_id}: no such decision in {DECISIONS_PATH}")
    if rec.get("status") != "approved":
        raise SystemExit(f"--decision {decision_id} has status {rec.get('status')!r}, not approved")
    if experiment_id not in (rec.get("refs") or []):
        raise SystemExit(f"--decision {decision_id} does not refer to {experiment_id} (refs {rec.get('refs')})")
    return {"id": decision_id, "status": rec["status"], "refs": list(rec.get("refs") or []),
            "decided_by": rec.get("decided_by"), "decided_at": str(rec.get("decided_at")), "source": DECISIONS_PATH}


def not_admitted_secondary(cal: dict, model: str, role: str, decision_id: str | None, point, point_key: str,
                           experiment_id: str, root: Path) -> dict:
    """Freeze of a model that calibration did not admit (e.g. Haiku in NEWSTRUCT, D-019): only as `secondary`, at one
    of the calibration's evaluated points, under an approved decision referring to the experiment. Returns the
    decision record for freeze.json."""
    if decision_id is None:
        raise SystemExit(f"{model} was not admitted by calibration (outcome {cal.get('outcome')}, protocol 3.4); a "
                         f"not_admitted model can run only as a secondary model with --role secondary "
                         f"--{point_key} <value> --decision <approved decision id>")
    if cal.get("outcome") != "not_admitted":
        raise SystemExit(f"{model}: calibration outcome {cal.get('outcome')!r}; only a not_admitted model can be "
                         "frozen under a decision")
    if role != "secondary":
        raise SystemExit(f"{model} was not admitted by calibration: role {role!r} refused, only secondary")
    if point is None or point not in (cal.get("evaluated_order") or []):
        raise SystemExit(f"--{point_key} {point} is not one of the calibration's evaluated values "
                         f"{cal.get('evaluated_order')}")
    return approved_decision(decision_id, experiment_id, root)


def calibration_mismatches(cal_freeze: dict, snap: dict, cfg: dict, model: str, point_param: str,
                           config_path: str) -> list[str]:
    """What differs between the calibration and this freeze: every pinned file and units file of the snapshot (not
    the config file itself, where other lanes fill their own calibrated values, and not the protocol and standard
    documents, which the run's own freeze locks), this model's own config entry (without the calibrated
    `params[point_param]`, filled after calibration) and `prompt.syntax_block`."""
    out = []
    if cal_freeze.get("kind") != "calibration":
        out.append("freeze.json of the calibration directory is not a calibration record")
    old = cal_freeze.get("sha256") or {}
    skip = {config_path, cfg.get("protocol"), cfg.get("standard")}
    for f in sorted(set(old) | set(snap["sha256"])):
        if f not in skip and old.get(f) != snap["sha256"].get(f):
            out.append(f)

    def entry(c: dict | None) -> dict | None:
        m = model_config(c, model) if c else None
        if m is None:
            return None
        m = json.loads(json.dumps(m))
        (m.get("params") or {}).pop(point_param, None)
        return m
    cal_cfg = cal_freeze.get("config")
    if cal_cfg is None:
        out.append("calibration freeze.json has no config")
    else:
        if entry(cal_cfg) != entry(cfg):
            out.append(f"config entry of {model}")
        if prompt_settings(cal_cfg)[0] != prompt_settings(cfg)[0]:
            out.append("prompt.syntax_block")
    return out


def check_calibration(cal_dir: Path, model: str, experiment_id: str, snap: dict, cfg: dict, point_param: str,
                      config_path: str) -> dict:
    """calibration.json of `cal_dir` after the consistency checks of freeze (refusal on any mismatch)."""
    cal = read_json(cal_dir / "calibration.json")
    cal_freeze = read_json(cal_dir / "freeze.json")
    if cal["model"] != model or cal_freeze.get("model") != model:
        raise SystemExit(f"calibration is for {cal['model']}, not {model}")
    if cal.get("experiment_id", experiment_id) != experiment_id or cal_freeze.get("experiment_id") != experiment_id:
        raise SystemExit(f"{cal_dir} is not a calibration of {experiment_id}")
    bad = calibration_mismatches(cal_freeze, snap, cfg, model, point_param, config_path)
    if bad:
        raise SystemExit(f"changed since the calibration: {bad}")
    return cal


def lab_form_cap(cfg: dict, model: str, calibration_dir: str, spend_dirs: list[str]) -> float:
    """Lab episode form, API lane: the model's cap (`api_cap_usd`) minus what the calibration ledger and every
    `--spend-dir` ledger booked. Budgets across --out directories belong to the lab coordinator; these arguments let it pass the other
    ledgers of the same (experiment, model)."""
    booked = ledger_booked_usd(Path(calibration_dir)) if calibration_dir else 0.0
    booked += sum(ledger_booked_usd(Path(d)) for d in spend_dirs or [])
    return api_cap_usd(cfg, model) - booked


# ------------------------------------------------------------------------------------------------ run, lab form

def cmd_run(args, mod) -> int:
    """`run --root`: the shared run command. `mod` supplies `snapshot`, `load_units`, `schedule`, `part_of`,
    `Context`, `Executor`, `run_plan`, `write_result`, `run_budget(freeze) -> (budget_of, point)` and
    `EST_USD_PER_EPISODE` (looked up at call time)."""
    root = common.ROOT
    rd = RunDir(Path(args.root))
    freeze = read_json(rd.freeze)
    if freeze.get("kind") != "run":
        raise SystemExit("not a run directory (use calibrate for calibration directories)")
    cfg, model = freeze["config"], freeze["model"]
    current = mod.snapshot(cfg, root)
    if current["sha256"] != freeze["sha256"]:
        changed = [k for k in freeze["sha256"] if freeze["sha256"][k] != current["sha256"].get(k)]
        raise SystemExit(f"frozen files changed since freeze: {changed}")
    if freeze["provider"] == "ollama":
        meta = common.ollama_metadata(model)
        if meta["digest"] != freeze["model_digest"]:
            raise SystemExit(f"model digest changed: {meta['digest']} != {freeze['model_digest']}")
    only = [p.strip() for p in (args.parts or "").split(",") if p.strip()]
    if any(p not in freeze["parts"] for p in only):
        raise SystemExit(f"--parts {only} is not a subset of the frozen parts {freeze['parts']}")
    units = mod.load_units(root)
    full_plan = mod.schedule(units, freeze["parts"])
    total = len(full_plan)
    plan = [x for x in full_plan if not only or mod.part_of(x[0], x[1]) in only]
    if only and "B" in only and "A" not in only:
        have = {r["key"] for r in read_jsonl(rd.main)}
        if any(episode_key(lay, u["unit"], a) not in have for lay, u, a, _o in full_plan
               if mod.part_of(lay, u) == "A"):
            raise SystemExit("part B starts only after this model's part A is complete in this run directory "
                             "(standard section 5)")
    ctx = mod.Context(units)
    ledger = None
    if is_api(freeze["provider"]):
        # cap = usd_max - calibration ledger (fixed at freeze); this ledger books the run's own attempts
        ledger = SpendLedger(rd.root / "spend.jsonl", float(freeze["api_cap_usd"]))
    ex = mod.Executor(ctx, cfg, model, bool(freeze["syntax_block"]), rd, ledger, getattr(args, "client", None),
                      expected_digest=freeze.get("model_digest"))
    budget_of, point = mod.run_budget(freeze)
    rd.acquire()
    if current["frozen_commit"] != freeze["frozen_commit"]:
        rd.log_error("deviation", f"HEAD {current['frozen_commit']} differs from frozen commit "
                                  f"{freeze['frozen_commit']}; frozen files unchanged")
    try:
        state, code = mod.run_plan(rd, ex, plan, budget_of, point, total, freeze.get("api_cap_usd"),
                                   freeze.get("api_cost_per_episode_usd", mod.EST_USD_PER_EPISODE), {"model": model})
        if state != "complete":
            return code
        records = read_jsonl(rd.main)
        mod.write_result(rd, freeze, records, total, ledger)
        status = read_json(rd.status)  # keep the measured throughput of this invocation
        status.update(state="done" if len(records) == total else "paused", done=len(records), heartbeat_at=utc(),
                      parts_run=only or freeze["parts"])
        common.write_json_atomic(rd.status, status)
        return 0
    except KeyboardInterrupt:
        rd.write_status("paused", len(read_jsonl(rd.main)), total, -1, time.time(), 0, model=model)
        return 130
    except Exception as err:  # noqa: BLE001 - recorded, then re-raised
        rd.log_error("runner_failure", repr(err))
        rd.write_status("failed", len(read_jsonl(rd.main)), total, -1, time.time(), 0, model=model, error=repr(err))
        raise
    finally:
        rd.release()


def run_batch(out: Path, ex: Executor, groups: list[list[tuple[str, dict, str]]], budget_of, point: int,
              ledger: SpendLedger | None, cap: float | None, prior_per_episode: float, done: int) -> int:
    """The lab episode form's loop over unit groups (same rules as `run`): API cap checked before each unit (exit
    3); circuit breaker (exit 2, the held-back episodes not recorded, logged in errors.jsonl next to `out`);
    persistent rate limit (exit 2)."""
    def log(kind: str, message: str, unit: str | None = None, **extra) -> None:
        common.append_jsonl(out.with_name("errors.jsonl"), {"utc": utc(), "kind": kind, "unit": unit,
                                                            "message": message, **extra})
    breaker = Breaker()
    for group in groups:
        u = group[0][1]
        if ledger is not None:
            need = est_unit_cost_usd(ledger, done, len(group), prior_per_episode)
            if ledger.booked_usd + need > cap:
                for r in breaker.flush():
                    common.append_jsonl(out, r)
                log("cap_reached", f"booked {ledger.booked_usd:.4f} USD + unit estimate {need:.4f} > cap "
                                   f"{cap:.2f} USD; stopped before unit", unit=u["unit"])
                return 3
        for layer, unit, arm in group:
            try:
                rec = ex.one(layer, unit, arm, budget_of(unit), point, 0)
            except CapReached as err:
                for r in breaker.flush():
                    common.append_jsonl(out, r)
                log("cap_reached", repr(err), unit=unit["unit"])
                return 3
            except RateLimited as err:
                log_unrecorded(log, breaker.flush(), "rate limited")
                log("rate_limited", repr(err), unit=unit["unit"])
                return 2
            ready, tripped = breaker.push(rec)
            for r in ready:
                common.append_jsonl(out, r)
                done += 1
            if tripped:
                log_unrecorded(log, breaker.flush(), "circuit breaker")
                log("circuit_breaker", f"{BREAKER_EPISODES} consecutive episodes ended in an infrastructure error; "
                                       "not recorded", unit=unit["unit"])
                return 2
    for r in breaker.flush():
        common.append_jsonl(out, r)
    return 0


def batch_groups(batch: Path, index: dict, have: set[str]) -> list[list[tuple[str, dict, str]]]:
    """Lab batch lines (unit, task, arm, seed) not yet in `have`, grouped by consecutive (layer, unit)."""
    groups: list[list[tuple[str, dict, str]]] = []
    for line in Path(batch).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        job = json.loads(line)
        layer = job.get("task") or "main"
        unit = index[(layer, job["unit"])]
        if episode_key(layer, unit["unit"], job["arm"]) in have:
            continue
        if groups and groups[-1][0][1]["unit"] == unit["unit"] and groups[-1][0][0] == layer:
            groups[-1].append((layer, unit, job["arm"]))
        else:
            groups.append([(layer, unit, job["arm"])])
    return groups
