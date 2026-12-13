"""OpenRouter provider of the API lane. The approved models are the rows of `MODELS` (model -> provider pin,
quantization, pinned fallback prices, endpoints URL, decision): Mistral Nemo (`mistralai/mistral-nemo`, D-018; not
admitted by calibration, kept for the record) and Mistral Small 3.2 (`mistralai/mistral-small-3.2-24b-instruct`,
D-020), both pinned to DeepInfra fp8 for SCOMP-PROBE-NEWSTRUCT (one OpenRouter cap of 5 USD, separate from the Haiku
cap). Any other model is refused.

One call = one POST to the chat completions endpoint with the episode loop's Ollama payload translated field for
field: the same messages, temperature 0, the same per-call step seed and max_tokens = num_predict (1024); JSON-schema
output with the frozen action schema; the provider pinned (DeepInfra only, fp8, no fallbacks, required parameters);
usage accounting included. The answer must come from the pinned provider and from the requested model, otherwise the
run stops
(`ModelMismatch`, validity, standard section 8). The
pin names the provider and the quantization only, so OpenRouter may route to a variant of that endpoint with another
price (DeepInfra fp8 "flex" for Mistral Small); the cost booked is the response's own `usage.cost`. Calls are not reproducible call for call across providers or
provider updates; the seed is passed for the provider's own determinism only.

Ledger and call rules follow the Haiku provider of `scomp.runners.lab`: one ledger reserve per HTTP attempt (an
upper bound: every body byte as one input token at the pinned input price, plus max_tokens at the output price, plus
a margin), settled with the actual cost: `usage.cost` (OpenRouter credits, USD) when present, else the model's pinned
prices (Nemo 0.029 / 0.03, Small 0.075 / 0.20 USD per million input / output tokens); the ledger records which
(`usage.cost_source`). At least 0.40 s
between request starts; timeout 65 s; HTTP 429, 502 and 503 retried here with back-off (four attempts in all), not
infrastructure errors (persisting: `RateLimited`, the run stops as failed); 429 is booked at 0, 502 / 503 at the
reserve (the upstream provider may have billed); 400 / 401 / 403 / 404 are booked at 0 and raised as an
infrastructure error of the episode; 402 (insufficient credit) is booked at 0 and stops the run cleanly like the cap
(`CreditExhausted`, never retried); a timeout, a connection error or any other status is booked at the reserve and
raised as an infrastructure error. The API key comes from the environment (`OPENROUTER_API_KEY`) and is never
logged. Standard library only; `transport`, `clock` and `sleep` are injectable (offline tests).
"""
from __future__ import annotations

import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable

from scomp.runners.lab import CapReached, ModelMismatch, ProviderError, RateLimited, SpendLedger

CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS_URL = "https://openrouter.ai/api/v1/models"


@dataclass(frozen=True)
class Model:
    """One approved OpenRouter model: the provider pin and the fallback prices (nano-USD per token)."""
    model: str
    provider: str
    quantization: str
    price_in_nano: int
    price_out_nano: int
    decision: str

    @property
    def endpoints_url(self) -> str:
        return f"{MODELS_URL}/{self.model}/endpoints"

    @property
    def provider_pin(self) -> dict:
        return {"order": [self.provider], "only": [self.provider], "quantizations": [self.quantization],
                "allow_fallbacks": False, "require_parameters": True}


NEMO_MODEL = "mistralai/mistral-nemo"
SMALL_MODEL = "mistralai/mistral-small-3.2-24b-instruct"
MODELS = {  # prices as listed by OpenRouter for DeepInfra fp8 on 2026-12-06
    NEMO_MODEL: Model(NEMO_MODEL, "DeepInfra", "fp8", 29, 30, "D-018"),  # not admitted (calibration -v2); record
    SMALL_MODEL: Model(SMALL_MODEL, "DeepInfra", "fp8", 75, 200, "D-020"),
}
RESERVE_MARGIN_NANO = 100_000
TIMEOUT_S = 65.0
ATTEMPTS = 4
RETRY_STATUS = (429, 502, 503)
NO_CHARGE_STATUS = (400, 401, 402, 403, 404, 429)
KEY_ENV = "OPENROUTER_API_KEY"

# transport(method, url, headers, body or None, timeout) -> (status, headers, body bytes); raises on a timeout or a
# connection failure
Transport = Callable[[str, str, dict, "bytes | None", float], "tuple[int, dict, bytes]"]


class CreditExhausted(CapReached):
    """HTTP 402: the OpenRouter credit is exhausted; the run stops cleanly like at the cap (not retried)."""


def urllib_transport(method: str, url: str, headers: dict, body: bytes | None, timeout: float):
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https URLs
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers or {}), err.read()


def spec(model: str) -> Model:
    """The approved row of `model`; any other model is refused."""
    if model not in MODELS:
        raise SystemExit(f"{model!r} is not approved on the OpenRouter lane; approved: "
                         + ", ".join(f"{m.model} ({m.decision})" for m in MODELS.values()))
    return MODELS[model]


def charge(m: Model, usage: dict) -> tuple[int, str]:
    """(nano-USD, source): `usage.cost` (USD credits) when present, else the model's pinned prices."""
    cost = usage.get("cost")
    if isinstance(cost, (int, float)):
        return int(round(cost * 1_000_000_000)), "usage.cost"
    return (m.price_in_nano * int(usage.get("prompt_tokens") or 0)
            + m.price_out_nano * int(usage.get("completion_tokens") or 0)), "pinned_prices"


def request(payload: dict) -> dict:
    """The request body for one call of the episode loop's (Ollama) payload."""
    m = spec(payload["model"])
    opts = payload["options"]
    return {
        "model": m.model,
        "messages": payload["messages"],
        "temperature": opts["temperature"],
        "seed": opts["seed"],
        "max_tokens": opts["num_predict"],
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "action", "strict": True, "schema": payload["format"]}},
        "provider": m.provider_pin,
        "usage": {"include": True},
    }


def reserve_nano(model: str, body: bytes, max_tokens: int) -> int:
    """Upper bound of one attempt: every body byte as an input token, plus max_tokens, at the pinned prices."""
    m = spec(model)
    return m.price_in_nano * len(body) + m.price_out_nano * max_tokens + RESERVE_MARGIN_NANO


class OpenRouterChat:
    """Chat function of one approved model on OpenRouter (see the module docstring)."""

    spacing_s = 0.40

    def __init__(self, model: str, ledger: SpendLedger, transport: Transport | None = None,
                 api_key: str | None = None) -> None:
        self.spec = spec(model)
        key = api_key if api_key is not None else os.environ.get(KEY_ENV, "")
        if not key:
            raise SystemExit(f"{KEY_ENV} is not set (the OpenRouter lane needs it; see .env.example)")
        self._headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        self.transport = transport or urllib_transport
        self.ledger = ledger
        self.local = threading.local()
        self.gate = threading.Lock()
        self.next_request = 0.0
        self.clock = time.monotonic
        self.sleep = time.sleep

    def __repr__(self) -> str:  # never show the key
        return f"OpenRouterChat(model={self.spec.model!r})"

    def for_unit(self, unit: str) -> "OpenRouterChat":
        self.local.unit = unit
        return self

    def _slot(self, unit: str, reserve: int) -> int:
        """Wait for the request gate, then reserve (CapReached propagates before any HTTP call)."""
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
        m = self.spec
        if payload["model"] != m.model:
            raise ValueError(f"this chat serves {m.model}, not {payload['model']!r}")
        req = request(payload)
        body = json.dumps(req, ensure_ascii=False).encode("utf-8")
        reserve = reserve_nano(m.model, body, req["max_tokens"])
        last = None
        for attempt in range(ATTEMPTS):
            call = self._slot(unit, reserve)
            started = time.monotonic_ns()
            status, headers, raw, failure = None, {}, b"", None
            try:
                status, headers, raw = self.transport("POST", CHAT_URL, self._headers, body, TIMEOUT_S)
            except (TimeoutError, socket.timeout, urllib.error.URLError, OSError) as err:
                failure = ProviderError(f"OpenRouter request failed: {type(err).__name__}: {err}")
            data, usage, booked, source = None, None, None, None
            if failure is None and status == 200:
                try:
                    data = json.loads(raw.decode("utf-8"))
                except ValueError:
                    failure = ProviderError("OpenRouter answered 200 with a body that is not JSON")
                if data is not None and not isinstance(data, dict):
                    data, failure = None, ProviderError("OpenRouter answered 200 with a body that is not an object")
                if data is not None:
                    usage = dict(data.get("usage") or {})
                    if usage:
                        booked, source = charge(m, usage)
                        usage["cost_source"] = source
                    else:  # usage accounting was requested; without it the cost is unknown: book the reserve
                        failure = ProviderError("OpenRouter answered 200 without usage")
                    if not data.get("choices"):
                        failure = ProviderError(f"OpenRouter answered 200 without choices: {data.get('error')!r}")
            elif failure is None:
                failure = ProviderError(f"OpenRouter HTTP {status}: {raw[:300].decode('utf-8', 'replace')}")
            if booked is None:
                booked = 0 if status in NO_CHARGE_STATUS else None  # None: book the reserve (may have been billed)
            error = None if failure is None else str(failure)
            if failure is None and booked > reserve:
                error = "provider usage exceeded the reservation"
            self.ledger.settle(call, unit, booked, usage, error, status=status,
                               response_id=(data or {}).get("id") if isinstance(data, dict) else None)
            if status == 402:
                raise CreditExhausted(f"OpenRouter credit exhausted (HTTP 402): {raw[:200].decode('utf-8', 'replace')}")
            if status in RETRY_STATUS:
                header = str(headers.get("retry-after") or headers.get("Retry-After") or "")
                delay = (max(2 ** (attempt + 1), min(30, int(header))) if header.isdecimal() else 2 ** (attempt + 1))
                with self.gate:
                    self.next_request = max(self.next_request, self.clock() + delay)
                last = status
                continue
            if failure is not None:
                raise failure
            served_by = data.get("provider")
            if served_by != m.provider or data.get("model") != m.model:
                raise ModelMismatch(f"OpenRouter answered with model {data.get('model')!r} from provider "
                                    f"{served_by!r}; pinned {m.model!r} from {m.provider!r}")
            if error is not None:
                raise ProviderError(error)
            choice = data["choices"][0]
            finish = choice.get("finish_reason")
            details = usage.get("prompt_tokens_details") or {}
            return {
                "done": True, "message": {"content": (choice.get("message") or {}).get("content") or ""},
                "done_reason": "length" if finish == "length" else finish,
                "prompt_eval_count": usage.get("prompt_tokens"),
                "prompt_eval_cached_count": details.get("cached_tokens") or 0,
                "eval_count": usage.get("completion_tokens"), "total_duration": time.monotonic_ns() - started,
                "cost_nano": booked, "response_id": data.get("id"), "served_by": served_by,
            }
        raise RateLimited(f"HTTP {last} persisted after {ATTEMPTS} attempts")

    def alive(self) -> bool:
        """GET the model's endpoint list (no spending)."""
        try:
            status, _h, _b = self.transport("GET", self.spec.endpoints_url, self._headers, None, 10.0)
            return status == 200
        except (TimeoutError, socket.timeout, urllib.error.URLError, OSError):
            return False


def model_meta(model: str) -> dict:
    """Model metadata recorded at calibration and freeze (no call)."""
    m = spec(model)
    return {"model": m.model, "digest": None, "api": "openrouter", "provider_pin": m.provider_pin,
            "prices_nano_per_token": {"input": m.price_in_nano, "output": m.price_out_nano},
            "decision": m.decision}

