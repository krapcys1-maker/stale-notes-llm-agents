"""Claude Haiku chat of SCOMP-NEWSTRUCT-CONFIRM-V2: `lab.HaikuChat` with two changes, nothing else.

1. Output limit. `max_tokens` is 8192 instead of 2048 (protocol docs/protocols/SCOMP-NEWSTRUCT-CONFIRM-V2.md section 4).
   In the v1 run 1.96 % of the turns stopped at the 2048-token limit, almost all inside adaptive thinking, and the cut
   JSON counted as a format failure. The request timeout is raised with it (65 s -> 150 s: 8192 tokens at the measured
   170-240 tokens/s take 34-48 s) and the ledger's reserve is computed for the new limit.
2. Prompt caching. `cache_control` {"type": "ephemeral"} is added to the system block and to the last content block of
   the last message (the stable prefix of every turn of an episode: the system prompt, the first user turn and all earlier
   turns). The text of every prompt is byte-identical to v1's; only its container changes (a string becomes a one-block
   list). `uncached(request)` undoes the change and is what the offline test compares with `lab.HaikuChat.request`.

Everything else is `lab.HaikuChat`, which is a pinned file of frozen experiments and is not edited: model id, adaptive
thinking, effort medium, JSON-schema output, no temperature and no seed, the 48,000-byte body bound (checked on the
uncached request, so the same requests are refused), at least 0.40 s between request starts, no SDK retries, HTTP 429
retried with back-off and booked at 0, every other failure booked at its reserve, one ledger reserve per HTTP attempt
(`lab.haiku_charge` prices cache creation at twice and cache reads at a tenth of the input rate). `__call__` below is
the body of `lab.HaikuChat.__call__` with the three marked lines changed.
"""
from __future__ import annotations

import copy
import time

from scomp.runners import common, lab

V2_MAX_TOKENS = 8192
V2_TIMEOUT_S = 150.0
CACHE_CONTROL = {"type": "ephemeral"}


def cached(request: dict) -> dict:
    """The v1 request (`lab.HaikuChat.request`) with `cache_control` on the system block and on the last block of the
    last message, and the v2 output limit. The input is not modified."""
    req = copy.deepcopy(request)
    req["max_tokens"] = V2_MAX_TOKENS
    req["system"] = [{"type": "text", "text": request["system"], "cache_control": dict(CACHE_CONTROL)}]
    last = req["messages"][-1]
    last["content"] = [{"type": "text", "text": request["messages"][-1]["content"],
                        "cache_control": dict(CACHE_CONTROL)}]
    return req


def uncached(req: dict) -> dict:
    """Inverse of `cached` (with the v1 output limit): the request as `lab.HaikuChat.request` builds it."""
    out = copy.deepcopy(req)
    out["max_tokens"] = lab.HAIKU_MAX_TOKENS
    (block,) = out["system"]
    assert set(block) == {"type", "text", "cache_control"} and block["type"] == "text"
    out["system"] = block["text"]
    last = out["messages"][-1]
    (block,) = last["content"]
    assert set(block) == {"type", "text", "cache_control"} and block["type"] == "text"
    last["content"] = block["text"]
    return out


class HaikuChatV2(lab.HaikuChat):
    """`lab.HaikuChat` with prompt caching and the v2 output limit (module docstring)."""

    def __init__(self, ledger: lab.SpendLedger, client=None) -> None:
        if client is None:
            import anthropic
            client = anthropic.Anthropic(max_retries=0, timeout=V2_TIMEOUT_S)  # V2: timeout
        super().__init__(ledger, client)

    @staticmethod
    def request(payload: dict) -> dict:
        return cached(lab.HaikuChat.request(payload))

    def __call__(self, payload: dict) -> dict:
        unit = getattr(self.local, "unit", "")
        req = self.request(payload)
        encoded = common.canonical_json(uncached(req))  # V2: the bound is checked on the v1 request
        if len(encoded) > lab.HAIKU_MAX_BODY:
            raise lab.BodyTooLarge(f"request body {len(encoded)} bytes > {lab.HAIKU_MAX_BODY}")
        reserve = 1_000 * (len(encoded) + 6000) + 2_500 * V2_MAX_TOKENS  # V2: reserve for the new output limit
        for attempt in range(lab.HAIKU_ATTEMPTS):
            call = self._slot(unit, reserve)
            started = time.monotonic_ns()
            reply, usage, status, failure, delay = None, None, None, None, 0.0
            try:
                reply = self.client.messages.create(**req)
                status = 200
                usage = lab._usage_dict(reply.usage)
            except Exception as err:  # noqa: BLE001 - booked, then re-raised or retried below
                failure = err
                status = getattr(err, "status_code", None)
                if status == 429:
                    headers = getattr(getattr(err, "response", None), "headers", None) or {}
                    header = str(headers.get("retry-after", ""))
                    delay = (max(2 ** (attempt + 1), min(30, int(header))) if header.isdecimal()
                             else 2 ** (attempt + 1))
            if usage is not None:
                booked = lab.haiku_charge(usage)
            else:
                booked = 0 if status in lab.NO_CHARGE_STATUS else None
            error = None if failure is None else repr(failure)
            if failure is None and booked > reserve:
                error = "provider usage exceeded the reservation"
            self.ledger.settle(call, unit, booked, usage, error, status=status,
                               response_id=getattr(reply, "id", None) if reply is not None else None)
            if delay:
                with self.gate:
                    self.next_request = max(self.next_request, self.clock() + delay)
            if failure is None:
                if reply.model != lab.HAIKU_MODEL:
                    raise lab.ModelMismatch(f"provider answered with {reply.model!r}")
                if error is not None:
                    raise lab.ProviderError(error)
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
        raise lab.RateLimited(f"HTTP 429 persisted after {lab.HAIKU_ATTEMPTS} attempts")
