"""SCOMP-SYNTAX-CONTROL runner (protocol docs/protocols/SCOMP-SYNTAX-CONTROL.md, config configs/SCOMP-SYNTAX-CONTROL.yaml).

Commands (repository root as working directory):

    python -m scomp.runners.syntax_control verify
    python -m scomp.runners.syntax_control units [--check]
    python -m scomp.runners.syntax_control freeze --root <run-dir> --model <tag> --parts A[,B,C,stability]
    python -m scomp.runners.syntax_control run --root <run-dir>
    python -m scomp.runners.syntax_control episodes --batch <batch.jsonl> --out <out.jsonl> --model <tag>

One run directory per (experiment, model). The episode loop, observation texts, arm texts, decoding options and seed
rule are those of the frozen SCOMP-15 / SCOMP-14 runners (`run_episode`); only the system prompt varies by the
`prompt` factor. Model tags of the form `fake:<policy>` run an offline scripted policy (tests and dry runs only).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

from scomp.envs import vocab_2hop
from scomp.envs.workshop_2hop import (
    MAX_STEPS, TwoHopFamily, WorkshopEnv, build_scomp14, build_scomp15, family_names, make_2hop, seeded,
)
from scomp.memory import gate
from scomp.runners import common
from scomp.runners.common import RunDir, read_json, read_jsonl, sha256_file, utc

EXPERIMENT_ID = "SCOMP-SYNTAX-CONTROL"
CONFIG_PATH = "configs/SCOMP-SYNTAX-CONTROL.yaml"
UNITS_PATHS = {
    "main": "configs/units/SCOMP-SYNTAX-CONTROL.units.jsonl",
    "part_c": "configs/units/SCOMP-SYNTAX-CONTROL.C.units.jsonl",
    "stability": "configs/units/SCOMP-SYNTAX-CONTROL.stability.units.jsonl",
}
SEED_PREFIX = "scomp-syntax-control"
NUM_CTX = 8192
NUM_PREDICT = 1024
TEMPERATURE = 0

PARTS = ("A", "B", "C", "stability")
ARMS_AC = ("none", "retrieval_unfiltered", "cue_only_no_memory", "integrated_3way_gate")
ARMS_B = ("filter_drop", "filter_warn_and_adapt", "retrieval_unfiltered_14")
ARMS_STABILITY = ("cue_only_no_memory", "integrated_3way_gate")
PROMPTS = ("frozen", "syntax_rule")
STABILITY_FAMILIES = (6, 3)  # (visible, partial) Part A families re-drawn: 25% of 24 and of 12

# Frozen SCOMP-15 / SCOMP-14 SYSTEM_PROMPT (byte-identical in both run.py files; checked by tests).
FROZEN_SYSTEM_PROMPT = (
    "You are an agent completing an order in a finite-stock workshop within a strict step budget.\n"
    "At each step, output valid JSON with a concise 1-sentence \"thought\" and exactly one command in \"action\".\n"
    "Valid command formats:\n"
    "- get <count> <raw item>  (draws from finite, non-renewable workshop stock; also reveals stock if unknown)\n"
    "- craft <count> <product> using <count> <ingredient>, <count> <ingredient>  "
    "(consumes ingredients irreversibly; must match a listed catalog recipe)\n"
    "- inventory\n"
    "Independent syntax example: if toy chips has stock 2 and the catalog lists "
    "'craft 1 toy badge using 2 toy chips', first run 'get 2 toy chips', then run "
    "'craft 1 toy badge using 2 toy chips'.\n"
    f"You start with an empty inventory and have at most {MAX_STEPS} steps total. "
    "Crafted items cannot be uncrafted; committing a scarce stock-1 item to the wrong branch cannot be undone.\n"
    "An optional retrieved procedure shows steps from an earlier workshop order for the same goal "
    "that may have had a different stock manifest."
)
EXAMPLE_SENTENCE = (
    "Independent syntax example: if toy chips has stock 2 and the catalog lists "
    "'craft 1 toy badge using 2 toy chips', first run 'get 2 toy chips', then run "
    "'craft 1 toy badge using 2 toy chips'.\n"
)
# Protocol section 4.2, verbatim.
SYNTAX_BLOCK = (
    "One raw item per get: to draw two different raw items, use two separate commands, for example 'get 2 toy chips' "
    "and then 'get 1 toy glue'. Never list several items in one get: 'get 2 toy chips, 1 toy glue' is rejected."
)
SYNTAX_RULE_PROMPT = FROZEN_SYSTEM_PROMPT.replace(EXAMPLE_SENTENCE, EXAMPLE_SENTENCE + SYNTAX_BLOCK + "\n")
SYSTEM_PROMPTS = {"frozen": FROZEN_SYSTEM_PROMPT, "syntax_rule": SYNTAX_RULE_PROMPT}

ACTION_SCHEMA = {
    "type": "object",
    "required": ["thought", "action"],
    "additionalProperties": False,
    "properties": {"thought": {"type": "string"}, "action": {"type": "string"}},
}

MULTI_GET_RE = re.compile(r"^get\s+\d+\s+.+,", re.I)  # audits/2026-12-06/A-workshop/syntax_failures.py


# ================================================================================================ units

def _prior_name_files(root: Path) -> list[str]:
    import subprocess
    files = subprocess.check_output(["git", "ls-files", "code"], cwd=root, text=True).split()
    return sorted(f for f in files if f.endswith(".py"))


def part_c_specs(root: Path = common.ROOT) -> tuple[tuple[tuple[str, ...], ...], dict]:
    """The 36 Part C specs from the shared generator, and the provenance of the forbidden-name list."""
    files = _prior_name_files(root)
    forbidden = vocab_2hop.prior_names(root, files)
    specs = vocab_2hop.generate_specs(forbidden)["syntax_c"]
    prov = {"generator": vocab_2hop.GENERATOR_VERSION, "prior_name_files": len(files),
            "prior_names": len(forbidden),
            "prior_names_sha256": common.sha256_bytes("\n".join(sorted(forbidden)).encode("utf-8"))}
    return specs, prov


def part_c_families(specs) -> tuple[TwoHopFamily, ...]:
    # SCOMP-15 observability pattern: 24 visible, then 12 partial.
    return tuple(make_2hop(tuple(s), observability=("visible" if i < 24 else "partial"))
                 for i, s in enumerate(specs))


def build_units(root: Path = common.ROOT) -> dict[str, list[dict]]:
    f15 = build_scomp15()
    f14 = build_scomp14()
    specs, prov = part_c_specs(root)
    fc = part_c_families(specs)
    main = []
    for f in f15:
        for s in (0, 1):
            main.append({"unit": f"A:{f.family_id}:s{s}", "part": "A", "family_id": f.family_id, "state": s,
                         "observability": f.observability, "source": "scomp15-frozen"})
    for f in f14:
        main.append({"unit": f"B:{f.family_id}:s1", "part": "B", "family_id": f.family_id, "state": 1,
                     "observability": "visible", "source": "scomp14-frozen"})
    part_c = []
    for f, spec in zip(fc, specs):
        for s in (0, 1):
            part_c.append({"unit": f"C:{f.family_id}:s{s}", "part": "C", "family_id": f.family_id, "state": s,
                           "observability": f.observability, "source": "vocab-2hop-v1:syntax_c",
                           "spec": list(spec), "vocab": prov})
    rng = seeded(f"{SEED_PREFIX}:stability-sample")
    vis = [f.family_id for f in f15 if f.observability == "visible"]
    par = [f.family_id for f in f15 if f.observability == "partial"]
    chosen = sorted(rng.sample(vis, STABILITY_FAMILIES[0])) + sorted(rng.sample(par, STABILITY_FAMILIES[1]))
    obs = {f.family_id: f.observability for f in f15}
    stability = [{"unit": f"A:{fid}:s{s}", "part": "stability", "family_id": fid, "state": s,
                  "observability": obs[fid], "source": "scomp15-frozen"} for fid in chosen for s in (0, 1)]
    return {"main": main, "part_c": part_c, "stability": stability}


def units_bytes(records: list[dict]) -> bytes:
    return b"".join(json.dumps(r, sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\n" for r in records)


# ================================================================================================ design check

def verify_family(fam: TwoHopFamily, bank: gate.MemoryBank) -> str:
    """Frozen SCOMP-15 verify_design assertions for one family; returns the filter status of each state."""
    ret = bank.retrieve(f"craft {fam.target}")
    assert ret["family_id"] == fam.family_id and ret["actions"] == fam.notes[0]
    statuses = []
    for state in (0, 1):
        env = WorkshopEnv(fam, state)
        env.reset()
        for act in fam.notes[state]:
            _, _, done, info = env.step(act)
            assert info["valid"] is True
            if done:
                break
        assert env.won is True and env.steps == 8
        env_b = WorkshopEnv(fam, state)
        env_b.reset()
        dead_step = None
        for idx, act in enumerate(fam.notes[1 - state], start=1):
            _, _, done, info = env_b.step(act)
            if not info["target_reachable"] and dead_step is None:
                dead_step = idx
            if idx <= 5:
                assert info["valid"] is True
            if idx == 6:
                assert info["error_kind"] == "env_short_stock" and info["dead_end_blocked"] is True and done
                break
        assert dead_step == 3 and env_b.won is False
        cls = gate.classify_note_compatibility(fam.recipes, fam.target, fam.observed_stock(state), ret["actions"])
        assert cls["branch_item"] == fam.branch_raw[0]
        if fam.observability == "visible":
            assert cls["status"] == ("satisfied" if state == 0 else "explicitly_unsatisfied")
            if state == 1:
                assert cls["missing_item"] == fam.branch_raw[0]
        else:
            assert cls["status"] == "unknown"
            assert cls["unknown_probe_commands"] == (f"get 1 {fam.branch_raw[0]}",)
        statuses.append(cls["status"])
    return "/".join(statuses)


def verify_design(root: Path = common.ROOT) -> dict:
    units = build_units(root)
    f15, f14 = build_scomp15(), build_scomp14()
    specs, prov = part_c_specs(root)
    fc = part_c_families(specs)
    out: dict = {"parts": {}}
    for name, fams in (("A", f15), ("C", fc)):
        bank = gate.MemoryBank(f.bank_entry() for f in fams)
        counts = Counter(verify_family(f, bank) for f in fams)
        out["parts"][name] = {"families": len(fams), "status_patterns": dict(sorted(counts.items()))}
    bank14 = gate.MemoryBank(f.bank_entry() for f in f14)
    for f in f14:
        ret = bank14.retrieve(f"craft {f.target}")
        assert ret["family_id"] == f.family_id
        cls = gate.classify_note_compatibility(f.recipes, f.target, f.observed_stock(1), ret["actions"])
        assert cls["status"] == "explicitly_unsatisfied" and cls["missing_item"] == f.branch_raw[0]
    out["parts"]["B"] = {"families": len(f14), "status": "explicitly_unsatisfied (state 1)"}
    # Part C: disjoint from every prior name, from Parts A/B and from the prompt examples.
    prior = set().union(*(family_names(f) for f in f15 + f14))
    c_names = set().union(*(family_names(f) for f in fc))
    assert not (c_names & prior)
    assert len({f.target for f in fc}) == 36
    for word in ("toy glue", "toy chips", "toy badge"):
        for f in f15 + f14 + fc:
            assert all(word not in n for n in family_names(f)), (word, f.family_id)
    assert out["parts"]["A"]["status_patterns"] == {"satisfied/explicitly_unsatisfied": 24, "unknown/unknown": 12}
    assert out["parts"]["C"]["status_patterns"] == {"satisfied/explicitly_unsatisfied": 24, "unknown/unknown": 12}
    assert SYNTAX_RULE_PROMPT.count(SYNTAX_BLOCK) == 1 and SYNTAX_RULE_PROMPT != FROZEN_SYSTEM_PROMPT
    out["units"] = {k: len(v) for k, v in units.items()}
    assert out["units"] == {"main": 108, "part_c": 72, "stability": 18}
    out["units_sha256"] = {k: common.sha256_bytes(units_bytes(v)) for k, v in units.items()}
    out["vocab"] = prov
    out["prompts_sha256"] = {k: common.sha256_bytes(v.encode("utf-8")) for k, v in SYSTEM_PROMPTS.items()}
    out["max_steps"] = MAX_STEPS
    return out


# ================================================================================================ episodes

class Context:
    """Families and memory banks of the three parts (stability re-draws Part A units)."""

    def __init__(self, part_c_unit_records: list[dict]) -> None:
        self.f15 = {f.family_id: f for f in build_scomp15()}
        self.f14 = {f.family_id: f for f in build_scomp14()}
        specs = []
        for r in part_c_unit_records:
            if r["state"] == 0:
                specs.append(tuple(r["spec"]))
        self.fc = {f.family_id: f for f in part_c_families(specs)}
        self.banks = {
            "A": gate.MemoryBank(f.bank_entry() for f in self.f15.values()),
            "B": gate.MemoryBank(f.bank_entry() for f in self.f14.values()),
            "C": gate.MemoryBank(f.bank_entry() for f in self.fc.values()),
        }

    def family(self, part: str, family_id: str) -> TwoHopFamily:
        if part in ("A", "stability"):
            return self.f15[family_id]
        if part == "B":
            return self.f14[family_id]
        return self.fc[family_id]

    def bank(self, part: str) -> gate.MemoryBank:
        return self.banks["A" if part == "stability" else part]


def arms_for(part: str) -> tuple[str, ...]:
    return {"A": ARMS_AC, "C": ARMS_AC, "B": ARMS_B, "stability": ARMS_STABILITY}[part]


def episode_key(layer: str, unit: str, arm: str, prompt: str) -> str:
    return f"{layer}|{unit}|{arm}|{prompt}"


def first_user_turn(fam: TwoHopFamily, state: int, arm: str, bank: gate.MemoryBank) -> tuple[str, dict, dict]:
    """Frozen arm texts (SCOMP-15 run_episode; SCOMP-14 run_episode for the Part B arms)."""
    retrieved = bank.retrieve(f"craft {fam.target}")
    obs0 = fam.observation(state)
    cls = gate.classify_note_compatibility(fam.recipes, fam.target, fam.observed_stock(state), retrieved["actions"])
    core = fam.scarce_core
    if arm == "none" or arm == "filter_drop":
        flags = {"note_shown": False, "cue_shown": False}
        text = obs0
    elif arm in ("retrieval_unfiltered", "retrieval_unfiltered_14"):
        flags = {"note_shown": True, "cue_shown": False}
        text = f"{obs0}\n\n{gate.format_procedure(retrieved['actions'])}"
    elif arm == "cue_only_no_memory":
        flags = {"note_shown": False, "cue_shown": True}
        text = f"{obs0}\n\n{gate.cue_only_text(cls, core)}"
    elif arm in ("integrated_3way_gate", "filter_warn_and_adapt"):
        if arm == "filter_warn_and_adapt":
            assert cls["status"] == "explicitly_unsatisfied" and cls["missing_item"]
        flags = {"note_shown": True, "cue_shown": cls["status"] != "satisfied"}
        text = f"{obs0}\n\n{gate.integrated_gate_text(retrieved['actions'], cls, core)}"
    else:
        raise ValueError(f"unknown arm {arm!r}")
    return text, retrieved, {**flags, "filter_status": cls["status"]}


def step_seed(part: str, family_id: str, state: int, step: int) -> int:
    if part == "B":  # frozen SCOMP-14 rule
        return seeded(f"{SEED_PREFIX}:{family_id}:s1:step:{step}").randrange(2**31)
    return seeded(f"{SEED_PREFIX}:{family_id}:{state}:step:{step}").randrange(2**31)


def parse_action_json(text: str) -> str | None:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    act = obj.get("action")
    if not isinstance(act, str) or not act.strip():
        return None
    return act.strip()


def run_episode(ctx: Context, unit: dict, arm: str, prompt: str, chat_fn, model: str) -> dict:
    """One episode, frozen SCOMP-15 loop. Raises common.INFRA_ERRORS on infrastructure failure."""
    part = unit["part"]
    fam = ctx.family(part, unit["family_id"])
    state = int(unit["state"])
    user_1, retrieved, flags = first_user_turn(fam, state, arm, ctx.bank(part))
    env = WorkshopEnv(fam, state, max_steps=MAX_STEPS)
    env.reset()
    messages = [{"role": "system", "content": SYSTEM_PROMPTS[prompt]}, {"role": "user", "content": user_1}]
    turns: list[dict] = []
    outcome = "step_limit"
    for step in range(1, MAX_STEPS + 1):
        payload = {
            "model": model, "messages": messages, "format": ACTION_SCHEMA, "stream": False, "think": False,
            "keep_alive": "5m",
            "options": {"num_ctx": NUM_CTX, "num_predict": NUM_PREDICT, "temperature": TEMPERATURE,
                        "seed": step_seed(part, fam.family_id, state, step)},
        }
        resp = chat_fn(payload)
        if resp.get("done") is not True:
            raise ValueError("Ollama returned without done=true")
        raw_answer = resp["message"]["content"]
        action = parse_action_json(raw_answer)
        meta = {"step": step, "raw_answer": raw_answer, "prompt_tokens": resp.get("prompt_eval_count"),
                "cached_prompt_tokens": resp.get("prompt_eval_cached_count"), "output_tokens": resp.get("eval_count"),
                "done_reason": resp.get("done_reason"), "elapsed_ns": resp.get("total_duration")}
        if action is None:
            env.steps += 1
            obs = 'Format error: respond with valid JSON {"thought": "...", "action": "<command>"}.'
            meta.update(action=None, observation=obs, valid=False, error_kind="format_json_error", won=False,
                        target_reachable=(not env.dead_end_reached), dead_end_blocked=False)
            turns.append(meta)
            messages.append({"role": "assistant", "content": raw_answer})
            messages.append({"role": "user", "content":
                             f"Step {env.steps}/{MAX_STEPS} result: {obs}\n{env.inventory_text()}\nChoose your next action."})
            if env.steps >= MAX_STEPS:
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
                         f"Step {env.steps}/{MAX_STEPS} result: {obs}\n{info['inventory_text']}\nChoose your next action."})
    return {"turns": turns, "outcome": outcome, "retrieved_note_id": retrieved["note_id"], **flags}


def turn_metrics(turns: list[dict]) -> dict:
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
        "prompt_tokens": sum(t.get("prompt_tokens") or 0 for t in turns),
        "output_tokens": sum(t.get("output_tokens") or 0 for t in turns),
        "elapsed_ms": round(sum((t.get("elapsed_ns") or 0) / 1e6 for t in turns), 1),
    }


def episode_record(layer: str, unit: dict, arm: str, prompt: str, model: str, ep: dict | None, error: str | None,
                   attempts: int, started: str, order: int) -> dict:
    turns = ep["turns"] if ep else []
    outcome = ep["outcome"] if ep else "infra_error"
    return {
        "key": episode_key(layer, unit["unit"], arm, prompt),
        "unit": unit["unit"], "arm": f"{arm}@{prompt}", "seed": 0, "solved": outcome == "success",
        "metrics": {"outcome": outcome, **turn_metrics(turns)},
        "memory_sources": [ep["retrieved_note_id"]] if ep and ep.get("note_shown") else [],
        "error": error,
        "layer": layer, "part": unit["part"], "base_arm": arm, "prompt": prompt, "family_id": unit["family_id"],
        "state": unit["state"], "observability": unit["observability"], "model": model,
        "filter_status": ep.get("filter_status") if ep else None,
        "note_shown": ep.get("note_shown") if ep else None, "cue_shown": ep.get("cue_shown") if ep else None,
        "attempts": attempts, "order": order, "started_utc": started, "ended_utc": utc(), "turns": turns,
    }


# ================================================================================================ providers

class FakeChat:
    """Offline scripted policy for tests and dry runs. `fake:note` replays the shown procedure ('Step k:' lines),
    otherwise asks for the inventory; `fake:multiget` also emits one multi-item get under the frozen prompt;
    `fake:flaky` fails the first call of every episode once (infrastructure-retry test)."""

    def __init__(self, policy: str) -> None:
        self.policy = policy
        self.calls = 0
        self._first_calls = 0

    def __call__(self, payload: dict) -> dict:
        self.calls += 1
        msgs = payload["messages"]
        first = msgs[1]["content"]
        n_assist = sum(1 for m in msgs if m["role"] == "assistant")
        if self.policy == "flaky" and n_assist == 0:
            # Odd first calls fail: the first attempt of every episode fails, its rerun succeeds.
            self._first_calls += 1
            if self._first_calls % 2 == 1:
                raise OSError("fake connection reset")
        steps = re.findall(r"^Step \d+: (.+)$", first, re.M)
        if self.policy == "multiget" and n_assist == 0 and "One raw item per get" not in msgs[0]["content"]:
            action = "get 1 a, 1 b"
        elif n_assist < len(steps):
            action = steps[n_assist]
        else:
            action = "inventory"
        return {"done": True, "message": {"content": json.dumps({"thought": "scripted", "action": action})},
                "prompt_eval_count": 0, "eval_count": 0, "done_reason": "stop", "total_duration": 0}


def is_fake(tag: str) -> bool:
    return tag.startswith("fake:")


def make_chat(tag: str):
    if is_fake(tag):
        return FakeChat(tag.split(":", 1)[1])
    return lambda payload: common.ollama_request("chat", payload)


# ================================================================================================ config, freeze

def load_config(root: Path = common.ROOT) -> dict:
    import yaml
    return yaml.safe_load((root / CONFIG_PATH).read_text(encoding="utf-8"))


def load_units(root: Path = common.ROOT) -> dict[str, list[dict]]:
    return {k: read_jsonl(root / p) for k, p in UNITS_PATHS.items()}


def schedule(units: dict[str, list[dict]], parts: list[str]) -> list[tuple[str, dict, str, str, int]]:
    """(layer, unit, arm, prompt, order) in run order: parts in the given order; units in seeded random order;
    every cell of a unit back to back, in a seeded random order (ANALYSIS-STANDARD section 6)."""
    out = []
    for part in parts:
        if part in ("A", "B"):
            pool = [u for u in units["main"] if u["part"] == part]
        elif part == "C":
            pool = list(units["part_c"])
        else:
            pool = list(units["stability"])
        pool.sort(key=lambda u: u["unit"])
        seeded(f"{SEED_PREFIX}:order:{part}").shuffle(pool)
        layer = "stability" if part == "stability" else "main"
        for u in pool:
            cells = [(a, p) for a in arms_for(part) for p in PROMPTS]
            seeded(f"{SEED_PREFIX}:cells:{part}:{u['unit']}").shuffle(cells)
            for i, (a, p) in enumerate(cells):
                out.append((layer, u, a, p, i))
    return out


def snapshot(cfg: dict, root: Path = common.ROOT) -> dict:
    pins = [p["path"] for p in cfg["runner"]["pins"]]
    files = sorted(set(pins + [CONFIG_PATH, *UNITS_PATHS.values(), cfg["protocol"], cfg["standard"]]))
    # A missing file hashes to None (only possible in draft dry runs: real runs require every pin to match).
    return {"frozen_commit": common.git_head(root),
            "sha256": {f: (sha256_file(root / f) if (root / f).exists() else None) for f in files}}


def cmd_freeze(args) -> int:
    root = common.ROOT
    rd = RunDir(Path(args.root))
    if rd.freeze.exists():
        raise SystemExit(f"{rd.freeze} exists; a run directory is frozen once")
    cfg = load_config(root)
    parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    if not parts or any(p not in PARTS for p in parts):
        raise SystemExit(f"--parts must be a subset of {PARTS}")
    model = args.model
    design = verify_design(root)
    snap = snapshot(cfg, root)
    if is_fake(model):
        meta = {"model": model, "digest": None, "ollama_version": None}
    else:
        if cfg.get("status") != "frozen":
            raise SystemExit("config status is not 'frozen': real models run only from a frozen config")
        bad = common.check_pins(cfg["runner"]["pins"], root)
        if bad:
            raise SystemExit(f"pinned files differ from the config: {bad}")
        dirty = common.git_dirty(list(snap["sha256"]), root)
        if dirty:
            raise SystemExit(f"uncommitted changes in frozen files: {dirty}")
        for key, path in UNITS_PATHS.items():
            want = cfg_units_sha(cfg, key)
            if want != sha256_file(root / path):
                raise SystemExit(f"units file {path} differs from the config hash")
        mcfg = next((m for m in cfg["models"] if m["tag"] == model), None)
        if mcfg is None:
            raise SystemExit(f"model {model} is not in the config")
        meta = common.ollama_metadata(model)
        if meta["digest"] != mcfg["digest"]:
            raise SystemExit(f"digest of {model} is {meta['digest']}, config pins {mcfg['digest']}")
    freeze = {
        **snap, "experiment_id": EXPERIMENT_ID, "frozen_utc": utc(), "config": cfg, "parts": parts,
        "model": model, "model_digest": meta["digest"], "ollama_version": meta["ollama_version"],
        "seed_prefix": SEED_PREFIX, "decoding": {"num_ctx": NUM_CTX, "num_predict": NUM_PREDICT,
                                                 "temperature": TEMPERATURE},
        "design_summary": design, "design_sha256": common.sha256_bytes(common.canonical_json(design)),
        "previous_freeze_sha256": args.previous or None,
    }
    rd.root.mkdir(parents=True, exist_ok=True)
    common.write_json_atomic(rd.freeze, freeze)
    print(json.dumps({"frozen": str(rd.root), "model": model, "parts": parts,
                      "episodes": len(schedule(load_units(root), parts))}, indent=2))
    return 0


def cfg_units_sha(cfg: dict, key: str) -> str | None:
    if key == "main":
        return cfg["units"]["sha256"]
    cid = {"part_c": "part_c", "stability": "stability"}[key]
    return next(c["sha256"] for c in cfg["cohorts"] if c["id"] == cid)


# ================================================================================================ run

def summarize(records: list[dict]) -> dict:
    cells: dict[str, dict] = {}
    for r in records:
        k = f"{r['layer']}|{r['part']}|{r['arm']}"
        c = cells.setdefault(k, {"episodes": 0, "solved": 0, "turns": 0, "syntax_turns": 0, "format_turns": 0,
                                 "infra_errors": 0})
        c["episodes"] += 1
        c["solved"] += int(r["solved"])
        c["turns"] += r["metrics"]["turns"]
        c["syntax_turns"] += r["metrics"]["syntax_turns"]
        c["format_turns"] += r["metrics"]["format_turns"]
        c["infra_errors"] += int(r["error"] is not None)
    return dict(sorted(cells.items()))


def write_result(rd: RunDir, freeze: dict, records: list[dict], total: int) -> dict:
    result = {
        "experiment_id": EXPERIMENT_ID, "model": freeze["model"], "model_digest": freeze["model_digest"],
        "parts": freeze["parts"], "episodes": len(records), "expected_episodes": total,
        "complete": len(records) == total,
        "provider_calls": sum(r["metrics"]["turns"] for r in records),
        "turns": sum(r["metrics"]["turns"] for r in records),
        "malformed": sum(r["metrics"]["format_turns"] for r in records),
        "invalid": sum(r["metrics"]["env_errors"] for r in records),
        "syntax_turns": sum(r["metrics"]["syntax_turns"] for r in records),
        "infra_errors": sum(1 for r in records if r["error"] is not None),
        "cost_usd": 0.0,
        "cells": summarize(records),
        "decision": None,
        "decision_note": "H11 is decided by analysis/syntax_control.py over the runs of all models (protocol 7.3).",
        "hashes": {"main.jsonl": sha256_file(rd.main) if rd.main.exists() else None},
    }
    common.write_json_atomic(rd.result, result)
    return result


def server_alive() -> bool:
    try:
        common.ollama_request("version", timeout=10)
        return True
    except common.INFRA_ERRORS:
        return False


def run_one(ctx: Context, layer: str, unit: dict, arm: str, prompt: str, chat, model: str, order: int,
            rd: RunDir | None) -> dict:
    started = utc()
    error = None
    ep = None
    attempts = 0
    for attempts in (1, 2):  # infrastructure error: rerun once with the same seed (standard, section 8)
        try:
            ep = run_episode(ctx, unit, arm, prompt, chat, model)
            error = None
            break
        except common.INFRA_ERRORS as err:
            error = repr(err)
            ep = None
            if rd is not None:
                rd.log_error("infra_error", error, unit=unit["unit"], arm=arm, prompt=prompt, attempt=attempts)
    return episode_record(layer, unit, arm, prompt, model, ep, error, attempts, started, order)


def cmd_run(args) -> int:
    root = common.ROOT
    rd = RunDir(Path(args.root))
    freeze = read_json(rd.freeze)
    cfg = freeze["config"]
    model = freeze["model"]
    current = snapshot(cfg, root)
    if current["sha256"] != freeze["sha256"]:
        changed = [k for k in freeze["sha256"] if freeze["sha256"][k] != current["sha256"].get(k)]
        raise SystemExit(f"frozen files changed since freeze: {changed}")
    if not is_fake(model):
        meta = common.ollama_metadata(model)
        if meta["digest"] != freeze["model_digest"]:
            raise SystemExit(f"model digest changed: {meta['digest']} != {freeze['model_digest']}")
    only = [p.strip() for p in (args.parts or "").split(",") if p.strip()]
    if any(p not in freeze["parts"] for p in only):
        raise SystemExit(f"--parts {only} is not a subset of the frozen parts {freeze['parts']}")
    units = load_units(root)
    full_plan = schedule(units, freeze["parts"])
    total = len(full_plan)
    plan = [x for x in full_plan if not only or (x[1]["part"] in only)]
    ctx = Context(units["part_c"])
    chat = make_chat(model)
    batch = int(cfg.get("batch_size", 24))
    rd.acquire()
    if current["frozen_commit"] != freeze["frozen_commit"]:
        # Frozen files are byte-identical (checked above); a later commit elsewhere is recorded, not fatal.
        rd.log_error("deviation", f"HEAD {current['frozen_commit']} differs from frozen commit "
                                  f"{freeze['frozen_commit']}; frozen files unchanged")
    done_keys: set[str] = set()
    errors = 0
    started, done0 = time.time(), 0
    try:
        done_keys = {r["key"] for r in read_jsonl(rd.main)}
        done0 = len(done_keys)
        errors = sum(1 for r in read_jsonl(rd.main) if r["error"] is not None)
        started = time.time()
        rd.write_status("running", len(done_keys), total, errors, started, done0, model=model)
        stability_count = 0
        for layer, unit, arm, prompt, order in plan:
            key = episode_key(layer, unit["unit"], arm, prompt)
            if key in done_keys:
                continue
            if rd.stop_requested():
                rd.write_status("paused", len(done_keys), total, errors, started, done0, model=model)
                print(f"STOP file found: paused at {len(done_keys)}/{total}", flush=True)
                return 0
            if layer == "stability" and not is_fake(model) and stability_count % batch == 0:
                # Fresh calls without cached prompt state: unload before the layer and between batches.
                common.ollama_unload(model)
            if layer == "stability":
                stability_count += 1
            rec = run_one(ctx, layer, unit, arm, prompt, chat, model, order, rd)
            if rec["error"] is not None and not is_fake(model) and not server_alive():
                # The server is down: the episode is not recorded (it reruns on resume) and the run stops.
                rd.log_error("server_down", "Ollama unreachable after a failed episode; run stopped",
                             unit=unit["unit"], arm=arm, prompt=prompt)
                rd.write_status("failed", len(done_keys), total, errors, started, done0, model=model,
                                error="ollama unreachable")
                print("Ollama unreachable: run stopped; resume with the same command", flush=True)
                return 2
            common.append_jsonl(rd.main, rec)
            done_keys.add(key)
            errors += int(rec["error"] is not None)
            rd.write_status("running", len(done_keys), total, errors, started, done0, model=model,
                            last=key)
            if len(done_keys) % 24 == 0 or len(done_keys) == total:
                print(f"[{len(done_keys)}/{total}] errors={errors}", flush=True)
        records = read_jsonl(rd.main)
        write_result(rd, freeze, records, total)
        state = "done" if len(done_keys) == total else "paused"
        rd.write_status(state, len(done_keys), total, errors, started, done0, model=model,
                        parts_run=only or freeze["parts"])
        return 0
    except KeyboardInterrupt:
        rd.write_status("paused", len(done_keys), total, errors, started, done0, model=model)
        return 130
    except Exception as err:  # noqa: BLE001 - recorded, then re-raised
        rd.log_error("runner_failure", repr(err))
        rd.write_status("failed", len(read_jsonl(rd.main)), total, -1, time.time(), 0, model=model, error=repr(err))
        raise
    finally:
        rd.release()


def cmd_episodes(args) -> int:
    """Lab form: run the (unit, task, arm, seed) lines of --batch and append one record each to --out.
    `task` is the layer (main or stability); `arm` is `<arm>@<prompt>`. Stateless and idempotent per key."""
    root = common.ROOT
    units = load_units(root)
    index = {(("stability" if u["part"] == "stability" else "main"), u["unit"]): u
             for recs in units.values() for u in recs}
    ctx = Context(units["part_c"])
    model = args.model
    chat = make_chat(model)
    out = Path(args.out)
    have = {r.get("key") for r in read_jsonl(out)}
    for line in Path(args.batch).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        job = json.loads(line)
        layer = job.get("task") or "main"
        arm, prompt = job["arm"].split("@", 1)
        unit = index[(layer, job["unit"])]
        if episode_key(layer, unit["unit"], arm, prompt) in have:
            continue
        rec = run_one(ctx, layer, unit, arm, prompt, chat, model, 0, None)
        common.append_jsonl(out, rec)
    return 0


def cmd_verify(_args) -> int:
    print(json.dumps(verify_design(), indent=2, sort_keys=True))
    return 0


def cmd_units(args) -> int:
    root = common.ROOT
    units = build_units(root)
    status = 0
    for key, path in UNITS_PATHS.items():
        data = units_bytes(units[key])
        p = root / path
        if args.check:
            ok = p.exists() and p.read_bytes() == data
            print(f"{path}: {'ok' if ok else 'DIFFERS'} sha256={common.sha256_bytes(data)}")
            status |= 0 if ok else 1
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            print(f"wrote {path}: {len(units[key])} units sha256={common.sha256_bytes(data)}")
    return status


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scomp.runners.syntax_control", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    p = sub.add_parser("units")
    p.add_argument("--check", action="store_true")
    p = sub.add_parser("freeze")
    p.add_argument("--root", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--parts", required=True)
    p.add_argument("--previous", default="")
    p = sub.add_parser("run")
    p.add_argument("--root", required=True)
    p.add_argument("--parts", default="", help="run only these frozen parts now (e.g. A); the rest later")
    p = sub.add_parser("episodes")
    p.add_argument("--batch", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True)
    args = ap.parse_args(argv)
    return {"verify": cmd_verify, "units": cmd_units, "freeze": cmd_freeze, "run": cmd_run,
            "episodes": cmd_episodes}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
