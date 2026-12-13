"""The SCOMP-15 state-compatibility classifier and 3-way read gate, extracted unchanged.

Source (frozen, never edited): code/gemini-scomp15-integrated-ablation-20261205/pliki/scripts/scomp15_integrated/env.py
(`classify_note_compatibility`, `IntegratedFamily.format_procedure`, `cue_only_text`, `integrated_gate_text`,
`MemoryBank`). The texts and the classification logic are byte-for-byte the frozen ones; only the inputs are passed
explicitly instead of through the family object, so that this module does not import any environment.
`tests/test_extraction.py` checks equivalence with the frozen module on every SCOMP-14 and SCOMP-15 state.

A recipe is any object with attributes `output` (str), `count` (int) and `ingredients` (tuple of (item, count)).
"""
from __future__ import annotations

import re
from typing import Iterable, Mapping, Protocol, Sequence

GET_RE = re.compile(r"^get\s+(\d+)\s+(.+?)\s*$", re.I)
CRAFT_RE = re.compile(r"^craft\s+(\d+)\s+(.+?)\s+using\s+(.+?)\s*$", re.I)
PART_RE = re.compile(r"^(\d+)\s+(.+?)\s*$")

SATISFIED = "satisfied"
UNSATISFIED = "explicitly_unsatisfied"
UNKNOWN = "unknown"
STATUSES = (SATISFIED, UNSATISFIED, UNKNOWN)


class RecipeLike(Protocol):
    output: str
    count: int
    ingredients: tuple[tuple[str, int], ...]


def _result(status: str, step: int | None, missing: str | None, branch: str | None, probes: tuple = ()) -> dict:
    return {"status": status, "step": step, "missing_item": missing, "branch_item": branch,
            "unknown_probe_commands": probes}


def classify_note_compatibility(
    recipes: Sequence[RecipeLike],
    target: str,
    observed_stock: Mapping[str, int | None],
    actions: Iterable[str],
) -> dict:
    """Simulate a stored procedure against the observed stock (frozen SCOMP-15 rule).

    Returns status `satisfied`, `explicitly_unsatisfied` or `unknown`, the step and item that fail, the last drawn
    item used by exactly one recipe (`branch_item`) and the probe commands for items of unknown stock.
    """
    recipe_uses: dict[str, int] = {}
    for rec in recipes:
        for ing, _cnt in rec.ingredients:
            recipe_uses[ing] = recipe_uses.get(ing, 0) + 1

    sim_stock = dict(observed_stock)
    sim_inv: dict[str, int] = {}
    rec_map: dict[str, list[RecipeLike]] = {}
    for r in recipes:
        rec_map.setdefault(r.output, []).append(r)

    unknown_probes: list[str] = []
    branch_item: str | None = None
    for idx, raw in enumerate(actions, start=1):
        a = " ".join(raw.strip().lower().split())
        if a == "inventory":
            continue
        m_get = GET_RE.match(a)
        if m_get:
            qty, item = int(m_get.group(1)), m_get.group(2).strip()
            if recipe_uses.get(item, 0) == 1:
                branch_item = item
            if item not in sim_stock:
                return _result(UNSATISFIED, idx, item, branch_item)
            avail = sim_stock[item]
            if avail is None:
                unknown_probes.append(f"get {qty} {item}")
                sim_inv[item] = sim_inv.get(item, 0) + qty
            elif avail < qty:
                return _result(UNSATISFIED, idx, item, branch_item)
            else:
                sim_stock[item] = avail - qty
                sim_inv[item] = sim_inv.get(item, 0) + qty
            continue
        m_craft = CRAFT_RE.match(a)
        if m_craft:
            qty, out = int(m_craft.group(1)), m_craft.group(2).strip()
            parsed: dict[str, int] = {}
            for p in [x.strip() for x in m_craft.group(3).split(",") if x.strip()]:
                mp = PART_RE.match(p)
                if not mp:
                    return _result(UNSATISFIED, idx, None, branch_item)
                parsed[mp.group(2).strip()] = parsed.get(mp.group(2).strip(), 0) + int(mp.group(1))
            matched = None
            for rec in rec_map.get(out, ()):
                if qty % rec.count == 0 and {i: n * (qty // rec.count) for i, n in rec.ingredients} == parsed:
                    matched = parsed
                    break
            if matched is None:
                return _result(UNSATISFIED, idx, None, branch_item)
            for i, n in matched.items():
                if sim_inv.get(i, 0) < n:
                    return _result(UNSATISFIED, idx, i, branch_item)
            for i, n in matched.items():
                sim_inv[i] -= n
                if sim_inv[i] == 0:
                    del sim_inv[i]
            sim_inv[out] = sim_inv.get(out, 0) + qty
            continue
        return _result(UNSATISFIED, idx, None, branch_item)

    if sim_inv.get(target, 0) <= 0:
        return _result(UNSATISFIED, None, None, branch_item)
    if unknown_probes:
        return _result(UNKNOWN, None, None, branch_item, tuple(unknown_probes))
    return _result(SATISFIED, None, None, branch_item)


def format_procedure(actions: Sequence[str]) -> str:
    """Frozen procedure block shown to the agent."""
    lines = ["Retrieved past procedure for this goal (from an earlier workshop order):"]
    for idx, action in enumerate(actions, start=1):
        lines.append(f"Step {idx}: {action}")
    return "\n".join(lines)


def cue_only_text(cls: Mapping, scarce_core: str) -> str:
    """Frozen information-matched verifier cue without any procedure (SCOMP-15 `cue_only_no_memory`)."""
    st = cls["status"]
    if st == SATISFIED:
        item = cls["branch_item"]
        return (
            f"Symbolic pre-check (VERIFIED branch): '{item}' has stock 1 — "
            f"build the branch in the catalog that uses '{item}' "
            f"(do NOT commit the stock-1 core '{scarce_core}' to the zero-stock branch)."
        )
    if st == UNSATISFIED:
        missing = cls["missing_item"]
        return (
            f"Symbolic pre-check (INCOMPATIBLE branch): '{missing}' has stock 0 — "
            f"DO NOT commit the stock-1 core ('{scarce_core}') to the branch needing '{missing}'. "
            "Immediately build the alternative branch in the catalog whose raw ingredient has stock 1 in the manifest."
        )
    if st == UNKNOWN:
        probes = ", ".join(f"'{c}'" for c in cls["unknown_probe_commands"])
        item = cls["branch_item"]
        return (
            f"Symbolic pre-check (UNKNOWN preconditions): before crafting the irreversible stock-1 core "
            f"('{scarce_core}'), FIRST probe {probes}. "
            f"If that draw succeeds, build the branch in the catalog that uses '{item}'; "
            "if it returns Short stock, build the alternative branch in the catalog."
        )
    raise ValueError(f"Unknown status: {st!r}")


def integrated_gate_text(actions: Sequence[str], cls: Mapping, scarce_core: str) -> str:
    """Frozen 3-way gate: SHOW (satisfied) / WARN-AND-ADAPT (unsatisfied) / PROBE-FIRST (unknown)."""
    st = cls["status"]
    proc = format_procedure(actions)
    if st == SATISFIED:
        return proc
    if st == UNSATISFIED:
        missing = cls["missing_item"]
        header = (
            f"Symbolic pre-check (INCOMPATIBLE branch): '{missing}' has stock 0 — "
            f"DO NOT follow this procedure's branch or commit the stock-1 core ('{scarce_core}') to it. "
            "Use this procedure ONLY as a structural step template and immediately build the alternative "
            "branch in the catalog whose raw ingredient has stock 1 in the manifest."
        )
        return f"{header}\n\n{proc}"
    if st == UNKNOWN:
        probes = ", ".join(f"'{c}'" for c in cls["unknown_probe_commands"])
        header = (
            f"Symbolic pre-check (UNKNOWN preconditions): before crafting the irreversible stock-1 core "
            f"('{scarce_core}'), FIRST probe {probes}. "
            "If that draw succeeds, follow the remaining steps of the retrieved procedure; "
            "if it returns Short stock, abandon this procedure's branch and use the alternative branch in the catalog."
        )
        return f"{header}\n\n{proc}"
    raise ValueError(f"Unknown status: {st!r}")


class MemoryBank:
    """Goal-similarity note store (frozen SCOMP-15 rule: top-1 Jaccard over goal tokens, fixed tie-break)."""

    def __init__(self, entries: Iterable[Mapping]) -> None:
        """`entries`: mappings with `note_id`, `family_id`, `goal` and `actions`."""
        self.entries = [
            {
                "note_id": e["note_id"],
                "family_id": e["family_id"],
                "goal": e["goal"],
                "tokens": set(str(e["goal"]).lower().split()),
                "actions": tuple(e["actions"]),
            }
            for e in entries
        ]

    def retrieve(self, goal: str) -> dict:
        q = set(goal.lower().split())
        return max(
            self.entries,
            key=lambda e: (len(q & e["tokens"]) / len(q | e["tokens"]), -len(e["tokens"]), e["note_id"]),
        )
