"""Deterministic writer of the agent's own procedures and exact-goal retrieval (SCOMP-EXPERIENCE-TRANSFER, protocol
docs/protocols/SCOMP-EXPERIENCE-TRANSFER.md, sections 4 and 5).

Writer (`write_note`): from one successful episode it keeps the actions the environment accepted (turns with
`valid is True`, in their normalised form), removes those whose products or raw items are not on the dependency path
to the target, keeps the order of the rest and stores `{goal: "craft <target>", actions, provenance}`. Nothing is
added, corrected or taken from the generator; an unsolved episode gives no note.

The dependency path is a backward closure over the agent's own accepted actions, with quantities: starting from one
unit of the target, the actions are visited from last to first; a `craft` whose product is still needed is kept, its
needed amount is reduced by the crafted count and its ingredients become needed; a `get` of a still-needed raw item
is kept and reduces the need by its count; every other action (`inventory`, off-path draws and crafts, surplus draws
or crafts of an item already covered by later ones) is removed. In a successful episode of the training state this is
exactly the set of actions that produced the target.

Bank (`bank_entries`, `bank_sha256`): one entry per family with a note, sorted by family id; the hash is the sha256 of
the canonical JSON of the entries, so re-running the writer on the stored trajectories reproduces it.

Retrieval (`retrieve_same_goal`): the frozen `MemoryBank.retrieve` (top-1 goal-token Jaccard with its tie-break),
accepted only when the retrieved note's goal is the query goal (Jaccard = 1 and identical text); otherwise no note.
This is the protocol's pre-registered deviation from the frozen top-1 rule (section 5).

Standard library only; no I/O, no model calls, no environment imports (docs/LAB_INTEGRATION.md, section 2.8).
"""
from __future__ import annotations

import hashlib
import json
from typing import Iterable, Mapping, Sequence

from scomp.memory.gate import CRAFT_RE, GET_RE, PART_RE, MemoryBank

WRITER_VERSION = "own-procedure-writer-v1"


def goal_of(target: str) -> str:
    return f"craft {target}"


def _norm(action: str) -> str:
    return " ".join(action.strip().lower().split())


def accepted_actions(turns: Iterable[Mapping]) -> list[str]:
    """The actions the environment accepted, in order (normalised form recorded by the episode loop)."""
    return [_norm(t["action"]) for t in turns if t.get("valid") is True and t.get("action")]


def _parse(action: str) -> tuple[str, str | None, int, dict[str, int]]:
    """(kind, item, count, ingredients): kind 'get', 'craft' or 'other'."""
    m = GET_RE.match(action)
    if m:
        return "get", m.group(2).strip(), int(m.group(1)), {}
    m = CRAFT_RE.match(action)
    if m:
        parts: dict[str, int] = {}
        for p in [x.strip() for x in m.group(3).split(",") if x.strip()]:
            mp = PART_RE.match(p)
            if not mp:
                return "other", None, 0, {}
            parts[mp.group(2).strip()] = parts.get(mp.group(2).strip(), 0) + int(mp.group(1))
        return "craft", m.group(2).strip(), int(m.group(1)), parts
    return "other", None, 0, {}


def path_closure(actions: Sequence[str], target: str) -> list[str]:
    """The actions on the dependency path to one unit of `target`, in their original order (module docstring)."""
    need: dict[str, int] = {target: 1}
    keep = [False] * len(actions)
    for i in range(len(actions) - 1, -1, -1):
        kind, item, count, parts = _parse(actions[i])
        if kind == "other" or item is None or need.get(item, 0) <= 0:
            continue
        keep[i] = True
        need[item] = max(0, need[item] - count)
        if kind == "craft":
            for ing, n in parts.items():
                need[ing] = need.get(ing, 0) + n
    return [a for a, k in zip(actions, keep) if k]


def write_note(turns: Sequence[Mapping], solved: bool, target: str, provenance: Mapping) -> dict | None:
    """The note of one episode, or None when it was not solved (or the closure is empty)."""
    if not solved:
        return None
    actions = path_closure(accepted_actions(turns), _norm(target))
    if not actions:
        return None
    return {"goal": goal_of(target), "actions": actions, "provenance": dict(provenance)}


def bank_entries(notes: Iterable[Mapping]) -> list[dict]:
    """Bank entries in the frozen `MemoryBank` format (note_id, family_id, goal, actions) plus provenance, sorted by
    family id. `notes`: write_note outputs whose provenance holds `family_id`."""
    out = []
    for n in notes:
        fid = n["provenance"]["family_id"]
        out.append({"note_id": f"own:{fid}", "family_id": fid, "goal": n["goal"], "actions": list(n["actions"]),
                    "provenance": dict(n["provenance"])})
    out.sort(key=lambda e: e["family_id"])
    if len({e["family_id"] for e in out}) != len(out):
        raise ValueError("two notes for one family")
    return out


def bank_sha256(entries: Sequence[Mapping]) -> str:
    data = json.dumps(list(entries), sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def retrieve_same_goal(entries: Sequence[Mapping], goal: str) -> dict | None:
    """The frozen top-1 retrieval, kept only for the same goal (Jaccard = 1 and identical goal text)."""
    if not entries:
        return None
    hit = MemoryBank(entries).retrieve(goal)
    q = set(goal.lower().split())
    if hit["tokens"] != q or " ".join(str(hit["goal"]).lower().split()) != " ".join(goal.lower().split()):
        return None
    src = next(e for e in entries if e["note_id"] == hit["note_id"])
    return dict(src)
