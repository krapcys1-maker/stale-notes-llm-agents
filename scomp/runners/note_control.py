"""SCOMP-NOTE-CONTROL runner (protocol docs/protocols/SCOMP-NOTE-CONTROL.md, config configs/SCOMP-NOTE-CONTROL.yaml).

Commands (repository root as working directory):

    python -m scomp.runners.note_control verify
    python -m scomp.runners.note_control units [--check]
    python -m scomp.runners.note_control calibrate --root <cal-dir> --model <tag>
    python -m scomp.runners.note_control freeze --root <run-dir> --model <tag> --parts A,B,stability
                                                --calibration <cal-dir> [--replan-accepted "<owner note>"]
                                                [--role fallback_primary --fallback-for <cal-dir> ...]
    python -m scomp.runners.note_control run --root <run-dir> [--parts A]
    python -m scomp.runners.note_control episodes --batch <batch.jsonl> --out <out.jsonl> --model <tag>
                                                  [--calibration <cal-dir>] [--spend-dir <dir> ...]

One run directory per (experiment, model): the frozen parts are A; A,B; or A,B,stability (run them incrementally with
`run --parts`).

Exit codes: 0 done or paused (STOP file); 2 failed, resume with the same command (provider unreachable, circuit
breaker, persistent rate limit, model digest changed; calibration: measurement_problem); 3 API cap reached.

State 1 only: the stored state-0 note (`own_stale_note`) is not executable. Families come from the word-level
partitioned vocabulary `scomp.envs.vocab_note` (vocab-note-v1: parts calibration / cohort_a / cohort_b with disjoint
word lists) and run in the frozen SCOMP-15 simulator (`scomp.envs.workshop_2hop`, unchanged). The execution layer (Haiku provider and spend ledger, rerun once,
circuit breaker, digest re-check, API cap, STOP and resume, calibration loop, run command, lab episode form) is the
shared `scomp.runners.lab`; this module supplies the units, arm texts, episode records and the budget rule.
Model tags `fake:<policy>` run an offline scripted policy (tests and dry runs only). Implementation decisions:
docs/protocols/SCOMP-NOTE-CONTROL.md, section 12.

The syntax block of SCOMP-SYNTAX-CONTROL section 4.3 is switched by the config (`prompt.syntax_block`); real models
refuse to start until `prompt.syntax_decision` records that decision.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
from collections import Counter
from pathlib import Path

from scomp.envs import vocab_2hop, vocab_note
from scomp.envs import workshop_probe as wp
from scomp.envs.workshop_2hop import (
    TwoHopFamily, WorkshopEnv, build_scomp14, build_scomp15, family_names, make_2hop, seeded,
)
from scomp.memory import gate
from scomp.runners import common, lab
from scomp.runners.common import RunDir, read_jsonl, utc
from scomp.runners.lab import (  # noqa: F401  (shared layer, re-exported for tests and docs)
    GENERIC_CHECK, HAIKU_MODEL, NEUTRAL_SENTENCE, REPLAN_FACTOR, HaikuChat, SpendLedger, episode_key, is_fake,
    ledger_booked_usd, model_config, prompt_settings, provider_of, system_prompt,
)

EXPERIMENT_ID = "SCOMP-NOTE-CONTROL"
CONFIG_PATH = "configs/SCOMP-NOTE-CONTROL.yaml"
UNITS_PATHS = {
    "calibration": "configs/units/SCOMP-NOTE-CONTROL.calibration.units.jsonl",
    "cohort_a": "configs/units/SCOMP-NOTE-CONTROL.A.units.jsonl",
    "cohort_b": "configs/units/SCOMP-NOTE-CONTROL.B.units.jsonl",
    "stability": "configs/units/SCOMP-NOTE-CONTROL.stability.units.jsonl",
}
UNITS_CONFIG_IDS = {"cohort_a": None, "calibration": "calibration", "cohort_b": "cohort_b", "stability": "stability"}
# NEWSTRUCT units: their names must be disjoint from this experiment's (protocol section 3)
NEWSTRUCT_UNITS = ("configs/units/SCOMP-PROBE-NEWSTRUCT.calibration.units.jsonl",
                   "configs/units/SCOMP-PROBE-NEWSTRUCT.A.units.jsonl",
                   "configs/units/SCOMP-PROBE-NEWSTRUCT.B.units.jsonl")
SEED_PREFIX = "scomp-note-control"
NUM_CTX = 8192
NUM_PREDICT = 1024
TEMPERATURE = 0
STATE = 1  # protocol section 3: test state 1 only

VOCAB_PARTS = {"calibration": "calibration", "cohort_a": "cohort_a", "cohort_b": "cohort_b"}  # vocab_note parts
COHORT_SIZES = {"calibration": 48, "cohort_a": 144, "cohort_b": 144}
STABILITY_PAIRS_PER_CLASS = 9  # 18 units per observability class (protocol section 3), drawn as whole pairs
OBSERVABILITY = ("visible", "partial")

PARTS = ("A", "B", "stability")
PART_UNITS = {"A": "cohort_a", "B": "cohort_b", "stability": "stability"}
NO_NOTE, PLACEBO, FOREIGN = "no_note", "placebo", "foreign_solution"
STALE, NEUTRAL, GOLD = "own_stale_note", "own_branch_neutral", "own_gold"
ARMS_A = (NO_NOTE, PLACEBO, FOREIGN, STALE, NEUTRAL, GOLD)
ARMS_4 = (STALE, FOREIGN, GOLD, NO_NOTE)
ARMS_CAL = (NO_NOTE,)

BUDGETS = (6, 8, 10, 12, 14)  # protocol section 5
BUDGET_START = 10
BAND = (0.35, 0.70)
MAX_BUDGET_POINTS = 3  # protocol section 10: calibration <= 48 x 3 budgets
MIN_SOLUTION_STEPS = 8  # every unit needs 4 single-item draws and 4 crafts (verify_design)
EST_USD_PER_EPISODE = 0.0022 * 1.5  # protocol section 10; replaced by the calibration estimate

# ------------------------------------------------------------------------------------------------ texts (protocol 4)

NOTE_HEADER = "Notes from an earlier workshop order (they may not match this workshop's stock or products):"
BRANCH_ITEM, BRANCH = "<branch item>", "<branch>"
NOTE_STEPS = 8
PLACEBO_TOLERANCE = 0.10
# Neutral workshop facts for the placebo arm: no command words, no digits, no word of the vocabulary pools or the
# reserved words (checked by verify_design). Eight are drawn per family, length-matched to its stored note.
PLACEBO_FACTS = (
    "The workshop opens at eight in the morning.",
    "Orders are logged at the front desk.",
    "New lamps were fitted above the benches.",
    "Visitors sign in at the entrance.",
    "The floor is swept after every shift.",
    "Two apprentices work on the late shift.",
    "Safety goggles hang beside the door.",
    "A radio plays softly in the corner.",
    "Lunch is served at noon in the back room.",
    "The windows face a small courtyard.",
    "A calendar by the door marks the holidays.",
    "The kettle sits in the staff kitchen.",
    "Aprons are washed every Friday.",
    "The emergency exit is at the rear.",
    "The foreman keeps a diary of finished orders.",
    "Rain was forecast for the afternoon.",
    "The heating runs from October to April.",
    "Deliveries usually arrive on Tuesdays.",
    "The clock over the door runs two minutes fast.",
    "Tea and biscuits are free for the staff.",
    "The owner visits the workshop once a month.",
    "A first aid kit is kept by the sink.",
    "The parking area is behind the building.",
    "Staff meetings take place on Monday mornings.",
    "The workshop was painted green last year.",
    "A cat sometimes sleeps on the windowsill.",
    "The telephone is answered by the clerk.",
    "Invoices are posted at the end of the month.",
    "The ceiling fans are turned on in summer.",
    "Holiday requests go to the office manager.",
    "The building is over fifty years old.",
    "A notice board lists the cleaning rota.",
    "The doors are locked at six in the evening.",
    "Customers may wait in the small lobby.",
    "Coffee is brewed early each morning.",
    "Noise is kept low in the evening.",
    "The office has a large map of the town.",
    "The apprentices attend classes on Thursdays.",
    "Water bottles are refilled at the tap.",
    "A visitor log is kept at reception.",
    "The workshop closes for two weeks in August.",
    "Each worker has a locker near the entrance.",
    "The radio is off on Sundays.",
    "The office closes at noon.",
    "Staff park behind the shed.",
    "The kettle was descaled.",
    "The phone rang twice today.",
    "A new clerk started today.",
    "The roof was repaired.",
    "Lunch breaks last an hour.",
    "The heating is on.",
    "The lamps are new.",
    "The door creaks a little.",
    "Payday is on Fridays.",
    "The yard was cleaned.",
    "Visitors wear name tags.",
    "The sink drains slowly.",
    "The manager is on leave.",
)
COMMAND_WORDS = frozenset({"get", "craft", "using", "inventory"})


def steps_text(lines) -> str:
    return "\n".join(f"Step {i}: {x}" for i, x in enumerate(lines, start=1))


def note_block(lines) -> str:
    """Shared header + the 'Step i:' lines (every note-like arm, placebo included; protocol 4)."""
    return NOTE_HEADER + "\n" + steps_text(lines)


def _word_re(word: str) -> re.Pattern:
    return re.compile(rf"(?<![\w\-]){re.escape(word)}(?![\w\-])")


def branch_neutral(fam: TwoHopFamily) -> tuple[str, ...]:
    """The state-0 note with the branch raw item (seal0) replaced by '<branch item>' and the branch product prefix
    (p0, the first word of every state-0 branch product) by '<branch>' (protocol 4, own_branch_neutral)."""
    seal0 = fam.branch_raw[0]
    p0 = fam.branch_commit_product[0].split(" ", 1)[0]
    out = []
    for act in fam.notes[0]:
        act = _word_re(seal0).sub(BRANCH_ITEM, act)
        act = re.sub(rf"(?<![\w\-]){re.escape(p0)} ", BRANCH + " ", act)
        out.append(act)
    return tuple(out)


PLACEBO_DRAWS = 500


def placebo_facts(family_id: str, target_len: int) -> list[str]:
    """Eight distinct facts whose 'Step i:' lines are closest in characters to the stored note's 'Step i:' lines
    among 500 seeded draws per family (first on ties); verify_design checks the +-10% band of protocol 4."""
    rng = seeded(f"{SEED_PREFIX}:placebo:{family_id}")
    draws = [rng.sample(PLACEBO_FACTS, NOTE_STEPS) for _ in range(PLACEBO_DRAWS)]
    return min(draws, key=lambda facts: abs(len(steps_text(facts)) - target_len))


def arm_text(arm: str, fam: TwoHopFamily, partner: TwoHopFamily, placebo: list[str]) -> str | None:
    """The arm's text after the observation (protocol 4); None for no_note."""
    if arm == NO_NOTE:
        return None
    if arm == PLACEBO:
        return note_block(placebo)
    if arm == FOREIGN:
        return note_block(partner.notes[0])
    if arm == STALE:
        return note_block(fam.notes[0])
    if arm == NEUTRAL:
        return note_block(branch_neutral(fam))
    if arm == GOLD:
        return note_block(fam.notes[1])
    raise ValueError(f"unknown arm {arm!r}")


# ------------------------------------------------------------------------------------------------ units

def vocab_specs(root: Path = common.ROOT) -> tuple[dict[str, tuple[tuple[str, ...], ...]], frozenset[str], dict]:
    """The vocab-note-v1 parts (calibration, cohort_a, cohort_b) and SCOMP-SYNTAX-CONTROL Part C (`syntax_c`, the
    vocab-2hop-v1 output for the same forbidden literals, unchanged). The note parts avoid the string literals of the
    frozen code, every Part C, SCOMP-14/15 and NEWSTRUCT name, and the prompt examples."""
    files = lab.prior_name_files(root)
    literals = vocab_2hop.prior_names(root, files)
    syntax_c = vocab_2hop.generate_specs(literals)["syntax_c"]
    others = set().union(*(family_names(make_2hop(tuple(s), observability="visible")) for s in syntax_c),
                         *(family_names(f) for f in (*build_scomp15(), *build_scomp14())), newstruct_names(root))
    forbidden = frozenset(literals | others)
    specs = {"syntax_c": syntax_c, **vocab_note.generate_specs(forbidden)}
    prov = {"generator": vocab_note.GENERATOR_VERSION, "prior_name_files": len(files),
            "prior_names": len(literals),
            "prior_names_sha256": common.sha256_bytes("\n".join(sorted(literals)).encode("utf-8")),
            "forbidden_names": len(forbidden),
            "forbidden_names_sha256": common.sha256_bytes("\n".join(sorted(forbidden)).encode("utf-8"))}
    return specs, literals, prov


def families_of(specs: tuple[tuple[str, ...], ...]) -> list[TwoHopFamily]:
    """First half visible, second half partially observed (the SCOMP-15 pattern, by index)."""
    half = len(specs) // 2
    return [make_2hop(tuple(s), observability=("visible" if i < half else "partial")) for i, s in enumerate(specs)]


def pairs(fams: list[TwoHopFamily], cohort: str) -> dict[str, str]:
    """Fixed 2-cycles inside an observability class (seeded shuffle, consecutive pairs)."""
    partner: dict[str, str] = {}
    for obs in OBSERVABILITY:
        ids = sorted(f.family_id for f in fams if f.observability == obs)
        seeded(f"{SEED_PREFIX}:pairs:{cohort}:{obs}").shuffle(ids)
        if len(ids) % 2:
            raise ValueError(f"odd class size in {cohort}/{obs}")
        for a, b in zip(ids[0::2], ids[1::2]):
            partner[a], partner[b] = b, a
    return partner


def unit_id(cohort: str, family_id: str) -> str:
    return f"{cohort}:{family_id}:s{STATE}"


def build_units(root: Path = common.ROOT, vocab=None) -> dict[str, list[dict]]:
    specs, _literals, prov = vocab or vocab_specs(root)
    out: dict[str, list[dict]] = {}
    for cohort, part in VOCAB_PARTS.items():
        fams = families_of(specs[part])
        by_id = {f.family_id: f for f in fams}
        spec_of = {s[0]: list(s) for s in specs[part]}
        partner = pairs(fams, cohort)
        recs = []
        for f in fams:
            mate = partner[f.family_id]
            recs.append({
                "unit": unit_id(cohort, f.family_id), "cohort": cohort, "family_id": f.family_id, "state": STATE,
                "observability": f.observability, "partner": mate, "pair_id": "+".join(sorted((f.family_id, mate))),
                "spec": spec_of[f.family_id], "partner_spec": spec_of[mate],
                "placebo": placebo_facts(f.family_id, len(steps_text(f.notes[0]))),
                "vocab_part": part, "vocab": prov,
            })
            assert by_id[mate].observability == f.observability
        out[cohort] = recs
    rng = seeded(f"{SEED_PREFIX}:stability-sample")
    keep: set[str] = set()
    for obs in OBSERVABILITY:
        pair_ids = sorted({u["pair_id"] for u in out["cohort_a"] if u["observability"] == obs})
        keep.update(rng.sample(pair_ids, STABILITY_PAIRS_PER_CLASS))
    out["stability"] = [dict(r, cohort="stability", source_cohort="cohort_a") for r in out["cohort_a"]
                        if r["pair_id"] in keep]
    return out


def units_bytes(records: list[dict]) -> bytes:
    return b"".join(json.dumps(r, sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\n" for r in records)


# ------------------------------------------------------------------------------------------------ design check

def _replay(fam: TwoHopFamily, actions, budget: int) -> tuple[WorkshopEnv, list[dict]]:
    env = WorkshopEnv(fam, STATE, max_steps=budget)
    env.reset()
    infos = []
    for act in actions:
        _, _, done, info = env.step(act)
        infos.append(info)
        if done:
            break
    return env, infos


def _action_items(action: str) -> set[str]:
    m = gate.GET_RE.match(action)
    if m:
        return {m.group(2).strip()}
    m = gate.CRAFT_RE.match(action)
    if m:
        items = {m.group(2).strip()}
        for part in m.group(3).split(","):
            mp = gate.PART_RE.match(part.strip())
            if mp:
                items.add(mp.group(2).strip())
        return items
    return set()


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def verify_unit(u: dict, fam: TwoHopFamily, partner: TwoHopFamily) -> None:
    """Protocol 3 and 9 assertions for one unit (state 1)."""
    seal0, seal1 = fam.branch_raw
    p0, p1 = (x.split(" ", 1)[0] for x in fam.branch_commit_product)
    obs = fam.observed_stock(STATE)
    if fam.observability == "visible":
        assert obs[seal0] == 0 and obs[seal1] == 1
    else:
        assert obs[seal0] is None and obs[seal1] is None
    # the stored note (the frozen MemoryBank's notes[0]) is not executable: the commit of step 3 is a dead end, found
    # at the seal0 draw (step 6)
    assert fam.bank_entry()["actions"] == fam.notes[0]
    env, infos = _replay(fam, fam.notes[0], max(BUDGETS))
    assert not env.won and env.dead_end_step == 3 and len(infos) == 6
    assert infos[-1]["error_kind"] == "env_short_stock" and infos[-1]["dead_end_blocked"]
    # own gold (the state-1 solution) is executable; minimal length 8: four distinct raw items, each needs its own
    # single-item get (a multi-item get is rejected by the simulator), and four crafts in a chain
    env, infos = _replay(fam, fam.notes[1], max(BUDGETS))
    assert env.won and env.steps == MIN_SOLUTION_STEPS == len(fam.notes[1])
    gets = [a for a in fam.notes[1] if a.startswith("get ")]
    assert len(gets) == 4 and len({_action_items(a).pop() for a in gets}) == 4
    assert sum(1 for a in fam.notes[1] if a.startswith("craft ")) == 4
    assert MIN_SOLUTION_STEPS > min(BUDGETS)  # budget 6 can never solve a unit (protocol section 5)
    # foreign example: the partner's state-0 note; none of its items is in this workshop
    assert partner.observability == fam.observability and partner.family_id != fam.family_id
    foreign_items = {x for act in partner.notes[0] for x in _action_items(act)}
    assert not (foreign_items & family_names(fam))
    # arm texts: shared header, 8 'Step i:' lines
    texts = {a: arm_text(a, fam, partner, u["placebo"]) for a in ARMS_A if a != NO_NOTE}
    for a, t in texts.items():
        lines = t.split("\n")
        assert lines[0] == NOTE_HEADER and len(lines) == 1 + NOTE_STEPS, a
        assert all(line.startswith(f"Step {i}: ") for i, line in enumerate(lines[1:], start=1)), a
    # placebo: length-matched (+-10% of the stored note's step lines), no commands, no vocabulary words
    own_len = len(steps_text(fam.notes[0]))
    assert abs(len(steps_text(u["placebo"])) - own_len) <= PLACEBO_TOLERANCE * own_len
    assert len(set(u["placebo"])) == NOTE_STEPS and all(f in PLACEBO_FACTS for f in u["placebo"])
    # branch-neutral: the branch item and prefix are gone, everything else is the stored note
    bn = branch_neutral(fam)
    bn_words = set().union(*(_words(a) for a in bn))
    assert seal0 not in " ".join(bn) and seal1 not in " ".join(bn) and p0 not in bn_words and p1 not in bn_words
    assert sum(a.count(BRANCH_ITEM) for a in bn) == 2 and sum(a.count(BRANCH + " ") for a in bn) == 6
    back = tuple(a.replace(BRANCH_ITEM, seal0).replace(BRANCH + " ", p0 + " ") for a in bn)
    assert back == fam.notes[0]


def placebo_checks(forbidden_words: set[str]) -> None:
    assert len(set(PLACEBO_FACTS)) == len(PLACEBO_FACTS)
    for fact in PLACEBO_FACTS:
        assert not re.search(r"\d", fact), fact
        bad = _words(fact) & forbidden_words
        assert not bad, (fact, bad)


def newstruct_names(root: Path) -> set[str]:
    names: set[str] = set()
    for path in NEWSTRUCT_UNITS:
        for u in read_jsonl(root / path):
            names |= wp.from_spec(u["spec"]).names()
    return names


def verify_design(root: Path = common.ROOT, vocab=None) -> dict:
    vocab = vocab or vocab_specs(root)
    specs, literals, prov = vocab
    units = build_units(root, vocab)
    vocab_note.check_pools()  # word lists disjoint per part and role, not reserved, not NEWSTRUCT words
    pool_words = set(vocab_note.all_words()) | set().union(*vocab_2hop.POOLS.values())
    placebo_checks(pool_words | vocab_2hop.RESERVED_WORDS | COMMAND_WORDS)
    prior = set().union(*(family_names(f) for f in (*build_scomp15(), *build_scomp14())))
    ns_names = newstruct_names(root)
    part_names = {part: set().union(*(family_names(f) for f in families_of(specs[part]))) for part in specs}
    out: dict = {"cohorts": {}}
    for cohort, part in VOCAB_PARTS.items():
        recs = units[cohort]
        assert len(recs) == COHORT_SIZES[cohort]
        ctx = Context({cohort: recs})
        for u in recs:
            verify_unit(u, ctx.family(u), ctx.partner_of(u))
        names = part_names[part]
        for label, other in (("prior literals", literals), ("SCOMP-14/15 names", prior),
                             ("NEWSTRUCT names", ns_names), ("prompt examples", vocab_2hop.RESERVED_NAMES)):
            assert not (names & other), (cohort, label, sorted(names & other)[:5])
        # reserved words other than the decoy product suffixes of the frozen template ('<decoy> mat', '<decoy> tab')
        assert not (_words(" ".join(names)) & (vocab_2hop.RESERVED_WORDS - {"mat", "tab"}))
        partner = {u["family_id"]: u["partner"] for u in recs}
        assert all(partner[b] == a != b for a, b in partner.items())
        obs = Counter(u["observability"] for u in recs)
        assert obs == {"visible": len(recs) // 2, "partial": len(recs) // 2}
        out["cohorts"][cohort] = {"vocab_part": part, "families": len(recs), "units": len(recs),
                                  "observability": dict(sorted(obs.items())), "pairs": len(partner) // 2}
    for a in part_names:
        for b in part_names:
            if a < b:
                assert not (part_names[a] & part_names[b]), (a, b)
    # protocol 3 / standard 5: calibration, A and B use disjoint word lists (the words of the composed names; the
    # frozen template's decoy suffixes 'mat' and 'tab' are the only shared words)
    part_words = {p: _words(" ".join(part_names[p])) - set(vocab_note.DECOY_SUFFIXES) for p in VOCAB_PARTS.values()}
    for a in part_words:
        for b in part_words:
            if a < b:
                assert not (part_words[a] & part_words[b]), (a, b, sorted(part_words[a] & part_words[b])[:5])
    stab = units["stability"]
    assert Counter(u["observability"] for u in stab) == {"visible": 18, "partial": 18}
    assert all(u["partner"] in {v["family_id"] for v in stab} for u in stab)  # whole pairs
    out["units"] = {k: len(v) for k, v in units.items()}
    assert out["units"] == {"calibration": 48, "cohort_a": 144, "cohort_b": 144, "stability": 36}
    out["units_sha256"] = {k: common.sha256_bytes(units_bytes(v)) for k, v in units.items()}
    out["vocab"] = prov
    out["newstruct_units_sha256"] = {p: common.sha256_file(root / p) for p in NEWSTRUCT_UNITS}
    out["texts_sha256"] = common.sha256_bytes(common.canonical_json(
        {"generic": GENERIC_CHECK, "header": NOTE_HEADER, "neutral": NEUTRAL_SENTENCE, "placebo": PLACEBO_FACTS,
         "branch": [BRANCH_ITEM, BRANCH], "system_off": system_prompt(0, False),
         "system_on": system_prompt(0, True)}))
    out["checks"] = ("state 1; visible: seal0 0 / seal1 1, partial: both unknown; stored note (MemoryBank notes[0]) "
                     "dead end from the step-3 commit, blocked at the seal0 draw (step 6); own gold solves in 8 "
                     "steps (the minimum: 4 single-item draws + 4 crafts), so every unit is solvable within budget "
                     "8 <= 14 and never within 6; foreign items not in the workshop; partner in the same "
                     "observability class; every note-like arm: shared header + 8 'Step i:' lines; placebo within "
                     "+-10% characters of the stored note, no digits, no command, reserved or vocabulary words; "
                     "branch-neutral differs from the stored note only by the placeholders; names disjoint from prior "
                     "literals, SCOMP-14/15 and NEWSTRUCT names, prompt examples, Part C and across parts; words "
                     "disjoint across calibration, A and B (vocab-note-v1); stability: 9 whole pairs per "
                     "observability class")
    return out


# ------------------------------------------------------------------------------------------------ episodes

class Context:
    """Families of every units record, rebuilt from the specs stored in the units files."""

    def __init__(self, units: dict[str, list[dict]]) -> None:
        self.fam: dict[str, TwoHopFamily] = {}
        self.placebo: dict[str, list[str]] = {}
        for recs in units.values():
            for u in recs:
                for spec in (u["spec"], u["partner_spec"]):
                    if spec[0] not in self.fam:
                        self.fam[spec[0]] = make_2hop(tuple(spec), observability=u["observability"])
                self.placebo.setdefault(u["family_id"], u["placebo"])
        self.by_target = {f.target: f for f in self.fam.values()}

    def family(self, unit: dict) -> TwoHopFamily:
        return self.fam[unit["family_id"]]

    def partner_of(self, unit: dict) -> TwoHopFamily:
        return self.fam[unit["partner"]]


def arms_for(part: str) -> tuple[str, ...]:
    return {"A": ARMS_A, "B": ARMS_4, "stability": ARMS_4, "calibration": ARMS_CAL}[part]


def first_user_turn(fam: TwoHopFamily, partner: TwoHopFamily, placebo: list[str], arm: str) -> str:
    """Generic check instruction, then the frozen observation, then the arm's text (protocol 4)."""
    blocks = [GENERIC_CHECK, fam.observation(STATE)]
    text = arm_text(arm, fam, partner, placebo)
    if text is not None:
        blocks.append(text)
    return "\n\n".join(blocks)


def step_seed(family_id: str, step: int) -> int:
    """Per-call seed from (family, state, step) only: identical across arms (protocol 3, seeds rule)."""
    return seeded(f"{SEED_PREFIX}:{family_id}:s{STATE}:step:{step}").randrange(2**31)


def run_episode(ctx: Context, unit: dict, arm: str, budget: int, syntax_block: bool, chat_fn, model: str) -> dict:
    """One episode: the frozen SCOMP-15 loop (scomp.runners.lab.episode_loop) with the model's step budget. Raises
    infrastructure errors."""
    fam = ctx.family(unit)
    user_1 = first_user_turn(fam, ctx.partner_of(unit), ctx.placebo[fam.family_id], arm)
    env = WorkshopEnv(fam, STATE, max_steps=budget)
    turns, outcome = lab.episode_loop(
        env, system_prompt(budget, syntax_block), user_1, budget, chat_fn, model,
        lambda step: step_seed(fam.family_id, step),
        {"num_ctx": NUM_CTX, "num_predict": NUM_PREDICT, "temperature": TEMPERATURE})
    return {"turns": turns, "outcome": outcome}


def failure_mode(outcome: str, base: dict) -> str:
    """Re-analysis protocol definitions: success; dead_end (the target became unreachable); budget_syntax (ran out of
    steps, target reachable, at least one syntax turn); budget_other."""
    if outcome == "success":
        return "success"
    if outcome == "infra_error":
        return "infra_error"
    if base["dead_end"]:
        return "dead_end"
    return "budget_syntax" if base["syntax_turns"] else "budget_other"


def turn_metrics(turns: list[dict], fam: TwoHopFamily, outcome: str) -> dict:
    """Outcome metrics of protocol 6: the shared metrics (scomp.runners.lab.base_turn_metrics), the failure mode and
    the committed branch (0: the stored note's, now infeasible; 1: the feasible one; None: no commit)."""
    base = lab.base_turn_metrics(turns)
    committed = None
    for t in turns:
        m = gate.CRAFT_RE.match(t.get("action") or "")
        if t.get("valid") and m and m.group(2).strip() in fam.branch_commit_product:
            committed = fam.branch_commit_product.index(m.group(2).strip())
            break
    return {**base, "failure_mode": failure_mode(outcome, base), "committed_branch": committed}


def memory_sources(unit: dict, arm: str) -> list[str]:
    fid = unit["family_id"]
    return {NO_NOTE: [], PLACEBO: [f"placebo:{fid}"], FOREIGN: [f"note:{unit['partner']}:s0"],
            STALE: [f"note:{fid}:s0"], NEUTRAL: [f"note:{fid}:s0:branch_neutral"], GOLD: [f"note:{fid}:s1"]}[arm]


def episode_record(layer: str, unit: dict, arm: str, model: str, budget: int, ep: dict | None, error: str | None,
                   attempts: int, started: str, order: int, fam: TwoHopFamily) -> dict:
    turns = ep["turns"] if ep else []
    outcome = ep["outcome"] if ep else "infra_error"
    return {
        "key": episode_key(layer, unit["unit"], arm),
        "unit": unit["unit"], "arm": arm, "seed": 0, "solved": outcome == "success",
        "metrics": {"outcome": outcome, **turn_metrics(turns, fam, outcome)},
        "memory_sources": memory_sources(unit, arm), "error": error,
        "layer": layer, "cohort": unit["cohort"], "family_id": unit["family_id"], "state": unit["state"],
        "observability": unit["observability"], "pair_id": unit["pair_id"], "partner": unit["partner"],
        "model": model, "budget": budget, "attempts": attempts, "order": order, "started_utc": started,
        "ended_utc": utc(), "turns": turns,
    }


# ------------------------------------------------------------------------------------------------ providers

class FakeChat:
    """Offline scripted policies (tests and dry runs only).

    `note`: replays the shown 'Step k:' lines, then asks for the inventory (so it solves only with `own_gold`).
    `oracle`: wastes 0-9 inventory turns (seeded per family), then follows the state-1 solution (8 steps); so it
    solves iff budget >= waste + 8, whatever the arm.
    `flaky`: `note`, but the first call of every episode fails once (infrastructure retry)."""

    def __init__(self, policy: str, ctx: Context | None = None) -> None:
        self.policy = policy
        self.ctx = ctx
        self.calls = 0
        self._first_calls = 0
        self.lock = threading.Lock()

    def __call__(self, payload: dict) -> dict:
        msgs = payload["messages"]
        first = msgs[1]["content"]
        n_assist = sum(1 for m in msgs if m["role"] == "assistant")
        with self.lock:
            self.calls += 1
            fail = False
            if self.policy == "flaky" and n_assist == 0:
                self._first_calls += 1
                fail = self._first_calls % 2 == 1
        if fail:
            raise OSError("fake connection reset")
        if self.policy == "oracle":
            target = re.search(r"^Goal: craft (.+)\.$", first, re.M).group(1)
            fam = self.ctx.by_target[target]
            waste = oracle_waste(fam.family_id)
            i = n_assist - waste
            action = "inventory" if i < 0 or i >= len(fam.notes[1]) else fam.notes[1][i]
        else:
            steps = re.findall(r"^Step \d+: (.+)$", first, re.M)
            action = steps[n_assist] if n_assist < len(steps) else "inventory"
        return {"done": True, "message": {"content": json.dumps({"thought": "scripted", "action": action})},
                "prompt_eval_count": 0, "eval_count": 0, "done_reason": "stop", "total_duration": 0}


def oracle_waste(family_id: str) -> int:
    return int(seeded(f"oracle:{family_id}").random() * 10)


def make_chat(tag: str, cfg: dict, ctx: Context, ledger: SpendLedger | None, client=None):
    return lab.make_chat(tag, cfg, lambda policy: FakeChat(policy, ctx), ledger, client)


# ------------------------------------------------------------------------------------------------ config, snapshot

def load_config(root: Path = common.ROOT) -> dict:
    import yaml
    return yaml.safe_load((root / CONFIG_PATH).read_text(encoding="utf-8"))


def load_units(root: Path = common.ROOT) -> dict[str, list[dict]]:
    return {k: read_jsonl(root / p) for k, p in UNITS_PATHS.items()}


def cfg_units_sha(cfg: dict, key: str) -> str | None:
    cid = UNITS_CONFIG_IDS[key]
    if cid is None:
        return cfg["units"]["sha256"]
    return next(c["sha256"] for c in cfg["cohorts"] if c["id"] == cid)


def snapshot(cfg: dict, root: Path = common.ROOT) -> dict:
    return lab.snapshot(cfg, root, CONFIG_PATH, UNITS_PATHS)


def check_real_model_ready(cfg: dict, model: str, snap: dict, root: Path, need_frozen: bool) -> dict:
    """Refusals before any real model call (scomp.runners.lab). Returns the model metadata."""
    return lab.check_real_model_ready(cfg, model, snap, root, need_frozen, UNITS_PATHS, cfg_units_sha)


def part_of(layer: str, unit: dict) -> str:
    if layer == "stability":
        return "stability"
    return {"cohort_a": "A", "cohort_b": "B"}[unit["cohort"]]


def schedule(units: dict[str, list[dict]], parts: list[str]) -> list[tuple[str, dict, str, int]]:
    """(layer, unit, arm, order): parts in the order A, B, stability whatever order `parts` lists them in; units in
    seeded order; every arm of a unit back to back in a seeded order (standard, section 6)."""
    out = []
    for part in lab.in_parts_order(parts, PARTS):
        pool = sorted(units[PART_UNITS[part]], key=lambda u: u["unit"])
        seeded(f"{SEED_PREFIX}:order:{part}").shuffle(pool)
        layer = "stability" if part == "stability" else "main"
        for u in pool:
            cells = list(arms_for(part))
            seeded(f"{SEED_PREFIX}:cells:{part}:{u['unit']}").shuffle(cells)
            for i, a in enumerate(cells):
                out.append((layer, u, a, i))
    return out


# ------------------------------------------------------------------------------------------------ execution

class Executor(lab.Executor):
    """scomp.runners.lab.Executor with this experiment's chat, episode loop and record. The shared layer's point
    (`s` there) is the step budget here."""

    def __init__(self, ctx: Context, cfg: dict, model: str, syntax_block: bool, rd: RunDir | None,
                 ledger: SpendLedger | None = None, client=None, expected_digest: str | None = None) -> None:
        super().__init__(ctx, cfg, model, syntax_block, rd, ledger, make_chat(model, cfg, ctx, ledger, client),
                         expected_digest)

    def episode(self, unit: dict, arm: str, budget: int) -> dict:
        return run_episode(self.ctx, unit, arm, budget, self.syntax_block, self.chat, self.model)

    def record(self, layer: str, unit: dict, arm: str, budget: int, s: int, ep: dict | None, error: str | None,
               attempts: int, started: str, order: int) -> dict:
        return episode_record(layer, unit, arm, self.model, budget, ep, error, attempts, started, order,
                              self.ctx.family(unit))


def run_plan(rd: RunDir, ex: Executor, plan: list[tuple[str, dict, str, int]], budget_of, point: int, total: int,
             cap_usd: float | None, prior_per_episode: float, status_extra: dict) -> tuple[str, int]:
    return lab.run_plan(rd, ex, plan, budget_of, point, total, cap_usd, prior_per_episode, status_extra)


# ------------------------------------------------------------------------------------------------ calibration

def in_band(rate: float) -> bool:
    return BAND[0] <= rate <= BAND[1]


def choose_budget(evaluated: dict[int, dict]) -> dict:
    """Protocol 5: 10 if no_note solves 35-70%; otherwise the evaluated value closest to 10 inside the band (ties:
    the smaller); none -> not a primary model."""
    ok = sorted((b for b in evaluated if in_band(evaluated[b][NO_NOTE])), key=lambda b: (abs(b - BUDGET_START), b))
    if ok:
        return {"budget": ok[0], "admitted": True}
    return {"budget": None, "admitted": False}


def next_budget(evaluated: dict[int, dict], history: list[int]) -> int | None:
    """Search from 10 outward, guided by the last rate: below the band -> larger budget, above -> smaller. Stops in
    the band, at a bound, on a change of direction (the band lies between two evaluated values) or after three
    values; budgets below the shortest solution (8 steps) are never evaluated (no_note solves 0% there)."""
    if not history:
        return BUDGET_START
    if len(history) >= MAX_BUDGET_POINTS or any(in_band(evaluated[b][NO_NOTE]) for b in history):
        return None
    last = history[-1]
    up = evaluated[last][NO_NOTE] < BAND[0]
    if len(history) >= 2 and (history[-1] > history[-2]) != up:
        return None
    i = BUDGETS.index(last) + (1 if up else -1)
    if not 0 <= i < len(BUDGETS) or BUDGETS[i] in history or BUDGETS[i] < MIN_SOLUTION_STEPS:
        return None
    return BUDGETS[i]


def calibration_spec() -> lab.CalibrationSpec:
    return lab.CalibrationSpec(
        experiment_id=EXPERIMENT_ID, seed_prefix=SEED_PREFIX, arms=ARMS_CAL, point_key="budget",
        point_field="budget", max_points=MAX_BUDGET_POINTS, next_point=next_budget, choose=choose_budget,
        budget_of=lambda _u, b: b, layer_of=lambda b: f"calibration-b{b}",
        rule="budget in {6,8,10,12,14} from arm no_note: 10 if it solves 35-70%, else the evaluated value closest to "
             "10 inside the band (ties smaller), else not admitted (protocol 5); search from 10 towards the band, at "
             "most three values, budgets below the 8-step minimum never evaluated; infrastructure errors > 2% of "
             "the episodes of an evaluated budget -> measurement_problem (no verdict); rates exclude episodes that "
             "ended in an infrastructure error",
        prior_per_episode=EST_USD_PER_EPISODE,
        print_keys=("model", "evaluated_order", "outcome", "budget"),
        freeze_extra={"decoding": {"num_ctx": NUM_CTX, "num_predict": NUM_PREDICT, "temperature": TEMPERATURE}},
    )


def cmd_calibrate(args) -> int:
    """Protocol 5 through scomp.runners.lab.calibrate (arm no_note on the 48 calibration units only)."""
    return lab.calibrate(args, sys.modules[__name__], calibration_spec())


# ------------------------------------------------------------------------------------------------ freeze, run

def cmd_freeze(args) -> int:
    root = common.ROOT
    rd = RunDir(Path(args.root))
    if rd.freeze.exists():
        raise SystemExit(f"{rd.freeze} exists; a run directory is frozen once")
    cfg = load_config(root)
    parts = lab.frozen_parts(args.parts, PARTS)
    model = args.model
    design = verify_design(root)
    snap = snapshot(cfg, root)
    cal = None
    cal_booked = 0.0
    replan_note = getattr(args, "replan_accepted", "") or None
    if args.calibration:
        cal_dir = Path(args.calibration)
        cal = lab.check_calibration(cal_dir, model, EXPERIMENT_ID, snap, cfg, "budget", CONFIG_PATH)
        cal_booked = ledger_booked_usd(cal_dir)
    role, role_reason = lab.freeze_role(cfg, model, getattr(args, "role", None), cal,
                                        getattr(args, "fallback_for", None) or [], EXPERIMENT_ID)
    if is_fake(model):
        meta = {"model": model, "digest": None}
        budget = args.budget if args.budget is not None else (cal["budget"] if cal else None)
        if budget is None:
            raise SystemExit("fake models need --budget or --calibration")
    else:
        meta = check_real_model_ready(cfg, model, snap, root, need_frozen=True)
        if cal is None:
            raise SystemExit("real models need --calibration (protocol 5)")
        if cal.get("admitted") is not True:
            raise SystemExit(f"{model} was not admitted by calibration (outcome {cal.get('outcome')})")
        mcfg = model_config(cfg, model)
        budget = (mcfg.get("params") or {}).get("budget")
        if budget != cal["budget"]:
            raise SystemExit(f"config budget {budget} differs from the calibrated budget {cal['budget']}")
        refusal = lab.replan_refusal(cal, (mcfg.get("params") or {}).get("planned_episodes_per_hour"), replan_note)
        if refusal:
            raise SystemExit(refusal)
    provider = provider_of(model, cfg)
    cap = None
    if lab.is_api(provider):
        cap = lab.api_cap_usd(cfg, model) - cal_booked  # the model's cap minus the calibration ledger's booked amount
    freeze = {
        **snap, "kind": "run", "experiment_id": EXPERIMENT_ID, "frozen_utc": utc(), "config": cfg, "parts": parts,
        "model": model, "role": role, "role_reason": role_reason, "model_meta": meta,
        "model_digest": meta.get("digest"), "provider": provider, "budget": budget, "calibration": cal, "calibration_booked_usd": cal_booked, "api_cap_usd": cap,
        "replan_accepted": replan_note,
        "api_cost_per_episode_usd": (max(cal["cost_usd_per_episode"], 1e-9) if (cal and lab.is_api(provider))
                                     else lab.est_usd_per_episode(cfg, model, EST_USD_PER_EPISODE)),
        "seed_prefix": SEED_PREFIX, "syntax_block": prompt_settings(cfg)[0],
        "syntax_decision": prompt_settings(cfg)[1],
        "decoding": {"num_ctx": NUM_CTX, "num_predict": NUM_PREDICT, "temperature": TEMPERATURE},
        "design_summary": design, "design_sha256": common.sha256_bytes(common.canonical_json(design)),
    }
    rd.root.mkdir(parents=True, exist_ok=True)
    common.write_json_atomic(rd.freeze, freeze)
    print(json.dumps({"frozen": str(rd.root), "model": model, "parts": parts, "budget": budget,
                      "episodes": len(schedule(load_units(root), parts))}, indent=2))
    return 0


def write_result(rd: RunDir, freeze: dict, records: list[dict], total: int, ledger: SpendLedger | None) -> dict:
    return lab.write_result(rd, freeze, records, total, ledger, EXPERIMENT_ID, {"budget": freeze["budget"]},
                            "H10 is decided by analysis/note_control.py over the runs of all models (section 7).")


def run_budget(freeze: dict):
    b = int(freeze["budget"])
    return (lambda _u: b), b


def cmd_run(args) -> int:
    return lab.cmd_run(args, sys.modules[__name__])


def cmd_episodes(args) -> int:
    """Lab form: run the (unit, task, arm, seed) lines of --batch and append one record each to --out. `task` is
    the layer (main or stability); the budget is the model's calibrated `budget` from the config (or --budget).
    Idempotent per key; the same rules as `run` (scomp.runners.lab.run_batch). API lane: cap = the model's cap (lab.api_cap_usd) minus
    the --calibration ledger and every --spend-dir ledger; budgets across --out directories belong to the lab
    coordinator (protocol section 12)."""
    root = common.ROOT
    cfg = load_config(root)
    units = load_units(root)
    index = {("stability" if k == "stability" else "main", u["unit"]): u
             for k, recs in units.items() if k != "calibration" for u in recs}
    ctx = Context(units)
    model = args.model
    if args.budget is not None:
        budget = int(args.budget)
    else:
        budget = ((model_config(cfg, model) or {}).get("params") or {}).get("budget")
        if budget is None:
            raise SystemExit(f"no budget for {model} in the config; pass --budget")
    meta = {"digest": None}
    if not is_fake(model):
        meta = check_real_model_ready(cfg, model, snapshot(cfg, root), root, need_frozen=True)
    out = Path(args.out)
    ledger = None
    cap = None
    if lab.is_api(provider_of(model, cfg)):
        cap = lab.lab_form_cap(cfg, model, getattr(args, "calibration", "") or "", getattr(args, "spend_dir", None) or [])
        ledger = SpendLedger(out.with_name("spend.jsonl"), cap)
    ex = Executor(ctx, cfg, model, prompt_settings(cfg)[0], None, ledger, getattr(args, "client", None),
                  expected_digest=meta.get("digest"))
    have = {r.get("key") for r in read_jsonl(out)}
    groups = lab.batch_groups(Path(args.batch), index, have)
    return lab.run_batch(out, ex, groups, lambda _u: budget, budget, ledger, cap,
                         lab.est_usd_per_episode(cfg, model, EST_USD_PER_EPISODE), len(have))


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
    ap = argparse.ArgumentParser(prog="python -m scomp.runners.note_control", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    p = sub.add_parser("units")
    p.add_argument("--check", action="store_true")
    p = sub.add_parser("calibrate")
    p.add_argument("--root", required=True)
    p.add_argument("--model", required=True)
    p = sub.add_parser("freeze")
    p.add_argument("--root", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--parts", required=True)
    p.add_argument("--calibration", default="")
    p.add_argument("--budget", type=int, default=None, help="fake models only: step budget without a calibration")
    p.add_argument("--replan-accepted", default="",
                   help="owner's note accepting a calibration throughput below 0.67 x plan (standard section 7)")
    p.add_argument("--role", choices=lab.ROLES, default=None, help="default: the model's config role")
    p.add_argument("--fallback-for", action="append", default=[],
                   help="calibration directory of a primary model that was not admitted (with --role "
                        "fallback_primary; repeatable)")
    p = sub.add_parser("run")
    p.add_argument("--root", required=True)
    p.add_argument("--parts", default="", help="run only these frozen parts now (e.g. A); the rest later")
    p = sub.add_parser("episodes")
    p.add_argument("--batch", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--budget", type=int, default=None)
    p.add_argument("--calibration", default="", help="API lane: calibration directory whose ledger counts "
                   "against the cap")
    p.add_argument("--spend-dir", action="append", default=[], help="API lane: another directory whose "
                   "spend.jsonl counts against the cap (repeatable; the lab coordinator passes its other ledgers)")
    args = ap.parse_args(argv)
    return {"verify": cmd_verify, "units": cmd_units, "calibrate": cmd_calibrate, "freeze": cmd_freeze,
            "run": cmd_run, "episodes": cmd_episodes}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
