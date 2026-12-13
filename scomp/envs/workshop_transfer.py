"""Training-state generator of SCOMP-EXPERIENCE-TRANSFER (protocol docs/protocols/SCOMP-EXPERIENCE-TRANSFER.md, 3.1-3.2).

Environment version "1+training-state": the SCOMP-PROBE-NEWSTRUCT family (`scomp.envs.workshop_probe.ProbeFamily`,
imported and never edited) with one extra state per family and this experiment's own word lists.

- `TransferFamily` subclasses `ProbeFamily` without new fields. Its three test states are the NEWSTRUCT states
  unchanged (`feasible`, `infeasible_visible`, `infeasible_unknown`: r_n and one distractor `unknown`, the alternative's
  raw item too in two of them). The extra state `training` is fully visible (frozen "complete" manifest header of the
  two-hop template) and only branch n is feasible: r_n = 1, the alternative's raw item r_a = 0 and, for k = 3, the
  third branch's raw item r_x = 0. Every other raw item (the stock-1 core, the auxiliary items, the decoy) has the
  same stock in training and in every test state (pinned stock, protocol 3.2), so the agent's own branch-n procedure
  can fail in a test state only through r_n; every test state differs from training at least in the visibility of
  r_n (hidden in every test state).
- The simulator is the frozen two-hop `WorkshopEnv`, which reads only `recipes`, `target`, `true_stock(state)` and
  `observation(state)`; the inherited safe policy and L*_safe work for the training state as well (2d + 2: nothing is
  unknown, so nothing is probed).
- Word lists (`WORDS`): three parts (calibration, cohort A, cohort B), six role pools each, pairwise disjoint, and
  disjoint from every earlier list (SCOMP-PROBE-NEWSTRUCT `workshop_probe.WORDS`, vocab-2hop-v1, vocab-note-v1) and
  from the reserved words (`check_words`). Family ids: `tk` (calibration), `ta` (cohort A), `tb` (cohort B); cohort B
  uses cohort A's generator seed + 1. Names avoid the caller's `forbidden` set (prior literals and family names).
- The catalog shuffle uses this experiment's label, so a family's catalog order is the same in all four of its states
  and unrelated to any NEWSTRUCT family.

Pure: standard library and the frozen generator modules only, no I/O.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from scomp.envs import workshop_probe as wp
from scomp.envs.workshop_2hop import WorkshopEnv  # noqa: F401  (the simulator used with these families)

GENERATOR_VERSION = "workshop-transfer-v1"
ENV_VERSION = "1+training-state"
LABEL = "scomp-experience-transfer"  # catalog shuffle namespace
TRAINING = "training"
TEST_STATES = wp.STATES
STATES = (TRAINING, *TEST_STATES)
NOTE, ALT, THIRD = wp.NOTE, wp.ALT, wp.THIRD
CELLS = wp.CELLS
VISIBLE_HEADER = "Workshop stock manifest (complete; finite and non-renewable):"  # frozen two-hop "visible" header

# (cohort, family-id prefix, families, generator seed); cohort B uses cohort A's seed + 1.
COHORTS: tuple[tuple[str, str, int, int], ...] = (
    ("calibration", "tk", 16, 0),
    ("cohort_a", "ta", 96, 1),
    ("cohort_b", "tb", 96, 2),
)

# Written for this experiment (2026-12-07); `check_words` proves them disjoint from every earlier list.
WORDS: dict[str, dict[str, tuple[str, ...]]] = {
    "calibration": {
        "materials": ("anise", "cardamom", "cumin", "fennel", "nutmeg", "paprika", "sumac", "turmeric", "clove",
                      "ginger", "mace", "caraway", "coriander", "dill"),
        "pieces": ("kernel", "husk", "pod", "seedlet", "sprig", "frond", "petal", "stalk", "tuber", "bulb", "pip",
                   "burr", "catkin", "spore"),
        "places": ("lakeside", "uptown", "midland", "frontier", "seaport", "hinterland"),
        "devices": ("sousaphone", "bassoon", "oboe", "piccolo", "tuba", "cornet"),
        "styles": ("airy", "bouncy", "chunky", "dapper", "fluffy", "glossy", "hefty", "jumbo", "lanky", "plush"),
        "members": ("awning", "balcony", "cornice", "dormer", "eave", "gable", "parapet", "pediment", "portico",
                    "veranda"),
    },
    "cohort_a": {
        "materials": ("apricot", "banana", "cranberry", "damson", "elderberry", "fig", "guava", "kiwi", "lemon",
                      "lime", "lychee", "mango", "melon", "nectarine", "papaya", "peach", "pear", "persimmon", "plum",
                      "quince", "raisin", "rhubarb", "tangerine", "date", "currant", "gooseberry", "mulberry",
                      "kumquat", "pomelo", "loquat"),
        "pieces": ("rind", "peel", "zest", "pulp", "juice", "nectar", "syrup", "jam", "jelly", "compote", "puree",
                   "chutney", "relish", "preserve", "cordial", "tincture", "extract", "essence", "infusion", "brine",
                   "pickle", "mash", "candy", "drop", "biscuit", "cake", "tart", "pie", "muffin", "scone"),
        "places": ("andean", "aegean", "baltic", "caspian", "celtic", "nordic", "pacific", "atlantic", "iberian",
                   "balkan", "saharan", "siberian"),
        "devices": ("toaster", "blender", "kettle", "percolator", "dehydrator", "juicer", "mixer", "grinder",
                    "steamer", "fryer", "smoker", "rotisserie"),
        "styles": ("breezy", "cheery", "dusky", "frosty", "gusty", "hazy", "icy", "misty", "muggy", "rainy", "snowy",
                   "stormy", "sunny", "windy", "balmy", "chilly"),
        "members": ("flap", "hopper", "chute", "funnel", "nozzle", "spout", "tray", "basin", "bin", "chamber",
                    "vessel", "reservoir", "trough", "duct", "vent", "hood"),
    },
    "cohort_b": {
        "materials": ("albatross", "bittern", "bunting", "cormorant", "curlew", "dunlin", "egret", "finch", "gannet",
                      "grebe", "heron", "ibis", "jackdaw", "kestrel", "lapwing", "linnet", "magpie", "merlin",
                      "nightjar", "oriole", "osprey", "pelican", "petrel", "plover", "puffin", "raven", "shrike",
                      "siskin", "swallow", "warbler"),
        "pieces": ("envelope", "folder", "binder", "ledger", "notepad", "postcard", "stamp", "label", "sticker",
                   "receipt", "ticket", "voucher", "leaflet", "pamphlet", "booklet", "brochure", "journal", "diary",
                   "almanac", "atlas", "manual", "scroll", "parchment", "vellum", "papyrus", "card", "memo",
                   "dossier", "portfolio", "register"),
        "places": ("rural", "urban", "civic", "royal", "imperial", "municipal", "colonial", "federal", "regional",
                   "provincial", "metropolitan", "village"),
        "devices": ("printer", "scanner", "plotter", "laminator", "shredder", "stapler", "router", "modem", "server",
                    "terminal", "keyboard", "monitor"),
        "styles": ("beige", "khaki", "maroon", "mauve", "lilac", "navy", "rose", "rust", "sepia", "tawny", "ashen",
                   "russet", "auburn", "cerise", "taupe", "fawn"),
        "members": ("pinnacle", "spire", "steeple", "belfry", "cupola", "minaret", "arcade", "atrium", "cloister",
                    "crypt", "nave", "apse", "transept", "chancel", "vestry", "narthex"),
    },
}
# Reserved: NEWSTRUCT's reserved words plus the state and memory words of this experiment.
RESERVED_WORDS = wp.RESERVED_WORDS | frozenset({"training", "test", "note", "memory", "bank", "attempt"})
RESERVED_NAMES = wp.RESERVED_NAMES


def earlier_words() -> frozenset[str]:
    """Every word of the earlier word lists: SCOMP-PROBE-NEWSTRUCT, vocab-2hop-v1 and vocab-note-v1."""
    from scomp.envs import vocab_2hop, vocab_note
    out: set[str] = set()
    for pools in wp.WORDS.values():
        for pool in pools.values():
            out.update(pool)
    for pool in vocab_2hop.POOLS.values():
        out.update(pool)
    out.update(vocab_note.all_words())
    return frozenset(out)


def check_words(other_words: Iterable[str] | None = None) -> None:
    """Pools pairwise disjoint across cohorts and roles, well formed, not reserved, not in an earlier list."""
    other = set(earlier_words() if other_words is None else other_words)
    seen: dict[str, str] = {}
    for cohort, pools in WORDS.items():
        for role, pool in pools.items():
            if len(set(pool)) != len(pool):
                raise ValueError(f"duplicate word in {cohort}/{role}")
            for w in pool:
                where = f"{cohort}/{role}"
                if w in seen:
                    raise ValueError(f"word {w!r} in {seen[w]} and {where}")
                if w in RESERVED_WORDS or not re.fullmatch(r"[a-z][a-z\-]*", w):
                    raise ValueError(f"reserved or malformed word {w!r} in {where}")
                if w in other:
                    raise ValueError(f"word {w!r} of {where} is in an earlier word list")
                seen[w] = where


# ------------------------------------------------------------------------------------------------ family

@dataclass(frozen=True)
class TransferFamily(wp.ProbeFamily):
    """A NEWSTRUCT family with the extra fully visible `training` state (module docstring)."""

    label: str = LABEL

    def true_stock(self, state: str) -> dict[str, int]:
        if state != TRAINING:
            return super().true_stock(state)
        stock = {self.scarce_core: 1, self.decoy: wp.DECOY_QTY}
        for a in self.aux_items():
            stock[a] = wp.AUX_QTY
        stock[self.branch_raw[NOTE]] = 1
        for j in range(1, self.k):
            stock[self.branch_raw[j]] = 0
        return dict(sorted(stock.items()))

    def hidden(self, state: str) -> tuple[str, ...]:
        if state == TRAINING:
            return ()
        return super().hidden(state)

    def observation(self, state: str) -> str:
        if state != TRAINING:
            return super().observation(state)
        cmds_text = "Crafting catalog:\n" + "\n".join(self.commands())
        lines = [f"- {item}: {qty}" for item, qty in self.true_stock(state).items()]
        return f"{cmds_text}\n\n{VISIBLE_HEADER}\n" + "\n".join(lines) + f"\n\nGoal: craft {self.target}."

    def feasible_branch(self, state: str) -> int:
        return NOTE if state == TRAINING else super().feasible_branch(state)

    def goal(self) -> str:
        """The goal text the memory bank stores and retrieves by (frozen bank format: 'craft <target>')."""
        return f"craft {self.target}"

    def pinned_items(self) -> tuple[str, ...]:
        """Raw items whose stock is pinned between training and test (protocol 3.2): all but r_n, the alternative
        branch items and the distractor."""
        free = {*self.branch_raw, self.distractor_item()}
        raws = (self.scarce_core, self.decoy, *self.aux_items(), *self.branch_raw)
        return tuple(sorted(x for x in raws if x not in free))


def from_spec(spec: dict) -> TransferFamily:
    return TransferFamily(
        family_id=spec["family_id"], cohort=spec["cohort"], cell=(int(spec["k"]), int(spec["d"])), p=int(spec["p"]),
        target=spec["target"], scarce_core=spec["core"], aux=tuple(spec["aux"]),
        branch_raw=tuple(spec["branch_raw"]), prefixes=tuple(spec["prefixes"]), members=tuple(spec["members"]),
        decoy=spec["decoy"], distractor=spec["distractor"])


# ------------------------------------------------------------------------------------------------ generator

def cell_counts(cohort: str, n: int, seed: int) -> list[tuple[tuple[int, int], int]]:
    """Families per (k, d) cell: n / 12 each when n is a multiple of 12 (16 per cell); otherwise even counts that
    differ by 2 at most, the larger ones in seeded cells (calibration, 16 families: 4, 4, 2, 2, 2, 2)."""
    if n % len(CELLS) == 0:
        return [(c, n // len(CELLS)) for c in CELLS]
    pairs = n // 2
    base, extra = divmod(pairs, len(CELLS))
    order = list(CELLS)
    wp.seeded(f"{GENERATOR_VERSION}:{seed}:{cohort}:cells").shuffle(order)
    big = set(order[:extra])
    return [(c, 2 * (base + (1 if c in big else 0))) for c in CELLS]


def generate(forbidden: frozenset[str] = frozenset()) -> dict[str, tuple[TransferFamily, ...]]:
    """Every cohort's families; deterministic for a given `forbidden` name set. Within a cohort, targets and raw items
    are unique; product names are unique within a family; no name is in `forbidden` or a reserved name."""
    check_words()
    out: dict[str, tuple[TransferFamily, ...]] = {}
    for cohort, prefix, n, seed in COHORTS:
        w = WORDS[cohort]
        rng = wp.seeded(f"{GENERATOR_VERSION}:{seed}:{cohort}")
        used: set[str] = set(RESERVED_NAMES)
        fams: list[TransferFamily] = []
        idx = 0

        def fresh(first: tuple[str, ...], second: tuple[str, ...]) -> str:
            for _ in range(200_000):
                name = f"{rng.choice(first)} {rng.choice(second)}"
                if name not in used and name not in forbidden:
                    used.add(name)
                    return name
            raise RuntimeError(f"vocabulary exhausted in {cohort}")  # pragma: no cover

        for (k, d), count in cell_counts(cohort, n, seed):
            kinds = ["decoy"] * count
            if k == 3:
                kinds = ["third_branch"] * (count // 2) + ["decoy"] * (count - count // 2)
                rng.shuffle(kinds)
            for pos in range(count):
                idx += 1
                p = rng.randint(2, d)
                target = fresh(w["places"], w["devices"])
                core = fresh(w["materials"], w["pieces"])
                aux = tuple(None if i == p else fresh(w["materials"], w["pieces"]) for i in range(1, d + 1))
                branch_raw = tuple(fresh(w["materials"], w["pieces"]) for _ in range(k))
                decoy = fresh(w["materials"], w["pieces"])
                for _ in range(200_000):
                    prefixes = tuple(rng.sample(w["styles"], k))
                    members = tuple(rng.sample(w["members"], d))
                    prods = {f"{a} {b}" for a in prefixes for b in members}
                    if not (prods & forbidden) and not (prods & RESERVED_NAMES):
                        break
                else:  # pragma: no cover
                    raise RuntimeError(f"no admissible products for {cohort} family {idx}")
                for extra in (f"{decoy} mat", f"{decoy} tab"):
                    if extra in forbidden:  # pragma: no cover - three-word names
                        raise RuntimeError(f"decoy product {extra!r} is a prior name")
                fams.append(TransferFamily(
                    family_id=f"{prefix}{idx:03d}", cohort=cohort, cell=(k, d), p=p, target=target,
                    scarce_core=core, aux=aux, branch_raw=branch_raw, prefixes=prefixes, members=members,
                    decoy=decoy, distractor=kinds[pos]))
        out[cohort] = tuple(fams)
    return out
