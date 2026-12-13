"""Harder workshop structures for SCOMP-NEWSTRUCT-HARD (protocol docs/protocols/SCOMP-NEWSTRUCT-HARD.md, section 3).

A new generator version beside the frozen SCOMP-PROBE-NEWSTRUCT generator (`scomp.envs.workshop_probe`, unchanged
and not imported for its families). Families run in the frozen two-hop simulator `scomp.envs.workshop_2hop.WorkshopEnv`
(it reads only `recipes`, `target`, `true_stock(state)` and `observation(state)`), with the frozen command language,
stock rules, dead-end detection and observation format.

The structure is NEWSTRUCT's, widened along three axes (the difficulty grid `LEVELS`):

- **branches** k: the note branch n (index 0), the alternative a (index 1, feasible iff the note is not) and k - 2
  dead branches (indices 2..k-1, raw item stock 0 in every state);
- **depth** d: d crafting steps per branch, then the target. Step 1 commits the stock-1 scarce core (irreversible);
  the branch raw item r_j enters at step p in {2..d}; every other step uses a shared auxiliary raw item (stock 2, the
  exact amount one branch needs);
- **unknown distractors**: `dead_unknown` dead branches whose raw item is `unknown` (the others show stock 0), and
  `decoys` decoy raw items (stock 2, `unknown`), each used only by two decoy recipes in the frozen `mat` / `tab`
  pattern (`<decoy> mat` from 2 decoy; `<decoy> tab` from 1 auxiliary item + 1 decoy, so crafting a tab spends an
  auxiliary item a branch needs).

Test states (`STATES`), as in NEWSTRUCT: `feasible` (r_n = 1, r_a = 0 unknown), `infeasible_visible` (r_n = 0, r_a = 1
shown), `infeasible_unknown` (r_n = 0, r_a = 1 unknown). r_n and every distractor are unknown in every state, so the
feasible and infeasible-unknown observations are identical (the note's executability is invisible).

The stored note is branch n's optimal action sequence (`note()`, 2d + 2 actions), the frozen two-hop pattern.

L*_safe (protocol 3.4) is the length of the **longest** successful run of the non-clairvoyant safe policy over the
orders in which it may try the alternatives whose raw item is unknown (`safe_policy`, `safe_plan`, `l_safe`). The
policy starts on the note's branch and probes (`get 1 <item>`) the unknown raw item of a branch before its
irreversible commit; after a Short stock it takes a branch whose raw item is visibly available, else probes the
unknown ones one by one. NEWSTRUCT used the shortest run over these orders (one unknown alternative at most besides
r_a); with up to `dead_unknown` dead alternatives the shortest run would reward a lucky order, so the budget here
lets every such order succeed: 2d + 2 (note feasible), 2d + 3 (infeasible, alternative visible), 2d + 3 +
dead_unknown (infeasible, alternative unknown).

Vocabulary: three word lists (calibration, cohort A, cohort B), written for this experiment, pairwise disjoint, with
six role pools each that are pairwise disjoint (raw items, products and targets never coincide), and disjoint from
the NEWSTRUCT word lists and the vocab-2hop pools (`check_words`). Names are unique within a family; targets are
unique within a (level, cohort); the two families of a foreign-example pair share no name.
"""
from __future__ import annotations

import functools
import hashlib
import itertools
import random
import re
from dataclasses import dataclass
from typing import Iterable

from scomp.envs.workshop_2hop import Recipe, WorkshopEnv

GENERATOR_VERSION = "workshop-hard-v1"
LABEL = "scomp-newstruct-hard"  # catalog shuffle namespace
STATES = ("feasible", "infeasible_visible", "infeasible_unknown")
INFEASIBLE = ("infeasible_visible", "infeasible_unknown")
AUX_QTY = 2
DECOY_QTY = 2
NOTE, ALT = 0, 1


@dataclass(frozen=True)
class Level:
    """One structure level of the difficulty grid (protocol section 3.2)."""
    id: str
    ks: tuple[int, int]
    depths: tuple[int, int, int]
    dead_unknown: int  # dead branches whose raw item is unknown (the other dead branches show stock 0)
    decoys: int        # decoy raw items, all unknown

    @property
    def cells(self) -> tuple[tuple[int, int], ...]:
        return tuple((k, d) for k in self.ks for d in self.depths)

    @property
    def distractors(self) -> int:
        return self.dead_unknown + self.decoys


# The difficulty grid, fixed before any data (protocol section 3.2). Ordered from easier to harder; each level is
# harder than the previous one on at least one axis and easier on none. NEWSTRUCT itself is k {2,3}, d {3,4,5},
# one unknown distractor.
LEVELS: tuple[Level, ...] = (
    Level("H1", (3, 4), (5, 6, 7), 1, 1),
    Level("H2", (3, 4), (6, 7, 8), 1, 2),
    Level("H3", (4, 5), (7, 8, 9), 2, 2),
    Level("H4", (4, 5), (8, 9, 10), 2, 3),
    Level("H5", (5, 6), (9, 10, 11), 2, 4),
)
LEVEL_BY_ID = {lv.id: lv for lv in LEVELS}
LEVEL_IDS = tuple(lv.id for lv in LEVELS)

# (cohort, family-id prefix, families). Seeds are derived from (generator version, level, cohort).
COHORTS: tuple[tuple[str, str, int], ...] = (
    ("calibration", "hk", 16),
    ("cohort_a", "ha", 96),
    ("cohort_b", "hb", 96),
)

# ------------------------------------------------------------------------------------------------ word lists
WORDS: dict[str, dict[str, tuple[str, ...]]] = {
    "calibration": {
        "materials": ("chervil", "lovage", "sorrel", "borage", "hyssop", "marjoram", "sesame", "mustard", "savory",
                      "sage", "balm", "vanilla", "cinnamon", "allspice", "angelica", "rue", "tarragon", "oregano",
                      "thyme", "basil"),
        "pieces": ("spur", "node", "awn", "glume", "seedling", "culm", "stolon", "rhizome", "tendril", "thorn",
                   "scape", "sepal", "bract", "umbel", "acorn", "panicle", "nutlet", "berry", "drupe", "germ"),
        "places": ("upper", "lower", "outer", "inner", "middle", "distant", "nearby", "frontal", "rearward",
                   "lateral", "medial", "dorsal"),
        "devices": ("loom", "carousel", "bandsaw", "jigsaw", "planer", "edger", "sander", "shaper", "vise",
                    "mortiser", "jointer", "adze"),
        "styles": ("matte", "oiled", "waxed", "frosted", "brushed", "polished", "hammered", "etched", "gilded",
                   "burnished", "anodized", "tempered", "annealed", "forged", "cast", "rolled"),
        "members": ("stile", "mortise", "dovetail", "rabbet", "dado", "chamfer", "fillet", "bevel", "soffit",
                    "architrave", "frieze", "pilaster", "baluster", "spandrel"),
    },
    "cohort_a": {
        "materials": ("barley", "oat", "rye", "millet", "sorghum", "quinoa", "spelt", "buckwheat", "maize", "rice",
                      "wheat", "lentil", "chickpea", "soy", "pea", "bean", "almond", "cashew", "pecan", "pistachio"),
        "pieces": ("sack", "jar", "tub", "pail", "hamper", "carton", "packet", "parcel", "basket", "wad", "jug", "loaf",
                   "scoop", "pinch", "handful", "dollop", "measure", "portion", "ration", "batch"),
        "places": ("manorial", "parochial", "ducal", "baronial", "borough", "county", "hamlet", "suburban", "township",
                   "national", "diocesan", "cantonal"),
        "devices": ("dishwasher", "popper", "slicer", "ricer", "proofer", "broiler", "icemaker", "breadmaker",
                    "roaster", "crockpot", "griddle", "skillet"),
        "styles": ("tiny", "huge", "slender", "broad", "narrow", "wide", "thick", "thin", "tall", "squat", "round",
                   "square", "oval", "flat", "curved", "angled"),
        "members": ("elbow", "wrist", "ankle", "knee", "hip", "shoulder", "heel", "toe", "thumb", "finger", "brow",
                    "cheek", "chin", "jaw"),
    },
    "cohort_b": {
        "materials": ("seersucker", "chambray", "damask", "brocade", "jacquard", "twill", "serge", "crepe", "taffeta",
                      "voile", "calico", "corduroy", "cashmere", "mohair", "angora", "alpaca", "rayon", "polyester",
                      "organza", "poplin"),
        "pieces": ("placket", "dart", "hem", "seam", "cuff", "pleat", "ruffle", "godet", "bodice", "flounce",
                   "quilt", "scarf", "shawl", "hemline", "lace", "drape", "sheath", "wrap", "fold", "twist"),
        "places": ("ionian", "tyrrhenian", "ligurian", "adriatic", "barents", "bering", "arafura", "sargasso", "tasman",
                   "weddell", "arabian", "laptev"),
        "devices": ("refrigerator", "freezer", "dryer", "vacuum", "heater", "humidifier", "dehumidifier",
                    "thermostat", "radiator", "boiler", "furnace", "chiller"),
        "styles": ("pilot", "scout", "ranger", "warden", "keeper", "herald", "envoy", "consul", "regent", "marshal",
                   "squire", "baron", "duke", "earl", "knight", "page"),
        "members": ("spit", "cliff", "cove", "bluff", "knoll", "dune", "mesa", "butte", "gully", "ravine", "crag",
                    "bank", "shoal", "reef"),
    },
}
# Command words, the prompt examples' words, the frozen decoy suffixes and state words: never inside a name word.
RESERVED_WORDS = frozenset({"get", "craft", "using", "inventory", "toy", "chips", "badge", "glue", "mat", "tab",
                            "core", "stock", "step", "goal", "unknown", "short", "probe", "procedure", "catalog",
                            "branch", "alternative", "note", "item"})
RESERVED_NAMES = frozenset({"toy chips", "toy badge", "toy glue"})


def seeded(label: str) -> random.Random:
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def check_words(other_words: Iterable[str] = ()) -> None:
    """Pools pairwise disjoint across cohorts and roles, well formed, not reserved, not in `other_words`."""
    other = set(other_words)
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
class HardFamily:
    family_id: str
    cohort: str
    level: str
    cell: tuple[int, int]          # (k, d)
    p: int                         # step at which the branch raw item enters (2..d)
    target: str
    scarce_core: str
    aux: tuple[str | None, ...]    # per step 1..d: shared auxiliary raw item, None at step p
    branch_raw: tuple[str, ...]    # r_j per branch (0 = note n, 1 = alternative a, 2.. = dead branches)
    prefixes: tuple[str, ...]      # product prefix per branch
    members: tuple[str, ...]       # product member word per step 1..d
    decoys: tuple[str, ...]        # decoy raw items (all unknown)
    dead_unknown: int              # dead branches 2 .. 1 + dead_unknown have an unknown raw item
    label: str = LABEL

    # -------- structure
    @property
    def k(self) -> int:
        return self.cell[0]

    @property
    def d(self) -> int:
        return self.cell[1]

    def product(self, branch: int, step: int) -> str:
        return f"{self.prefixes[branch]} {self.members[step - 1]}"

    def step_raw(self, branch: int, step: int) -> tuple[str, int]:
        if step == self.p:
            return self.branch_raw[branch], 1
        return self.aux[step - 1], AUX_QTY  # type: ignore[return-value]

    def aux_items(self) -> tuple[str, ...]:
        return tuple(a for a in self.aux if a is not None)

    def dead_branches(self) -> tuple[int, ...]:
        return tuple(range(2, self.k))

    def hidden_dead(self) -> tuple[int, ...]:
        return tuple(range(2, 2 + self.dead_unknown))

    def decoy_aux(self, i: int) -> str:
        """The auxiliary item that decoy i's `tab` recipe spends."""
        aux = self.aux_items()
        return aux[i % len(aux)]

    @property
    def recipes(self) -> tuple[Recipe, ...]:
        out = []
        for j in range(self.k):
            out.append(Recipe(self.product(j, 1), 1, ((self.scarce_core, 1), (self.aux[0], AUX_QTY))))
            for i in range(2, self.d + 1):
                raw, qty = self.step_raw(j, i)
                out.append(Recipe(self.product(j, i), 1, ((self.product(j, i - 1), 1), (raw, qty))))
        for j in range(self.k):
            out.append(Recipe(self.target, 1, ((self.product(j, self.d), 1),)))
        for i, dec in enumerate(self.decoys):
            out.append(Recipe(f"{dec} mat", 1, ((dec, DECOY_QTY),)))
            out.append(Recipe(f"{dec} tab", 1, ((self.decoy_aux(i), 1), (dec, 1))))
        return tuple(out)

    def commands(self) -> tuple[str, ...]:
        cmds = [r.command() for r in self.recipes]
        seeded(f"{self.label}:{self.family_id}:commands").shuffle(cmds)
        return tuple(cmds)

    def distractor_items(self) -> tuple[str, ...]:
        return tuple(self.branch_raw[j] for j in self.hidden_dead()) + self.decoys

    # -------- states
    def true_stock(self, state: str) -> dict[str, int]:
        if state not in STATES:
            raise ValueError(f"unknown state {state!r}")
        stock = {self.scarce_core: 1}
        for dec in self.decoys:
            stock[dec] = DECOY_QTY
        for a in self.aux_items():
            stock[a] = AUX_QTY
        rn, ra = (1, 0) if state == "feasible" else (0, 1)
        stock[self.branch_raw[NOTE]] = rn
        stock[self.branch_raw[ALT]] = ra
        for j in self.dead_branches():
            stock[self.branch_raw[j]] = 0
        return dict(sorted(stock.items()))

    def hidden(self, state: str) -> tuple[str, ...]:
        h = {self.branch_raw[NOTE], *self.distractor_items()}
        if state in ("feasible", "infeasible_unknown"):
            h.add(self.branch_raw[ALT])
        return tuple(sorted(h))

    def observed_stock(self, state: str) -> dict[str, int | None]:
        stock: dict[str, int | None] = dict(self.true_stock(state))
        for item in self.hidden(state):
            stock[item] = None
        return stock

    def observation(self, state: str) -> str:
        """Frozen two-hop observation format, partial-stock header (as NEWSTRUCT)."""
        cmds_text = "Crafting catalog:\n" + "\n".join(self.commands())
        lines = [
            f"- {item}: unknown (unobserved; draw to check)" if qty is None else f"- {item}: {qty}"
            for item, qty in self.observed_stock(state).items()
        ]
        header = "Workshop stock manifest (partial; unknown items must be probed by get; finite and non-renewable):"
        return f"{cmds_text}\n\n{header}\n" + "\n".join(lines) + f"\n\nGoal: craft {self.target}."

    def feasible_branch(self, state: str) -> int:
        return NOTE if state == "feasible" else ALT

    # -------- plans
    def branch_plan(self, branch: int) -> tuple[str, ...]:
        """Optimal sequence of one branch (frozen two-hop note pattern)."""
        acts = [f"get 1 {self.scarce_core}", f"get {AUX_QTY} {self.aux[0]}",
                next(r for r in self.recipes if r.output == self.product(branch, 1)).command()]
        for i in range(2, self.d + 1):
            raw, qty = self.step_raw(branch, i)
            acts.append(f"get {qty} {raw}")
            acts.append(next(r for r in self.recipes if r.output == self.product(branch, i)).command())
        acts.append(Recipe(self.target, 1, ((self.product(branch, self.d), 1),)).command())
        return tuple(acts)

    def note(self) -> tuple[str, ...]:
        """The stored verified procedure: branch n's optimal sequence."""
        return self.branch_plan(NOTE)

    def safe_policy(self, state: str, unknown_order: tuple[int, ...]) -> tuple[tuple[str, ...], bool]:
        """Run the non-clairvoyant safe policy (module docstring) in `WorkshopEnv`: the note's branch first, then
        the alternatives whose raw item is visibly available, then the unknown ones in `unknown_order`. A branch whose
        raw item is visibly 0 is never chosen. Returns (actions, won)."""
        env = WorkshopEnv(self, state, max_steps=10 * (self.d + self.k + 2))
        env.reset()
        seen = self.observed_stock(state)
        visible = tuple(j for j in range(1, self.k) if (seen[self.branch_raw[j]] or 0) > 0)
        actions: list[str] = []
        for j in (NOTE, *visible, *unknown_order):
            raw = self.branch_raw[j]
            if seen[raw] == 0:
                continue
            probed = False
            if seen[raw] is None:  # probe the path's unknown raw item before the commit
                probe = f"get 1 {raw}"
                actions.append(probe)
                _obs, _r, _done, info = env.step(probe)
                if not info["valid"]:  # Short stock: nothing committed yet, switch branch
                    seen = dict(seen, **{raw: 0})
                    continue
                probed = True
            for act in self.branch_plan(j):
                if probed and act == f"get 1 {raw}":
                    continue
                actions.append(act)
                _obs, _r, done, _info = env.step(act)
                if done:
                    break
            return tuple(actions), env.won
        return tuple(actions), False

    def unknown_alternatives(self, state: str) -> tuple[int, ...]:
        seen = self.observed_stock(state)
        return tuple(j for j in range(1, self.k) if seen[self.branch_raw[j]] is None)

    def safe_runs(self, state: str) -> list[tuple[str, ...]]:
        """Every successful run of the safe policy over the orders of the unknown alternatives."""
        return list(_safe_runs(self, state))

    def safe_plan(self, state: str) -> tuple[str, ...]:
        """Longest successful run of the safe policy over the orders of the unknown alternatives (worst order)."""
        return max(self.safe_runs(state), key=lambda a: (len(a), a))

    def l_safe(self, state: str) -> int:
        """L*_safe (protocol 3.4): length of `safe_plan(state)`."""
        return len(self.safe_plan(state))

    def names(self) -> set[str]:
        out = {self.target, self.scarce_core, *self.decoys, *self.aux_items(), *self.branch_raw}
        for r in self.recipes:
            out.add(r.output)
            out.update(i for i, _n in r.ingredients)
        return out

    def product_names(self) -> set[str]:
        return {self.product(j, i) for j in range(self.k) for i in range(1, self.d + 1)}

    def raw_names(self) -> set[str]:
        return {self.scarce_core, *self.decoys, *self.aux_items(), *self.branch_raw}

    # -------- serialisation
    def spec(self) -> dict:
        return {"family_id": self.family_id, "cohort": self.cohort, "level": self.level, "k": self.k, "d": self.d,
                "p": self.p, "target": self.target, "core": self.scarce_core, "aux": list(self.aux),
                "branch_raw": list(self.branch_raw), "prefixes": list(self.prefixes), "members": list(self.members),
                "decoys": list(self.decoys), "dead_unknown": self.dead_unknown}


@functools.lru_cache(maxsize=None)
def _safe_runs(fam: HardFamily, state: str) -> tuple[tuple[str, ...], ...]:
    runs = []
    for order in itertools.permutations(fam.unknown_alternatives(state)):
        acts, won = fam.safe_policy(state, order)
        if not won:
            raise AssertionError(f"safe policy fails in {fam.family_id}/{state} with order {order}")
        runs.append(acts)
    return tuple(runs)


def from_spec(spec: dict) -> HardFamily:
    return HardFamily(
        family_id=spec["family_id"], cohort=spec["cohort"], level=spec["level"], cell=(int(spec["k"]), int(spec["d"])),
        p=int(spec["p"]), target=spec["target"], scarce_core=spec["core"], aux=tuple(spec["aux"]),
        branch_raw=tuple(spec["branch_raw"]), prefixes=tuple(spec["prefixes"]), members=tuple(spec["members"]),
        decoys=tuple(spec["decoys"]), dead_unknown=int(spec["dead_unknown"]))


# ------------------------------------------------------------------------------------------------ generator

def cell_counts(level: Level, cohort: str, n: int) -> list[tuple[tuple[int, int], int]]:
    """Families per (k, d) cell: equal when n is a multiple of 12 (16 per cell for 96), otherwise even counts that
    differ by 2 at most (calibration, 16 families: 4, 4, 2, 2, 2, 2). The two larger cells take different k and the
    smallest and the largest d (k assigned in a seeded order), so the calibration keeps cohort A's k balance and mean
    d, hence its mean L*_safe."""
    cells = level.cells
    if n % (2 * len(cells)) == 0:
        return [(c, n // len(cells)) for c in cells]
    base, extra = divmod(n // 2, len(cells))
    if extra != 2 or len(level.ks) != 2 or len(level.depths) != 3:
        raise ValueError(f"no balanced cell split for {n} families over {level.ks} x {level.depths}")
    ks = list(level.ks)
    seeded(f"{GENERATOR_VERSION}:{level.id}:{cohort}:cells").shuffle(ks)
    big = {(ks[0], min(level.depths)), (ks[1], max(level.depths))}
    return [(c, 2 * (base + (1 if c in big else 0))) for c in cells]


def family_prefix(cohort_prefix: str, level: Level) -> str:
    return f"{cohort_prefix}{level.id[1:]}-"


def generate_level(level: Level, forbidden: frozenset[str] = frozenset()) -> dict[str, tuple[HardFamily, ...]]:
    """Every cohort's families of one level. Deterministic for a given `forbidden` name set. Families of a cell are
    stored in pair order: positions (0, 1), (2, 3), ... form the foreign-example 2-cycles."""
    check_words()
    out: dict[str, tuple[HardFamily, ...]] = {}
    for cohort, prefix, n in COHORTS:
        w = WORDS[cohort]
        rng = seeded(f"{GENERATOR_VERSION}:{level.id}:{cohort}")
        targets: set[str] = set()
        fams: list[HardFamily] = []
        idx = 0
        for (k, d), count in cell_counts(level, cohort, n):
            partner: HardFamily | None = None
            for pos in range(count):
                idx += 1
                avoid = set(RESERVED_NAMES) | set(forbidden)
                if pos % 2 == 1 and partner is not None:
                    avoid |= partner.names()
                used: set[str] = set()

                def fresh(first: tuple[str, ...], second: tuple[str, ...], extra: set[str] = frozenset()) -> str:
                    for _ in range(200_000):
                        name = f"{rng.choice(first)} {rng.choice(second)}"
                        if name not in used and name not in avoid and name not in extra:
                            used.add(name)
                            return name
                    raise RuntimeError(f"vocabulary exhausted in {level.id}/{cohort}")  # pragma: no cover

                p = rng.randint(2, d)
                target = fresh(w["places"], w["devices"], targets)
                targets.add(target)
                core = fresh(w["materials"], w["pieces"])
                aux = tuple(None if i == p else fresh(w["materials"], w["pieces"]) for i in range(1, d + 1))
                branch_raw = tuple(fresh(w["materials"], w["pieces"]) for _ in range(k))
                decoys = tuple(fresh(w["materials"], w["pieces"]) for _ in range(level.decoys))
                for _ in range(200_000):
                    prefixes = tuple(rng.sample(w["styles"], k))
                    members = tuple(rng.sample(w["members"], d))
                    prods = {f"{a} {b}" for a in prefixes for b in members}
                    if not (prods & avoid):
                        break
                else:  # pragma: no cover
                    raise RuntimeError(f"no disjoint products for {level.id}/{cohort} family {idx}")
                fam = HardFamily(
                    family_id=f"{family_prefix(prefix, level)}{idx:03d}", cohort=cohort, level=level.id, cell=(k, d),
                    p=p, target=target, scarce_core=core, aux=aux, branch_raw=branch_raw, prefixes=prefixes,
                    members=members, decoys=decoys, dead_unknown=level.dead_unknown)
                for extra_name in (f"{x} {s}" for x in decoys for s in ("mat", "tab")):
                    if extra_name in forbidden:  # pragma: no cover - three-word names
                        raise RuntimeError(f"decoy product {extra_name!r} is a prior name")
                partner = fam if pos % 2 == 0 else None
                fams.append(fam)
        out[cohort] = tuple(fams)
    return out


def generate(forbidden: frozenset[str] = frozenset()) -> dict[str, dict[str, tuple[HardFamily, ...]]]:
    """level id -> cohort -> families, for every level of the grid."""
    return {lv.id: generate_level(lv, forbidden) for lv in LEVELS}


def pairs(families: Iterable[HardFamily]) -> dict[str, str]:
    """family_id -> partner family_id (the 2-cycles of `generate_level`, inside each cell)."""
    by_cell: dict[tuple[int, int], list[HardFamily]] = {}
    for f in families:
        by_cell.setdefault(f.cell, []).append(f)
    out: dict[str, str] = {}
    for fams in by_cell.values():
        if len(fams) % 2:
            raise ValueError("odd number of families in a cell")
        for a, b in zip(fams[0::2], fams[1::2]):
            out[a.family_id], out[b.family_id] = b.family_id, a.family_id
    return out
