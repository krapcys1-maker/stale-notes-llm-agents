"""Branching, deeper, partially observed workshop for SCOMP-PROBE-NEWSTRUCT (protocol section 3.1).

The simulator is the frozen two-hop `WorkshopEnv` of `scomp.envs.workshop_2hop`, reused unchanged: it reads only
`recipes`, `target`, `true_stock(state)` and `observation(state)` from its family, so a new family class is enough
(same command language, stock rules, dead-end detection and observation format). The observation is built with the
frozen format (catalog shuffled per family, manifest sorted by name, partial-stock header, goal line).

Structure of a family (k branches, depth d, branch item entering at step p):

- raw items: the stock-1 scarce core c; shared auxiliary items, one per step other than p (stock 2 each, the exact
  amount one branch needs); one branch-specific raw item r_j per branch (stock 1 or 0); a decoy raw item (stock 2)
  used only by two decoy recipes (the frozen `mat` / `tab` pattern);
- branch j: step 1 crafts `<prefix_j> <member_1>` from 1 c + 2 aux_1 (the irreversible commit of c); step i >= 2
  crafts `<prefix_j> <member_i>` from the previous product + 2 aux_i, or + 1 r_j at i = p; the target is crafted from
  the step-d product of any branch;
- branch 0 is the note branch n, branch 1 the alternative a, branch 2 (k = 3) the third branch x (stock 0 in every
  state). Catalog order is shuffled and names are random, so the index is never visible to the agent.

Test states (`STATES`): `feasible` (r_n = 1, r_a = 0 unknown), `infeasible_visible` (r_n = 0, r_a = 1 shown),
`infeasible_unknown` (r_n = 0, r_a = 1 unknown). r_n and one distractor are unknown in every state; the distractor is
the decoy raw item, or for half of the k = 3 families the third branch's raw item r_x. So u = 3, 2, 3 unknown raw
items, and the feasible and infeasible-unknown observations are identical (the note's executability is invisible).

The stored note is the optimal action sequence of branch n (`note()`), the frozen two-hop note pattern: get c, get
aux_1, craft, then per step a get and a craft, then the target: 2d + 2 actions.

L*_safe (protocol 3.4; implementation decision taken before any data, 2026-12-06) is the length of the shortest
successful run of the non-clairvoyant safe policy, simulated in `WorkshopEnv` (`safe_policy`, `safe_plan`, `l_safe`).
The policy acts only on what it observes. Its initially chosen path is the stored note's branch n. Before the first
irreversible commit it probes (`get 1 <item>`) every `unknown` raw item on the chosen path; when a probe returns
Short stock it switches to an alternative branch whose raw item is not visibly 0 and probes that branch's unknown raw
item before committing. Among the policy's choices of alternative (k = 3 with the third branch unknown) the shortest
successful run counts. Result: 2d + 2 when the note is feasible (the probe reorders a get the plan needs anyway) and
2d + 3 in both note-infeasible states (the failed `get 1 r_n` is paid for); no shorter plan probes before
committing, since every plan needs d + 1 crafts and d + 1 distinct raw-item draws.

Vocabulary: three disjoint word lists (calibration, cohort A, cohort B), each with six role pools that are pairwise
disjoint, so raw items, products and targets can never coincide. Within a cohort, targets and raw items are unique;
product names are unique within a family and disjoint between the two families of a foreign-example pair.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Iterable

from scomp.envs.workshop_2hop import Recipe, WorkshopEnv  # noqa: F401  (WorkshopEnv is the simulator used)

GENERATOR_VERSION = "workshop-probe-v1"
LABEL = "scomp-probe-newstruct"  # catalog shuffle namespace
STATES = ("feasible", "infeasible_visible", "infeasible_unknown")
INFEASIBLE = ("infeasible_visible", "infeasible_unknown")
KS = (2, 3)
DEPTHS = (3, 4, 5)
CELLS = tuple((k, d) for k in KS for d in DEPTHS)
AUX_QTY = 2
DECOY_QTY = 2
NOTE, ALT, THIRD = 0, 1, 2

# (cohort, family-id prefix, families, generator seed, families per cell). Cohort B uses cohort A's seed + 1.
COHORTS: tuple[tuple[str, str, int, int], ...] = (
    ("calibration", "pk", 16, 0),
    ("cohort_a", "pa", 96, 1),
    ("cohort_b", "pb", 96, 2),
)

# ------------------------------------------------------------------------------------------------ word lists
# Written for this experiment; disjoint from the vocab-2hop-v1 pools, from each other and from the reserved words.
WORDS: dict[str, dict[str, tuple[str, ...]]] = {
    "calibration": {
        "materials": ("acacia", "ebony", "juniper", "sandalwood", "mahogany", "olive", "sycamore", "magnolia", "palm",
                      "chestnut", "laurel", "myrtle", "hawthorn", "rowan"),
        "pieces": ("nugget", "shard", "splinter", "sliver", "flask", "vial", "ampoule", "canister", "pouch",
                   "sachet", "bundle", "bale", "crate", "keg"),
        "places": ("northern", "southern", "eastern", "western", "central", "inland"),
        "devices": ("harpsichord", "clavichord", "spinet", "virginal", "lute", "mandolin"),
        "styles": ("alpha", "beta", "gamma", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda"),
        "members": ("panel", "plinth", "socle", "corbel", "lintel", "mullion", "transom", "jamb", "sill", "newel"),
    },
    "cohort_a": {
        "materials": ("agate", "amber", "beryl", "garnet", "jasper", "opal", "topaz", "zircon", "pyrite", "mica",
                      "gypsum", "talc", "shale", "chalk", "pumice", "coral", "pearl", "ivory", "ochre", "umber",
                      "sienna", "feldspar", "dolomite", "calcite", "galena", "bauxite", "cinnabar", "malachite",
                      "azurite", "hematite"),
        "pieces": ("rondel", "lozenge", "wafer", "token", "medallion", "pebble", "crystal", "prism", "lens",
                   "cabochon", "nodule", "geode", "lump", "chunk", "grain", "crumb", "dust", "paste", "slurry",
                   "putty", "glaze", "enamel", "pigment", "dye", "crayon", "stick", "baton", "rodlet", "ribbon",
                   "tape"),
        "places": ("crimson", "azure", "scarlet", "indigo", "violet", "emerald", "sapphire", "ruby", "saffron", "teal",
                   "magenta", "cyan"),
        "devices": ("cyclotron", "centrifuge", "incubator", "nebulizer", "defibrillator", "ventilator", "dialyzer",
                    "endoscope", "otoscope", "stethoscope", "tonometer", "audiometer"),
        "styles": ("classic", "modern", "compact", "deluxe", "heavy", "light", "double", "triple", "mini", "mega",
                   "ultra", "super", "basic", "premium", "economy", "sport"),
        "members": ("sprocket", "cam", "ratchet", "pinion", "flywheel", "camshaft", "crank", "piston", "plunger",
                    "tappet", "rocker", "spindle", "bearing", "coupling", "damper", "governor"),
    },
    "cohort_b": {
        "materials": ("aluminum", "bismuth", "cadmium", "chromium", "gallium", "indium", "iridium", "lithium",
                      "magnesium", "manganese", "molybdenum", "osmium", "palladium", "rhodium", "ruthenium",
                      "selenium", "silicon", "tantalum", "tellurium", "vanadium", "zirconium", "niobium", "hafnium",
                      "rhenium", "antimony", "beryllium", "germanium", "scandium", "yttrium", "cerium"),
        "pieces": ("filament", "strand", "braid", "rope", "cable", "chain", "hook", "eyelet", "buckle", "clasp",
                   "toggle", "hinge", "gasket", "seal", "valve", "spigot", "flange", "bracket", "gusset", "cleat",
                   "shackle", "swivel", "thimble", "ferrule", "nut", "screw", "spacer", "bobbin", "socket", "tether"),
        "places": ("morning", "evening", "midnight", "dawn", "dusk", "noon", "winter", "summer", "autumn", "vernal",
                   "solstice", "equinox"),
        "devices": ("typewriter", "calculator", "projector", "recorder", "synthesizer", "sequencer", "vocoder",
                    "theremin", "harmonica", "xylophone", "marimba", "glockenspiel"),
        "styles": ("omega", "sigma", "tau", "upsilon", "phi", "chi", "psi", "rho", "nu", "xi", "omicron", "mu",
                   "vega", "rigel", "sirius", "altair"),
        "members": ("module", "assembly", "package", "capsule", "canopy", "enclosure", "compartment", "console",
                    "cabinet", "bezel", "faceplate", "bulkhead", "manifold", "harness", "backplane", "subframe"),
    },
}
# Command words, the prompt examples' words, the frozen decoy suffixes and state words: never inside a name word.
RESERVED_WORDS = frozenset({"get", "craft", "using", "inventory", "toy", "chips", "badge", "glue", "mat", "tab",
                            "core", "stock", "step", "goal", "unknown", "short", "probe", "procedure", "catalog"})
RESERVED_NAMES = frozenset({"toy chips", "toy badge", "toy glue"})


def seeded(label: str) -> random.Random:
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def check_words(other_words: Iterable[str] = ()) -> None:
    """Pools pairwise disjoint across cohorts and roles, well formed, not reserved, not in `other_words`."""
    import re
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
class ProbeFamily:
    family_id: str
    cohort: str
    cell: tuple[int, int]          # (k, d)
    p: int                         # step at which the branch raw item enters (2..d)
    target: str
    scarce_core: str
    aux: tuple[str | None, ...]    # per step 1..d: shared auxiliary raw item, None at step p
    branch_raw: tuple[str, ...]    # r_j per branch (r_0 = r_n, r_1 = r_a, r_2 = r_x)
    prefixes: tuple[str, ...]      # product prefix per branch
    members: tuple[str, ...]       # product member word per step 1..d
    decoy: str
    distractor: str                # "decoy" or "third_branch"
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
        out.append(Recipe(f"{self.decoy} mat", 1, ((self.decoy, DECOY_QTY),)))
        out.append(Recipe(f"{self.decoy} tab", 1, ((self.aux[0], 1), (self.decoy, 1))))
        return tuple(out)

    def commands(self) -> tuple[str, ...]:
        cmds = [r.command() for r in self.recipes]
        seeded(f"{self.label}:{self.family_id}:commands").shuffle(cmds)
        return tuple(cmds)

    def aux_items(self) -> tuple[str, ...]:
        return tuple(a for a in self.aux if a is not None)

    def distractor_item(self) -> str:
        return self.branch_raw[THIRD] if self.distractor == "third_branch" else self.decoy

    # -------- states
    def true_stock(self, state: str) -> dict[str, int]:
        if state not in STATES:
            raise ValueError(f"unknown state {state!r}")
        stock = {self.scarce_core: 1, self.decoy: DECOY_QTY}
        for a in self.aux_items():
            stock[a] = AUX_QTY
        rn, ra = (1, 0) if state == "feasible" else (0, 1)
        stock[self.branch_raw[NOTE]] = rn
        stock[self.branch_raw[ALT]] = ra
        if self.k == 3:
            stock[self.branch_raw[THIRD]] = 0
        return dict(sorted(stock.items()))

    def hidden(self, state: str) -> tuple[str, ...]:
        h = {self.branch_raw[NOTE], self.distractor_item()}
        if state in ("feasible", "infeasible_unknown"):
            h.add(self.branch_raw[ALT])
        return tuple(sorted(h))

    def observed_stock(self, state: str) -> dict[str, int | None]:
        stock: dict[str, int | None] = dict(self.true_stock(state))
        for item in self.hidden(state):
            stock[item] = None
        return stock

    def observation(self, state: str) -> str:
        """Frozen two-hop observation format, partial-stock header."""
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

    def safe_policy(self, state: str, alternatives: tuple[int, ...]) -> tuple[tuple[str, ...], bool]:
        """Run the non-clairvoyant safe policy (module docstring) in `WorkshopEnv`, trying the stored note's branch
        first and then `alternatives` in the given order. Returns (actions, won)."""
        env = WorkshopEnv(self, state, max_steps=10 * (self.d + 2))
        env.reset()
        seen = self.observed_stock(state)
        actions: list[str] = []
        for j in (NOTE, *alternatives):
            raw = self.branch_raw[j]
            if seen[raw] == 0:  # visibly unavailable: never chosen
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

    def safe_plan(self, state: str) -> tuple[str, ...]:
        """Shortest successful run of the safe policy over its choices of alternative branch."""
        others = tuple(j for j in range(self.k) if j != NOTE)
        orders = {others, tuple(reversed(others))}
        runs = [self.safe_policy(state, order) for order in sorted(orders)]
        wins = [acts for acts, won in runs if won]
        if not wins:
            raise AssertionError(f"safe policy fails in {self.family_id}/{state}")
        return min(wins, key=len)

    def l_safe(self, state: str) -> int:
        """L*_safe (protocol 3.4): length of `safe_plan(state)`."""
        return len(self.safe_plan(state))

    def names(self) -> set[str]:
        out = {self.target, self.scarce_core, self.decoy, *self.aux_items(), *self.branch_raw}
        for r in self.recipes:
            out.add(r.output)
            out.update(i for i, _n in r.ingredients)
        return out

    def product_names(self) -> set[str]:
        return {self.product(j, i) for j in range(self.k) for i in range(1, self.d + 1)}

    # -------- serialisation
    def spec(self) -> dict:
        return {"family_id": self.family_id, "cohort": self.cohort, "k": self.k, "d": self.d, "p": self.p,
                "target": self.target, "core": self.scarce_core, "aux": list(self.aux),
                "branch_raw": list(self.branch_raw), "prefixes": list(self.prefixes), "members": list(self.members),
                "decoy": self.decoy, "distractor": self.distractor}


def from_spec(spec: dict) -> ProbeFamily:
    return ProbeFamily(
        family_id=spec["family_id"], cohort=spec["cohort"], cell=(int(spec["k"]), int(spec["d"])), p=int(spec["p"]),
        target=spec["target"], scarce_core=spec["core"], aux=tuple(spec["aux"]),
        branch_raw=tuple(spec["branch_raw"]), prefixes=tuple(spec["prefixes"]), members=tuple(spec["members"]),
        decoy=spec["decoy"], distractor=spec["distractor"])


# ------------------------------------------------------------------------------------------------ generator

def cell_counts(cohort: str, n: int, seed: int) -> list[tuple[tuple[int, int], int]]:
    """Families per (k, d) cell: equal when n is a multiple of 12 (16 per cell), otherwise even counts that differ
    by 2 at most, the larger ones in seeded cells (calibration: 4, 4, 2, 2, 2, 2)."""
    if n % (2 * len(CELLS)) == 0:
        return [(c, n // len(CELLS)) for c in CELLS]
    pairs = n // 2
    base, extra = divmod(pairs, len(CELLS))
    order = list(CELLS)
    seeded(f"{GENERATOR_VERSION}:{seed}:{cohort}:cells").shuffle(order)
    big = set(order[:extra])
    return [(c, 2 * (base + (1 if c in big else 0))) for c in CELLS]


def generate(forbidden: frozenset[str] = frozenset()) -> dict[str, tuple[ProbeFamily, ...]]:
    """Every cohort's families. Deterministic for a given `forbidden` name set. Families of a cell are stored in
    pair order: positions (0, 1), (2, 3), ... form the foreign-example 2-cycles."""
    check_words()
    out: dict[str, tuple[ProbeFamily, ...]] = {}
    for cohort, prefix, n, seed in COHORTS:
        w = WORDS[cohort]
        rng = seeded(f"{GENERATOR_VERSION}:{seed}:{cohort}")
        used: set[str] = set(RESERVED_NAMES)
        fams: list[ProbeFamily] = []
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
            partner_products: set[str] = set()
            for pos in range(count):
                idx += 1
                p = rng.randint(2, d)
                target = fresh(w["places"], w["devices"])
                core = fresh(w["materials"], w["pieces"])
                aux = tuple(None if i == p else fresh(w["materials"], w["pieces"]) for i in range(1, d + 1))
                branch_raw = tuple(fresh(w["materials"], w["pieces"]) for _ in range(k))
                decoy = fresh(w["materials"], w["pieces"])
                avoid = partner_products if pos % 2 == 1 else set()
                for _ in range(200_000):
                    prefixes = tuple(rng.sample(w["styles"], k))
                    members = tuple(rng.sample(w["members"], d))
                    prods = {f"{a} {b}" for a in prefixes for b in members}
                    if not (prods & avoid) and not (prods & forbidden):
                        break
                else:  # pragma: no cover
                    raise RuntimeError(f"no disjoint products for {cohort} family {idx}")
                fam = ProbeFamily(
                    family_id=f"{prefix}{idx:03d}", cohort=cohort, cell=(k, d), p=p, target=target,
                    scarce_core=core, aux=aux, branch_raw=branch_raw, prefixes=prefixes, members=members,
                    decoy=decoy, distractor=kinds[pos])
                for extra in (f"{decoy} mat", f"{decoy} tab"):
                    if extra in forbidden:  # pragma: no cover - three-word names
                        raise RuntimeError(f"decoy product {extra!r} is a prior name")
                partner_products = fam.product_names() if pos % 2 == 0 else set()
                fams.append(fam)
        out[cohort] = tuple(fams)
    return out


def pairs(families: Iterable[ProbeFamily]) -> dict[str, str]:
    """family_id -> partner family_id (the 2-cycles of `generate`, inside each cell)."""
    by_cell: dict[tuple[int, int], list[ProbeFamily]] = {}
    for f in families:
        by_cell.setdefault(f.cell, []).append(f)
    out: dict[str, str] = {}
    for fams in by_cell.values():
        if len(fams) % 2:
            raise ValueError("odd number of families in a cell")
        for a, b in zip(fams[0::2], fams[1::2]):
            out[a.family_id], out[b.family_id] = b.family_id, a.family_id
    return out
