"""Fresh three-branch families for SCOMP-LIST-ORDER (protocol docs/protocols/SCOMP-LIST-ORDER.md, section 2).

Structure, simulator, observation format and safe policy are `scomp.envs.workshop_probe`'s (`ProbeFamily`), imported
unchanged. The frozen generator there has one word list per cohort, all used, so it cannot supply unseen families;
this module adds only a new vocabulary and a balanced name assignment.

In a note-infeasible state branch 0 is the stored (stale) branch, branch 1 the viable one and branch 2 the other dead
one. Balanced by construction, within every depth of every block:

- `product_order`: whether the viable step-1 product sorts before the dead one (the alphabetical order of the
  `gate_explicit` sentence);
- `item_order`: whether the viable raw item sorts before the dead one (the alphabetical order of the symmetric list);
- `distractor`: the dead branch's raw item is unknown ("third_branch") or shown with stock 0 ("decoy");
- and within every block, `note_pos`: the sorted position (0, 1, 2) of the stored branch's raw item.

Two blocks of 48 families (16 per depth), plus 6 calibration families that share no name with them.
"""
from __future__ import annotations

from scomp.envs import workshop_probe as wp

GENERATOR_VERSION = "workshop-order-v1"
DEPTHS = (3, 4, 5)
BLOCKS = (1, 2)
PER_DEPTH = 16  # families per depth and block: 2 x 2 x 2 factor cells, twice
CAL_PER_DEPTH = 2
STATES = wp.INFEASIBLE  # stale units only
FIRST, SECOND = "viable_first", "viable_second"
ORDERS = (FIRST, SECOND)
DISTRACTORS = ("third_branch", "decoy")

WORDS: dict[str, tuple[str, ...]] = {
    "materials": ("olivine", "epidote", "kyanite", "barite", "fluorite", "apatite", "spinel", "biotite", "augite",
                  "gneiss", "schist", "gabbro", "diorite", "rhyolite", "andesite", "tuff", "loess", "marl",
                  "travertine", "alabaster", "soapstone", "serpentine", "laterite", "kaolin", "bentonite",
                  "anthracite", "lignite", "peat", "shellac", "rosin", "gutta", "balata", "chicle", "mastic",
                  "damar", "copal", "frankincense", "myrrh", "benzoin", "camphor"),
    "pieces": ("ampul", "bristle", "barb", "bud", "cusp", "stave", "hoop", "splint", "speck", "mote", "fleck",
               "spangle", "sequin", "tinsel", "folio", "quire", "ream", "faggot", "fascine", "clew", "warp",
               "weft", "selvage", "paring", "shaving", "filing", "turning", "trimming", "sherd", "tessera", "lea"),
    "places": ("atoll", "bayou", "caldera", "cirque", "dell", "escarpment", "everglade", "firth", "geyser",
               "gorge", "grotto", "gulch", "heath", "inlet"),
    "devices": ("ammeter", "bolometer", "calorimeter", "clinometer", "colorimeter", "dosimeter", "dynamometer",
                "ergometer", "galvanometer", "goniometer", "gravimeter", "heliograph", "inclinometer",
                "interferometer"),
    "styles": ("antique", "arched", "banded", "beveled", "chiseled", "dotted", "fluted", "grooved", "knurled",
               "lacquered", "mottled", "notched", "pleated", "quilted", "ribbed", "scalloped", "striped", "tapered"),
    "members": ("armature", "sprue", "ratline", "gunwale", "keelson", "thwart", "gaff", "tiller", "rowlock",
                "yardarm", "bowsprit", "voussoir", "keystone", "fascia", "sconce", "escutcheon", "trivet",
                "linchpin"),
}


def check_words(other_words: set[str]) -> None:
    """Pools pairwise disjoint, not reserved and not in any earlier word list."""
    seen: set[str] = set()
    for role, pool in WORDS.items():
        for w in pool:
            if w in seen:
                raise ValueError(f"word {w!r} twice ({role})")
            if w in wp.RESERVED_WORDS:
                raise ValueError(f"reserved word {w!r} ({role})")
            if w in other_words:
                raise ValueError(f"word {w!r} ({role}) is in an earlier word list")
            seen.add(w)


def _family(rng, used: set[str], family_id: str, cohort: str, d: int, product_order: str, item_order: str,
            distractor: str, note_pos: int) -> wp.ProbeFamily:
    w = WORDS

    def fresh(first: str, second: str) -> str:
        for _ in range(100_000):
            name = f"{rng.choice(w[first])} {rng.choice(w[second])}"
            if name not in used:
                used.add(name)
                return name
        raise RuntimeError("vocabulary exhausted")  # pragma: no cover

    p = rng.randint(2, d)
    target = fresh("places", "devices")
    core = fresh("materials", "pieces")
    aux = tuple(None if i == p else fresh("materials", "pieces") for i in range(1, d + 1))
    raws = sorted(fresh("materials", "pieces") for _ in range(3))
    note_raw = raws.pop(note_pos)
    alt_raw, third_raw = raws if item_order == FIRST else raws[::-1]
    styles = rng.sample(w["styles"], 3)
    note_prefix = styles.pop(rng.randrange(3))
    low, high = sorted(styles)
    alt_prefix, third_prefix = (low, high) if product_order == FIRST else (high, low)
    decoy = fresh("materials", "pieces")
    return wp.ProbeFamily(
        family_id=family_id, cohort=cohort, cell=(3, d), p=p, target=target, scarce_core=core, aux=aux,
        branch_raw=(note_raw, alt_raw, third_raw), prefixes=(note_prefix, alt_prefix, third_prefix),
        members=tuple(rng.sample(w["members"], d)), decoy=decoy, distractor=distractor)


def generate() -> tuple[list[tuple[wp.ProbeFamily, dict]], list[tuple[wp.ProbeFamily, dict]]]:
    """(main families, calibration families), each with its design factors. Deterministic."""
    used: set[str] = set(wp.RESERVED_NAMES)
    main: list[tuple[wp.ProbeFamily, dict]] = []
    idx = 0
    for block in BLOCKS:
        rng = wp.seeded(f"{GENERATOR_VERSION}:block{block}")
        positions = [0, 1, 2] * (PER_DEPTH * len(DEPTHS) // 3)
        rng.shuffle(positions)
        for d in DEPTHS:
            combos = [(po, io, ds) for po in ORDERS for io in ORDERS for ds in DISTRACTORS]
            combos = combos * (PER_DEPTH // len(combos))
            rng.shuffle(combos)
            for po, io, ds in combos:
                idx += 1
                pos = positions.pop()
                fam = _family(rng, used, f"lo{idx:03d}", "order_main", d, po, io, ds, pos)
                main.append((fam, {"block": block, "product_order": po, "item_order": io, "note_pos": pos}))
    rng = wp.seeded(f"{GENERATOR_VERSION}:calibration")
    cal: list[tuple[wp.ProbeFamily, dict]] = []
    i = 0
    for d in DEPTHS:
        for _ in range(CAL_PER_DEPTH):
            po, io, ds, pos = ORDERS[i % 2], ORDERS[(i // 2) % 2], DISTRACTORS[i % 2], i % 3
            i += 1
            fam = _family(rng, used, f"loc{i:02d}", "order_cal", d, po, io, ds, pos)
            cal.append((fam, {"block": 0, "product_order": po, "item_order": io, "note_pos": pos}))
    return main, cal


def unit_records(families: list[tuple[wp.ProbeFamily, dict]]) -> list[dict]:
    """One record per family and stale state, in the SCOMP-PROBE-NEWSTRUCT units format plus the design factors."""
    partner = wp.pairs(f for f, _ in families)
    by_id = {f.family_id: f for f, _ in families}
    out = []
    for fam, factors in families:
        other = by_id[partner[fam.family_id]]
        pair = "+".join(sorted((fam.family_id, other.family_id)))
        for state in STATES:
            out.append({
                "unit": f"{fam.cohort}:{fam.family_id}:{state}", "cohort": fam.cohort, "family_id": fam.family_id,
                "state": state, "k": fam.k, "d": fam.d, "p": fam.p, "cell": f"k{fam.k}d{fam.d}",
                "distractor": fam.distractor, "note_feasible": False, "l_safe": fam.l_safe(state),
                "r_n": fam.branch_raw[wp.NOTE], "hidden": list(fam.hidden(state)), "pair_id": pair,
                "partner": other.family_id, "spec": fam.spec(), "partner_spec": other.spec(), **factors,
            })
    return out
