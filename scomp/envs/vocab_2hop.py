"""Word lists for new two-hop workshop families (frozen `_make_2hop` template).

One deterministic generator produces every new two-hop family of the programme in one pass, so that the parts are
disjoint by construction (SCOMP-NOTE-CONTROL protocol, section 3; SCOMP-SYNTAX-CONTROL protocol, section 3, Part C):

| part | families | used by |
|---|---|---|
| `syntax_c` | 36 | SCOMP-SYNTAX-CONTROL Part C |
| `note_calibration` | 48 | SCOMP-NOTE-CONTROL calibration |
| `note_a` | 144 | SCOMP-NOTE-CONTROL cohort A |
| `note_b` | 144 | SCOMP-NOTE-CONTROL cohort B |

Parts are generated in this order, each from its own seeded stream, and a later part avoids every name of the
earlier ones; so a part never changes when a later part is added or resized (Part C is frozen first).

Names are two words: raw items `<material> <piece>`, targets `<place> <instrument>`, products `<style> <member>`.
The six word pools are pairwise disjoint, so a raw item can never equal a product or a target. Every name (raw
item, product, decoy product, target) is unique across all generated families, and none occurs as a string in any
frozen SCOMP code (`prior_names`) or in the system prompt's examples. The generator is pure; `prior_names` reads the
frozen files and is used only when the units files are built and checked.
"""
from __future__ import annotations

import hashlib
import random
import re
from pathlib import Path
from typing import Iterable

GENERATOR_VERSION = "vocab-2hop-v1"

PARTS: tuple[tuple[str, str, int], ...] = (
    # (part, family-id prefix, number of families), in generation order
    ("syntax_c", "sc", 36),
    ("note_calibration", "nk", 48),
    ("note_a", "na", 144),
    ("note_b", "nb", 144),
)

MATERIALS = (
    "alder", "aspen", "balsa", "bamboo", "beech", "birch", "cedar", "cherry", "cypress", "elm", "fir", "hazel",
    "hickory", "larch", "linden", "maple", "oak", "pine", "poplar", "rosewood", "spruce", "teak", "walnut", "willow",
    "yew", "acetal", "nylon", "vinyl", "kevlar", "mylar", "latex", "resin", "rubber", "cork", "wool", "linen",
    "hemp", "jute", "sisal", "canvas", "leather", "suede", "copper", "bronze", "brass", "pewter", "zinc", "tin",
    "nickel", "cobalt", "chrome", "iron", "steel", "lead", "tungsten", "titanium", "silver", "gold", "platinum",
    "graphite", "carbon", "quartz", "glass", "ceramic", "slate", "granite", "marble", "basalt", "flint", "jade",
    "onyx", "obsidian",
)
PIECES = (
    "bead", "bolt", "rivet", "washer", "shim", "dowel", "peg", "rod", "bar", "strip", "sheet", "plate", "disc",
    "ring", "wire", "cord", "thread", "tube", "pellet", "granule", "powder", "flake", "block", "brick", "tile",
    "slab", "ingot", "billet", "blank", "slug", "stud", "pin", "clip", "spring", "coil", "mesh", "foil", "film",
    "grommet", "bushing", "sleeve", "collar", "cap", "plug", "wedge", "button", "cube", "sphere", "cone", "spool",
    "skein", "pad", "gauze", "wax", "varnish", "lacquer",
)
PLACES = (
    "alpine", "arctic", "coastal", "desert", "harbor", "prairie", "canyon", "glacier", "meadow", "summit", "delta",
    "lagoon", "tundra", "savanna", "orchard", "quarry", "island", "valley", "river", "forest", "marsh", "ridge",
    "plateau", "highland", "lowland", "monsoon", "polar", "tidal", "lunar", "stellar", "orbital", "abyssal",
    "boreal", "estuary", "fjord", "volcanic", "riverside", "hillside", "seaside", "upland",
)
INSTRUMENTS = (
    "sextant", "astrolabe", "theodolite", "gyrocompass", "barograph", "hygrometer", "anemometer", "chronometer",
    "metronome", "tachometer", "odometer", "planimeter", "stereoscope", "periscope", "kaleidoscope", "telegraph",
    "phonograph", "gramophone", "harmonium", "accordion", "concertina", "dulcimer", "zither", "carillon", "sundial",
    "orrery", "armillary", "abacus", "lathe", "kiln", "forge", "bellows", "capstan", "derrick", "pulley", "sluice",
    "turbine", "dynamo", "magneto", "alternator", "rectifier", "oscillator", "resonator", "modulator", "amplifier",
    "transponder", "beacon", "compass", "seismometer", "pyrometer", "spectroscope", "telescope", "microscope",
    "altimeter", "manometer", "viscometer",
)
STYLES = (
    "brisk", "calm", "crisp", "dense", "eager", "faint", "fierce", "gentle", "grand", "humble", "keen", "lean",
    "lively", "mellow", "mild", "nimble", "plain", "prime", "proud", "quick", "quiet", "rapid", "robust", "rough",
    "rustic", "sharp", "sleek", "slim", "smooth", "snug", "solid", "sound", "spare", "stark", "steady", "stout",
    "sturdy", "subtle", "supple", "swift", "taut", "tidy", "tough", "trim", "vivid", "warm", "wild", "wise", "bold",
    "brave", "bright", "clever", "deft", "fair", "fine", "firm", "fresh", "frank", "glad", "hardy", "jolly", "loyal",
    "merry", "noble",
)
MEMBERS = (
    "arm", "axle", "base", "beam", "bed", "bell", "body", "boss", "bridge", "cage", "case", "chassis", "column",
    "cover", "cradle", "crown", "deck", "dome", "drum", "fork", "frame", "gantry", "gear", "girder", "guide", "head",
    "hub", "hull", "jacket", "keel", "knuckle", "latch", "lever", "link", "mast", "mount", "neck", "nest",
    "pedestal", "pivot", "platen", "pylon", "rack", "rail", "rib", "rotor", "saddle", "shaft", "shell", "shroud",
    "shoe", "skid", "spar", "spine", "stator", "stem", "strut", "truss", "turret", "yoke", "wheel", "wing", "vane",
    "carriage",
)
POOLS = {"materials": MATERIALS, "pieces": PIECES, "places": PLACES, "instruments": INSTRUMENTS,
         "styles": STYLES, "members": MEMBERS}

# Words that must not appear in generated names: the command language, the prompt's syntax examples
# (frozen 'toy chips' / 'toy badge', SCOMP-SYNTAX-CONTROL's 'toy glue') and the decoy product suffixes.
RESERVED_WORDS = frozenset({"get", "craft", "using", "inventory", "toy", "chips", "badge", "glue", "mat", "tab",
                            "core", "stock", "step", "goal"})
RESERVED_NAMES = frozenset({"toy chips", "toy badge", "toy glue"})

_LITERAL = re.compile(r"""(?<![A-Za-z0-9_])(["'])([a-z][a-z0-9 \-]{1,60})\1""")


def _seeded(label: str) -> random.Random:
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def check_pools() -> None:
    seen: dict[str, str] = {}
    for name, pool in POOLS.items():
        if len(set(pool)) != len(pool):
            raise ValueError(f"duplicate word in pool {name}")
        for w in pool:
            if w in seen:
                raise ValueError(f"word {w!r} in pools {seen[w]} and {name}")
            if w in RESERVED_WORDS or not re.fullmatch(r"[a-z][a-z\-]*", w):
                raise ValueError(f"reserved or malformed word {w!r} in pool {name}")
            seen[w] = name


def prior_names(root: Path, files: Iterable[str]) -> frozenset[str]:
    """Every lower-case string literal (2-61 characters) in the given frozen source files."""
    out: set[str] = set()
    for rel in files:
        text = (root / rel).read_text(encoding="utf-8")
        out.update(m.group(2).strip() for m in _LITERAL.finditer(text))
    return frozenset(out)


def generate_specs(forbidden: frozenset[str] = frozenset()) -> dict[str, tuple[tuple[str, ...], ...]]:
    """All parts' family specs: (family_id, domain, target, core, aux1, aux2, decoy, seal0, seal1, p0, p1,
    mid1, mid2, mid3), the `make_2hop` argument order. Deterministic for a given `forbidden` set."""
    check_pools()
    used: set[str] = set(RESERVED_NAMES)

    def free(name: str) -> bool:
        return name not in used and name not in forbidden

    out: dict[str, tuple[tuple[str, ...], ...]] = {}
    for part, prefix, n in PARTS:
        rng = _seeded(f"{GENERATOR_VERSION}:{part}")
        specs = []
        for k in range(1, n + 1):
            for _attempt in range(100_000):
                target = f"{rng.choice(PLACES)} {rng.choice(INSTRUMENTS)}"
                raws = [f"{rng.choice(MATERIALS)} {rng.choice(PIECES)}" for _ in range(6)]
                p0, p1 = rng.sample(STYLES, 2)
                mids = rng.sample(MEMBERS, 3)
                products = [f"{p} {m}" for p in (p0, p1) for m in mids]
                decoy_products = [f"{raws[3]} mat", f"{raws[3]} tab"]
                names = [target, *raws, *products, *decoy_products]
                if len(set(names)) == len(names) and all(free(x) for x in names):
                    break
            else:  # pragma: no cover - pools are large enough by a wide margin
                raise RuntimeError(f"vocabulary exhausted at {part} {k}")
            used.update(names)
            core, aux1, aux2, decoy, seal0, seal1 = raws
            specs.append((f"{prefix}{k:03d}", f"gen-{part}", target, core, aux1, aux2, decoy, seal0, seal1,
                          p0, p1, mids[0], mids[1], mids[2]))
        out[part] = tuple(specs)
    return out
