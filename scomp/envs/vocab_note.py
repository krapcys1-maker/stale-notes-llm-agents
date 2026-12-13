"""Word lists of SCOMP-NOTE-CONTROL (frozen `_make_2hop` template), partitioned per part at the word level.

Protocol section 3 and ANALYSIS-STANDARD section 5 require disjoint word lists for calibration, cohort A and cohort B,
not only disjoint composed names. `scomp.envs.vocab_2hop` (vocab-2hop-v1) draws its parts from shared word pools, so
its note parts shared words across parts; it stays unchanged because SCOMP-SYNTAX-CONTROL Part C is drawn from it.
This module (vocab-note-v1) supersedes its note parts:

| part | families | family ids | used by |
|---|---|---|---|
| `calibration` | 48 | nk001-nk048 | SCOMP-NOTE-CONTROL calibration |
| `cohort_a` | 144 | na001-na144 | SCOMP-NOTE-CONTROL cohort A |
| `cohort_b` | 144 | nb001-nb144 | SCOMP-NOTE-CONTROL cohort B |

Every role pool (materials, pieces, places, instruments, styles, members) is the vocab-2hop-v1 pool plus the new words
below, split by a seeded shuffle into three disjoint sub-pools, one per part (`POOLS`, checked by `check_pools`). Names
are two words as in vocab-2hop-v1: raw items `<material> <piece>`, targets `<place> <instrument>`, products
`<style> <member>`; decoy products `<decoy raw> mat` / `<decoy raw> tab` (the frozen template's suffixes, the only
words shared across parts). Every name is unique across the three parts and avoids the caller's `forbidden` names
(the string literals of the frozen code, SCOMP-SYNTAX-CONTROL Part C, SCOMP-14/15 and SCOMP-PROBE-NEWSTRUCT names)
and the prompt examples. The new words are disjoint from the vocab-2hop-v1 pools, the SCOMP-PROBE-NEWSTRUCT word
lists and the reserved words. The generator is pure (standard library, no I/O).
"""
from __future__ import annotations

import re
from typing import Iterable, Mapping

from scomp.envs import vocab_2hop
from scomp.envs import workshop_probe as wp

GENERATOR_VERSION = "vocab-note-v1"

PARTS: tuple[tuple[str, str, int], ...] = (
    # (part, family-id prefix, number of families), in generation order
    ("calibration", "nk", 48),
    ("cohort_a", "na", 144),
    ("cohort_b", "nb", 144),
)
ROLES = ("materials", "pieces", "places", "instruments", "styles", "members")

NEW_WORDS = {
    "materials": ("cotton", "silk", "felt", "burlap", "denim", "tweed", "velvet", "satin", "flannel", "muslin",
                  "chiffon", "gingham"),
    "pieces": ("batten", "lath", "shingle", "plank", "patch", "swatch", "scrap", "offcut", "remnant", "roll", "twine",
               "yarn", "fiber", "wadding", "tuft", "fleece", "hank", "reel", "coupon", "tablet", "tassel", "fringe",
               "loop", "knot", "plait", "quill", "nib", "sheaf"),
    "styles": ("agile", "ample", "brief", "candid", "civil", "cozy", "dainty", "earnest", "frugal", "gallant",
               "honest", "jaunty", "lucid", "modest", "neat", "polite", "prompt", "serene", "sincere", "spry",
               "affable", "astute", "blithe", "bonny", "comely", "docile", "elegant", "genial"),
    "members": ("boom", "brace", "buttress", "cowl", "crossbar", "footing", "fulcrum", "hatch", "jib", "joist",
                "ledge", "mantle", "outrigger", "pawl", "purlin", "rafter", "sash", "stanchion", "trestle",
                "trunnion", "bollard", "cantilever", "chock", "davit", "finial", "gudgeon", "lug", "tenon"),
}
# words per part (calibration, cohort A, cohort B); the sums equal the pool sizes
PART_SIZES = {"materials": (20, 32, 32), "pieces": (20, 32, 32), "places": (10, 15, 15),
              "instruments": (12, 22, 22), "styles": (20, 36, 36), "members": (20, 36, 36)}
DECOY_SUFFIXES = ("mat", "tab")
RESERVED_WORDS = vocab_2hop.RESERVED_WORDS
RESERVED_NAMES = vocab_2hop.RESERVED_NAMES


def _seeded(label: str):
    return vocab_2hop._seeded(label)


def _partition() -> dict[str, dict[str, tuple[str, ...]]]:
    pools: dict[str, dict[str, tuple[str, ...]]] = {part: {} for part, _p, _n in PARTS}
    for role in ROLES:
        words = sorted(vocab_2hop.POOLS[role] + NEW_WORDS.get(role, ()))
        if len(words) != sum(PART_SIZES[role]):
            raise ValueError(f"pool {role} has {len(words)} words, part sizes sum to {sum(PART_SIZES[role])}")
        _seeded(f"{GENERATOR_VERSION}:partition:{role}").shuffle(words)
        i = 0
        for (part, _p, _n), size in zip(PARTS, PART_SIZES[role]):
            pools[part][role] = tuple(sorted(words[i:i + size]))
            i += size
    return pools


POOLS = _partition()


def newstruct_words() -> frozenset[str]:
    """Every word of the SCOMP-PROBE-NEWSTRUCT word lists."""
    return frozenset(w for pools in wp.WORDS.values() for pool in pools.values() for x in pool for w in x.split())


def check_pools(pools: Mapping[str, Mapping[str, tuple[str, ...]]] = POOLS,
                other_words: Iterable[str] | None = None) -> None:
    """Every word in exactly one (part, role) pool, well formed, not reserved and not in `other_words` (default:
    the SCOMP-PROBE-NEWSTRUCT word lists). Raises ValueError."""
    other = newstruct_words() if other_words is None else frozenset(other_words)
    if set(pools) != {part for part, _p, _n in PARTS}:
        raise ValueError(f"parts {sorted(pools)} differ from {[p for p, _x, _n in PARTS]}")
    seen: dict[str, str] = {}
    for part, roles in pools.items():
        if set(roles) != set(ROLES):
            raise ValueError(f"roles of {part}: {sorted(roles)}")
        for role, pool in roles.items():
            where = f"{part}/{role}"
            if len(set(pool)) != len(pool):
                raise ValueError(f"duplicate word in {where}")
            for w in pool:
                if w in seen:
                    raise ValueError(f"word {w!r} in {seen[w]} and {where}")
                if w in RESERVED_WORDS or not re.fullmatch(r"[a-z][a-z\-]*", w):
                    raise ValueError(f"reserved or malformed word {w!r} in {where}")
                if w in other:
                    raise ValueError(f"word {w!r} of {where} is in an excluded word list")
                seen[w] = where


def all_words(pools: Mapping[str, Mapping[str, tuple[str, ...]]] = POOLS) -> frozenset[str]:
    return frozenset(w for roles in pools.values() for pool in roles.values() for w in pool)


def generate_specs(forbidden: frozenset[str] = frozenset()) -> dict[str, tuple[tuple[str, ...], ...]]:
    """Family specs of every part: (family_id, domain, target, core, aux1, aux2, decoy, seal0, seal1, p0, p1, mid1,
    mid2, mid3), the `make_2hop` argument order. Each name is drawn from the names still free (not used by an
    earlier family, not forbidden), so a part never runs out by chance. Deterministic for a given `forbidden`."""
    check_pools()
    used: set[str] = set(RESERVED_NAMES)

    def free(name: str) -> bool:
        return name not in used and name not in forbidden

    out: dict[str, tuple[tuple[str, ...], ...]] = {}
    for part, prefix, n in PARTS:
        pool = POOLS[part]
        rng = _seeded(f"{GENERATOR_VERSION}:{part}")
        targets = [f"{a} {b}" for a in pool["places"] for b in pool["instruments"]]
        raw_names = [f"{a} {b}" for a in pool["materials"] for b in pool["pieces"]]
        style_pairs = [(a, b) for a in pool["styles"] for b in pool["styles"] if a != b]
        specs = []
        for k in range(1, n + 1):
            options = [t for t in targets if free(t)]
            if not options:  # pragma: no cover - sizes leave a wide margin
                raise RuntimeError(f"targets exhausted at {part} {k}")
            target = rng.choice(options)
            used.add(target)
            raws: list[str] = []
            for i in range(6):
                options = [r for r in raw_names if free(r)]
                if i == 3:  # the decoy raw: its decoy products must be free too
                    options = [r for r in options if all(free(f"{r} {s}") for s in DECOY_SUFFIXES)]
                if not options:  # pragma: no cover
                    raise RuntimeError(f"raw items exhausted at {part} {k}")
                raws.append(rng.choice(options))
                used.add(raws[-1])
            used.update(f"{raws[3]} {s}" for s in DECOY_SUFFIXES)
            order = list(style_pairs)
            rng.shuffle(order)
            for p0, p1 in order:
                mids = [m for m in pool["members"] if free(f"{p0} {m}") and free(f"{p1} {m}")]
                if len(mids) >= 3:
                    mids = rng.sample(mids, 3)
                    break
            else:  # pragma: no cover
                raise RuntimeError(f"products exhausted at {part} {k}")
            used.update(f"{p} {m}" for p in (p0, p1) for m in mids)
            core, aux1, aux2, decoy, seal0, seal1 = raws
            specs.append((f"{prefix}{k:03d}", f"gen-{part}", target, core, aux1, aux2, decoy, seal0, seal1,
                          p0, p1, mids[0], mids[1], mids[2]))
        out[part] = tuple(specs)
    return out
