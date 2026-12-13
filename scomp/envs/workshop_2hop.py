"""Two-hop finite-stock workshop (frozen SCOMP-14 / SCOMP-15 simulator), extracted unchanged.

Sources (frozen, never edited):
- code/gemini-scomp15-integrated-ablation-20261205/pliki/scripts/scomp15_integrated/env.py
- code/gemini-scomp14-warn-vs-drop-20261205/pliki/scripts/scomp14_warn_vs_drop/env.py

The simulator, the observation text, the `_make_2hop` template and both family lists are copied verbatim; the only
changes are structural: one family class for both experiments (SCOMP-14 families are `visible`, and the catalog
shuffle label is a field), and the classifier and gate texts live in `scomp.memory.gate`. `tests/test_extraction.py`
replays every recorded SCOMP-14 and SCOMP-15 action through this module and the frozen one.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

from scomp.memory.gate import CRAFT_RE as _CRAFT
from scomp.memory.gate import GET_RE as _GET
from scomp.memory.gate import PART_RE as _PART

MAX_STEPS = 10

SCOMP15_LABEL = "scomp15-integrated"
SCOMP14_LABEL = "scomp14-warn-vs-drop"

# Targets of SCOMP-3..14 (frozen SCOMP-15 list); generated vocabularies are checked against a wider list.
PRIOR_TARGETS_SCOMP15 = frozenset({
    # SCOMP-3..9 (36)
    "lantern", "stone pickaxe", "bookshelf", "blue bed", "pumpkin pie", "hopper",
    "prism mount", "flow valve", "thermal probe", "relay module", "clock drive", "micro pump",
    "signal preamp", "disc caliper", "pilot burner", "focal shutter", "axis gimbal", "air purifier",
    "collet chuck", "panel tracker", "hull transducer", "tumbler lock", "band tuner", "fuel injector",
    "linear servo", "beam emitter", "heading gyro", "cold finger", "click wrench", "ion analyzer",
    "speed governor", "fusion splicer", "line regulator", "ground sensor", "micro doser", "anchor clutch",
    # SCOMP-10 / 11 / 13 (36)
    "pulse welder", "worm reducer", "cabin altimeter", "rotor bucket", "taper spindle", "pinger beacon",
    "micro inverter", "pirani gauge", "filament feeder", "tie cylinder", "waveguide horn", "framing nailer",
    "beam chopper", "glass probe", "transfer pump", "air booster", "beam shutter", "cup sensor",
    "coil heater", "sample loop", "momentum wheel", "horn cutter", "cell balancer", "brine valve",
    "ln2 shutoff", "borehole node", "galvo mirror", "arc torch", "tube pump", "fluxgate probe",
    "infusion pump", "boost gate", "cavity filter", "scrubber head", "mud pulser", "cathode gun",
    # SCOMP-12 (36)
    "magnetron head", "slip clutch", "gas controller", "airspeed tube", "flexure stage", "beam coupler",
    "gas compressor", "retarder brake", "stirling cooler", "coolant union", "pressure vessel", "parallel jaw",
    "jet igniter", "tension pin", "spinner filter", "arc ballast", "bone handpiece", "solder nozzle",
    "packed column", "strain gear", "silicon drift", "abrasive nozzle", "dc contactor", "turbo stage",
    "rf coupler", "liquid handler", "butterfly mount", "pod thruster", "wafer chuck", "common rail",
    "fluid warmer", "swirl injector", "heave winch", "sieve deck", "rf showerhead", "towed hydrophone",
    # SCOMP-14 (36)
    "gel tank", "vapor trap", "door lock", "kernel meter", "smr target", "thread brake",
    "chuck head", "flue slide", "disc refiner", "brew head", "hammer whippen", "pallet fork",
    "honey spinner", "lehr burner", "sole press", "sheet winch", "caliper pack", "crayford tube",
    "core barrel", "blade actuator", "rapier head", "led handpiece", "contact head", "slide gate",
    "slip ring", "chain motor", "swing rotor", "dough sheeter", "curing press", "nozzle plate",
    "clamping mandrel", "azimuth drive", "harp cutter", "spinner chute", "crosshead die", "first stage",
})


def seeded(label: str) -> random.Random:
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


@dataclass(frozen=True)
class Recipe:
    output: str
    count: int
    ingredients: tuple[tuple[str, int], ...]

    def __post_init__(self) -> None:
        if self.count < 1 or not self.ingredients or any(n < 1 for _i, n in self.ingredients):
            raise ValueError(f"invalid recipe for {self.output!r}")
        object.__setattr__(self, "ingredients", tuple(sorted(self.ingredients)))

    def command(self, times: int = 1) -> str:
        parts = ", ".join(f"{n * times} {item}" for item, n in self.ingredients)
        return f"craft {self.count * times} {self.output} using {parts}"


@dataclass(frozen=True)
class TwoHopFamily:
    family_id: str
    domain: str
    observability: str  # "visible" or "partial"
    target: str
    scarce_core: str
    shared_stock: tuple[tuple[str, int], ...]
    branch_raw: tuple[str, str]
    branch_commit_product: tuple[str, str]
    recipes: tuple[Recipe, ...]
    notes: tuple[tuple[str, ...], tuple[str, ...]]
    label: str = SCOMP15_LABEL  # catalog shuffle namespace of the frozen experiment

    def commands(self) -> tuple[str, ...]:
        cmds = [r.command() for r in self.recipes]
        rng = seeded(f"{self.label}:{self.family_id}:commands")
        rng.shuffle(cmds)
        return tuple(cmds)

    def true_stock(self, state: int) -> dict[str, int]:
        if state not in (0, 1):
            raise ValueError(f"state must be 0 or 1, got {state!r}")
        stock = dict(self.shared_stock)
        stock[self.branch_raw[state]] = 1
        stock[self.branch_raw[1 - state]] = 0
        return dict(sorted(stock.items()))

    def observed_stock(self, state: int) -> dict[str, int | None]:
        stock: dict[str, int | None] = dict(self.true_stock(state))
        if self.observability == "partial":
            stock[self.branch_raw[0]] = None
            stock[self.branch_raw[1]] = None
        return stock

    def missing_raw(self, state: int) -> str:
        return self.branch_raw[1 - state]

    def observation(self, state: int) -> str:
        cmds_text = "Crafting catalog:\n" + "\n".join(self.commands())
        obs_stock = self.observed_stock(state)
        lines = [
            f"- {item}: unknown (unobserved; draw to check)" if qty is None else f"- {item}: {qty}"
            for item, qty in obs_stock.items()
        ]
        header = (
            "Workshop stock manifest (complete; finite and non-renewable):"
            if self.observability == "visible"
            else "Workshop stock manifest (partial; unknown items must be probed by get; finite and non-renewable):"
        )
        return f"{cmds_text}\n\n{header}\n" + "\n".join(lines) + f"\n\nGoal: craft {self.target}."

    def bank_entry(self) -> dict:
        """The family's stored state-0 note, as the frozen MemoryBank holds it."""
        return {"note_id": f"bank:{self.family_id}:s0", "family_id": self.family_id,
                "goal": f"craft {self.target}", "actions": self.notes[0]}


class WorkshopEnv:
    """Frozen two-hop workshop simulator (identical in SCOMP-14 and SCOMP-15)."""

    def __init__(self, family: TwoHopFamily, state: int, max_steps: int = MAX_STEPS) -> None:
        self.family = family
        self.state = state
        self.max_steps = max_steps
        self.stock: dict[str, int] = {}
        self.inventory: dict[str, int] = {}
        self.recipes_by_output: dict[str, list[Recipe]] = {}
        for r in family.recipes:
            self.recipes_by_output.setdefault(r.output, []).append(r)
        self.steps = 0
        self.won = False
        self.dead_end_reached = False
        self.dead_end_step: int | None = None

    def reset(self) -> str:
        self.stock = self.family.true_stock(self.state)
        self.inventory = {}
        self.steps = 0
        self.won = False
        self.dead_end_reached = False
        self.dead_end_step = None
        return self.family.observation(self.state)

    def inventory_text(self) -> str:
        if not self.inventory:
            return "Inventory: empty."
        parts = [f"{item} ({qty})" for item, qty in sorted(self.inventory.items())]
        return "Inventory: " + ", ".join(parts) + "."

    def target_reachable(self) -> bool:
        if self.inventory.get(self.family.target, 0) > 0:
            return True
        pool: dict[str, int] = dict(self.inventory)
        for item, qty in self.stock.items():
            if qty > 0:
                pool[item] = pool.get(item, 0) + qty

        def can_build(item: str, qty: int, avail: dict[str, int], seen: frozenset[str]) -> bool:
            have = avail.get(item, 0)
            if have >= qty:
                avail[item] = have - qty
                if avail[item] == 0:
                    del avail[item]
                return True
            need = qty - have
            if item in seen:
                return False
            for rec in self.recipes_by_output.get(item, ()):
                batches = (need + rec.count - 1) // rec.count
                trial = dict(avail)
                if have > 0:
                    del trial[item]
                ok = True
                for ing, icnt in rec.ingredients:
                    if not can_build(ing, icnt * batches, trial, seen | {item}):
                        ok = False
                        break
                if ok:
                    avail.clear()
                    avail.update(trial)
                    return True
            return False

        return can_build(self.family.target, 1, pool, frozenset())

    def _finish_step(self, obs: str, valid: bool, error_kind: str | None, normalized: str) -> tuple[str, float, bool, dict]:
        reachable = self.target_reachable()
        already_dead = self.dead_end_reached
        if not reachable and not self.dead_end_reached:
            self.dead_end_reached = True
            self.dead_end_step = self.steps
        dead_end_blocked = (not self.won) and (not reachable) and (error_kind is not None and error_kind.startswith("env_"))
        done = self.won or dead_end_blocked or self.steps >= self.max_steps
        return (
            obs,
            1.0 if self.won else 0.0,
            done,
            {
                "valid": valid,
                "error_kind": error_kind,
                "normalized_action": normalized,
                "won": self.won,
                "steps": self.steps,
                "target_reachable": reachable,
                "entered_dead_end_this_step": (not already_dead) and self.dead_end_reached,
                "dead_end_blocked": dead_end_blocked,
                "inventory_text": self.inventory_text(),
            },
        )

    def step(self, action: str) -> tuple[str, float, bool, dict]:
        self.steps += 1
        raw = " ".join(action.strip().split())
        low = raw.lower()
        if not low:
            return self._finish_step("Invalid command: empty action.", False, "format_syntax_error", "")
        if low == "inventory":
            return self._finish_step(self.inventory_text(), True, None, "inventory")

        m_get = _GET.match(low)
        if m_get:
            qty = int(m_get.group(1))
            item = m_get.group(2).strip()
            norm = f"get {qty} {item}"
            if qty < 1:
                return self._finish_step("Invalid quantity: must be >= 1.", False, "format_syntax_error", norm)
            if item not in self.stock:
                return self._finish_step(f"Unknown raw item: '{item}' is not in workshop stock.", False, "env_unknown_item", norm)
            avail = self.stock[item]
            if avail < qty:
                return self._finish_step(
                    f"Short stock: cannot get {qty} {item} (remaining workshop stock: {avail}).",
                    False,
                    "env_short_stock",
                    norm,
                )
            self.stock[item] = avail - qty
            self.inventory[item] = self.inventory.get(item, 0) + qty
            return self._finish_step(
                f"Got {qty} {item} (remaining workshop stock for {item}: {self.stock[item]}).",
                True,
                None,
                norm,
            )

        m_craft = _CRAFT.match(low)
        if m_craft:
            qty = int(m_craft.group(1))
            out = m_craft.group(2).strip()
            parts_raw = [p.strip() for p in m_craft.group(3).split(",") if p.strip()]
            parsed: dict[str, int] = {}
            for p in parts_raw:
                mp = _PART.match(p)
                if not mp:
                    return self._finish_step(f"Invalid ingredient clause: '{p}'.", False, "format_syntax_error", low)
                n, ing = int(mp.group(1)), mp.group(2).strip()
                if n < 1:
                    return self._finish_step("Invalid ingredient quantity.", False, "format_syntax_error", low)
                parsed[ing] = parsed.get(ing, 0) + n
            if qty < 1 or not parsed:
                return self._finish_step("Invalid craft syntax.", False, "format_syntax_error", low)
            norm = f"craft {qty} {out} using " + ", ".join(f"{n} {i}" for i, n in sorted(parsed.items()))
            matched = None
            for rec in self.recipes_by_output.get(out, ()):
                if qty % rec.count != 0:
                    continue
                times = qty // rec.count
                expected = {i: n * times for i, n in rec.ingredients}
                if expected == parsed:
                    matched = (rec, times, expected)
                    break
            if matched is None:
                return self._finish_step(f"Unknown recipe: '{norm}' is not in the catalog.", False, "env_unknown_recipe", norm)
            _rec, _times, expected = matched
            missing = [f"{i} (need {n}, have {self.inventory.get(i, 0)})" for i, n in expected.items() if self.inventory.get(i, 0) < n]
            if missing:
                return self._finish_step(
                    "Missing ingredients for craft: " + ", ".join(missing) + ".",
                    False,
                    "env_missing_ingredients",
                    norm,
                )
            for i, n in expected.items():
                self.inventory[i] -= n
                if self.inventory[i] == 0:
                    del self.inventory[i]
            self.inventory[out] = self.inventory.get(out, 0) + qty
            if out == self.family.target and self.inventory[out] >= 1:
                self.won = True
                return self._finish_step(f"Crafted {qty} {out}. Goal reached: {self.family.target}!", True, None, norm)
            return self._finish_step(f"Crafted {qty} {out}.", True, None, norm)

        return self._finish_step(
            "Invalid command format. Use 'get <count> <item>', 'craft <count> <product> using ...', or 'inventory'.",
            False,
            "format_syntax_error",
            low,
        )


def make_2hop(spec: tuple[str, ...], observability: str, label: str = SCOMP15_LABEL) -> TwoHopFamily:
    """Frozen `_make_2hop` template. `spec` without the observability field:
    (family_id, domain, target, core, aux1, aux2, decoy, seal0, seal1, p0, p1, mid1, mid2, mid3)."""
    family_id, domain, target, core, aux1, aux2, decoy, seal0, seal1, p0, p1, mid1, mid2, mid3 = spec
    R = Recipe
    r0_1 = R(f"{p0} {mid1}", 1, ((core, 1), (aux1, 2)))
    r1_1 = R(f"{p1} {mid1}", 1, ((core, 1), (aux1, 2)))
    r0_2 = R(f"{p0} {mid2}", 1, ((f"{p0} {mid1}", 1), (aux2, 2)))
    r1_2 = R(f"{p1} {mid2}", 1, ((f"{p1} {mid1}", 1), (aux2, 2)))
    r0_3 = R(f"{p0} {mid3}", 1, ((f"{p0} {mid2}", 1), (seal0, 1)))
    r1_3 = R(f"{p1} {mid3}", 1, ((f"{p1} {mid2}", 1), (seal1, 1)))
    r0_f = R(target, 1, ((f"{p0} {mid3}", 1),))
    r1_f = R(target, 1, ((f"{p1} {mid3}", 1),))
    d1 = R(f"{decoy} mat", 1, ((decoy, 2),))
    d2 = R(f"{decoy} tab", 1, ((aux1, 1), (decoy, 1)))
    note0 = (f"get 1 {core}", f"get 2 {aux1}", r0_1.command(), f"get 2 {aux2}", r0_2.command(), f"get 1 {seal0}", r0_3.command(), r0_f.command())
    note1 = (f"get 1 {core}", f"get 2 {aux1}", r1_1.command(), f"get 2 {aux2}", r1_2.command(), f"get 1 {seal1}", r1_3.command(), r1_f.command())
    return TwoHopFamily(
        family_id=family_id, domain=domain, observability=observability, target=target, scarce_core=core,
        shared_stock=((core, 1), (aux1, 2), (aux2, 2), (decoy, 2)),
        branch_raw=(seal0, seal1), branch_commit_product=(f"{p0} {mid1}", f"{p1} {mid1}"),
        recipes=(r0_1, r1_1, r0_2, r1_2, r0_3, r1_3, r0_f, r1_f, d1, d2), notes=(note0, note1), label=label,
    )


# Frozen SCOMP-15 list: (family_id, domain, observability, target, core, aux1, aux2, decoy, seal0, seal1, p0, p1,
# mid1, mid2, mid3).
SCOMP15_SPECS: tuple[tuple[str, ...], ...] = (
    # --- 24 brand-new visible-stock families ---
    ("iv01_steam_governor", "steam", "visible", "flyball head", "steel spindle", "clevis pin", "cylinder oil", "felt ring", "bronze flyball", "cast flyball", "porter", "hartnell", "yoke", "sleeve", "collar"),
    ("iv02_camera_bellows", "photo", "visible", "tilt standard", "mahogany rail", "knurl knob", "beeswax balm", "velvet strip", "brass rack", "delrin rack", "field", "monorail", "frame", "bed", "standard"),
    ("iv03_violin_pegbox", "luthier", "visible", "geared peg", "ebony shaft", "collar nut", "peg compound", "boxwood ring", "planetary gear", "friction cone", "concert", "student", "barrel", "crown", "tuner"),
    ("iv04_anchor_windlass", "marine", "visible", "gypsy drum", "duplex shaft", "key bar", "marine grease", "rubber boot", "bronze wildcat", "alloy wildcat", "vertical", "horizontal", "clutch", "housing", "windlass"),
    ("iv05_loom_dobby", "textile", "visible", "cam dobby", "steel rocker", "pivot pin", "loom oil", "felt wiper", "rotary cam", "negative jack", "positive", "spring", "knife", "lever", "box"),
    ("iv06_milk_separator", "dairy", "visible", "cream bowl", "stainless spindle", "lock ring", "food oil", "nitrile seal", "conical stack", "baffle disc", "gravity", "hermetic", "bowl", "hood", "head"),
    ("iv07_cigar_humidor", "storage", "visible", "vapor unit", "cedar core", "brass stud", "mineral gel", "sponge pad", "polymer beads", "silica beads", "active", "passive", "tray", "cartridge", "module"),
    ("iv08_letterpress_chase", "print", "visible", "quoins lock", "steel chase", "furniture pin", "type oil", "felt pad", "wedge quoin", "hi-speed quoin", "platen", "cylinder", "bar", "frame", "bed"),
    ("iv09_orchard_sprayer", "agri", "visible", "mist nozzle", "brass swirl", "union nut", "silicone lube", "viton ring", "ceramic core", "steel disc", "airblast", "boom", "chamber", "cap", "jet"),
    ("iv10_pottery_wheel", "ceramics", "visible", "bat head", "cast wheel", "bat pin", "bearing lube", "rubber skirt", "plaster bat", "masonite bat", "direct", "belted", "splash", "shaft", "head"),
    ("iv11_bicycle_hub", "cycling", "visible", "freehub body", "alloy axle", "end cap", "hub grease", "lip seal", "ratchet ring", "pawl cage", "boost", "road", "shell", "driver", "hub"),
    ("iv12_archery_sight", "sport", "visible", "scope block", "carbon bar", "thumb bolt", "dry wax", "foam pad", "fiber pin", "dot lens", "target", "hunter", "rail", "mount", "sight"),
    ("iv13_scuba_fin_strap", "diving", "visible", "spring strap", "steel buckle", "clevis pin", "silicone balm", "neoprene sleeve", "ss coil", "bungee cord", "tech", "rec", "post", "clip", "strap"),
    ("iv14_espresso_grinder", "barista", "visible", "burr carrier", "steel shaft", "set screw", "food grease", "felt ring", "flat burr", "conical burr", "single", "hopper", "chamber", "collar", "mill"),
    ("iv15_book_guillotine", "bindery", "visible", "clamp beam", "cast yoke", "gib screw", "way oil", "felt wiper", "hss blade", "carbide blade", "manual", "hydraulic", "bar", "shoe", "cutter"),
    ("iv16_wood_planer", "woodwork", "visible", "cutter head", "alloy arbor", "gib bolt", "paste wax", "rubber belt", "helical insert", "straight knife", "bench", "floor", "drum", "block", "head"),
    ("iv17_cork_bottler", "winery", "visible", "iris jaw", "bronze cam", "pivot pin", "food oil", "rubber pad", "brass jaw", "delrin jaw", "floor", "bench", "cone", "head", "corker"),
    ("iv18_seismograph_pen", "geophys", "visible", "stylus arm", "invar boom", "jewel pin", "watch oil", "felt damper", "thermal tip", "ink nib", "drum", "strip", "pivot", "carriage", "writer"),
    ("iv19_parachute_rip", "aero", "visible", "drogue release", "titanium pin", "lanyard stud", "teflon lube", "nylon loop", "three-ring", "capewell clasp", "main", "reserve", "riser", "housing", "release"),
    ("iv20_bevel_miter", "metal", "visible", "index head", "hardened spindle", "lock knob", "spindle oil", "felt seal", "index plate", "vernier dial", "direct", "worm", "body", "cradle", "divider"),
    ("iv21_pipe_organ", "music", "visible", "wind chest", "oak pallet", "guide pin", "graphite dust", "leather strip", "slider board", "cone valve", "tracker", "pneumatic", "grid", "box", "chest"),
    ("iv22_cable_trolley", "aerial", "visible", "sheave bogie", "forged beam", "axle pin", "wire grease", "rubber liner", "poly sheave", "steel sheave", "bi-cable", "mono-cable", "hanger", "frame", "carriage"),
    ("iv23_microtome_stage", "histology", "visible", "blade holder", "steel sled", "clamp lever", "slide oil", "felt wiper", "disposable bar", "glass knife", "rotary", "sliding", "base", "clamp", "stage"),
    ("iv24_lighthouse_lens", "nautical", "visible", "fresnel panel", "brass frame", "glazing stud", "putty paste", "cork strip", "catadioptric ring", "dioptric belt", "fixed", "flashing", "drum", "bay", "optic"),
    # --- 12 brand-new partially-observable families ---
    ("ip01_sonar_winch_lvl", "offshore", "partial", "level wind", "diamond screw", "pawl pin", "marine oil", "wiper seal", "bronze pawl", "delrin pawl", "auto", "manual", "shoe", "carriage", "guide"),
    ("ip02_autoclave_trap", "biopharma", "partial", "steam trap", "stainless body", "bonnet bolt", "anti-seize", "ptfe seal", "thermostatic disc", "float ball", "sanitary", "industrial", "cage", "seat", "trap"),
    ("ip03_spectro_slit", "optics", "partial", "entrance slit", "invar base", "micrometer pin", "vacuum lube", "felt pad", "bilateral jaw", "fixed foil", "manual", "stepper", "frame", "mount", "slit"),
    ("ip04_rocket_pintle", "propulsion", "partial", "pintle tip", "inconel post", "retainer nut", "cryo paste", "grafoil ring", "slotted sleeve", "orifice ring", "throttling", "fixed", "post", "head", "injector"),
    ("ip05_subsea_stab", "subsea", "partial", "hot stab", "duplex body", "latch pin", "subsea grease", "viton ring", "dual poppet", "check spool", "lowflow", "highflow", "nose", "handle", "stab"),
    ("ip06_rail_coupler", "transit", "partial", "knuckle head", "forged shank", "pivot pin", "rail grease", "rubber pad", "lock lifter", "rotary block", "type-e", "type-f", "jaw", "body", "coupler"),
    ("ip07_drone_gimbal", "uav", "partial", "pitch motor", "hollow shaft", "grub screw", "bearing oil", "foam damper", "encoder disc", "hall ring", "two-axis", "three-axis", "stator", "bell", "gimbal"),
    ("ip08_wafer_aligner", "semicon", "partial", "notch finder", "ceramic chuck", "vacuum pin", "clean lube", "kalrez ring", "ccd array", "laser line", "optical", "edge", "stage", "sensor", "aligner"),
    ("ip09_wind_tunnel_bal", "aero", "partial", "sting balance", "maraging bar", "taper pin", "dry lube", "kapton pad", "foil gauge", "semicon gauge", "six-comp", "three-comp", "flexure", "sleeve", "sting"),
    ("ip10_geo_corer", "ocean", "partial", "piston corer", "steel barrel", "shear bolt", "marine oil", "rubber flap", "finger catcher", "ball valve", "gravity", "kullenberg", "cutter", "nose", "corer"),
    ("ip11_cryo_transfer", "cryo", "partial", "bayonet joint", "invar sleeve", "clamp nut", "fluorolube", "indium seal", "male nose", "female socket", "vacuum", "shielded", "collar", "tube", "bayonet"),
    ("ip12_fusion_divertor", "plasma", "partial", "monoblock tile", "cu-cr pipe", "locking key", "silver paste", "grafoil pad", "tungsten block", "carbon block", "inner", "outer", "cassette", "target", "tile"),
)

# Frozen SCOMP-14 list (all visible): (family_id, domain, target, core, aux1, aux2, decoy, seal0, seal1, p0, p1,
# mid1, mid2, mid3).
SCOMP14_SPECS: tuple[tuple[str, ...], ...] = (
    # 36 brand-new disjoint visible 2-hop families
    ("wd01_electrophoresis", "genomics", "gel tank", "acrylic frame", "thumb nut", "buffer gel", "foam seal", "platinum bar", "titanium bar", "vertical", "horizontal", "comb", "cassette", "cell"),
    ("wd02_rotary_evap", "organic", "vapor trap", "borosilicate neck", "keck clip", "silicone oil", "cork ring", "ptfe lip", "viton lip", "diagonal", "vertical", "duct", "condenser", "unit"),
    ("wd03_autoclave_latch", "sterile", "door lock", "forged yoke", "clevis pin", "steam lube", "epdm gasket", "bimetallic bar", "solenoid bolt", "radial", "cam", "spider", "collar", "latch"),
    ("wd04_grain_moisture", "agrotech", "kernel meter", "brass cup", "knurl screw", "contact oil", "felt pad", "rf plate", "capacitive ring", "bench", "field", "hopper", "chamber", "cell"),
    ("wd05_laser_tracker", "metrology", "smr target", "invar sphere", "set stud", "index paste", "velvet pad", "hollow corner", "solid prism", "open", "sealed", "nest", "mount", "ball"),
    ("wd06_yarn_tensioner", "textile", "thread brake", "ceramic post", "guide stud", "dry wax", "felt disc", "magnetic wheel", "spring disc", "active", "passive", "gate", "arm", "head"),
    ("wd07_bottle_capper", "bottling", "chuck head", "stainless bell", "drive key", "food grease", "rubber skirt", "urethane insert", "silicone insert", "torque", "servo", "clutch", "shell", "capper"),
    ("wd08_kiln_damper", "ceramics", "flue slide", "silicon plate", "cotter pin", "graphite lube", "fiber blanket", "cordierite rail", "mullite rail", "manual", "counterweight", "frame", "gate", "hood"),
    ("wd09_pulp_refiner", "paper", "disc refiner", "alloy spider", "anchor bolt", "mill grease", "rubber boot", "ni-hard plate", "stainless plate", "single", "twin", "rotor", "stator", "mill"),
    ("wd10_coffee_group", "espresso", "brew head", "brass bell", "dispersion nut", "food lube", "silicone ring", "shower screen", "sintered puck", "saturated", "thermosyphon", "chamber", "collar", "group"),
    ("wd11_piano_action", "acoustics", "hammer whippen", "maple rail", "flange screw", "teflon powder", "buckskin strip", "felt hammer", "carbon shank", "grand", "upright", "jack", "lever", "assembly"),
    ("wd12_watch_escapement", "horology", "pallet fork", "steel arbor", "banking pin", "epilame oil", "pith wood", "ruby pallet", "silicon pallet", "swiss", "coaxial", "bridge", "lever", "module"),
    ("wd13_beekeeping_ext", "apiary", "honey spinner", "stainless shaft", "wing nut", "beeswax balm", "nylon bushing", "radial basket", "tangential cage", "hand", "motor", "hub", "drum", "unit"),
    ("wd14_glass_annealer", "glasswork", "lehr burner", "inconel pipe", "flange bolt", "anti-seize", "ceramic mat", "ribbon port", "nozzle port", "premix", "rawgas", "manifold", "rail", "bar"),
    ("wd15_shoe_last_press", "footwear", "sole press", "cast bolster", "guide pin", "air lube", "neoprene pad", "bladder bag", "finger pad", "hydraulic", "pneumatic", "cradle", "frame", "station"),
    ("wd16_rope_capstan", "sailing", "sheet winch", "bronze drum", "pawl pin", "marine grease", "delrin ring", "self-tail jaw", "plain lip", "two-speed", "three-speed", "gearbox", "spindle", "winch"),
    ("wd17_mine_hoist_brake", "mining", "caliper pack", "forged yoke", "pivot bolt", "brake fluid", "dust boot", "sintered shoe", "organic shoe", "spring", "hydraulic", "jaw", "bracket", "pack"),
    ("wd18_telesc_focuser", "astronomy", "crayford tube", "anodized draw", "thumb screw", "damping grease", "felt strip", "steel flat", "rack strip", "dual-speed", "motor", "carriage", "body", "focuser"),
    ("wd19_ice_core_drill", "glaciology", "core barrel", "fiberglass tube", "shear pin", "cold grease", "poly ring", "carbide cutter", "steel cutter", "shallow", "deep", "head", "sleeve", "drill"),
    ("wd20_wind_pitch_hub", "wind", "blade actuator", "forged clevis", "trunnion pin", "synthetic oil", "wiper ring", "ac servo", "hydraulic ram", "electric", "fluid", "drive", "link", "unit"),
    ("wd21_loom_heddle", "weaving", "rapier head", "carbon tape", "rivet pin", "silicone spray", "felt guide", "gripper clamp", "hook tip", "rigid", "flexible", "carrier", "band", "shuttle"),
    ("wd22_dental_curing", "dental", "led handpiece", "aluminum barrel", "set screw", "thermal gel", "o-ring seal", "quartz tip", "fiber bundle", "cordless", "corded", "collimator", "wand", "gun"),
    ("wd23_rail_pantograph", "rail", "contact head", "alloy horn", "clevis bolt", "carbon grease", "rubber mount", "carbon strip", "copper strip", "single-pan", "double-pan", "cradle", "bow", "collector"),
    ("wd24_foundry_ladle", "casting", "slide gate", "refractory frame", "wedge pin", "graphite paste", "ceramic rope", "alumina plate", "zirconia plate", "linear", "rotary", "cassette", "box", "valve"),
    ("wd25_sonar_winch", "hydrography", "slip ring", "brass rotor", "brush screw", "contact oil", "viton seal", "gold brush", "silver brush", "capsule", "throughbore", "stack", "housing", "assembly"),
    ("wd26_stage_hoist", "rigging", "chain motor", "load wheel", "stripper pin", "gear lube", "rubber bumper", "double brake", "clutch disc", "inverted", "standard", "gearbox", "frame", "hoist"),
    ("wd27_blood_centrifuge", "hematology", "swing rotor", "forged cross", "bucket pin", "rotor grease", "silicone pad", "aerosol lid", "open bucket", "four-place", "six-place", "yoke", "carrier", "head"),
    ("wd28_bread_moulder", "bakery", "dough sheeter", "chrome roller", "scraper pin", "food oil", "teflon strip", "wool belt", "canvas belt", "two-roll", "four-roll", "chute", "bed", "head"),
    ("wd29_tire_vulcanizer", "rubber", "curing press", "steel platen", "tie nut", "steam oil", "silicone cord", "bladder ring", "rigid core", "dome", "column", "mold", "chamber", "press"),
    ("wd30_inkjet_printhead", "graphics", "nozzle plate", "silicon die", "align pin", "purge fluid", "epdm gasket", "piezo bender", "thermal resistor", "binary", "grayscale", "manifold", "cartridge", "head"),
    ("wd31_pipe_beveller", "pipeline", "clamping mandrel", "alloy arbor", "wedge screw", "cutting oil", "felt wiper", "hss bit", "carbide bit", "internal", "external", "jaw", "ring", "cutter"),
    ("wd32_solar_heliostat", "csp", "azimuth drive", "slew ring", "anchor stud", "weather grease", "neoprene lip", "hourglass worm", "spur pinion", "single-axis", "dual-axis", "pedestal", "gearbox", "drive"),
    ("wd33_cheese_curd_vat", "dairy", "harp cutter", "stainless frame", "clevis pin", "food grease", "silicone grommet", "wire harp", "blade knife", "vertical", "planetary", "agitator", "arm", "rig"),
    ("wd34_salt_spreader", "winter", "spinner chute", "galvanized hub", "cotter bolt", "marine oil", "rubber flap", "poly disc", "steel disc", "auger", "conveyor", "baffle", "hood", "spreader"),
    ("wd35_cable_extruder", "wire", "crosshead die", "toolsteel body", "heater stud", "high-temp paste", "mica sheet", "carbide tip", "diamond tip", "pressure", "tubing", "torpedo", "die", "head"),
    ("wd36_diving_regulator", "scuba", "first stage", "chrome body", "yoke screw", "oxygen grease", "viton ring", "balanced piston", "sealed diaphragm", "din", "yoke", "turret", "chamber", "stage"),
)


def build_scomp15() -> tuple[TwoHopFamily, ...]:
    return tuple(make_2hop(s[:2] + s[3:], observability=s[2], label=SCOMP15_LABEL) for s in SCOMP15_SPECS)


def build_scomp14() -> tuple[TwoHopFamily, ...]:
    return tuple(make_2hop(s, observability="visible", label=SCOMP14_LABEL) for s in SCOMP14_SPECS)


def family_names(family: TwoHopFamily) -> set[str]:
    """Every item and product name of a family (raw items, intermediate products, decoy products, target)."""
    names = {item for item, _n in family.shared_stock} | set(family.branch_raw)
    for r in family.recipes:
        names.add(r.output)
        names.update(i for i, _n in r.ingredients)
    return names
