"""StarCraft 2 action definitions.

PySC2's full action space is parameterised: ``function_id`` + per-arg target
coordinates.  That doesn't fit the existing ``Discrete(N)`` policies cleanly,
so this MVP exposes a flat discrete subset for tabular / discrete-output
policies.  Continuous target coordinates are emitted directly by the
multi-head linear / CMA-ES / LSTM policies.

Action representation
---------------------
Each row in ``DISCRETE_ACTIONS`` is a 4-vector ``[fn_idx, x, y, queue]`` where:

  ``fn_idx``   — integer index into ``FUNCTION_IDS`` below.
  ``x, y``     — normalised screen target coords in ``[0, 1]``.  Ignored for
                 functions that don't take a screen-point arg.
  ``queue``    — 0 or 1, whether to queue the order.

The framework's discrete-action policies still see fixed-shape rows; the
client (``games.sc2.client``) is responsible for translating each row into
a real ``actions.FunctionCall`` at execution time.

Layout (issue #276)
--------------------
Function IDs are processed in ascending order.  Spatial fn_ids (names ending
in ``_screen`` or ``_minimap``) receive a full N×N grid of target rows; all
other fn_ids (quick-cast, select_army, no_op, …) receive a single centre row.
This gives a uniform **[command × location]** structure: all spatial commands
have identical positional coverage.

Function-ID encoding
--------------------
Names in ``FUNCTION_IDS`` must be valid ``pysc2.lib.actions.FUNCTIONS``
attribute names, or be listed in ``PYSC2_NAMES``.  Unknown names resolve to ``no_op`` gracefully via
``getattr(..., no_op)`` — a wrong name is a silent no-op, never a crash.

Action-call encoding by fn_name pattern (see ``action_to_function_call``)
--------------------------------------------------------------------------
- ``no_op``                  → ``FunctionCall(fn_id, [])``
- ``select_army`` / ``select_idle_worker``
                             → ``FunctionCall(fn_id, [[0]])``
- ``select_point``            → ``FunctionCall(fn_id, [[0], [sx, sy]])``
- ``select_rect``             → ``FunctionCall(fn_id, [[0], [sx,sy],[sx,sy]])``
  (degenerate rect = single-point click)
- names ending in ``_quick`` (all train/morph/ability quick-casts)
                             → ``FunctionCall(fn_id, [[queue]])``
- everything else (``_screen`` / ``_minimap`` spatial)
                             → ``FunctionCall(fn_id, [[queue], [sx, sy]])``

Race gating
-----------
``fn_ids_for_race(race)`` returns the subset of ``FUNCTION_IDS`` keys
applicable to *race* (``"terran"``, ``"protoss"``, ``"zerg"``,
``"random"``).  Policies that know their race can permanently mask the
irrelevant fn_idx scores to ``-inf`` so the agent never wastes capacity
learning that a Terran cannot build a Hatchery.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from framework.run_config import ProbeAction
from games.sc2.unit_slots import N_OWN_SLOTS, N_TARGETS

# ---------------------------------------------------------------------------
# Function-id table
# ---------------------------------------------------------------------------
# Indices are stable; the env client resolves them to PySC2 function ids at
# call time so we don't need pysc2 imported at framework level.
#
# Names must match pysc2.lib.actions.FUNCTIONS attributes exactly, unless
# PYSC2_NAMES maps them to one.  An incorrect name degrades silently to no_op
# (never a crash).

FUNCTION_IDS = {
    # --- core ---
    0: "no_op",
    1: "select_army",
    2: "Move_screen",
    3: "Attack_screen",
    4: "select_idle_worker",
    5: "Harvest_Gather_screen",
    # --- issue #276 (initial 5): BuildMarines / Simple64 basics ---
    6: "select_point",
    7: "Train_Marine_quick",
    8: "Build_Barracks_screen",
    9: "Build_SupplyDepot_screen",
    10: "Train_SCV_quick",
    # --- issue #276 (expanded): full cross-race action coverage ---
    # movement / combat
    # Patrol_screen / Patrol_minimap were removed in issue #359 (rarely useful);
    # all following fn_ids shifted down by 2 to keep the table contiguous.
    11: "Move_minimap",
    12: "HoldPosition_quick",
    13: "Stop_quick",
    14: "Attack_minimap",
    # selection / logistics
    15: "select_rect",
    16: "Harvest_Return_quick",
    17: "Rally_Units_screen",
    18: "Rally_Workers_screen",
    19: "Rally_Units_minimap",
    20: "Rally_Workers_minimap",
    # === Terran buildings ===
    21: "Build_CommandCenter_screen",
    22: "Build_Refinery_screen",
    23: "Build_EngineeringBay_screen",
    24: "Build_Factory_screen",
    25: "Build_Armory_screen",
    26: "Build_Bunker_screen",
    27: "Build_MissileTurret_screen",
    28: "Build_Starport_screen",
    29: "Build_GhostAcademy_screen",
    30: "Build_FusionCore_screen",
    31: "Build_TechLab_quick",
    32: "Build_Reactor_quick",
    # === Terran training ===
    33: "Train_Marauder_quick",
    34: "Train_Ghost_quick",
    35: "Train_Hellion_quick",
    36: "Train_SiegeTank_quick",
    37: "Train_Medivac_quick",
    38: "Train_Viking_quick",
    39: "Train_Raven_quick",
    40: "Train_Banshee_quick",
    41: "Train_Battlecruiser_quick",
    42: "Train_Cyclone_quick",
    43: "Train_Thor_quick",
    44: "Train_Liberator_quick",
    # === Terran unit abilities ===
    45: "Effect_Stim_quick",
    46: "Morph_SiegeMode_quick",
    47: "Morph_Unsiege_quick",
    # === Protoss buildings ===
    48: "Build_Nexus_screen",
    49: "Build_Pylon_screen",
    50: "Build_Gateway_screen",
    51: "Build_Assimilator_screen",
    52: "Build_CyberneticsCore_screen",
    53: "Build_Forge_screen",
    54: "Build_PhotonCannon_screen",
    55: "Build_RoboticsFacility_screen",
    56: "Build_Stargate_screen",
    57: "Build_TwilightCouncil_screen",
    58: "Build_TemplarArchive_screen",
    59: "Build_DarkShrine_screen",
    60: "Build_RoboticsBay_screen",
    61: "Build_FleetBeacon_screen",
    62: "Build_ShieldBattery_screen",
    # === Protoss training / morphs ===
    63: "Train_Probe_quick",
    64: "Train_Zealot_quick",
    65: "Train_Stalker_quick",
    66: "Train_Adept_quick",
    67: "Train_HighTemplar_quick",
    68: "Train_DarkTemplar_quick",
    69: "Train_Sentry_quick",
    70: "Train_Phoenix_quick",
    71: "Train_Carrier_quick",
    72: "Train_VoidRay_quick",
    73: "Train_Oracle_quick",
    74: "Train_Colossus_quick",
    75: "Train_Immortal_quick",
    76: "Train_Tempest_quick",
    77: "Train_Disruptor_quick",
    78: "Morph_Archon_quick",
    79: "Train_Mothership_quick",
    # === Zerg buildings ===
    80: "Build_Hatchery_screen",
    81: "Build_SpawningPool_screen",
    82: "Build_Extractor_screen",
    83: "Build_EvolutionChamber_screen",
    84: "Build_HydraliskDen_screen",
    85: "Build_BanelingNest_screen",
    86: "Build_RoachWarren_screen",
    87: "Build_Spire_screen",
    88: "Build_InfestationPit_screen",
    89: "Build_UltraliskCavern_screen",
    90: "Build_CreepTumor_screen",
    91: "Build_SpineCrawler_screen",
    92: "Build_SporeCrawler_screen",
    93: "Build_NydusNetwork_screen",
    94: "Build_LurkerDen_screen",
    # === Zerg training / morphs ===
    95: "Train_Drone_quick",
    96: "Train_Overlord_quick",
    97: "Train_Zergling_quick",
    98: "Train_Baneling_quick",
    99: "Train_Roach_quick",
    100: "Train_Ravager_quick",
    101: "Train_Hydralisk_quick",
    102: "Train_Infestor_quick",
    103: "Train_SwarmHost_quick",
    104: "Train_Mutalisk_quick",
    105: "Train_Corruptor_quick",
    106: "Train_BroodLord_quick",
    107: "Train_Viper_quick",
    108: "Train_Ultralisk_quick",
    109: "Train_Lurker_quick",
    110: "Train_Queen_quick",
    111: "Morph_Lair_quick",
    112: "Morph_Hive_quick",
    113: "Morph_Overseer_quick",
    114: "Morph_GreaterSpire_quick",
    115: "Morph_BroodLord_quick",
}

# FUNCTION_IDS names that PySC2 spells differently (#593).  The FUNCTION_IDS
# names are kept because they label saved analytics.
PYSC2_NAMES: dict[str, str] = {
    "Train_Viking_quick": "Train_VikingFighter_quick",
    "Train_Ravager_quick": "Morph_Ravager_quick",
    "Train_BroodLord_quick": "Morph_BroodLord_quick",
    "Train_Lurker_quick": "Morph_Lurker_quick",
}

# fn_idx → the fn_idx that owns the same PySC2 function.  A PySC2 id maps back
# to the owner only.
DUPLICATE_FN_IDS: dict[int, int] = {106: 115}

# ---------------------------------------------------------------------------
# Slot selection (issue #641)
# ---------------------------------------------------------------------------
# ``select_slot_{i}`` selects the unit or cluster in own-unit slot i of the
# observation.  These are not PySC2 functions: the client turns them into
# ``select_point`` / ``select_rect`` from the slot tracker.  They are kept out
# of :data:`FUNCTION_IDS` on purpose, because its size fixes the shape of rich
# observations and of most policies' weights; only a policy whose
# ``fn_subset`` names them can emit them.

SLOT_FUNCTION_IDS: dict[int, str] = {len(FUNCTION_IDS) + i: f"select_slot_{i}" for i in range(N_OWN_SLOTS)}
#: fn_idx of ``select_slot_0``.
FIRST_SLOT_FN_IDX: int = min(SLOT_FUNCTION_IDS)

# ---------------------------------------------------------------------------
# Target orders (issue #649)
# ---------------------------------------------------------------------------
# ``move_target_{j}`` / ``attack_target_{j}`` order the selected units onto the
# j-th nearest target to them: the client sends ``Move_screen`` /
# ``Attack_screen`` at that target's pixel, ignoring the action's x / y.  Opt-in
# like the slot selections, and only with the ``move_attack_targets`` preset,
# whose ``target_{j}_*`` inputs describe the same targets in the same order.

MOVE_TARGET_FUNCTION_IDS: dict[int, str] = {
    len(FUNCTION_IDS) + N_OWN_SLOTS + j: f"move_target_{j}" for j in range(N_TARGETS)
}
ATTACK_TARGET_FUNCTION_IDS: dict[int, str] = {
    len(FUNCTION_IDS) + N_OWN_SLOTS + N_TARGETS + j: f"attack_target_{j}" for j in range(N_TARGETS)
}
TARGET_FUNCTION_IDS: dict[int, str] = {**MOVE_TARGET_FUNCTION_IDS, **ATTACK_TARGET_FUNCTION_IDS}
# ---------------------------------------------------------------------------
# Spread line (issue #691)
# ---------------------------------------------------------------------------
# ``spread_line`` sends the own units to a line in front of the enemy, one PySC2
# call per use (see :mod:`games.sc2.spread`).  Opt-in, and only with the
# ``move_attack_spread`` preset.
#: fn_idx of ``spread_line``.
SPREAD_LINE_FN_IDX: int = len(FUNCTION_IDS) + N_OWN_SLOTS + 2 * N_TARGETS
#: The opt-in actions that are not PySC2 functions.
EXTRA_FUNCTION_IDS: dict[int, str] = {**SLOT_FUNCTION_IDS, **TARGET_FUNCTION_IDS, SPREAD_LINE_FN_IDX: "spread_line"}
#: Every name a policy action can carry: PySC2 functions plus the opt-in actions.
ALL_FUNCTION_NAMES: dict[int, str] = {**FUNCTION_IDS, **EXTRA_FUNCTION_IDS}

# ---------------------------------------------------------------------------
# Spatial fn_id set — actions that take a screen or minimap point argument.
# These get a full N×N grid in DISCRETE_ACTIONS; all others get one row.
# ---------------------------------------------------------------------------

SPATIAL_FN_IDS: frozenset[int] = frozenset(
    fn_idx
    for fn_idx, name in FUNCTION_IDS.items()
    if name.endswith("_screen") or name.endswith("_minimap") or name in ("select_point", "select_rect")
)

# ---------------------------------------------------------------------------
# Race gating
# ---------------------------------------------------------------------------
# Maps race name → set of fn_idx values applicable to that race.
# Universal actions (movement, attack, harvesting, selection) are in every set.
# "random" includes every action (agent may be any race).

_UNIVERSAL_FN_IDS: frozenset[int] = frozenset(
    {
        0,  # no_op
        1,  # select_army
        2,  # Move_screen
        3,  # Attack_screen
        4,  # select_idle_worker
        5,  # Harvest_Gather_screen
        6,  # select_point
        11,  # Move_minimap
        12,  # HoldPosition_quick
        13,  # Stop_quick
        14,  # Attack_minimap
        15,  # select_rect
        16,  # Harvest_Return_quick
        17,  # Rally_Units_screen
        18,  # Rally_Workers_screen
        19,  # Rally_Units_minimap
        20,  # Rally_Workers_minimap
    }
)

_TERRAN_FN_IDS: frozenset[int] = frozenset(
    {
        7,
        8,
        9,
        10,  # Train_Marine, Build_Barracks, Build_SupplyDepot, Train_SCV
        21,
        22,
        23,
        24,
        25,  # CommandCenter, Refinery, EngineeringBay, Factory, Armory
        26,
        27,
        28,
        29,
        30,  # Bunker, MissileTurret, Starport, GhostAcademy, FusionCore
        31,
        32,  # TechLab_quick, Reactor_quick
        33,
        34,
        35,
        36,
        37,  # Marauder, Ghost, Hellion, SiegeTank, Medivac
        38,
        39,
        40,
        41,
        42,  # Viking, Raven, Banshee, Battlecruiser, Cyclone
        43,
        44,  # Thor, Liberator
        45,
        46,
        47,  # Stim, SiegeMode, Unsiege
    }
)

_PROTOSS_FN_IDS: frozenset[int] = frozenset(
    {
        48,
        49,
        50,
        51,
        52,  # Nexus, Pylon, Gateway, Assimilator, CyberneticsCore
        53,
        54,
        55,
        56,
        57,  # Forge, PhotonCannon, RoboticsFacility, Stargate, TwilightCouncil
        58,
        59,
        60,
        61,
        62,  # TemplarArchive, DarkShrine, RoboticsBay, FleetBeacon, ShieldBattery
        63,
        64,
        65,
        66,
        67,  # Probe, Zealot, Stalker, Adept, HighTemplar
        68,
        69,
        70,
        71,
        72,  # DarkTemplar, Sentry, Phoenix, Carrier, VoidRay
        73,
        74,
        75,
        76,
        77,  # Oracle, Colossus, Immortal, Tempest, Disruptor
        78,
        79,  # Morph_Archon, Mothership
    }
)

_ZERG_FN_IDS: frozenset[int] = frozenset(
    {
        80,
        81,
        82,
        83,
        84,  # Hatchery, SpawningPool, Extractor, EvolutionChamber, HydraliskDen
        85,
        86,
        87,
        88,
        89,  # BanelingNest, RoachWarren, Spire, InfestationPit, UltraliskCavern
        90,
        91,
        92,
        93,
        94,  # CreepTumor, SpineCrawler, SporeCrawler, NydusNetwork, LurkerDen
        95,
        96,
        97,
        98,
        99,  # Drone, Overlord, Zergling, Baneling, Roach
        100,
        101,
        102,
        103,  # Ravager, Hydralisk, Infestor, SwarmHost
        104,
        105,
        106,
        107,  # Mutalisk, Corruptor, BroodLord, Viper
        108,
        109,
        110,  # Ultralisk, Lurker, Queen
        111,
        112,
        113,
        114,
        115,  # Morph_Lair, Hive, Overseer, GreaterSpire, BroodLord
    }
)

RACE_FUNCTION_IDS: dict[str, frozenset[int]] = {
    "terran": _UNIVERSAL_FN_IDS | _TERRAN_FN_IDS,
    "protoss": _UNIVERSAL_FN_IDS | _PROTOSS_FN_IDS,
    "zerg": _UNIVERSAL_FN_IDS | _ZERG_FN_IDS,
    "random": frozenset(FUNCTION_IDS.keys()),
}


# ---------------------------------------------------------------------------
# Function-id subsets for the linear policies' action head (issue #578)
# ---------------------------------------------------------------------------

#: Named values for ``policy_params.fn_subset``.
FN_SUBSET_PRESETS: dict[str, tuple[int, ...]] = {
    # Single-group movement minigames (MoveToBeacon):
    # no_op, select_army, Move_screen, Attack_screen.
    "minigame_move": (0, 1, 2, 3),
    # The same plus select_slot_0..9, to order single units or clusters.
    # Needs an observation preset with own-unit slots (move_attack_split).
    "minigame_split": (0, 1, 2, 3, *SLOT_FUNCTION_IDS),
    # The same plus move_target_0..4 and attack_target_0..4, to send the
    # selected units onto a target.  Needs move_attack_targets.
    "minigame_targets": (0, 1, 2, 3, *SLOT_FUNCTION_IDS, *TARGET_FUNCTION_IDS),
    # Spread on each wave, else attack the nearest target, or retreat:
    # Move_screen, attack_target_0, spread_line.  Needs move_attack_spread.
    "minigame_spread": (2, min(ATTACK_TARGET_FUNCTION_IDS), SPREAD_LINE_FN_IDX),
}


def resolve_fn_subset(value: Any = None) -> tuple[int, ...]:
    """Turn a ``fn_subset`` config value into a sorted tuple of fn_idx values.

    Accepts ``None`` or ``"all"`` (every function in :data:`FUNCTION_IDS`,
    without the opt-in actions), a name from :data:`FN_SUBSET_PRESETS`, or a
    list of fn_idx values and/or names from :data:`ALL_FUNCTION_NAMES`.
    """
    if value is None or value == "all":
        return tuple(sorted(FUNCTION_IDS))
    if isinstance(value, str):
        if value in FN_SUBSET_PRESETS:
            return FN_SUBSET_PRESETS[value]
        raise ValueError(
            f"Unknown fn_subset preset {value!r}. Use 'all', one of {sorted(FN_SUBSET_PRESETS)}, "
            "or a list of function ids / names."
        )
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"fn_subset must be a preset name or a non-empty list, got {value!r}.")
    by_name = {name: fn_idx for fn_idx, name in ALL_FUNCTION_NAMES.items()}
    ids: list[int] = []
    for item in value:
        fn_idx = by_name.get(item) if isinstance(item, str) else item
        if isinstance(fn_idx, bool) or not isinstance(fn_idx, int) or fn_idx not in ALL_FUNCTION_NAMES:
            raise ValueError(f"fn_subset entry {item!r} is not a known function id or name.")
        ids.append(fn_idx)
    if len(set(ids)) != len(ids):
        raise ValueError(f"fn_subset contains duplicate entries: {value!r}.")
    return tuple(sorted(ids))


def fn_ids_for_race(race: str) -> frozenset[int]:
    """Return the fn_idx values applicable to *race*.

    Falls back to all fn_ids if *race* is not one of
    ``"terran"``, ``"protoss"``, ``"zerg"``, or ``"random"``.
    """
    return RACE_FUNCTION_IDS.get(race.lower(), frozenset(FUNCTION_IDS.keys()))


# ---------------------------------------------------------------------------
# Discrete action grid for minigame / tabular policies
# ---------------------------------------------------------------------------
# fn_ids are processed in ascending order.
# Spatial fn_ids (names ending in _screen or _minimap) get an N×N grid.
# Non-spatial fn_ids get a single centre row.

SCREEN_GRID_RESOLUTION: int = 8


def _grid_centres(resolution: int) -> list[tuple[float, float]]:
    """Return cell centres for an N×N grid over the unit square."""
    step = 1.0 / resolution
    centres = [(j * step + step / 2.0, i * step + step / 2.0) for i in range(resolution) for j in range(resolution)]
    return centres


def _build_discrete_actions(resolution: int) -> np.ndarray:
    """Construct the [fn_idx, x, y, queue] table.

    All spatial fn_ids get an N×N grid of target rows (uniform [command ×
    location] coverage).  Non-spatial fn_ids get a single centre row.
    fn_ids are placed in ascending order.
    """
    centres = _grid_centres(resolution)
    rows: list[list[float]] = []
    for fn_idx in sorted(FUNCTION_IDS.keys()):
        if fn_idx in SPATIAL_FN_IDS:
            for x, y in centres:
                rows.append([fn_idx, x, y, 0])
        else:
            rows.append([fn_idx, 0.5, 0.5, 0])
    return np.array(rows, dtype=np.float32)


DISCRETE_ACTIONS: np.ndarray = _build_discrete_actions(SCREEN_GRID_RESOLUTION)


# ---------------------------------------------------------------------------
# Probe actions — fixed action vectors for cold-start evaluation
# ---------------------------------------------------------------------------
# Each entry is (action_array, description_string).  Probes establish a
# reward floor before random-restart hill-climbing kicks in.
# Issue #127: keep no_op as the first probe so the cold-start search learns
# whether idling is competitive on the chosen map.

PROBE_ACTIONS: list[ProbeAction] = [
    ProbeAction(np.array([0, 0.5, 0.5, 0], dtype=np.float32), "no_op"),
    ProbeAction(np.array([1, 0.5, 0.5, 0], dtype=np.float32), "select_army"),
    ProbeAction(np.array([2, 0.5, 0.5, 0], dtype=np.float32), "move_centre"),
    ProbeAction(np.array([2, 0.2, 0.2, 0], dtype=np.float32), "move_top_left"),
    ProbeAction(np.array([2, 0.8, 0.8, 0], dtype=np.float32), "move_bottom_right"),
]


# ---------------------------------------------------------------------------
# Warmup action — forced for the first N steps of each episode
# ---------------------------------------------------------------------------
# select_army is a near-universal precondition; running it on step 0 means
# subsequent moves can target individual units without first re-selecting.

WARMUP_ACTION = np.array([1, 0.5, 0.5, 0], dtype=np.float32)


def discrete_action_to_fn_id(cell_idx: int) -> int:
    """Return the FUNCTION_IDS key for grid cell *cell_idx*."""
    return int(DISCRETE_ACTIONS[cell_idx, 0])


# ---------------------------------------------------------------------------
# Meta-action categories (issue #388) — hierarchical action space
# ---------------------------------------------------------------------------
# Actions are grouped into five logical tiers so a hierarchical policy can
# first choose a category, then a specific action within it.  Every fn_idx
# in FUNCTION_IDS belongs to exactly one category.

ACTION_CATEGORIES: dict[str, list[int]] = {
    "move": [
        0,  # no_op
        1,  # select_army
        2,  # Move_screen
        4,  # select_idle_worker
        5,  # Harvest_Gather_screen
        6,  # select_point
        11,  # Move_minimap
        12,  # HoldPosition_quick
        13,  # Stop_quick
        15,  # select_rect
        46,  # Morph_SiegeMode_quick — positional combat stance
        47,  # Morph_Unsiege_quick
        16,  # Harvest_Return_quick
        17,  # Rally_Units_screen
        18,  # Rally_Workers_screen
        19,  # Rally_Units_minimap
        20,  # Rally_Workers_minimap
    ],
    "attack": [
        3,  # Attack_screen
        14,  # Attack_minimap
        45,  # Effect_Stim_quick
    ],
    "build": [
        # Terran buildings + addons
        8,
        9,
        21,
        22,
        23,
        24,
        25,
        26,
        27,
        28,
        29,
        30,
        31,
        32,
        # Protoss buildings
        48,
        49,
        50,
        51,
        52,
        53,
        54,
        55,
        56,
        57,
        58,
        59,
        60,
        61,
        62,
        # Zerg buildings
        80,
        81,
        82,
        83,
        84,
        85,
        86,
        87,
        88,
        89,
        90,
        91,
        92,
        93,
        94,
    ],
    "train": [
        # Terran units
        7,
        10,
        33,
        34,
        35,
        36,
        37,
        38,
        39,
        40,
        41,
        42,
        43,
        44,
        # Protoss units
        63,
        64,
        65,
        66,
        67,
        68,
        69,
        70,
        71,
        72,
        73,
        74,
        75,
        76,
        77,
        78,  # Morph_Archon_quick — produces a new unit type
        79,
        # Zerg units
        95,
        96,
        97,
        98,
        99,
        100,
        101,
        102,
        103,
        104,
        105,
        106,
        107,
        108,
        109,
        110,
    ],
    "upgrade": [
        # Zerg building and unit morphs
        111,  # Morph_Lair_quick
        112,  # Morph_Hive_quick
        113,  # Morph_Overseer_quick
        114,  # Morph_GreaterSpire_quick
        115,  # Morph_BroodLord_quick
    ],
}

#: Canonical ordering of category names for weight-matrix row indices.
CATEGORY_NAMES: list[str] = ["move", "attack", "build", "train", "upgrade"]

#: Total number of meta-action categories.
N_CATEGORIES: int = len(CATEGORY_NAMES)

#: Inverse map: fn_idx → category name.  Every fn_idx in FUNCTION_IDS has
#: exactly one entry.
FN_IDX_TO_CATEGORY: dict[int, str] = {fn_idx: cat for cat, fn_idxs in ACTION_CATEGORIES.items() for fn_idx in fn_idxs}


def pysc2_function(functions, name: str):
    """Return PySC2's function for *name*, or None when PySC2 has no such function.

    *name* is translated through :data:`PYSC2_NAMES` first.

    ``pysc2.lib.actions.FUNCTIONS`` raises KeyError, not AttributeError, for an
    unknown name, so ``getattr(functions, name, None)`` is not enough (#581).
    """
    try:
        return getattr(functions, PYSC2_NAMES.get(name, name))
    except (AttributeError, KeyError):
        return None


def pysc2_ids_to_internal_fn_idx(pysc2_available_ids: set[int]) -> set[int]:
    """Convert a set of raw PySC2 function IDs to internal fn_idx values.

    PySC2's ``ob["available_actions"]`` contains PySC2 function IDs (e.g. 331
    for Move_screen).  Our mask logic uses the repo-internal fn_idx keys that
    index into FUNCTION_IDS.  This converts between the two so that
    ``build_available_actions_mask()`` receives the correct values.

    Imports PySC2 lazily so callers without it installed (framework code,
    unit tests) can import this module freely.
    """
    try:
        from pysc2.lib import actions as _pysc2_actions  # type: ignore[import-untyped]
    except ModuleNotFoundError:
        return set(FUNCTION_IDS.keys())
    result: set[int] = set()
    for fn_idx, name in FUNCTION_IDS.items():
        fn = pysc2_function(_pysc2_actions.FUNCTIONS, name)
        if fn is not None and int(fn.id) in pysc2_available_ids:
            result.add(fn_idx)
    return result


def build_available_actions_mask(available_fn_ids: set[int], n_cells: int = len(DISCRETE_ACTIONS)) -> np.ndarray:
    """Boolean mask of shape (n_cells,) — True where the action is legal."""
    return np.array(
        [discrete_action_to_fn_id(i) in available_fn_ids for i in range(n_cells)],
        dtype=bool,
    )


def action_to_function_call(action: np.ndarray, screen_size: int, minimap_size: int | None = None):
    """Translate a 4-vector action row into a PySC2 ``FunctionCall``.

    Parameters
    ----------
    action :
        4-vector ``[fn_idx, x, y, queue]`` produced by a policy.
    screen_size :
        Size of the screen feature layer (e.g. 64).  Used to denormalise
        the coordinate args for ``*_screen`` actions.
    minimap_size :
        Size of the minimap feature layer.  Used to denormalise ``*_minimap``
        targets.  Defaults to ``screen_size`` for backwards compatibility.

    Returns
    -------
    pysc2.lib.actions.FunctionCall

    Notes
    -----
    Imports PySC2 lazily so that callers without PySC2 installed (unit
    tests, framework code) can import this module freely.

    Encoding rules (see module docstring for full table):
    - ``no_op``                → ``FunctionCall(fn_id, [])``
    - ``select_army`` / ``select_idle_worker``
                               → ``FunctionCall(fn_id, [[0]])``
    - ``select_point``          → ``FunctionCall(fn_id, [[0], [sx, sy]])``
    - ``select_rect``           → ``FunctionCall(fn_id, [[0], [sx,sy],[sx,sy]])``
    - names ending in ``_quick`` (train/morph/ability)
                               → ``FunctionCall(fn_id, [[queue]])``
    - all other spatial actions (``_screen`` / ``_minimap``)
                               → ``FunctionCall(fn_id, [[queue], [sx, sy]])``
    """
    from pysc2.lib import actions  # type: ignore[import-untyped]

    fn_idx = int(action[0])
    x_norm = float(np.clip(action[1], 0.0, 1.0))
    y_norm = float(np.clip(action[2], 0.0, 1.0))
    queue = int(np.clip(round(float(action[3])), 0, 1))
    name = FUNCTION_IDS.get(fn_idx, "no_op")
    functions = actions.FUNCTIONS
    if hasattr(functions, "__getitem__"):
        try:
            fn = functions[PYSC2_NAMES.get(name, name)]
        except KeyError:
            fn = functions.no_op
            name = "no_op"
    else:
        fn = pysc2_function(functions, name)
        if fn is None:
            fn = functions.no_op
            name = "no_op"
    fn_id = int(fn.id)
    minimap = screen_size if minimap_size is None else minimap_size
    target_size = minimap if name.endswith("_minimap") else screen_size
    sx = int(x_norm * (target_size - 1))
    sy = int(y_norm * (target_size - 1))

    if name == "no_op":
        return actions.FunctionCall(fn_id, [])
    if name in ("select_army", "select_idle_worker"):
        return actions.FunctionCall(fn_id, [[0]])
    if name == "select_point":
        # select_point_act=0: single-unit click (not add/toggle).
        return actions.FunctionCall(fn_id, [[0], [sx, sy]])
    if name == "select_rect":
        # Degenerate rect (start == end) acts as a single-point click.
        return actions.FunctionCall(fn_id, [[0], [sx, sy], [sx, sy]])
    if name.endswith("_quick"):
        # All quick-cast actions (train, morph, abilities) take only a
        # queued flag — no spatial target.
        return actions.FunctionCall(fn_id, [[queue]])
    # Default: spatial actions with [queued, target_screen/minimap].
    # Covers Move_screen/minimap, Attack_screen/minimap,
    # Harvest_Gather_screen, all Build_*_screen, Rally_*_screen/minimap, etc.
    return actions.FunctionCall(fn_id, [[queue], [sx, sy]])


def _fc_arg_scalar(arguments: list, idx: int) -> int:
    """Extract an integer scalar (e.g. the ``queued`` flag) from arg ``idx``.

    PySC2 args are length-1 lists like ``[queue]``; tolerate bare scalars and
    missing args by returning ``0``.
    """
    if idx >= len(arguments):
        return 0
    arg = arguments[idx]
    try:
        return int(arg[0])
    except (TypeError, IndexError, ValueError):
        try:
            return int(arg)
        except (TypeError, ValueError):
            return 0


def _fc_arg_xy(arguments: list, idx: int) -> tuple[int, int] | None:
    """Extract a ``(sx, sy)`` screen/minimap coordinate from arg ``idx``.

    Returns ``None`` when the argument is absent or malformed.
    """
    if idx >= len(arguments):
        return None
    arg = arguments[idx]
    try:
        return int(arg[0]), int(arg[1])
    except (TypeError, IndexError, ValueError):
        return None


def function_call_to_action(
    function_call: Any,
    screen_size: int,
    minimap_size: int | None = None,
) -> np.ndarray | None:
    """Inverse of :func:`action_to_function_call`.

    Convert a PySC2 ``FunctionCall`` back into the framework's
    ``[fn_idx, x, y, queue]`` action vector.  This is the primitive the
    offline replay reader uses to recover the action a human/bot issued on
    each frame (issue #350).

    Parameters
    ----------
    function_call :
        A ``pysc2.lib.actions.FunctionCall`` — or any object exposing
        ``.function`` (the raw PySC2 function id) and ``.arguments`` (the
        per-arg value lists).
    screen_size :
        Screen feature-layer size used to normalise ``*_screen`` /
        ``select_point`` / ``select_rect`` coordinates back to ``[0, 1]``.
    minimap_size :
        Minimap feature-layer size used to normalise ``*_minimap``
        coordinates.  Defaults to ``screen_size``.

    Returns
    -------
    np.ndarray | None
        ``[fn_idx, x, y, queue]`` (float32).  Non-spatial actions report the
        centre coordinate ``x = y = 0.5``.  Returns ``None`` — the skip
        sentinel — when the PySC2 function id maps to no framework ``fn_idx``
        (an action outside :data:`FUNCTION_IDS`); callers skip such frames
        rather than raising.

    Notes
    -----
    The PySC2-id → ``fn_idx`` mapping is sourced from
    ``games.sc2.client._get_pysc2_id_to_fn_idx`` (imported lazily to avoid a
    circular import and to keep this module importable without PySC2), so the
    forward and inverse directions stay in lockstep.
    """
    from games.sc2.client import _get_pysc2_id_to_fn_idx

    fn_id = int(function_call.function)
    fn_idx = _get_pysc2_id_to_fn_idx().get(fn_id)
    if fn_idx is None:
        return None

    name = FUNCTION_IDS.get(fn_idx, "no_op")
    arguments = list(getattr(function_call, "arguments", None) or [])
    minimap = screen_size if minimap_size is None else minimap_size
    target_size = minimap if name.endswith("_minimap") else screen_size

    queue = 0
    coord: tuple[int, int] | None = None
    if name == "no_op" or name in ("select_army", "select_idle_worker"):
        pass
    elif name == "select_point":
        # FunctionCall(fn_id, [[select_act], [sx, sy]]) — coords in arg 1.
        coord = _fc_arg_xy(arguments, 1)
    elif name == "select_rect":
        # FunctionCall(fn_id, [[select_add], [sx, sy], [sx, sy]]) — first corner.
        coord = _fc_arg_xy(arguments, 1)
    elif name.endswith("_quick"):
        queue = _fc_arg_scalar(arguments, 0)
    else:
        # Spatial: FunctionCall(fn_id, [[queue], [sx, sy]]).
        queue = _fc_arg_scalar(arguments, 0)
        coord = _fc_arg_xy(arguments, 1)

    if coord is None:
        x_norm, y_norm = 0.5, 0.5
    else:
        denom = max(target_size - 1, 1)
        # Clamp to [0, 1] — mirrors action_to_function_call's coordinate
        # clipping so the action vector stays invariant even when a malformed
        # replay/action stream carries out-of-range or unexpected arg values.
        x_norm = float(np.clip(coord[0] / denom, 0.0, 1.0))
        y_norm = float(np.clip(coord[1] / denom, 0.0, 1.0))

    queue = int(np.clip(queue, 0, 1))
    return np.array([float(fn_idx), x_norm, y_norm, float(queue)], dtype=np.float32)
