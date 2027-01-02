"""StarCraft 2 observation space definition.

The PySC2 API exposes a rich observation: structured ``player`` totals, two
spatial feature-layer stacks (minimap and screen), per-unit feature lists, and
score breakdowns.  The framework policies (linear, MLP, evolutionary) consume
flat fixed-size vectors, so the SC2 integration projects PySC2's observation
into preset specs (issue #126, #637, #641, #649):

``SC2_MINIGAME_OBS_SPEC``  (15 dims)
    Compact spec covering player totals plus a few spatial summary statistics.
    Designed for the 7 standard PySC2 minigames.  Unchanged from before #126
    so existing minigame champions keep loading.

``SC2_LADDER_OBS_SPEC``   (~46 dims)
    Extension adding economy breakdowns (collected / spent minerals + vespene,
    killed / total value, idle worker / production time), army-vs-worker supply
    split, screen unit-density / mean-HP summaries, top-K enemy features,
    minimap-camera position, and an alert-count scalar (from PySC2's
    ``obs.observation["alerts"]``, non-zero when under major attack).
    Default for 1v1 ladder play.

``SC2_RICH_OBS_SPEC``     (323 dims)
    Full superset for research experiments: everything in the ladder spec plus
    8 per-unit-type counts, per-quadrant screen counts of self / enemy,
    top-3 closest enemies (rel_x, rel_y, hp_ratio), available-actions binary
    mask, one-hot of last function id, per-side shield / energy screen
    summaries, Zerg creep coverage, economy pipeline scalars, selected-unit
    shield / energy averages, screen visibility fraction, anti-air density,
    and mean friendly weapon cooldown.

    **PySC2 features intentionally deferred to a later phase:**

    * ``score_by_category`` / ``score_by_vital`` — per-category economic /
      damage breakdowns (Phase 2 of issue #126; adds ~40+ dims with complex
      2-D structure).
    * ``player_id`` — fixed per game; only meaningful in multi-agent settings.

``SC2_MOVE_ATTACK_OBS_SPEC``  (74 dims)
    Opt-in preset for the move-and-attack minigames (issue #637): ten own-unit
    slots, the five nearest targets and a few scalars.  No economy inputs.
    Never a map default.  See :mod:`games.sc2.unit_slots`.

``SC2_MOVE_ATTACK_SPLIT_OBS_SPEC``  (84 dims)
    ``move_attack`` plus one "selected" input per own-unit slot, for runs that
    use the ``select_slot_*`` actions (issue #641).  Never a map default.

``SC2_PER_UNIT_OBS_SPEC``  (21 dims per unit)
    One own unit's view, for per-unit control (issue #766).  The observation is
    a matrix of such rows.  Never a map default.

Map → preset selection is done by ``get_spec(map_name, preset=None)``.  Pass
an explicit ``preset`` (``"minigame"`` / ``"ladder"`` / ``"rich"`` / ``"move_attack"`` /
``"move_attack_split"``) to override the default mapping.
"""

from __future__ import annotations

import numpy as np

from framework.obs_spec import ObsDim, ObsSpec
from games.sc2.actions import FN_SUBSET_PRESETS, FUNCTION_IDS
from games.sc2.own_units import OWN_UNITS_ON_TOP
from games.sc2.unit_slots import N_OWN_SLOTS, N_TARGETS, OWN_FIELDS, TARGET_FIELDS

# ---------------------------------------------------------------------------
# Per-block dim definitions
# ---------------------------------------------------------------------------
# Each block is an immutable list of ObsDim entries.  Presets concatenate
# blocks together so the resulting spec is the union of all chosen blocks.

# --- Player totals (PySC2 obs.observation["player"]) -------------------------
_PLAYER_BASE_DIMS: list[ObsDim] = [
    ObsDim("minerals", 1000.0, "Current mineral count"),
    ObsDim("vespene", 1000.0, "Current vespene count"),
    ObsDim("food_used", 200.0, "Supply used"),
    ObsDim("food_cap", 200.0, "Supply cap"),
    ObsDim("army_count", 100.0, "Total army units"),
]

_SELECTED_DIMS: list[ObsDim] = [
    ObsDim("selected_count", 50.0, "Number of units currently selected"),
    ObsDim("selected_avg_hp", 100.0, "Mean HP of selected units"),
]

# --- Screen summary (player_relative) ----------------------------------------
_SCREEN_SUMMARY_DIMS: list[ObsDim] = [
    ObsDim("screen_self_count", 200.0, "Friendly unit pixel count on screen"),
    ObsDim("screen_enemy_count", 200.0, "Enemy unit pixel count on screen"),
    ObsDim("screen_self_cx", 64.0, "Friendly unit centroid x (screen)"),
    ObsDim("screen_self_cy", 64.0, "Friendly unit centroid y (screen)"),
    ObsDim("screen_enemy_cx", 64.0, "Enemy unit centroid x (screen)"),
    ObsDim("screen_enemy_cy", 64.0, "Enemy unit centroid y (screen)"),
]

# --- Player extras (used by the ladder spec) ---------------------------------
_PLAYER_EXTRA_DIMS: list[ObsDim] = [
    ObsDim("idle_worker_count", 50.0, "Idle worker count"),
    ObsDim("warp_gate_count", 20.0, "Warp gate count"),
    ObsDim("larva_count", 20.0, "Larva count"),
    ObsDim("food_workers", 200.0, "Supply tied up in workers"),
    ObsDim("food_army", 200.0, "Supply tied up in army units"),
]

# --- Minimap summary (ladder-only) -------------------------------------------
_MINIMAP_SUMMARY_DIMS: list[ObsDim] = [
    ObsDim("minimap_self_count", 200.0, "Friendly pixel count on minimap"),
    ObsDim("minimap_enemy_count", 200.0, "Enemy pixel count on minimap (visible only)"),
    ObsDim("minimap_visible_frac", 1.0, "Fraction of minimap currently visible"),
    ObsDim("minimap_explored_frac", 1.0, "Fraction of minimap ever explored"),
    ObsDim("minimap_camera_x", 64.0, "Camera centroid x on minimap"),
    ObsDim("minimap_camera_y", 64.0, "Camera centroid y on minimap"),
    ObsDim("game_loop", 20000.0, "Current game loop tick"),
]

# --- Score-cumulative breakdown (ladder + rich) ------------------------------
# PySC2's score_cumulative has 13 entries; we expose the most informative ones.
_SCORE_DIMS: list[ObsDim] = [
    ObsDim("score_total", 10000.0, "Cumulative environment score"),
    ObsDim("idle_production_time", 10000.0, "Time structures spent idle (sum)"),
    ObsDim("idle_worker_time", 10000.0, "Time workers spent idle (sum)"),
    ObsDim("total_value_units", 10000.0, "Mineral+vespene value of all units built"),
    ObsDim("total_value_structures", 10000.0, "Mineral+vespene value of all structures built"),
    ObsDim("killed_value_units", 10000.0, "Mineral+vespene value of enemy units killed"),
    ObsDim("killed_value_structures", 10000.0, "Mineral+vespene value of enemy structures killed"),
    ObsDim("collected_minerals", 10000.0, "Cumulative minerals collected"),
    ObsDim("collected_vespene", 10000.0, "Cumulative vespene collected"),
    ObsDim("collection_rate_minerals", 2000.0, "Mineral collection rate (per minute)"),
    ObsDim("collection_rate_vespene", 2000.0, "Vespene collection rate (per minute)"),
    ObsDim("spent_minerals", 10000.0, "Cumulative minerals spent"),
    ObsDim("spent_vespene", 10000.0, "Cumulative vespene spent"),
]

# --- Screen unit-density / HP summaries (ladder + rich) ----------------------
_SCREEN_HP_DIMS: list[ObsDim] = [
    ObsDim("screen_unit_density_mean", 16.0, "Mean unit density across screen"),
    ObsDim("screen_self_hp_mean", 100.0, "Mean friendly unit HP on screen"),
    ObsDim("screen_enemy_hp_mean", 100.0, "Mean enemy unit HP on screen"),
]

# --- Top-K enemy summary (ladder gives counts; rich gives positions) ---------
_TOPK_ENEMY_COUNTS_DIMS: list[ObsDim] = [
    ObsDim("topk_enemy_within_8", 50.0, "Enemy units within 8 px of friendly centroid"),
    ObsDim("topk_enemy_within_24", 50.0, "Enemy units within 24 px of friendly centroid"),
]

#: Top-3 closest enemies relative to friendly centroid (rich spec only).
_TOPK_ENEMY_FEATURES_DIMS: list[ObsDim] = [
    *(
        ObsDim(f"topk_enemy_{i}_rel_x", 64.0, f"Top-{i + 1} closest enemy: rel x to friendly centroid")
        for i in range(3)
    ),
    *(
        ObsDim(f"topk_enemy_{i}_rel_y", 64.0, f"Top-{i + 1} closest enemy: rel y to friendly centroid")
        for i in range(3)
    ),
    *(ObsDim(f"topk_enemy_{i}_hp_ratio", 1.0, f"Top-{i + 1} closest enemy: HP / max HP") for i in range(3)),
]

# --- Per-unit-type counts (rich) ---------------------------------------------
# Static union of common unit-type names across the three races.  PySC2
# exposes feature_units with a unit_type id; the client maps the id to a
# friendly label using pysc2.lib.units.

_RICH_UNIT_TYPES: tuple[str, ...] = (
    "Marine",
    "SCV",
    "Zergling",
    "Drone",
    "Probe",
    "Stalker",
    "Roach",
    "Mutalisk",
)

_PER_UNIT_TYPE_DIMS: list[ObsDim] = [
    ObsDim(f"unit_count_{name}", 50.0, f"Friendly count of unit type {name}") for name in _RICH_UNIT_TYPES
]

# --- Per-quadrant screen counts (rich) ---------------------------------------
_QUADRANT_DIMS: list[ObsDim] = [
    ObsDim("screen_self_NE_count", 100.0, "Friendly count, NE screen quadrant"),
    ObsDim("screen_self_NW_count", 100.0, "Friendly count, NW screen quadrant"),
    ObsDim("screen_self_SE_count", 100.0, "Friendly count, SE screen quadrant"),
    ObsDim("screen_self_SW_count", 100.0, "Friendly count, SW screen quadrant"),
    ObsDim("screen_enemy_NE_count", 100.0, "Enemy count, NE screen quadrant"),
    ObsDim("screen_enemy_NW_count", 100.0, "Enemy count, NW screen quadrant"),
    ObsDim("screen_enemy_SE_count", 100.0, "Enemy count, SE screen quadrant"),
    ObsDim("screen_enemy_SW_count", 100.0, "Enemy count, SW screen quadrant"),
]

# --- Available-actions binary mask + last-action one-hot (rich) --------------
_AVAILABLE_ACTIONS_DIMS: list[ObsDim] = [
    ObsDim(f"available_fn_{i}", 1.0, f"1 if PySC2 function id index {i} is available") for i in range(len(FUNCTION_IDS))
]

_LAST_ACTION_DIMS: list[ObsDim] = [
    ObsDim(f"last_fn_{i}", 1.0, f"1 if last issued action had fn_idx == {i}") for i in range(len(FUNCTION_IDS))
]

# --- Enemy unit-type counts (rich) -------------------------------------------
# Mirrors _PER_UNIT_TYPE_DIMS but counts visible enemy units from feature_units.
_ENEMY_UNIT_TYPE_DIMS: list[ObsDim] = [
    ObsDim(f"enemy_count_{name}", 50.0, f"Enemy count of unit type {name}") for name in _RICH_UNIT_TYPES
]

# --- Shield and energy screen summaries (rich) --------------------------------
# PySC2 exposes unit_shields and unit_energy as spatial feature layers on
# the screen.  Summing over player_relative masks gives per-side mean values.
_SHIELD_ENERGY_DIMS: list[ObsDim] = [
    ObsDim("screen_self_shield_mean", 100.0, "Mean shield of friendly units on screen"),
    ObsDim("screen_enemy_shield_mean", 100.0, "Mean shield of enemy units on screen"),
    ObsDim("screen_self_energy_mean", 200.0, "Mean energy of friendly units on screen"),
]

# --- Creep coverage (rich) ---------------------------------------------------
# PySC2 minimap has a binary creep layer (0 = no creep, 1 = creep).
_CREEP_DIMS: list[ObsDim] = [
    ObsDim("minimap_creep_frac", 1.0, "Fraction of minimap covered by Zerg creep"),
]

# --- Economy pipeline (rich) --------------------------------------------------
# PySC2 exposes upgrades (completed list), build_queue (units under
# construction), and cargo (units in transports).
_ECONOMY_PIPELINE_DIMS: list[ObsDim] = [
    ObsDim("upgrade_count", 30.0, "Number of completed upgrades"),
    ObsDim("build_queue_size", 20.0, "Units/structures currently under construction"),
    ObsDim("cargo_count", 10.0, "Units currently in transports"),
]


# --- Selected-unit extras (rich only) ----------------------------------------
# PySC2 single_select / multi_select rows are laid out as:
# [unit_type, player_relative, health, shields, energy,
#  transport_slots_taken, build_progress]
# We already use col 2 (health) in _SELECTED_DIMS (minigame baseline).
# Cols 3 (shields) and 4 (energy) add protoss / caster signal.
_SELECTED_EXTRA_DIMS: list[ObsDim] = [
    ObsDim("selected_avg_shields", 100.0, "Mean shield of currently selected units"),
    ObsDim("selected_avg_energy", 200.0, "Mean energy of currently selected units"),
]

# --- Screen visibility fraction (rich only) ----------------------------------
# PySC2 feature_screen has a visibility_map layer (0=hidden, 1=fogged,
# 2=visible).  The scalar fraction of tiles that are fully visible
# complements minimap_visible_frac and captures current camera coverage.
_SCREEN_VISIBILITY_DIMS: list[ObsDim] = [
    ObsDim("screen_visibility_frac", 1.0, "Fraction of screen tiles currently visible (visibility_map == 2)"),
]

# --- Anti-air density (rich only) --------------------------------------------
# PySC2 feature_screen includes a unit_density_aa channel (anti-air unit
# density per tile).  The mean gives a signal for air-threat awareness.
_SCREEN_ANTIAIR_DIMS: list[ObsDim] = [
    ObsDim("screen_unit_density_aa_mean", 16.0, "Mean anti-air unit density across screen (unit_density_aa layer)"),
]

# --- Friendly weapon cooldown (rich only) ------------------------------------
# PySC2 feature_units exposes weapon_cooldown (col 25) per unit.  A high
# mean cooldown signals that friendly units recently fired and cannot fire
# again immediately; near-zero means all weapons are ready.
_WEAPON_COOLDOWN_DIMS: list[ObsDim] = [
    ObsDim("self_weapon_cooldown_mean", 50.0, "Mean weapon cooldown for friendly units (0 = all ready to fire)"),
]

# --- Alerts (ladder + rich) --------------------------------------------------
# PySC2 ``obs.observation["alerts"]`` is a variable-size array (usually empty,
# occasionally 1–2 entries) emitted when the player is under major attack.
# Exposing the count as a scalar gives the policy a direct "under attack" signal
# that is not derivable from the spatial layers alone.  Max value is 2 per PySC2
# docs; we scale by 2.0 so the normalised value is always in [0, 1].
_ALERTS_DIMS: list[ObsDim] = [
    ObsDim("alert_count", 2.0, "Number of active alerts (0–2); >0 means under major attack"),
]

# --- Minimap enemy centroid — shared baseline block --------------------------
# The minimap always shows the full map regardless of camera position.
# Adding the enemy centroid on the minimap gives the policy a reliable
# beacon location signal even when the beacon has just been scored and
# respawned outside the current screen camera view.  This fixes the
# post-beacon idling bug where the agent spams "select_army" because it
# cannot see the beacon on screen (issue: sc2 idling after reward is hit).
# These dims are part of _MINIGAME_DIMS and therefore inherited by the
# ladder and rich presets as well.
_MINIMAP_BEACON_DIMS: list[ObsDim] = [
    ObsDim("minimap_enemy_cx", 64.0, "Enemy (beacon) centroid x on minimap"),
    ObsDim("minimap_enemy_cy", 64.0, "Enemy (beacon) centroid y on minimap"),
]


# --- Own-unit slots and nearest targets (move_attack only, issue #637) -------
# (scale, description) per field; values are built in games/sc2/unit_slots.py.
_OWN_FIELD_META = {
    "count": (1.0, "units in the slot (0 = empty slot, 1 = a single unit)"),
    "x": (1.0, "x, -1 (left edge) to 1 (right edge)"),
    "y": (1.0, "y, -1 (top edge) to 1 (bottom edge)"),
    "hp": (1.0, "mean HP / max HP"),
}
_TARGET_FIELD_META = {
    "present": (1.0, "1 if the target exists"),
    "x": (1.0, "x, -1 (left edge) to 1 (right edge)"),
    "y": (1.0, "y, -1 (top edge) to 1 (bottom edge)"),
    "hp": (1.0, "HP / max HP (0 for units without HP)"),
    "baneling": (1.0, "1 if the target is a Baneling"),
}

_OWN_SLOT_DIMS: list[ObsDim] = [
    ObsDim(f"own_{i}_{f}", _OWN_FIELD_META[f][0], f"Own-unit slot {i}: {_OWN_FIELD_META[f][1]}")
    for i in range(N_OWN_SLOTS)
    for f in OWN_FIELDS
]

_TARGET_SLOT_DIMS: list[ObsDim] = [
    ObsDim(f"target_{i}_{f}", _TARGET_FIELD_META[f][0], f"Target {i} (0 = nearest): {_TARGET_FIELD_META[f][1]}")
    for i in range(N_TARGETS)
    for f in TARGET_FIELDS
]


def _pick(dims: list[ObsDim], *names: str) -> list[ObsDim]:
    by_name = {d.name: d for d in dims}
    return [by_name[n] for n in names]


# ---------------------------------------------------------------------------
# Preset assembly
# ---------------------------------------------------------------------------

# How features are computed, where that has changed (ObsSpec.behaviours).  Every
# preset has it: the move_attack ones take no input from the picture's own
# units, nor does per_unit, but the screen_self_* values their rewards use do.
_BEHAVIOURS = (OWN_UNITS_ON_TOP,)

# Minigame preset — kept exactly as before #126 for backward compatibility
# with existing minigame champion weight files.
_MINIGAME_DIMS: list[ObsDim] = _PLAYER_BASE_DIMS + _SELECTED_DIMS + _SCREEN_SUMMARY_DIMS + _MINIMAP_BEACON_DIMS

#: 13-dim preset for PySC2 minigames.
SC2_MINIGAME_OBS_SPEC: ObsSpec = ObsSpec(_MINIGAME_DIMS, _BEHAVIOURS)

# Ladder preset — minigame baseline plus economy / minimap / score / HP
# summaries and top-K enemy counts.
_LADDER_DIMS: list[ObsDim] = (
    _MINIGAME_DIMS
    + _PLAYER_EXTRA_DIMS
    + _MINIMAP_SUMMARY_DIMS
    + _SCORE_DIMS
    + _SCREEN_HP_DIMS
    + _TOPK_ENEMY_COUNTS_DIMS
    + _ALERTS_DIMS
)

#: ~46-dim preset for 1v1 ladder play.
SC2_LADDER_OBS_SPEC: ObsSpec = ObsSpec(_LADDER_DIMS, _BEHAVIOURS)

# Rich preset — full superset for research / CNN policies.
_RICH_DIMS: list[ObsDim] = (
    _LADDER_DIMS
    + _PER_UNIT_TYPE_DIMS
    + _QUADRANT_DIMS
    + _TOPK_ENEMY_FEATURES_DIMS
    + _AVAILABLE_ACTIONS_DIMS
    + _LAST_ACTION_DIMS
    + _ENEMY_UNIT_TYPE_DIMS
    + _SHIELD_ENERGY_DIMS
    + _CREEP_DIMS
    + _ECONOMY_PIPELINE_DIMS
    + _SELECTED_EXTRA_DIMS
    + _SCREEN_VISIBILITY_DIMS
    + _SCREEN_ANTIAIR_DIMS
    + _WEAPON_COOLDOWN_DIMS
)

#: ~323-dim research preset.
SC2_RICH_OBS_SPEC: ObsSpec = ObsSpec(_RICH_DIMS, _BEHAVIOURS)

# Move-and-attack preset.  Only the availability bits of the ``minigame_move``
# action subset are kept; ``available_fn_0`` (no_op) is always 1 and so also
# serves as the constant input the linear policies otherwise lack.
_MOVE_ATTACK_DIMS: list[ObsDim] = (
    _OWN_SLOT_DIMS
    + _TARGET_SLOT_DIMS
    + _pick(_SELECTED_DIMS, "selected_count")
    + _WEAPON_COOLDOWN_DIMS
    + _SCREEN_VISIBILITY_DIMS
    + _pick(_AVAILABLE_ACTIONS_DIMS, *(f"available_fn_{i}" for i in FN_SUBSET_PRESETS["minigame_move"]))
    + _MINIMAP_BEACON_DIMS
)

#: 74-dim opt-in preset for the move-and-attack minigames.
SC2_MOVE_ATTACK_OBS_SPEC: ObsSpec = ObsSpec(_MOVE_ATTACK_DIMS, _BEHAVIOURS)

# The selected flags come after the move_attack inputs so that the first 74
# keep their positions.  They are a separate preset because adding inputs to
# move_attack would break weights already saved under it.
_OWN_SELECTED_DIMS: list[ObsDim] = [
    ObsDim(f"own_{i}_selected", 1.0, f"Own-unit slot {i}: share of its units that are selected")
    for i in range(N_OWN_SLOTS)
]

#: 84-dim opt-in preset for runs with the ``select_slot_*`` actions (issue #641).
SC2_MOVE_ATTACK_SPLIT_OBS_SPEC: ObsSpec = ObsSpec(_MOVE_ATTACK_DIMS + _OWN_SELECTED_DIMS, _BEHAVIOURS)

# For the move_target_* / attack_target_* actions (issue #649): the same names,
# but the target slots are ranked by distance to the selected units, and each
# own slot says whether its units already have an order.
_OWN_BUSY_DIMS: list[ObsDim] = [
    ObsDim(f"own_{i}_busy", 1.0, f"Own-unit slot {i}: share of its units that have an order")
    for i in range(N_OWN_SLOTS)
]
_SELECTION_TARGET_DIMS: dict[str, ObsDim] = {
    d.name: ObsDim(d.name, d.scale, d.description.replace("(0 = nearest)", "(0 = nearest to the selected units)"))
    for d in _TARGET_SLOT_DIMS
}

#: 94-dim opt-in preset for runs with the target orders (issue #649).
SC2_MOVE_ATTACK_TARGETS_OBS_SPEC: ObsSpec = ObsSpec(
    [_SELECTION_TARGET_DIMS.get(d.name, d) for d in _MOVE_ATTACK_DIMS] + _OWN_SELECTED_DIMS + _OWN_BUSY_DIMS,
    _BEHAVIOURS,
)

# For the spread_line action (issue #691).
_SPREAD_DIMS: list[ObsDim] = [
    ObsDim("spread_unplaced", 10.0, "Own units not yet sent to the spread line in this wave"),
    ObsDim("spread_available", 1.0, "1 while spread_line is placing, waiting or reselecting"),
]

#: 96-dim opt-in preset for runs with ``spread_line`` (issue #691).
SC2_MOVE_ATTACK_SPREAD_OBS_SPEC: ObsSpec = ObsSpec(SC2_MOVE_ATTACK_TARGETS_OBS_SPEC.dims + _SPREAD_DIMS, _BEHAVIOURS)


# For per-unit control (issue #766): one unit's own view.  Unlike the presets
# above, the observation is a matrix with one such row per own unit (see
# games.sc2.per_unit).  Distances are in game units.
_UNIT_VIEW: list[tuple[str, float, str]] = [
    ("present", 1.0, "1 for a row holding a unit (the constant input), 0 for padding"),
    ("hp", 45.0, "Health of the unit"),
    ("weapon_ready", 1.0, "1 while the weapon is off cooldown"),
    ("baneling_present", 1.0, "1 while any baneling is visible"),
    ("baneling_dist", 10.0, "Distance to the nearest baneling (20 when none)"),
    ("baneling_dx", 10.0, "x of the nearest baneling, relative to the unit"),
    ("baneling_dy", 10.0, "y of the nearest baneling, relative to the unit (screen axis: down is positive)"),
    ("banelings_in_blast", 4.0, "Banelings within a baneling's blast radius"),
    ("banelings_in_range", 4.0, "Banelings within attack range"),
    ("baneling_on_me", 1.0, "1 when a close baneling has this unit as its nearest"),
    ("baneling_near", 1.0, "1 when a baneling is close"),
    ("zergling_present", 1.0, "1 while any other enemy is visible"),
    ("zergling_dist", 10.0, "Distance to the nearest other enemy (20 when none)"),
    ("zergling_dx", 10.0, "x of the nearest other enemy, relative to the unit"),
    ("zergling_dy", 10.0, "y of the nearest other enemy, relative to the unit"),
    ("zerglings_in_blast", 4.0, "Other enemies within a baneling's blast radius"),
    ("zerglings_in_range", 4.0, "Other enemies within attack range"),
    ("ally_present", 1.0, "1 when there is another own unit"),
    ("ally_dist", 10.0, "Distance to the nearest own unit (20 when alone)"),
    ("allies_in_blast", 4.0, "Own units within a baneling's blast radius"),
    ("threatened_crowded", 1.0, "1 when a baneling is close and another own unit is within its blast radius"),
]

#: 21-dim view of one own unit, for ``obs_spec_preset: per_unit`` (issue #766).
SC2_PER_UNIT_OBS_SPEC: ObsSpec = ObsSpec(
    [ObsDim(f"unit_{n}", scale, text) for n, scale, text in _UNIT_VIEW],
    _BEHAVIOURS,
)


# ---------------------------------------------------------------------------
# Derived constants — mirror the style used by games.tmnf / games.torcs.
# ---------------------------------------------------------------------------

#: Default spec — minigames are the MVP.
SC2_OBS_SPEC: ObsSpec = SC2_MINIGAME_OBS_SPEC

BASE_OBS_DIM: int = SC2_OBS_SPEC.dim
OBS_NAMES: list[str] = SC2_OBS_SPEC.names
OBS_SCALES: np.ndarray = SC2_OBS_SPEC.scales
OBS_SPEC: list[ObsDim] = list(SC2_OBS_SPEC.dims)

LADDER_OBS_DIM: int = SC2_LADDER_OBS_SPEC.dim
LADDER_OBS_NAMES: list[str] = SC2_LADDER_OBS_SPEC.names

RICH_OBS_DIM: int = SC2_RICH_OBS_SPEC.dim
RICH_OBS_NAMES: list[str] = SC2_RICH_OBS_SPEC.names


#: The 7 standard PySC2 minigame map names.
MINIGAME_NAMES: tuple[str, ...] = (
    "MoveToBeacon",
    "CollectMineralShards",
    "FindAndDefeatZerglings",
    "DefeatRoaches",
    "DefeatZerglingsAndBanelings",
    "CollectMineralsAndGas",
    "BuildMarines",
)


_PRESETS: dict[str, ObsSpec] = {
    "minigame": SC2_MINIGAME_OBS_SPEC,
    "ladder": SC2_LADDER_OBS_SPEC,
    "rich": SC2_RICH_OBS_SPEC,
    "move_attack": SC2_MOVE_ATTACK_OBS_SPEC,
    "move_attack_split": SC2_MOVE_ATTACK_SPLIT_OBS_SPEC,
    "move_attack_targets": SC2_MOVE_ATTACK_TARGETS_OBS_SPEC,
    "move_attack_spread": SC2_MOVE_ATTACK_SPREAD_OBS_SPEC,
    "per_unit": SC2_PER_UNIT_OBS_SPEC,
}


def get_spec(map_name: str, preset: str | None = None) -> ObsSpec:
    """Return the appropriate ObsSpec for *map_name* / *preset*.

    Parameters
    ----------
    map_name :
        PySC2 map name.  When *preset* is omitted the default mapping is:
        minigame names → ``minigame``; anything else → ``ladder``.
    preset :
        Optional explicit preset key (``"minigame"`` / ``"ladder"`` / ``"rich"`` / ``"move_attack"`` /
        ``"move_attack_split"`` / ``"move_attack_targets"`` / ``"move_attack_spread"`` / ``"per_unit"``).  When set, overrides the map-name default.  Lets users opt into the
        ``rich`` superset without renaming their map.

    Raises
    ------
    ValueError
        If *preset* is not one of the registered keys.
    """
    if preset is not None:
        if preset not in _PRESETS:
            raise ValueError(f"Unknown obs_spec_preset {preset!r}.  Valid keys: {sorted(_PRESETS.keys())}")
        return _PRESETS[preset]
    if map_name in MINIGAME_NAMES:
        return SC2_MINIGAME_OBS_SPEC
    return SC2_LADDER_OBS_SPEC
