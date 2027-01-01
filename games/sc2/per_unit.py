"""Per-unit control: one small policy shared by every own unit (issue #766).

The ``per_unit`` observation preset is a matrix with one row per own unit (that
unit's own view, columns described by ``SC2_PER_UNIT_OBS_SPEC``), and the
action is a ``(rows, 1)`` array of order ids, one per unit.  The client turns
the orders into PySC2 raw unit commands, all in one game step.

Rows are the own units in tag order, padded with zeros to :data:`MAX_UNITS`.

Built for DefeatZerglingsAndBanelings: enemies of type Baneling are one class,
every other enemy is the "zergling" class, and the radii below are a marine's
and a baneling's.  On another map the orders still work, but the radii do not
describe its units.

Distances are in game units.  Nothing here grows with the length of a run: the
only state is the last step's :class:`Frame`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import yaml

from framework.fsio import atomic_path
from framework.obs_spec import ObsSpec
from games.sc2.obs_spec import SC2_PER_UNIT_OBS_SPEC

#: Rows of the observation.  Units beyond this many get no order.
MAX_UNITS = 32

#: Order ids, in action-value order.  ``none`` sends the unit nothing.
ORDERS: tuple[str, ...] = (
    "none",
    "attack_nearest",
    "attack_baneling",
    "attack_zergling",
    "attack_focus",
    "retreat_baneling",
    "spread",
    "hold",
)
#: Orders the policy scores, in weight-row order (everything but ``none``).
POLICY_ORDERS: tuple[str, ...] = ORDERS[1:]

#: Ids and names of the orders in the episode's action counts, kept apart from
#: the function ids that analytics otherwise labels.
COUNT_NAMES: dict[int, str] = {1000 + i: name for i, name in enumerate(ORDERS)}
COUNT_IDS: dict[str, int] = {name: i for i, name in COUNT_NAMES.items()}

#: Observation preset and maps these apply to.
PRESET = "per_unit"
MAPS: frozenset[str] = frozenset({"DefeatZerglingsAndBanelings", "DefeatRoaches", "FindAndDefeatZerglings"})

#: PySC2 ``raw_resolution``: raw positions are integers on a grid this wide.
RAW_RESOLUTION = 512

# Game units.
ATTACK_RANGE = 5.75  # marine range 5 plus both radii
BLAST_RADIUS = 2.6  # baneling splash 2.2 plus a marine's radius
THREAT_RADIUS = 5.0  # a baneling this close is about to arrive
MOVE_DISTANCE = 3.0  # how far a retreat or spread order points
DISTANCE_CAP = 20.0  # reported when there is no such unit

# pysc2.lib.features.FeatureUnit columns.
_UNIT_TYPE, _ALLIANCE, _HEALTH, _X, _Y, _WEAPON_COOLDOWN, _TAG = 0, 1, 2, 12, 13, 25, 29
_SELF, _ENEMY = 1, 4
_BANELING_TYPE = 9

_COL = {name: i for i, name in enumerate(SC2_PER_UNIT_OBS_SPEC.names)}
#: Order name -> the observation columns of which one must be non-zero for it to be allowed.
_REQUIRES: dict[str, tuple[str, ...]] = {
    "attack_nearest": ("unit_baneling_present", "unit_zergling_present"),
    "attack_focus": ("unit_baneling_present", "unit_zergling_present"),
    "attack_baneling": ("unit_baneling_present",),
    "attack_zergling": ("unit_zergling_present",),
    "retreat_baneling": ("unit_baneling_present",),
    "spread": ("unit_ally_present",),
}


@dataclass(frozen=True)
class Frame:
    """The units of one game step, positions in game units.  Rows of *own_xy* match the observation rows."""

    own_tags: np.ndarray
    own_xy: np.ndarray
    enemy_tags: np.ndarray
    enemy_xy: np.ndarray
    enemy_hp: np.ndarray
    enemy_baneling: np.ndarray
    #: ``(x_min, y_min, x_max, y_max)`` a move order is clamped to.
    bounds: tuple[float, float, float, float]


def observe(raw_units: Any, px_per_unit: float, bounds: tuple[float, float, float, float]) -> tuple[np.ndarray, Frame]:
    """Return ``((MAX_UNITS, dim) observation, frame)`` for PySC2's ``raw_units``.

    *px_per_unit* converts raw positions to game units.
    """
    obs = np.zeros((MAX_UNITS, SC2_PER_UNIT_OBS_SPEC.dim), dtype=np.float32)
    units = None if raw_units is None else np.asarray(raw_units, dtype=np.int64)
    if units is None or units.ndim != 2 or len(units) == 0:
        units = np.zeros((0, _TAG + 1), dtype=np.int64)
    units = units[np.argsort(units[:, _TAG], kind="stable")]
    own = units[units[:, _ALLIANCE] == _SELF][:MAX_UNITS]
    enemy = units[units[:, _ALLIANCE] == _ENEMY]
    frame = Frame(
        own_tags=own[:, _TAG].copy(),
        own_xy=own[:, [_X, _Y]] / px_per_unit,
        enemy_tags=enemy[:, _TAG].copy(),
        enemy_xy=enemy[:, [_X, _Y]] / px_per_unit,
        enemy_hp=enemy[:, _HEALTH].astype(np.float64),
        enemy_baneling=enemy[:, _UNIT_TYPE] == _BANELING_TYPE,
        bounds=bounds,
    )
    n = len(own)
    if not n:
        return obs, frame

    def column(name: str, values: Any) -> None:
        obs[:n, _COL[name]] = values

    column("unit_present", 1.0)
    column("unit_hp", own[:, _HEALTH])
    column("unit_weapon_ready", own[:, _WEAPON_COOLDOWN] == 0)

    ally_dist = np.linalg.norm(frame.own_xy[:, None, :] - frame.own_xy[None, :, :], axis=2)
    np.fill_diagonal(ally_dist, np.inf)
    allies_in_blast = (ally_dist <= BLAST_RADIUS).sum(axis=1)
    column("unit_ally_present", n > 1)
    column("unit_ally_dist", np.minimum(ally_dist.min(axis=1), DISTANCE_CAP))
    column("unit_allies_in_blast", allies_in_blast)

    for prefix, plural, mask in (
        ("baneling", "banelings", frame.enemy_baneling),
        ("zergling", "zerglings", ~frame.enemy_baneling),
    ):
        xy = frame.enemy_xy[mask]
        column(f"unit_{prefix}_dist", DISTANCE_CAP)
        if not len(xy):
            continue
        delta = xy[None, :, :] - frame.own_xy[:, None, :]
        dist = np.linalg.norm(delta, axis=2)
        nearest = delta[np.arange(n), dist.argmin(axis=1)]
        column(f"unit_{prefix}_present", 1.0)
        column(f"unit_{prefix}_dist", np.minimum(dist.min(axis=1), DISTANCE_CAP))
        column(f"unit_{prefix}_dx", np.clip(nearest[:, 0], -DISTANCE_CAP, DISTANCE_CAP))
        column(f"unit_{prefix}_dy", np.clip(nearest[:, 1], -DISTANCE_CAP, DISTANCE_CAP))
        column(f"unit_{plural}_in_blast", (dist <= BLAST_RADIUS).sum(axis=1))
        column(f"unit_{plural}_in_range", (dist <= ATTACK_RANGE).sum(axis=1))
        if prefix == "baneling":
            # A baneling goes for the unit nearest to it.
            on_me = np.zeros(n, dtype=bool)
            on_me[dist.argmin(axis=0)[dist.min(axis=0) <= THREAT_RADIUS]] = True
            near = dist.min(axis=1) <= THREAT_RADIUS
            column("unit_baneling_on_me", on_me)
            column("unit_baneling_near", near)
            column("unit_threatened_crowded", near & (allies_in_blast > 0))
    return obs, frame


def _clamp(point: np.ndarray, bounds: tuple[float, float, float, float]) -> np.ndarray:
    return np.clip(point, bounds[:2], bounds[2:])


def _away(position: np.ndarray, push: np.ndarray, bounds: tuple[float, float, float, float]) -> np.ndarray:
    """The point :data:`MOVE_DISTANCE` from *position* along *push*; sideways when a wall is in the way."""
    norm = float(np.linalg.norm(push))
    direction = push / norm if norm > 1e-9 else np.array([0.0, 1.0])
    centre = (np.array(bounds[:2]) + np.array(bounds[2:])) / 2.0
    side = np.array([-direction[1], direction[0]])
    if side @ (centre - position) < 0:
        side = -side
    point = _clamp(position + MOVE_DISTANCE * direction, bounds)
    if np.linalg.norm(point - position) < MOVE_DISTANCE / 2.0:
        point = _clamp(position + MOVE_DISTANCE * side, bounds)
    return point


def resolve_order(frame: Frame, row: int, order: str) -> tuple[str, Any] | None:
    """What unit *row* should be told for *order*.

    Returns ``("attack", enemy_tag)``, ``("move", (x, y))``, ``("hold", None)``,
    or None when the order has nothing to act on.
    """
    if order == "none" or row >= len(frame.own_tags):
        return None
    if order == "hold":
        return "hold", None
    position = frame.own_xy[row]
    if order == "spread":
        others = np.delete(frame.own_xy, row, axis=0)
        if not len(others):
            return None
        delta = position - others
        dist = np.linalg.norm(delta, axis=1)
        close = dist <= BLAST_RADIUS
        if not close.any():
            close = dist == dist.min()
        unit = delta[close] / np.maximum(dist[close], 1e-9)[:, None]
        # Units on the same spot split by row number.
        unit[dist[close] < 1e-9] = (np.cos(row * 2.4), np.sin(row * 2.4))
        weight = np.maximum(BLAST_RADIUS - dist[close], 0.1)
        x, y = _away(position, (unit * weight[:, None]).sum(axis=0), frame.bounds)
        return "move", (float(x), float(y))

    if not len(frame.enemy_tags):
        return None
    dist = np.linalg.norm(frame.enemy_xy - position, axis=1)
    if order in ("attack_baneling", "retreat_baneling"):
        wanted = frame.enemy_baneling
    elif order == "attack_zergling":
        wanted = ~frame.enemy_baneling
    else:
        wanted = np.ones(len(dist), dtype=bool)
    if not wanted.any():
        return None
    index = np.flatnonzero(wanted)
    nearest = index[np.argmin(dist[index])]
    if order == "retreat_baneling":
        x, y = _away(position, position - frame.enemy_xy[nearest], frame.bounds)
        return "move", (float(x), float(y))
    if order == "attack_focus":
        in_range = index[dist[index] <= ATTACK_RANGE]
        if len(in_range):
            # Every unit ranks the same way, so they concentrate: lowest health,
            # banelings first, then the closest to the army as a whole.
            centroid = frame.own_xy.mean(axis=0)
            to_army = np.linalg.norm(frame.enemy_xy[in_range] - centroid, axis=1)
            nearest = in_range[np.lexsort((to_army, ~frame.enemy_baneling[in_range], frame.enemy_hp[in_range]))[0]]
    return "attack", int(frame.enemy_tags[nearest])


# ---------------------------------------------------------------------------
# Hand-written references
# ---------------------------------------------------------------------------


def _reference(rows: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """Order name -> observation column -> weight; ``unit_present`` is the bias."""
    return {order: {f"unit_{k}": v for k, v in row.items()} for order, row in rows.items()}


def _hand_written(**rows: dict[str, float]) -> dict[str, dict[str, float]]:
    """A reference from the rows that should win at times; every other order scores -1.

    The margins are 1 to 3 on purpose, so that a search with a step size of 0.3
    can reach the unused orders.
    """
    return _reference({order: rows.get(order, {"present": -1.0}) for order in POLICY_ORDERS})


#: Fixed weight vectors usable as ``policy_params.initial_weights``.  Measured
#: scores are in games/sc2/README.md.
REFERENCES: dict[str, dict[str, dict[str, float]]] = {
    # Everyone shoots the nearest enemy.
    "nearest": _hand_written(attack_nearest={"present": 1.0}),
    # Everyone shoots the same, weakest, enemy in range.
    "focus": _hand_written(attack_focus={"present": 1.0}),
    # Step apart while another unit is within a blast radius, else focus fire.
    "spread_focus": _hand_written(attack_focus={"present": 1.0}, spread={"present": -1.0, "allies_in_blast": 12.0}),
    # The same, but with a baneling close only a unit with two or more such
    # neighbours steps away.
    "spread_focus_calm": _hand_written(
        attack_focus={"present": 1.0},
        spread={"present": -1.0, "allies_in_blast": 12.0, "baneling_near": -3.0},
    ),
}


def reference_weights(value: Any, obs_spec: ObsSpec = SC2_PER_UNIT_OBS_SPEC) -> np.ndarray:
    """The ``(len(POLICY_ORDERS), dim)`` matrix of a reference name or an order-to-weights mapping."""
    if isinstance(value, str):
        if value not in REFERENCES:
            raise ValueError(f"initial_weights {value!r} is not one of {sorted(REFERENCES)}.")
        value = REFERENCES[value]
    if not isinstance(value, dict):
        raise ValueError(f"initial_weights must be a reference name or a mapping, got {value!r}.")
    weights = np.zeros((len(POLICY_ORDERS), obs_spec.dim), dtype=np.float32)
    for order, row in value.items():
        if order not in POLICY_ORDERS or not isinstance(row, dict):
            raise ValueError(f"initial_weights: {order!r} is not an order with a weight mapping.")
        for name, weight in row.items():
            if name not in obs_spec.names:
                raise ValueError(f"initial_weights[{order!r}]: unknown observation {name!r}.")
            weights[POLICY_ORDERS.index(order), obs_spec.names.index(name)] = float(weight)
    return weights


# ---------------------------------------------------------------------------
# The shared policy
# ---------------------------------------------------------------------------


def is_per_unit_spec(obs_spec: ObsSpec) -> bool:
    return "unit_present" in obs_spec.names


class SC2PerUnitPolicy:
    """One linear scorer over a unit's own view, applied to every unit; argmax picks its order.

    ``len(POLICY_ORDERS) * obs_spec.dim`` weights, whatever the army size.  An
    order with nothing to act on is not considered, and a row without a unit
    gets ``none``.
    """

    def __init__(self, obs_spec: ObsSpec = SC2_PER_UNIT_OBS_SPEC, weights: np.ndarray | None = None) -> None:
        if not is_per_unit_spec(obs_spec):
            raise ValueError(f"SC2PerUnitPolicy needs obs_spec_preset: {PRESET}.")
        self._obs_spec = obs_spec
        shape = (len(POLICY_ORDERS), obs_spec.dim)
        if weights is None:
            weights = np.random.default_rng().standard_normal(shape)
        if weights.shape != shape:
            raise ValueError(f"weights shape {weights.shape} does not match {shape}.")
        self._weights = weights.astype(np.float32)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        """Order ids: ``[order]`` for one row, ``(rows, 1)`` for the whole matrix."""
        rows = np.atleast_2d(obs)
        scores = (rows / self._obs_spec.scales) @ self._weights.T
        for order, columns in _REQUIRES.items():
            absent = ~(rows[:, [_COL[c] for c in columns]] != 0).any(axis=1)
            scores[absent, POLICY_ORDERS.index(order)] = -np.inf
        orders = scores.argmax(axis=1) + 1
        orders[rows[:, _COL["unit_present"]] == 0] = 0
        out = orders.astype(np.float32)[:, None]
        return out if np.ndim(obs) == 2 else out[0]

    def _act(self, obs: np.ndarray, race_fn_ids: Any = None, available: Any = None) -> np.ndarray:
        """Same call as ``SC2MultiHeadLinearPolicy._act``; the function masks do not apply."""
        return self(obs)

    # -- serialisation -----------------------------------------------------

    def to_cfg(self) -> dict:
        cfg: dict = {"per_unit_orders": list(POLICY_ORDERS)}
        for i, order in enumerate(POLICY_ORDERS):
            cfg[f"order_{order}_weights"] = {n: float(self._weights[i, j]) for j, n in enumerate(self._obs_spec.names)}
        return cfg

    def save(self, path: str) -> None:
        with atomic_path(path) as tmp, open(tmp, "w") as f:
            yaml.dump(self.to_cfg(), f, default_flow_style=False, sort_keys=False)

    @classmethod
    def from_cfg(cls, cfg: dict, obs_spec: ObsSpec = SC2_PER_UNIT_OBS_SPEC) -> SC2PerUnitPolicy:
        """Rebuild from :meth:`to_cfg`.  Missing features are 0; an unknown order raises."""
        saved = {k[6:-8] for k in cfg if k.startswith("order_") and k.endswith("_weights")}
        if not saved:
            raise ValueError("not a per-unit weights file (no order_*_weights rows).")
        if saved - set(POLICY_ORDERS):
            raise ValueError(f"saved weights have unknown orders {sorted(saved - set(POLICY_ORDERS))}.")
        weights = np.zeros((len(POLICY_ORDERS), obs_spec.dim), dtype=np.float32)
        for i, order in enumerate(POLICY_ORDERS):
            row = cfg.get(f"order_{order}_weights", {})
            for j, name in enumerate(obs_spec.names):
                weights[i, j] = float(row.get(name, 0.0))
        return cls(obs_spec, weights)

    @classmethod
    def load(cls, path: str, obs_spec: ObsSpec = SC2_PER_UNIT_OBS_SPEC) -> SC2PerUnitPolicy:
        with open(path) as f:
            cfg = yaml.safe_load(f) or {}
        try:
            return cls.from_cfg(cfg, obs_spec)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc

    # -- flat weights and mutation ----------------------------------------

    def to_flat(self) -> np.ndarray:
        return self._weights.ravel().copy()

    def with_flat(self, flat: np.ndarray) -> SC2PerUnitPolicy:
        return SC2PerUnitPolicy(self._obs_spec, np.asarray(flat, dtype=np.float32).reshape(self._weights.shape))

    def mutated(self, scale: float = 0.1, share: float = 1.0) -> SC2PerUnitPolicy:
        rng = np.random.default_rng()
        flat = self.to_flat()
        noise = rng.normal(0.0, scale, len(flat)).astype(np.float32)
        if share < 1.0:
            noise[rng.random(len(flat)) >= share] = 0.0
        return self.with_flat(flat + noise)

    # -- BasePolicy shims ---------------------------------------------------

    def on_episode_start(self, **kwargs: Any) -> None:
        pass

    def update(self, *args: Any, **kwargs: Any) -> None:
        pass
