"""Own-unit slots and nearest targets for the ``move_attack`` obs preset (issue #637).

Own units on screen fill :data:`N_OWN_SLOTS` slots.  Up to that many units,
each slot is one unit at its exact position; above it, the units are merged by
closeness into that many clusters and each slot is a cluster centroid.  A slot
keeps its unit (or cluster) from step to step: see :class:`UnitSlots`.

PySC2 does not fill in unit tags for ``feature_units``, so slots are matched by
position only.

Positions are mapped to ``[-1, 1]`` with 0 at the screen centre, on the same
axis as the action head's ``x`` / ``y``: action = (feature + 1) / 2.
"""

from __future__ import annotations

from typing import Any

import numpy as np

N_OWN_SLOTS = 10
N_TARGETS = 5

#: Per-slot feature suffixes, in observation order.
OWN_FIELDS = ("count", "x", "y", "hp")
TARGET_FIELDS = ("present", "x", "y", "hp", "baneling")

# pysc2.lib.features.FeatureUnit columns.
_UNIT_TYPE, _ALLIANCE, _HEALTH_RATIO, _X, _Y = 0, 1, 7, 12, 13
# pysc2.lib.features.PlayerRelative values.
_SELF, _NEUTRAL, _ENEMY = 1, 3, 4


def cluster_units(units: np.ndarray, k: int = N_OWN_SLOTS) -> np.ndarray:
    """Group ``(n, 3)`` rows of ``[x, y, hp]`` into at most *k* groups.

    Returns ``(min(n, k), 4)`` rows of ``[x, y, count, mean_hp]``.  Above *k*
    units the two closest group centroids are merged until *k* are left
    (agglomerative, centroid linkage).  The result does not depend on the
    order of the input rows.
    """
    units = np.asarray(units, dtype=np.float64).reshape(-1, 3)
    units = units[np.lexsort((units[:, 2], units[:, 1], units[:, 0]))]
    n = len(units)
    pos = units[:, :2].copy()
    count = np.ones(n)
    hp_sum = units[:, 2].copy()
    alive = np.ones(n, dtype=bool)
    if n > k:
        diff = pos[:, None, :] - pos[None, :, :]
        dist = (diff**2).sum(axis=2)
        np.fill_diagonal(dist, np.inf)
        for _ in range(n - k):
            # dist is symmetric, so the first minimum has i < j.
            i, j = divmod(int(np.argmin(dist)), n)
            pos[i] = (pos[i] * count[i] + pos[j] * count[j]) / (count[i] + count[j])
            count[i] += count[j]
            hp_sum[i] += hp_sum[j]
            alive[j] = False
            row = ((pos - pos[i]) ** 2).sum(axis=1)
            row[~alive] = np.inf
            row[i] = np.inf
            dist[i, :] = dist[:, i] = row
            dist[j, :] = dist[:, j] = np.inf
    return np.column_stack([pos[alive], count[alive], hp_sum[alive] / count[alive]])


class UnitSlots:
    """Keeps each own-unit group in the same slot from one step to the next.

    Groups are matched to the previous step's slot positions, closest pair
    first.  A group with no match (first step, new unit) takes the lowest free
    slot, in left-to-right then top-to-bottom order.  The only state is one
    position per slot, so memory is fixed.  Call :meth:`reset` between episodes.
    """

    def __init__(self) -> None:
        self._previous: list[tuple[float, float] | None] = [None] * N_OWN_SLOTS

    def reset(self) -> None:
        self._previous = [None] * N_OWN_SLOTS

    def assign(self, groups: np.ndarray) -> list[np.ndarray | None]:
        """Place ``[x, y, count, hp]`` rows (at most one per slot) into slots."""
        groups = groups[np.lexsort((groups[:, 1], groups[:, 0]))]
        pairs = sorted(
            (float(np.hypot(g[0] - prev[0], g[1] - prev[1])), slot, idx)
            for slot, prev in enumerate(self._previous)
            if prev is not None
            for idx, g in enumerate(groups)
        )
        out: list[np.ndarray | None] = [None] * N_OWN_SLOTS
        placed: set[int] = set()
        for _, slot, idx in pairs:
            if out[slot] is None and idx not in placed:
                out[slot] = groups[idx]
                placed.add(idx)
        free = (slot for slot in range(N_OWN_SLOTS) if out[slot] is None)
        for idx, group in enumerate(groups):
            if idx not in placed:
                out[next(free)] = group
        self._previous = [None if g is None else (float(g[0]), float(g[1])) for g in out]
        return out


def _nearest_targets(targets: np.ndarray, own_xy: np.ndarray, centre: float) -> np.ndarray:
    """Return the :data:`N_TARGETS` rows of *targets* closest to any own unit.

    With no own unit on screen, distance is measured from the screen centre.
    """
    xy = targets[:, [_X, _Y]].astype(np.float64)
    ref = own_xy if len(own_xy) else np.array([[centre, centre]])
    dist = ((xy[:, None, :] - ref[None, :, :]) ** 2).sum(axis=2).min(axis=1)
    order = np.lexsort((xy[:, 0], xy[:, 1], dist))
    return targets[order[:N_TARGETS]]


def unit_slot_features(
    feat_units: np.ndarray | None,
    slots: UnitSlots,
    *,
    screen_size: int,
    unit_type_lookup: dict[int, str] | None,
    neutral_targets: bool,
) -> dict[str, float]:
    """Build the ``own_*`` and ``target_*`` observation features.

    *feat_units* is PySC2's ``feature_units``.  Targets are enemy units, plus
    neutral ones when *neutral_targets* is set (beacon and shard minigames).
    Absent slots and targets are all zeros.
    """
    out = {f"own_{i}_{f}": 0.0 for i in range(N_OWN_SLOTS) for f in OWN_FIELDS}
    out.update({f"target_{i}_{f}": 0.0 for i in range(N_TARGETS) for f in TARGET_FIELDS})
    units: Any = None if feat_units is None else np.asarray(feat_units)
    if units is None or units.ndim != 2 or units.shape[0] == 0 or units.shape[1] <= _Y:
        slots.reset()
        return out

    span = float(screen_size - 1)

    def axis(value: float) -> float:
        return 2.0 * float(np.clip(value, 0.0, span)) / span - 1.0

    own = units[units[:, _ALLIANCE] == _SELF]
    own_rows = np.column_stack([own[:, _X], own[:, _Y], own[:, _HEALTH_RATIO] / 255.0])
    for i, group in enumerate(slots.assign(cluster_units(own_rows))):
        if group is None:
            continue
        x, y, count, hp = group
        out[f"own_{i}_count"] = float(count)
        out[f"own_{i}_x"] = axis(x)
        out[f"own_{i}_y"] = axis(y)
        out[f"own_{i}_hp"] = float(hp)

    wanted = units[:, _ALLIANCE] == _ENEMY
    if neutral_targets:
        wanted |= units[:, _ALLIANCE] == _NEUTRAL
    lookup = unit_type_lookup or {}
    for i, row in enumerate(_nearest_targets(units[wanted], own_rows[:, :2], span / 2.0)):
        out[f"target_{i}_present"] = 1.0
        out[f"target_{i}_x"] = axis(row[_X])
        out[f"target_{i}_y"] = axis(row[_Y])
        out[f"target_{i}_hp"] = float(row[_HEALTH_RATIO]) / 255.0
        out[f"target_{i}_baneling"] = float(lookup.get(int(row[_UNIT_TYPE])) == "Baneling")
    return out
