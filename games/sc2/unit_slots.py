"""Own-unit slots and nearest targets for the ``move_attack`` obs preset (issue #637).

Own units on screen fill :data:`N_OWN_SLOTS` slots.  Up to that many units,
each slot is one unit at its exact position; above it, the units are merged by
closeness into that many clusters and each slot is a cluster centroid.  A slot
keeps its unit (or cluster) from step to step: see :class:`UnitSlots`.

PySC2 writes ``tag = 0`` in ``feature_units``; the real tags are in
``raw_units``, which is requested for this preset only (see :func:`unit_tags`).
Without it, slots are matched by position, which mixes units up when a tight
group moves.

Positions are mapped to ``[-1, 1]`` with 0 at the screen centre, on the same
axis as the action head's ``x`` / ``y``: action = (feature + 1) / 2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from games.sc2.spread import SpreadLine

N_OWN_SLOTS = 10
N_TARGETS = 5

#: Per-slot feature suffixes, in observation order.
OWN_FIELDS = ("count", "x", "y", "hp")
TARGET_FIELDS = ("present", "x", "y", "hp", "baneling")

# pysc2.lib.features.FeatureUnit columns.
_UNIT_TYPE, _ALLIANCE, _HEALTH_RATIO, _X, _Y = 0, 1, 7, 12, 13
_IS_SELECTED, _ORDER_LENGTH, _TAG, _IS_ON_SCREEN = 17, 26, 29, 35
# pysc2.lib.features.PlayerRelative values.
_SELF, _NEUTRAL, _ENEMY = 1, 3, 4


def unit_tags(feat_units: np.ndarray, raw_units: np.ndarray | None) -> np.ndarray:
    """Return the tag of each ``feature_units`` row, 0 where it is unknown.

    PySC2 builds both lists from the same units in the same order, so the
    on-screen rows of ``raw_units`` line up with ``feature_units``.  Cargo rows
    that PySC2 may append to ``feature_units`` get no tag.  If the lists do not
    line up, every tag is 0.
    """
    tags = np.zeros(len(feat_units), dtype=np.int64)
    raw = None if raw_units is None else np.asarray(raw_units)
    if raw is None or raw.ndim != 2 or raw.shape[1] <= _IS_ON_SCREEN:
        return tags
    raw = raw[raw[:, _IS_ON_SCREEN] == 1]
    n = len(raw)
    same = [_UNIT_TYPE, _ALLIANCE, _HEALTH_RATIO]
    if n <= len(tags) and np.array_equal(raw[:, same], feat_units[:n, same]):
        tags[:n] = raw[:, _TAG]
    return tags


def cluster_units(
    units: np.ndarray, tags: np.ndarray | None = None, k: int = N_OWN_SLOTS
) -> tuple[np.ndarray, list[frozenset[int]]]:
    """Group ``(n, 3)`` rows of ``[x, y, hp]`` into at most *k* groups.

    Returns ``(min(n, k), 4)`` rows of ``[x, y, count, mean_hp]`` and the set of
    known (non-zero) member tags of each.  Above *k* units the two closest
    group centroids are merged until *k* are left (agglomerative, centroid
    linkage).  The result does not depend on the order of the input rows.
    """
    groups, members, _ = _group_units(units, tags, k)
    return groups, members


def _group_units(
    units: np.ndarray, tags: np.ndarray | None, k: int
) -> tuple[np.ndarray, list[frozenset[int]], list[list[int]]]:
    """:func:`cluster_units`, plus the input row numbers in each group."""
    units = np.asarray(units, dtype=np.float64).reshape(-1, 3)
    tags = np.zeros(len(units), dtype=np.int64) if tags is None else np.asarray(tags)
    order = np.lexsort((tags, units[:, 2], units[:, 1], units[:, 0]))
    units, tags = units[order], tags[order]
    n = len(units)
    pos = units[:, :2].copy()
    count = np.ones(n)
    hp_sum = units[:, 2].copy()
    members = [{int(t)} - {0} for t in tags]
    rows = [[int(i)] for i in order]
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
            members[i] |= members[j]
            rows[i] += rows[j]
            alive[j] = False
            row = ((pos - pos[i]) ** 2).sum(axis=1)
            row[~alive] = np.inf
            row[i] = np.inf
            dist[i, :] = dist[:, i] = row
            dist[j, :] = dist[:, j] = np.inf
    groups = np.column_stack([pos[alive], count[alive], hp_sum[alive] / count[alive]])
    return (
        groups,
        [frozenset(m) for m, keep in zip(members, alive) if keep],
        [r for r, keep in zip(rows, alive) if keep],
    )


@dataclass(frozen=True)
class _Slot:
    pos: tuple[float, float]
    tags: frozenset[int]
    #: The member the slot follows when its group splits (0 = none known).
    anchor: int


class UnitSlots:
    """Keeps each own-unit group in the same slot from one step to the next.

    A group takes the slot it shares the most member tags with; on a tie, the
    slot whose anchor unit it holds, then the closest.  Groups and slots left
    over (and every one when no tags are known) are matched by position,
    closest pair first.  A group still unmatched takes the lowest free slot, in
    left-to-right then top-to-bottom order.  The only state is one position, the
    current member tags and the member bounding box per slot, plus the screen
    positions of the at most :data:`N_TARGETS` observed targets, so memory is
    bounded by the units on screen.  Call :meth:`reset` between episodes.
    """

    def __init__(self) -> None:
        self._previous: list[_Slot | None] = [None] * N_OWN_SLOTS
        self._selections: list[tuple[int, tuple[float, float, float, float]] | None] = [None] * N_OWN_SLOTS
        #: Screen ``(x, y)`` of ``target_0..`` in the last observation.
        self.targets: list[tuple[float, float]] = []
        #: ``spread_line`` state of the same player; None unless the preset has it.
        self.spread: SpreadLine | None = None

    def reset(self) -> None:
        self._previous = [None] * N_OWN_SLOTS
        self._selections = [None] * N_OWN_SLOTS
        self.targets = []
        if self.spread is not None:
            self.spread.reset()

    def selection(self, slot: int) -> tuple[int, tuple[float, float, float, float]] | None:
        """``(unit count, (x_min, y_min, x_max, y_max))`` of *slot*, or None if empty.

        The box spans the screen positions of the slot's members at the last
        :meth:`assign`.  Only rows that carry a box (columns 4-7) have one.
        """
        return self._selections[slot]

    def assign(self, groups: np.ndarray, members: list[frozenset[int]] | None = None) -> list[np.ndarray | None]:
        """Place ``[x, y, count, hp]`` rows (at most one per slot) into slots.

        *members* holds the unit tags of each row of *groups*.  Columns 4-7, if
        present, are the group's bounding box, kept for :meth:`selection`.
        """
        members = [frozenset()] * len(groups) if members is None else members
        order = np.lexsort((groups[:, 1], groups[:, 0]))
        groups, members = groups[order], [members[i] for i in order]
        candidates = []
        for slot, prev in enumerate(self._previous):
            if prev is None:
                continue
            for idx, group in enumerate(groups):
                shared = len(prev.tags & members[idx])
                dist = float(np.hypot(group[0] - prev.pos[0], group[1] - prev.pos[1]))
                candidates.append((-shared, prev.anchor not in members[idx], dist, slot, idx))
        # Shared members first; what has none in common is ranked by distance alone.
        candidates.sort(key=lambda c: (c[0], c[1] if c[0] else False, c[2], c[3], c[4]))
        taken: dict[int, int] = {}
        placed: set[int] = set()
        for *_, slot, idx in candidates:
            if slot not in taken and idx not in placed:
                taken[slot] = idx
                placed.add(idx)
        free = (slot for slot in range(N_OWN_SLOTS) if slot not in taken)
        for idx in range(len(groups)):
            if idx not in placed:
                taken[next(free)] = idx
        out: list[np.ndarray | None] = [None] * N_OWN_SLOTS
        current: list[_Slot | None] = [None] * N_OWN_SLOTS
        for slot, idx in taken.items():
            group, tags = groups[idx], members[idx]
            out[slot] = group
            prev = self._previous[slot]
            anchor = prev.anchor if prev is not None and prev.anchor in tags else min(tags, default=0)
            current[slot] = _Slot((float(group[0]), float(group[1])), tags, anchor)
        self._previous = current
        self._selections = [
            None if g is None or len(g) < 8 else (int(g[2]), (float(g[4]), float(g[5]), float(g[6]), float(g[7])))
            for g in out
        ]
        return out


def _nearest_targets(targets: np.ndarray, own_xy: np.ndarray, centre: float) -> np.ndarray:
    """Return the :data:`N_TARGETS` rows of *targets* closest to any unit at *own_xy*.

    With *own_xy* empty, distance is measured from the screen centre.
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
    raw_units: np.ndarray | None = None,
    by_selection: bool = False,
) -> dict[str, float]:
    """Build the ``own_*`` and ``target_*`` observation features.

    *feat_units* is PySC2's ``feature_units``.  Targets are enemy units, plus
    neutral ones when *neutral_targets* is set (beacon and shard minigames).
    *raw_units* supplies the unit tags that keep the own-unit slots.
    ``own_{i}_selected`` is the share of the slot's units that are selected.
    Targets are ranked by distance to any own unit.  With *by_selection* they are
    ranked by distance to any selected own unit (to any own unit when none is
    selected), and ``own_{i}_busy``, the share of the slot's units that have an
    order, is added.  Target positions are kept in ``slots.targets``.
    Absent slots and targets are all zeros.  With ``slots.spread`` set, that
    state is updated and ``spread_unplaced`` / ``spread_available`` are added.
    """
    out = {f"own_{i}_{f}": 0.0 for i in range(N_OWN_SLOTS) for f in OWN_FIELDS}
    out.update({f"own_{i}_selected": 0.0 for i in range(N_OWN_SLOTS)})
    if by_selection:
        out.update({f"own_{i}_busy": 0.0 for i in range(N_OWN_SLOTS)})
    out.update({f"target_{i}_{f}": 0.0 for i in range(N_TARGETS) for f in TARGET_FIELDS})
    units: Any = None if feat_units is None else np.asarray(feat_units)
    if units is None or units.ndim != 2 or units.shape[0] == 0 or units.shape[1] <= _Y:
        slots.reset()
        return out

    span = float(screen_size - 1)

    def axis(value: float) -> float:
        return 2.0 * float(np.clip(value, 0.0, span)) / span - 1.0

    is_own = units[:, _ALLIANCE] == _SELF
    own = units[is_own]
    own_rows = np.column_stack([own[:, _X], own[:, _Y], own[:, _HEALTH_RATIO] / 255.0])
    tags = unit_tags(units, raw_units)
    if slots.spread is not None:
        slots.spread.observe(units, tags)
        out["spread_unplaced"] = float(slots.spread.unplaced)
        out["spread_available"] = float(slots.spread.available)
    selected = own[:, _IS_SELECTED] != 0
    busy = own[:, _ORDER_LENGTH] > 0 if own.shape[1] > _ORDER_LENGTH else np.zeros(len(own), dtype=bool)
    groups, members, rows = _group_units(own_rows, tags[is_own], N_OWN_SLOTS)
    extra = np.array(
        [[*own_rows[r, :2].min(axis=0), *own_rows[r, :2].max(axis=0), selected[r].mean(), busy[r].mean()] for r in rows]
    ).reshape(len(rows), 6)
    for i, group in enumerate(slots.assign(np.column_stack([groups, extra]), members)):
        if group is None:
            continue
        x, y, count, hp = group[:4]
        out[f"own_{i}_count"] = float(count)
        out[f"own_{i}_x"] = axis(x)
        out[f"own_{i}_y"] = axis(y)
        out[f"own_{i}_hp"] = float(hp)
        out[f"own_{i}_selected"] = float(group[8])
        if by_selection:
            out[f"own_{i}_busy"] = float(group[9])

    wanted = units[:, _ALLIANCE] == _ENEMY
    if neutral_targets:
        wanted |= units[:, _ALLIANCE] == _NEUTRAL
    lookup = unit_type_lookup or {}
    reference = own_rows[selected, :2] if by_selection and selected.any() else own_rows[:, :2]
    nearest = _nearest_targets(units[wanted], reference, span / 2.0)
    slots.targets = [(float(row[_X]), float(row[_Y])) for row in nearest]
    for i, row in enumerate(nearest):
        out[f"target_{i}_present"] = 1.0
        out[f"target_{i}_x"] = axis(row[_X])
        out[f"target_{i}_y"] = axis(row[_Y])
        out[f"target_{i}_hp"] = float(row[_HEALTH_RATIO]) / 255.0
        out[f"target_{i}_baneling"] = float(lookup.get(int(row[_UNIT_TYPE])) == "Baneling")
    return out
