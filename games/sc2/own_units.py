"""Own units that another unit is drawn over (issue #758).

A feature layer holds one unit per pixel, the one drawn on top, so a beacon or
any other unit can hide an own unit from ``player_relative`` and the layers
beside it.  ``unit_density`` still counts every unit on a pixel and
``feature_units`` lists every unit: a pixel with two or more units that is not
drawn as own, inside an own unit's circle, is taken to be that unit's.

With nothing on an own unit the observation is the one from the layers as
drawn, with one rare exception: the circle is a little larger than what is
drawn, so two other units overlapping right beside an own unit can add a pixel
or two (none seen in 5,807 real frames).  Runs saved before this keep that one: see
:data:`OWN_UNITS_ON_TOP`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from framework.obs_spec import ObsSpec

#: Observation behaviour (``ObsSpec.behaviours``): hidden own units are seen.
#: A change to what :func:`find_hidden_own` returns needs a new version.
OWN_UNITS_ON_TOP = "own_units_on_top_v1"

# pysc2 FeatureUnit columns.
_ALLIANCE, _X, _Y, _RADIUS = 1, 12, 13, 15
_SELF = 1

# Screen layer -> the feature_units column that holds its value.  None: the value is _SELF.
_LAYER_COLUMNS: dict[str, int | None] = {
    "player_relative": None,
    "unit_type": 0,
    "unit_hit_points": 2,
    "unit_shields": 3,
    "unit_energy": 4,
    "unit_hit_points_ratio": 7,
    "unit_shields_ratio": 8,
    "unit_energy_ratio": 9,
    "player_id": 11,
    "selected": 17,
}


@dataclass(frozen=True)
class HiddenOwn:
    """Screen pixels of own units under another unit."""

    mask: np.ndarray  # bool (H, W)
    rows: np.ndarray  # feature_units rows of the own units
    owner: np.ndarray  # int (H, W): row of `rows` per pixel of `mask`

    def draw(self, name: str, layer: np.ndarray) -> np.ndarray:
        """A copy of screen layer *name* with the hidden own units on top.

        *layer* itself for a layer that does not say which unit is there.
        """
        if name not in _LAYER_COLUMNS:
            return layer
        out = np.array(layer)
        column = _LAYER_COLUMNS[name]
        if column is None:
            out[self.mask] = _SELF
        elif self.rows.shape[1] > column:
            out[self.mask] = self.rows[self.owner[self.mask], column]
        return out


def sees_hidden_own(obs_spec: ObsSpec) -> bool:
    """Whether runs on *obs_spec* see hidden own units (a saved policy's spec carries its own behaviours)."""
    return OWN_UNITS_ON_TOP in obs_spec.behaviours


def find_hidden_own(
    player_relative: np.ndarray | None, unit_density: np.ndarray | None, feat_units: np.ndarray | None
) -> HiddenOwn | None:
    """The own-unit pixels that are not drawn, or None when there are none."""
    if player_relative is None or unit_density is None or feat_units is None:
        return None
    units = np.asarray(feat_units)
    if units.ndim != 2 or units.shape[1] <= _RADIUS:
        return None
    covered = (np.asarray(unit_density) >= 2) & (np.asarray(player_relative) != _SELF)
    if not covered.any():
        return None
    own = units[units[:, _ALLIANCE] == _SELF]
    if len(own) == 0:
        return None
    ys, xs = np.nonzero(covered)
    # Squared distance of each covered pixel to each own unit, against its circle.
    dist = (xs[:, None] - own[None, :, _X]) ** 2 + (ys[:, None] - own[None, :, _Y]) ** 2
    inside = dist <= (np.maximum(own[:, _RADIUS], 1) + 0.5) ** 2
    found = inside.any(axis=1)
    if not found.any():
        return None
    mask = np.zeros(covered.shape, dtype=bool)
    owner = np.zeros(covered.shape, dtype=np.int64)
    mask[ys[found], xs[found]] = True
    owner[ys[found], xs[found]] = np.where(inside, dist, np.inf).argmin(axis=1)[found]
    return HiddenOwn(mask, own, owner)
