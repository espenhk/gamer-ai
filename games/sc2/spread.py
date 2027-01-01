"""State of the ``spread_line`` action: send the own units to a line (issue #691).

One action id covers the whole manoeuvre, so a policy only has to learn when to
use it.  Each use sends at most one PySC2 call:

1. For each unit in turn: select it, then (on the next use) move it to its
   point on the line.
2. While any unit still has an order, wait (``hold``), so that an attack order
   does not pull the line apart before it has formed or restart a fight.  A
   unit that cannot reach its destination keeps its order for ever, so orders
   stop counting after :data:`STALL_STEPS` observations in which no own unit
   moved, appeared or vanished, and none had a weapon cooldown.
3. Reselect the army, so that the next order goes to every unit.

The line stands ``standoff_px`` short of the enemy centroid, perpendicular to
the line between the two centroids, with ``gap_px`` between units, ordered by
where each unit already stands along it.  It is planned at the first use after
a new wave (the visible enemy count rising by more than :data:`WAVE_JUMP`).

The state is the units and enemies of the last observation and a queue of at
most one entry per own unit, replaced for every wave.
:meth:`SpreadLine.reset` clears it between episodes.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import numpy as np

#: A rise of more than this many visible enemies from one step to the next is a new wave.
WAVE_JUMP = 3
#: Observations without movement or weapon cooldown after which orders are not waited for.
#: The game stalled for good without it; the longest normal wait seen was 36 steps, with units moving.
STALL_STEPS = 5
#: Screen size the ``*_px`` settings are given for.
REFERENCE_SCREEN_SIZE = 64

# pysc2.lib.features.FeatureUnit columns and PlayerRelative values.
_ALLIANCE, _X, _Y, _IS_SELECTED, _WEAPON_COOLDOWN, _ORDER_LENGTH = 1, 12, 13, 17, 25, 26
_SELF, _ENEMY = 1, 4

Point = tuple[float, float]


@dataclass(frozen=True)
class SpreadLineParams:
    """``training_params.spread_line_params``.

    The distances are pixels of a 64-pixel feature screen and scale with
    ``screen_size``, so they cover the same share of the observation's
    ``[-1, 1]`` axis at every resolution.
    """

    #: Distance from the enemy centroid to the line.
    standoff_px: float = 18.0
    #: Distance between neighbouring units on the line.
    gap_px: float = 9.0
    #: Stay available, doing nothing, while any unit has an order.
    hold: bool = True

    @classmethod
    def from_config(cls, value: Any = None) -> SpreadLineParams:
        """Validate the config mapping; None gives the defaults."""
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        names = [f.name for f in fields(cls)]
        if not isinstance(value, dict) or not set(value) <= set(names):
            raise ValueError(f"spread_line_params must be a mapping with keys from {names}, got {value!r}.")
        for key in ("standoff_px", "gap_px"):
            number = value.get(key, getattr(cls, key))
            if isinstance(number, bool) or not isinstance(number, (int, float)) or not 0 < number < float("inf"):
                raise ValueError(f"spread_line_params.{key} must be a positive number, got {number!r}.")
        if not isinstance(value.get("hold", True), bool):
            raise ValueError(f"spread_line_params.hold must be true or false, got {value['hold']!r}.")
        return cls(**value)


class SpreadLine:
    """The spread manoeuvre of one player, fed by :meth:`observe` every step."""

    def __init__(self, params: SpreadLineParams | None = None, screen_size: int = REFERENCE_SCREEN_SIZE) -> None:
        self.params = params or SpreadLineParams()
        self._screen_size = screen_size
        self.reset()

    def reset(self) -> None:
        # Tag -> screen position of the own units whose tag is known.
        self._own: dict[int, Point] = {}
        self._n_own = 0
        self._busy = False
        # Own (tag, x, y) of the last observation, and how many in a row had orders but no activity.
        self._own_state: list[tuple[int, int, int]] = []
        self._still = 0
        self._all_selected = False
        self._enemies: np.ndarray = np.zeros((0, 2))
        self._n_enemies: int | None = None
        # Units still to place, as (tag, point); None until planned for this wave.
        self._queue: list[tuple[int, Point]] | None = None
        # The unit selected by the last use, to be moved by the next one.
        self._pending: tuple[int, Point] | None = None

    def observe(self, feat_units: np.ndarray, tags: np.ndarray) -> None:
        """Take in a ``feature_units`` array and the tag of each of its rows."""
        units = np.asarray(feat_units)
        own = units[:, _ALLIANCE] == _SELF
        enemy = units[:, _ALLIANCE] == _ENEMY
        self._n_own = int(own.sum())
        self._own = {int(t): (float(r[_X]), float(r[_Y])) for t, r in zip(np.asarray(tags)[own], units[own]) if t}
        ordered = bool((units[own, _ORDER_LENGTH] > 0).any())
        own_state = sorted((int(t), int(r[_X]), int(r[_Y])) for t, r in zip(np.asarray(tags)[own], units[own]))
        firing = bool((units[own, _WEAPON_COOLDOWN] > 0).any())
        self._still = self._still + 1 if ordered and not firing and own_state == self._own_state else 0
        self._own_state = own_state
        self._all_selected = bool((units[own, _IS_SELECTED] != 0).all())
        self._enemies = units[enemy][:, [_X, _Y]].astype(np.float64)
        count = len(self._enemies)
        if self._n_enemies is not None and count > self._n_enemies + WAVE_JUMP:
            self._queue = None
            self._pending = None
            self._still = 0
        self._busy = ordered and self._still < STALL_STEPS
        self._n_enemies = count
        if self._queue is not None:
            self._queue = [entry for entry in self._queue if entry[0] in self._own]
        if self._pending is not None and self._pending[0] not in self._own:
            self._pending = None

    @property
    def unplaced(self) -> int:
        """Units that have not been ordered to the line in this wave."""
        if self._queue is None:
            return self._n_own
        return len(self._queue) + (self._pending is not None)

    @property
    def available(self) -> bool:
        """Whether the manoeuvre still has something to do (or to wait for)."""
        if self._n_own == 0:
            return False
        if self._pending is not None or self._queue:
            return True
        if not len(self._enemies):
            # Between waves: wait for the next one.
            return self.params.hold
        if self._queue is None:
            return True
        return (self.params.hold and self._busy) or not self._all_selected

    def next_order(self) -> tuple[str, Point | None]:
        """Advance by one step and return what to send.

        ``("select", unit_xy)``, ``("move", point)``, ``("select_army", None)``
        or ``("wait", None)``.
        """
        if not len(self._enemies) or self._n_own == 0:
            return "wait", None
        if self._pending is not None:
            _, point = self._pending
            self._pending = None
            return "move", point
        if self._queue is None:
            self._queue = self._plan()
        if self._queue:
            self._pending = self._queue.pop(0)
            return "select", self._own[self._pending[0]]
        if self.params.hold and self._busy:
            return "wait", None
        return ("wait", None) if self._all_selected else ("select_army", None)

    def interrupt(self) -> None:
        """Another order is being sent: select the pending unit again later."""
        if self._pending is not None:
            assert self._queue is not None
            self._queue.insert(0, self._pending)
            self._pending = None

    def _plan(self) -> list[tuple[int, Point]]:
        if not self._own:
            return []
        scale = (self._screen_size - 1) / (REFERENCE_SCREEN_SIZE - 1)
        positions = np.array(list(self._own.values()))
        enemy_centre = self._enemies.mean(axis=0)
        axis = enemy_centre - positions.mean(axis=0)
        length = float(np.linalg.norm(axis))
        axis = axis / length if length > 1e-6 else np.array([1.0, 0.0])
        side = np.array([-axis[1], axis[0]])
        front = enemy_centre - self.params.standoff_px * scale * axis
        order = sorted(self._own, key=lambda tag: (float(np.dot(self._own[tag], side)), tag))
        plan = []
        for k, tag in enumerate(order):
            point = front + side * (k - (len(order) - 1) / 2) * self.params.gap_px * scale
            x, y = np.clip(point, 1, self._screen_size - 2)
            plan.append((tag, (float(x), float(y))))
        return plan
