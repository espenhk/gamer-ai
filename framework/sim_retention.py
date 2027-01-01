"""Bound the bulk per-episode data a run holds in memory (issue #729).

Every episode leaves a ``GreedySimResult`` behind.  Its scalar fields stay; its
bulk fields (what :meth:`GreedySimResult.slim` strips: the trace, the weight
snapshot and the large ``game_extras``) are kept for an evenly thinned sample of
episodes and a few notable ones only, so they do not grow with run length.
``experiment_data.json`` is written from ``slim()`` records, so nothing saved
there is lost; the end-of-run plots that read bulk fields see the sample.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

#: Sampled records that keep their bulk fields, besides the notable ones.
MAX_BULK_SIMS = 400


def drop_bulk(sim: Any) -> None:
    """Strip *sim* in place down to what ``slim()`` keeps."""
    light = sim.slim()
    sim.trace, sim.weights, sim.game_extras = light.trace, light.weights, light.game_extras


def drop_trace(sim: Any) -> None:
    sim.trace = None


class SimRetention:
    """Decide which of a run's records keep their bulk fields.

    The sample is every ``stride``-th record and every new best; once it holds
    more than *cap*, the stride doubles and the rest are dropped.  The highest
    reward, the latest improvement, the first finish and the fastest finish are
    kept as well, whatever the stride (at most four records on top of *cap*).

    *cap* ``None`` keeps everything: a budgeted chunk is bounded by its budget
    and writes its records in full to ``chunk_data.json``.
    """

    def __init__(self, cap: int | None = MAX_BULK_SIMS, drop: Callable[[Any], None] = drop_bulk) -> None:
        self.cap = cap
        self.stride = 1
        self._drop = drop
        self._sample: list = []
        self._best: Any = None
        self._improved: Any = None
        self._first_finish: Any = None
        self._fastest: Any = None

    def add(self, sim: Any) -> None:
        """Take in a finished record; strip whichever records stop being kept."""
        if self.cap is None:
            return
        out = [sim, self._best, self._improved, self._fastest]
        if self._best is None or sim.reward > self._best.reward:
            self._best = sim
        if sim.improved:
            self._improved = sim
        if sim.finish_time_s is not None:
            if self._first_finish is None:
                self._first_finish = sim
            if self._fastest is None or sim.finish_time_s < self._fastest.finish_time_s:
                self._fastest = sim
        if sim.improved or sim.sim % self.stride == 0:
            self._sample.append(sim)
        laps = (self._first_finish, self._fastest)
        # The lap records do not count towards the cap, so that thinning always ends.
        while sum(all(s is not lap for lap in laps) for s in self._sample) > self.cap:
            self.stride *= 2
            kept = []
            for other in self._sample:
                if other.sim % self.stride == 0 or self._pinned(other):
                    kept.append(other)
                else:
                    out.append(other)
            self._sample = kept
        for other in out:
            if other is not None and not self._pinned(other) and all(other is not s for s in self._sample):
                self._drop(other)

    def _pinned(self, sim: Any) -> bool:
        return any(sim is s for s in (self._best, self._improved, self._first_finish, self._fastest))
