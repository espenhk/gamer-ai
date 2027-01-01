"""Bounded-chunk training: stop on a budget and continue counting next time (issue #558).

Inert unless ``$GAMER_AI_PROGRESS_FILE`` is set (``scripts/long_run.py`` sets
it), so ordinary runs behave exactly as before.  With it set, the training
loops

* treat ``n_sims`` / ``total_timesteps`` as an absolute target and continue
  numbering from the iterations recorded in the progress file,
* keep the previous best reward, so a resumed run cannot overwrite its champion
  with a worse candidate,
* stop cleanly at ``$GAMER_AI_DEADLINE`` (epoch seconds) or at iteration
  ``$GAMER_AI_STOP_AT`` (absolute count), and
* flush learner state every ``$GAMER_AI_FLUSH_S`` seconds, when the best
  changes and when they stop.

SB3 also records ``last_step``, the step at the last finished episode, which
can be ahead of ``iterations_done`` (the saved state).

An "iteration" is a sim, generation or episode for the framework loops and an
env timestep for SB3.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections.abc import Callable

from framework.fsio import replace

logger = logging.getLogger(__name__)

PROGRESS_ENV = "GAMER_AI_PROGRESS_FILE"
DEADLINE_ENV = "GAMER_AI_DEADLINE"
STOP_AT_ENV = "GAMER_AI_STOP_AT"
FLUSH_ENV = "GAMER_AI_FLUSH_S"

#: Full ``ExperimentData`` of one chunk, written to ``<experiment>/results/``.
CHUNK_DATA_NAME = "chunk_data.json"


def read_progress(path: str) -> dict:
    """Return the progress record at *path*, or ``{}`` when absent or unreadable."""
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


class RunBudget:
    """Progress and stop conditions for one ``train_rl`` call."""

    def __init__(
        self,
        progress_file: str | None = None,
        *,
        deadline: float | None = None,
        stop_at: int | None = None,
        flush_s: float = 300.0,
        clock: Callable[[], float] = time.time,
        fresh: bool = False,
    ) -> None:
        self.progress_file = progress_file
        self.deadline = deadline
        self.stop_at = stop_at
        self.flush_s = flush_s
        self._clock = clock
        self._last_flush = clock()
        self._save: Callable[[], None] | None = None
        self._restore(read_progress(progress_file) if progress_file and not fresh else {})

    def _restore(self, data: dict) -> None:
        self.done = int(data.get("iterations_done") or 0)
        self.episodes = int(data.get("episodes") or 0)
        self.best_reward = float(data["best_reward"]) if data.get("best_reward") is not None else -math.inf
        self.mutation_scale: float | None = data.get("mutation_scale")
        self.target: int | None = data.get("target")
        #: Episode length (s) the best reward was measured at, for games that ramp it.
        self.baseline_s: float | None = data.get("baseline_s")
        #: Newest step this invocation logged (SB3 only); see :meth:`note_step`.
        self.last_step: int | None = None

    def forget(self) -> None:
        """Start counting from nothing: the record was an earlier run's."""
        self._restore({})

    def note_step(self, step: int) -> None:
        """Record that training has logged *step*, without moving ``iterations_done``."""
        if not self.active:
            return
        self.last_step = int(step)
        self.flush()

    @classmethod
    def from_env(cls, *, fresh: bool = False) -> RunBudget:
        """The budget of this invocation; *fresh* ignores what an earlier one recorded."""
        path = os.environ.get(PROGRESS_ENV)
        if not path:
            return cls()
        deadline = os.environ.get(DEADLINE_ENV)
        stop_at = os.environ.get(STOP_AT_ENV)
        return cls(
            path,
            deadline=float(deadline) if deadline else None,
            stop_at=int(stop_at) if stop_at else None,
            flush_s=float(os.environ.get(FLUSH_ENV) or 300.0),
            fresh=fresh,
        )

    @property
    def active(self) -> bool:
        return self.progress_file is not None

    def exhausted(self, done: int) -> bool:
        """True when no further iteration should start after *done* iterations."""
        if not self.active:
            return False
        if self.deadline is not None and self._clock() >= self.deadline:
            return True
        return self.stop_at is not None and done >= self.stop_at

    def tick(
        self,
        done: int,
        best_reward: float,
        *,
        target: int,
        save: Callable[[], None] | None = None,
        mutation_scale: float | None = None,
        baseline_s: float | None = None,
    ) -> None:
        """Record one finished iteration; flush when due, about to stop or the best changed."""
        if not self.active:
            return
        self.done, self.target, self._save = done, target, save
        self.episodes += 1
        # The loop's incumbent score (it can drop when the episode length ramps).
        # -inf means "re-baselining": keep the last known score.
        changed = math.isfinite(best_reward) and best_reward != self.best_reward
        if changed:
            self.best_reward = best_reward
        if baseline_s is not None:
            self.baseline_s = float(baseline_s)
        if mutation_scale is not None:
            self.mutation_scale = float(mutation_scale)
        # A new best is persisted at once: the loop has already saved those weights,
        # and a crash must not leave them paired with an older, lower score.
        due = changed or self._clock() - self._last_flush >= self.flush_s
        if due or self.exhausted(done) or done >= target:
            self.flush()

    def flush(self, *, complete: bool | None = None) -> None:
        """Run the state saver, then write the progress file (atomically)."""
        path = self.progress_file
        if path is None:
            return
        if self._save is not None:
            self._save()
        self._last_flush = self._clock()
        if complete is None:
            complete = self.target is not None and self.done >= self.target
        record = {
            "iterations_done": self.done,
            "target": self.target,
            "episodes": self.episodes,
            "best_reward": self.best_reward if math.isfinite(self.best_reward) else None,
            "mutation_scale": self.mutation_scale,
            "baseline_s": self.baseline_s,
            "last_step": self.last_step,
            "complete": bool(complete),
            "updated_at": self._clock(),
        }
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(record, fh)
        replace(tmp, path)
