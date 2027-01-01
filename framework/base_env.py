"""Abstract base class for game environment integrations.

Game integrations subclass BaseGameEnv and implement its abstract interface.
In practice, subclasses must implement ``_build_obs`` and may override the
optional default hooks for game-specific info and episode time limits.  The
framework layer only ever holds a reference of type BaseGameEnv and never
imports from games/.

Relationship to Gymnasium
--------------------------
BaseGameEnv inherits gymnasium.Env so game envs are drop-in compatible with
standard RL tooling (SB3, Gymnasium wrappers, etc.).  Concrete subclasses
still define observation_space and action_space in __init__ as usual.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import gymnasium as gym
import numpy as np


class BaseGameEnv(gym.Env, ABC):
    """Abstract base for game-specific Gymnasium environments.

    The framework training loop interacts exclusively via this interface.
    Game integrations live in games/<name>/ and inherit this class.

    Concrete subclasses must implement:

    _build_obs(step)
        Build the float32 observation array from the current game state.
        The shape must match self.observation_space.

    _get_game_info()
        Return a dict of game-specific metrics for the current step.
        These are merged into the Gymnasium step *info* dict and are
        available to game-specific analytics without any framework coupling.

        Recommended keys for TMNF-like racing games:
            "pos_x", "pos_z" — for bird's-eye trajectory plots
            "track_progress" — fraction of track completed [0, 1]
            "laps_completed" — cumulative lap count
            "lateral_offset" — metres from centreline

    The base class provides no-op default implementations that return
    empty values so subclasses can implement incrementally.
    """

    # ------------------------------------------------------------------
    # Abstract interface (game integrations implement these)
    # ------------------------------------------------------------------

    @abstractmethod
    def _build_obs(self, step: Any) -> np.ndarray:
        """Build and return the observation vector from the current game state."""

    def _get_game_info(self) -> dict:
        """Return game-specific metrics to include in the step info dict.

        Default implementation returns an empty dict.  Override in game
        integrations to expose metrics (positions, progress, etc.) that
        analytics and logging can consume without the framework knowing
        about game-specific concepts.
        """
        return {}

    # True when the time limit is measured on the game's own clock, so in-game
    # durations (probe_s) apply unchanged instead of being divided by ``speed``.
    time_limit_in_game_seconds: bool = False

    # ------------------------------------------------------------------
    # Files the env keeps beside the saved policy (optional capability)
    # ------------------------------------------------------------------

    def hold_saved_artifacts(self, held: bool) -> None:
        """Hold (True) or release (False) what the env writes beside the saved policy.

        With ``--re-initialize`` the framework holds from the env's creation until
        the old policy has been moved to ``discarded/``: episodes before that
        (the probe) must not change the old files, and after the release the env
        starts from what is then on disk.  The default is a no-op.
        """

    # ------------------------------------------------------------------
    # Episode time limit (optional capability)
    # ------------------------------------------------------------------

    def get_episode_time_limit(self) -> float | None:
        """Return the current per-episode time limit in seconds.

        Returns None when the environment has no configurable time limit.
        The framework training loop reads this once at the start of each
        phase and uses it to scale episode lengths progressively.
        """
        return None

    def set_episode_time_limit(self, seconds: float) -> None:
        """Set the per-episode time limit.

        The framework calls this each simulation to implement the 4-step
        progressive schedule (25% → 50% → 75% → 100% of the full limit).
        Game environments that support variable episode length override this
        method; the default is a no-op so environments without time limits
        work unchanged.
        """
