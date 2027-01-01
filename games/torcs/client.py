"""Thin wrapper around gym_torcs providing a uniform client interface.

The TorcsClient encapsulates the ``gym_torcs.TorcsEnv`` instance and exposes
``reset()`` / ``step()`` / ``close()`` methods that return data in the flat
numpy format expected by :class:`games.torcs.env.TorcsEnv`.

The client builds a fixed-length ``np.ndarray`` matching
:data:`games.torcs.obs_spec.TORCS_OBS_SPEC` from the raw SCR sensor values
(``TorcsEnv.client.S.d``), in raw units: the ``ObsSpec`` scales are the only
scaling.  The observation ``gym_torcs`` itself returns is not used: it divides
``track`` by 200 and the speeds by 50, and has no ``trackPos``, ``angle`` or
``distRaced`` (``make_observaton`` in upstream ``gym_torcs.py``).
"""

from __future__ import annotations

import contextlib
import logging
import sys
from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_KMH_PER_MS = 3.6

# Selected track sensor indices: 9 of the 19 rangefinders.  gym_torcs' snakeoil
# client asks for the angles -45 -19 -12 -7 -4 -2.5 -1.7 -1 -0.5 0 0.5 1 1.7 2.5
# 4 7 12 19 45 degrees, so these are -45, -7, -1.7, -0.5, 0, 0.5, 1.7, 7, 45.
_TRACK_SENSOR_INDICES = [0, 3, 6, 8, 9, 10, 12, 15, 18]


@contextlib.contextmanager
def _without_cli_args() -> Iterator[None]:
    """Hide ``sys.argv[1:]`` for the duration of a gym_torcs ``reset``.

    ``reset`` builds a ``snakeoil3.Client``, which reads the process command
    line and calls ``sys.exit(-1)`` on the arguments of ``main.py``.
    """
    args = sys.argv[1:]
    del sys.argv[1:]
    try:
        yield
    finally:
        sys.argv[1:] = args


class TorcsClient:
    """Manages a ``gym_torcs.TorcsEnv`` session.

    Parameters
    ----------
    vision : bool
        If True, request pixel observations from TORCS (64×64 image).
        Default is False (sensor-only mode).
    throttle : bool
        If True, expose a 2-dim continuous action (steer + accel).  If False,
        the action is steering only.  Default True.
    gear_change : bool
        If True, let the agent control gear shifting.  Default False (auto).
    """

    def __init__(
        self,
        vision: bool = False,
        throttle: bool = True,
        gear_change: bool = False,
    ) -> None:
        self._vision = vision
        self._throttle = throttle
        self._gear_change = gear_change
        self._torcs_env: Any = None  # lazy — created on first reset()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def reset(self, relaunch: bool = True) -> np.ndarray:
        """Reset the TORCS environment and return the initial observation.

        Parameters
        ----------
        relaunch : bool
            When True the TORCS process is killed and relaunched to avoid
            the memory leak documented in gym_torcs.  Recommended for long
            training runs.
        """
        if self._torcs_env is None:
            try:
                from gym_torcs import TorcsEnv as _GymTorcsEnv  # type: ignore[import-untyped]
            except ImportError as exc:
                raise ImportError(
                    "gym_torcs is required for the TORCS game integration.  "
                    "It is not pip-installable: see games/torcs/README.md."
                ) from exc
            self._torcs_env = _GymTorcsEnv(
                vision=self._vision,
                throttle=self._throttle,
                gear_change=self._gear_change,
            )
            with _without_cli_args():
                self._torcs_env.reset()
        else:
            with _without_cli_args():
                self._torcs_env.reset(relaunch=relaunch)
        return self._flatten_obs(self._raw_sensors())

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        """Take one step in the environment.

        Parameters
        ----------
        action : np.ndarray
            A (3,) array ``[steer, accel, brake]``, each in ``[-1, 1]`` or
            ``[0, 1]``.  Mapped to the TORCS action format internally.

        Returns
        -------
        obs : np.ndarray
            Flat observation vector of shape ``(BASE_OBS_DIM,)``.
        reward : float
            Reward returned by gym_torcs (unused by our reward calculator).
        done : bool
            True if the episode ended.
        info : dict
            Extra metadata.
        """
        steer, net_accel = self._map_action(action)
        # gym_torcs copies only steer and accel into the message, and snakeoil
        # clips accel to [0, 1]: braking goes into the message's own field.
        self._torcs_env.client.R.d["brake"] = max(-float(net_accel), 0.0)
        torcs_action = np.array([steer, max(float(net_accel), 0.0)], dtype=np.float32)
        _scaled_obs, reward, done, info = self._torcs_env.step(torcs_action)
        return self._flatten_obs(self._raw_sensors()), reward, done, info

    def close(self) -> None:
        """Shut down the TORCS process."""
        if self._torcs_env is not None:
            self._torcs_env.end()
            self._torcs_env = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _raw_sensors(self) -> Mapping[str, Any]:
        """The last SCR sensor message, as snakeoil parsed it (unscaled)."""
        return self._torcs_env.client.S.d

    def _flatten_obs(self, raw: Mapping[str, Any]) -> np.ndarray:
        """Convert raw SCR sensor values to a flat float32 array.

        The order matches :data:`games.torcs.obs_spec.TORCS_OBS_SPEC`.
        """
        speed = raw["speedX"] / _KMH_PER_MS  # SCR reports km/h
        track_pos = raw["trackPos"]
        lateral_offset = track_pos * 5.0  # rough conversion: trackPos is in [-1,1], track width ~10 m
        # SCR has no track-length sensor, so the lap fraction is unknown (0)
        # unless a server adds ``trackLength``.
        track_length = raw.get("trackLength", 0.0)
        progress = (raw["distRaced"] / track_length) % 1.0 if track_length > 0 else 0.0
        wheel_spin = raw["wheelSpinVel"][:4]
        track_edges = np.asarray(raw["track"], dtype=np.float32)[_TRACK_SENSOR_INDICES]

        return np.array(
            [
                speed,
                lateral_offset,
                raw["angle"],
                progress,
                raw["rpm"],
                *wheel_spin,
                *track_edges,
                track_pos,
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _map_action(action: np.ndarray) -> np.ndarray:
        """Map ``[steer, accel, brake]`` to ``[steer, accel - brake]``.

        A negative second value is braking; :meth:`step` sends it as such.
        """
        steer = float(np.clip(action[0], -1.0, 1.0))
        accel = float(np.clip(action[1], 0.0, 1.0))
        brake = float(np.clip(action[2], 0.0, 1.0))
        # Both pedals at once cancel: one net signal.
        net_accel = accel - brake
        return np.array([steer, net_accel], dtype=np.float32)
