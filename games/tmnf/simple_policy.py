"""TMNF-specific hand-coded PD baseline policy."""

from __future__ import annotations

import numpy as np

from games.tmnf.steering import PDHeadingController


class SimplePolicy:
    """
    Hardcoded PD+heading steering with a speed cap.

    Maps obs[1] (lateral offset, m) and obs[3] (yaw error, rad) to a continuous
    steering value through :class:`PDHeadingController`, and obs[0] (speed,
    m/s) to throttle and brake.  It reads the raw observation, so the scales in
    ``obs_spec.py`` do not enter the gains.

    The D term approximates lateral velocity as Δlateral_offset per step.

    Signs (measured on the game, issue #601): positive steer turns right,
    positive lateral offset is right of the centreline, and positive yaw error
    means the car points right of the track, so every term is subtracted.

    The car accelerates below *max_speed_ms*, coasts above it and brakes when
    more than ``BRAKE_MARGIN_MS`` over it (downhill).  Pass
    ``max_speed_ms=math.inf`` for full throttle.  The derivation of the gain and
    the cap is in the game README ("SimplePolicy").
    """

    MAX_SPEED_MS = 25.0
    BRAKE_MARGIN_MS = 5.0

    def __init__(
        self,
        lateral_gain: float | None = None,
        derivative_gain: float | None = None,
        heading_gain: float | None = None,
        max_speed_ms: float | None = None,
    ) -> None:
        """Arguments left at ``None`` keep the defaults."""
        self._steering = PDHeadingController(lateral_gain, derivative_gain, heading_gain)
        self.max_speed_ms = self.MAX_SPEED_MS if max_speed_ms is None else max_speed_ms
        self._prev_lateral = 0.0

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        speed = float(obs[0])
        lateral = float(obs[1])
        yaw = float(obs[3])

        lateral_vel = lateral - self._prev_lateral
        self._prev_lateral = lateral

        steer = self._steering.compute_steer(lateral, lateral_vel, yaw) / 100.0
        accel = 1.0 if speed < self.max_speed_ms else 0.0
        brake = 1.0 if speed > self.max_speed_ms + self.BRAKE_MARGIN_MS else 0.0
        return np.array([steer, accel, brake], dtype=np.float32)
