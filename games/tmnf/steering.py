"""Shared PD+heading steering controller.

Used by both AdaptiveClient (game-thread real-time control) and SimplePolicy
(observation-based policy that mirrors the same formula).  Having one class
means tuning the gains in one place propagates everywhere.
"""

import math


class PDHeadingController:
    """
    Three-term steering controller:

    P — position error (LATERAL_GAIN)
        Pulls the car back to center proportional to how far off it is.

    D — lateral velocity (DERIVATIVE_GAIN)
        Opposes sideways motion; prevents overshoot when correcting.

    Heading (HEADING_GAIN)
        Aligns the car's nose with the track forward direction.
        Makes the car anticipate curves rather than react to drift.

    Tuning guide — symptom → cause:
        Car corrects slowly on straights                   → P too low
        Smooth sine-wave oscillation, consistent amplitude → P too high
        Oscillation with growing amplitude                 → D too low
        Car sluggishly resists its own correction          → D too high
        Cuts corners / overshoots turns                    → Heading too low
        Constant twitching even when centred and aligned   → Heading too high
    """

    LATERAL_GAIN: float = 16.0  # steer% per metre off-centre (P term)
    DERIVATIVE_GAIN: float = 8.0  # steer% per unit of lateral velocity (D term)
    HEADING_GAIN: float = 350.0  # steer% per radian of heading error (issue #609)

    def __init__(
        self,
        lateral_gain: float | None = None,
        derivative_gain: float | None = None,
        heading_gain: float | None = None,
    ) -> None:
        """Gains left at ``None`` keep the class defaults above."""
        self.lateral_gain = self.LATERAL_GAIN if lateral_gain is None else lateral_gain
        self.derivative_gain = self.DERIVATIVE_GAIN if derivative_gain is None else derivative_gain
        self.heading_gain = self.HEADING_GAIN if heading_gain is None else heading_gain

    def compute_steer(self, lateral: float, lateral_vel: float, yaw_error: float) -> float:
        """Return a steer percentage in [-100, 100], positive = right.

        *lateral* and *lateral_vel* are positive to the right of the centreline.
        *yaw_error* is positive when the car points right of the track, so it
        is subtracted like the other two terms (issue #601).
        """
        steer = -lateral * self.lateral_gain - lateral_vel * self.derivative_gain - yaw_error * self.heading_gain
        return max(-100.0, min(100.0, steer))


def angle_diff(target: float, current: float) -> float:
    """Signed angular difference target − current, wrapped to [−π, π]."""
    return (target - current + math.pi) % (2 * math.pi) - math.pi
