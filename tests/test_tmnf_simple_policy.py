"""TMNF SimplePolicy response and closed-loop driving on the shipped centrelines (issue #609).

The closed loop is a kinematic model, not the game: the car follows a path
whose curvature is the steer times a speed-dependent value estimated from
``games/tmnf/replays/``, with a delayed action and a crude throttle.  It has no
slip, slopes or walls.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from games.tmnf.simple_policy import SimplePolicy
from games.tmnf.state import Vec3
from games.tmnf.steering import PDHeadingController, angle_diff
from games.tmnf.track import Centerline

TRACKS = Path(__file__).resolve().parents[1] / "games" / "tmnf" / "tracks"

# Path curvature (1/m) at full steer against speed (m/s), see the TMNF README.
SPEEDS = [15.0, 25.0, 35.0, 45.0, 65.0]
CURVATURE = [0.07, 0.045, 0.025, 0.018, 0.013]

DT = 0.05  # s per decision step
DELAY_STEPS = 2
MAX_OFFSET_M = 10.0


def _obs(speed=0.0, lateral=0.0, yaw=0.0):
    obs = np.zeros(21, dtype=np.float32)
    obs[0], obs[1], obs[3] = speed, lateral, yaw
    return obs


def _steer(**obs):
    # A fresh policy has a previous offset of 0, so hold the offset for one call
    # to leave only the P and heading terms.
    policy = SimplePolicy()
    policy(_obs(**obs))
    return float(policy(_obs(**obs))[0])


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_heading_response(side):
    assert _steer(yaw=side * 0.1) == pytest.approx(-side * 0.35)
    assert _steer(yaw=side * math.radians(20)) == pytest.approx(-side)
    assert _steer(yaw=side * math.pi) == pytest.approx(-side)


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_lateral_response(side):
    assert _steer(lateral=side * 1.0) == pytest.approx(-side * 0.16)
    assert _steer(lateral=side * 20.0) == pytest.approx(-side)


def test_compute_steer_saturates_at_full_steer():
    assert PDHeadingController().compute_steer(0.0, 0.0, 1.0) == -100.0
    assert PDHeadingController().compute_steer(0.0, 0.0, -1.0) == 100.0


def test_gains_are_configurable():
    policy = SimplePolicy(lateral_gain=0.0, derivative_gain=0.0, heading_gain=50.0, max_speed_ms=math.inf)
    steer, accel, brake = policy(_obs(speed=80.0, lateral=3.0, yaw=0.5))
    assert steer == pytest.approx(-0.25)
    assert (accel, brake) == (1.0, 0.0)


@pytest.mark.parametrize(
    ("speed", "accel", "brake"),
    [(0.0, 1.0, 0.0), (24.9, 1.0, 0.0), (27.0, 0.0, 0.0), (31.0, 0.0, 1.0)],
)
def test_speed_cap(speed, accel, brake):
    action = SimplePolicy()(_obs(speed=speed))
    assert (action[1], action[2]) == (accel, brake)


def _drive(track, policy):
    """Return (progress reached, largest offset in metres) from a standing start."""
    centerline = Centerline(str(TRACKS / f"{track}.npy"))
    points = np.load(TRACKS / f"{track}.npy")
    x, z = float(points[0][0]), float(points[0][2])
    yaw = math.atan2(points[3][0] - points[0][0], points[3][2] - points[0][2])
    speed, idx, largest, progress = 0.0, 0, 0.0, 0.0
    pending = [np.zeros(3, dtype=np.float32)] * DELAY_STEPS
    for _ in range(int(200.0 / DT)):
        proj = centerline.project_with_forward(Vec3(x, float(points[idx][1]), z), hint_idx=idx, window=10)
        idx, progress = proj.nearest_idx, proj.progress
        largest = max(largest, abs(proj.lateral_offset))
        if progress > 0.99 or largest > MAX_OFFSET_M:
            break
        error = angle_diff(math.atan2(proj.forward[0], proj.forward[2]), yaw)
        pending.append(policy(_obs(speed=speed, lateral=proj.lateral_offset, yaw=error)))
        steer, accel, brake = pending.pop(0)
        speed = max(0.0, speed + (10.0 * accel - 20.0 * brake - 1.0) * DT)
        yaw -= float(steer) * float(np.interp(speed, SPEEDS, CURVATURE)) * speed * DT
        x += speed * math.sin(yaw) * DT
        z += speed * math.cos(yaw) * DT
    return progress, largest


@pytest.mark.parametrize("track", ["a01", "a02", "a03", "a05"])
def test_model_car_finishes_the_lap(track):
    progress, largest = _drive(track, SimplePolicy())
    assert progress > 0.99
    assert largest <= MAX_OFFSET_M


def test_model_car_leaves_the_track_with_the_old_gain():
    progress, _ = _drive("a03", SimplePolicy(heading_gain=5.0, max_speed_ms=math.inf))
    assert progress < 0.5
