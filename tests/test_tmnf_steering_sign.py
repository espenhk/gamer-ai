"""Pin the TMNF steering sign convention (issue #601).

Measured on the game: a positive steer action turns the car right, and a left
turn increases the yaw angle ``atan2(x, z)``.  On a centreline running towards
+z, the car's left is therefore +x.
"""

import math
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest


def _stub_tminterface():
    """tminterface is Windows-only and not on PyPI."""
    for name in ("tminterface", "tminterface.client", "tminterface.interface", "tminterface.structs"):
        sys.modules.setdefault(name, types.ModuleType(name))
    client = sys.modules["tminterface.client"]
    if not hasattr(client, "Client"):
        client.Client = type("Client", (), {})
    interface = sys.modules["tminterface.interface"]
    if not hasattr(interface, "TMInterface"):
        interface.TMInterface = MagicMock


_stub_tminterface()

from games.tmnf.clients.rl_client import RLClient, StepState
from games.tmnf.env import TMNFEnv
from games.tmnf.simple_policy import SimplePolicy
from games.tmnf.state import StateData, Vec3
from games.tmnf.steering import PDHeadingController
from games.tmnf.track import Centerline

LEFT_X = 1.0  # +x is left of a track that runs towards +z
LEFT_YAW = 0.2  # radians; positive turns the nose towards +x


def _centerline(tmp_path, points):
    path = tmp_path / "line.npy"
    np.save(path, np.array(points, dtype=np.float32))
    return Centerline(str(path))


@pytest.fixture
def straight(tmp_path):
    return _centerline(tmp_path, [[0.0, 0.0, 10.0 * i] for i in range(11)])


def _obs(centerline, x=0.0, yaw=0.0):
    """Observation for a car at (x, 0, 50) heading *yaw*, built as the env builds it."""
    dyna = SimpleNamespace(
        position=(x, 0.0, 50.0),
        linear_speed=(0.0, 0.0, 10.0),
        angular_speed=(0.0, 0.0, 0.0),
        quat=(math.cos(yaw / 2), 0.0, math.sin(yaw / 2), 0.0),
    )
    wheel = SimpleNamespace(real_time_state=SimpleNamespace(has_ground_contact=True, is_sliding=False))
    raw = SimpleNamespace(
        dyna=SimpleNamespace(current_state=dyna),
        scene_mobil=SimpleNamespace(engine=SimpleNamespace(gear=1), turning_rate=0.0),
        simulation_wheels=[wheel] * 4,
    )
    data = StateData(raw, centerline=centerline)
    step = StepState(state_data=data, yaw_error=RLClient._compute_yaw_error(None, data), done=False)
    return TMNFEnv._build_obs(SimpleNamespace(_lidar=None), step)


@pytest.mark.parametrize("side", [1.0, -1.0], ids=["left", "right"])
def test_turned_car_is_steered_back(straight, side):
    obs = _obs(straight, yaw=side * LEFT_YAW)
    # Turned left: yaw error negative, steer positive (right).  Mirrored for right.
    assert obs[3] == pytest.approx(-side * LEFT_YAW, abs=1e-5)
    assert side * SimplePolicy()(obs)[0] > 0
    assert side * PDHeadingController().compute_steer(0.0, 0.0, float(obs[3])) > 0


@pytest.mark.parametrize("side", [1.0, -1.0], ids=["left", "right"])
def test_off_centre_car_is_steered_back(straight, side):
    obs = _obs(straight, x=side * LEFT_X)
    assert obs[1] == pytest.approx(-side * LEFT_X, abs=1e-5)
    assert side * SimplePolicy()(obs)[0] > 0
    assert side * PDHeadingController().compute_steer(float(obs[1]), 0.0, 0.0) > 0


@pytest.mark.parametrize("side", [1.0, -1.0], ids=["left", "right"])
def test_lookahead_signs_on_a_bend(tmp_path, side):
    bend = _centerline(tmp_path, [[0.0, 0.0, 0.0], [0.0, 0.0, 10.0], [side * 10.0 * LEFT_X, 0.0, 20.0]])
    lat, heading_change = bend.project_ahead(Vec3(0.0, 0.0, 0.0), nearest_idx=0, steps=1)
    assert side * heading_change > 0  # positive = the track turns left
    assert lat == pytest.approx(0.0)
    lat, _ = bend.project_ahead(Vec3(-side * LEFT_X, 0.0, 0.0), nearest_idx=0, steps=1)
    assert side * lat < 0  # positive = the waypoint is to the right of the car
