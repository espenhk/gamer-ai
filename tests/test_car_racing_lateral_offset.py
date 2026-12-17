"""Regression tests for CarRacing's across-track lateral features.

``lateral_offset_m`` and the lookahead ``lat`` features must measure the
sideways (across-track) distance from the centreline, positive to the right.
They previously projected onto the along-track axis.
"""

import tempfile
import unittest

import numpy as np
import pytest

# games.car_racing.env raises at import time without gymnasium[box2d], so the
# whole module (including the synthetic-track tests) needs Box2D.  It runs in
# the integration-tests.yml ``car-racing`` job, which installs it.
pytest.importorskip("Box2D", reason="gymnasium[box2d] not installed", exc_type=ImportError)
pytest.importorskip("pygame", reason="gymnasium[box2d] not installed", exc_type=ImportError)

from games.car_racing.env import CarRacingEnv  # noqa: E402


def _fwd(beta: float) -> np.ndarray:
    # Direction of travel in CarRacing's frame (track steps by (-sin b, cos b)).
    return np.array([-np.sin(beta), np.cos(beta)])


def _right(beta: float) -> np.ndarray:
    # Right-hand side of the direction of travel (== road edge axis (cos b, sin b)).
    return np.array([np.cos(beta), np.sin(beta)])


class _Mixin:
    env: CarRacingEnv
    beta: float
    centre: np.ndarray

    def lat(self, offset: np.ndarray) -> float:
        return self.env._track_features(self.centre + offset, self.beta)[0]

    def check_displacements(self):
        r, f = _right(self.beta), _fwd(self.beta)
        self.assertAlmostEqual(self.lat(np.zeros(2)), 0.0, places=6)
        self.assertAlmostEqual(self.lat(3.0 * r), 3.0, places=5)
        self.assertAlmostEqual(self.lat(-3.0 * r), -3.0, places=5)
        self.assertAlmostEqual(self.lat(2.0 * f), 0.0, places=5)
        self.assertAlmostEqual(self.lat(-2.0 * f), 0.0, places=5)


class TestSyntheticTrack(_Mixin, unittest.TestCase):
    """Straight track at an arbitrary heading, built without resetting the env."""

    def setUp(self):
        self.beta = 0.7
        steps = np.arange(200)[:, None] * 0.5 * _fwd(self.beta)[None, :]
        env = CarRacingEnv.__new__(CarRacingEnv)
        env._track_xy = steps
        env._track_beta = np.full(200, self.beta)
        env._lookahead_steps = [5, 15]
        self.env = env
        self.centre = steps[100]

    def test_lateral_offset_is_across_track(self):
        self.check_displacements()

    def test_lookahead_lat_is_across_track(self):
        r = _right(self.beta)
        # Waypoints lie on the centreline; a car displaced 2 m right sees them 2 m to its left.
        _, _, _, look = self.env._track_features(self.centre + 2.0 * r, self.beta)
        for lat, _yaw in look:
            self.assertAlmostEqual(lat, -2.0, places=5)
        _, _, _, look = self.env._track_features(self.centre - 2.0 * r, self.beta)
        for lat, _yaw in look:
            self.assertAlmostEqual(lat, 2.0, places=5)


class TestRealEnv(_Mixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from games.car_racing.env import make_env

        cls.env = make_env(tempfile.mkdtemp())
        cls.env.reset(seed=1)

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def setUp(self):
        i = 50
        self.beta = float(self.env._track_beta[i])
        self.centre = self.env._track_xy[i].copy()

    def test_track_direction_matches_assumed_axes(self):
        xy = self.env._track_xy
        step = xy[51] - xy[50]
        step /= np.linalg.norm(step)
        self.assertGreater(float(step @ _fwd(self.beta)), 0.9)

    def test_displacements(self):
        self.check_displacements()


if __name__ == "__main__":
    unittest.main()
