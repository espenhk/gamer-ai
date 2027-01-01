"""Regression tests for CarRacing's across-track lateral features.

``lateral_offset_m`` and the lookahead ``lat`` features must measure the
sideways (across-track) distance from the centreline, positive to the right.
They previously projected onto the along-track axis.  Also the lookahead
``lat`` scales and left/right behaviour (issue #716).
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest

# games.car_racing.env raises at import time without gymnasium[box2d], so the
# whole module (including the synthetic-track tests) needs Box2D.  It runs in
# the integration-tests.yml ``car-racing`` job, which installs it.
pytest.importorskip("Box2D", reason="gymnasium[box2d] not installed", exc_type=ImportError)
pytest.importorskip("pygame", reason="gymnasium[box2d] not installed", exc_type=ImportError)

from gymnasium.envs.box2d import car_racing

from framework.obs_fingerprint import check_or_record_obs_fingerprint, write_obs_fingerprint
from framework.obs_spec import ObsDim, ObsSpec
from games.car_racing.adapter import make_adapter
from games.car_racing.env import CarRacingEnv
from games.car_racing.obs_spec import (
    CAR_RACING_OBS_SPEC,
    CHECKPOINT_SPACING,
    IO_ENCODING,
    build_car_racing_obs_spec_from_steps,
)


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


def _lat_columns() -> list[int]:
    return [CAR_RACING_OBS_SPEC.names.index(f"lookahead_{s}_lat") for s in (5, 15, 30)]


class TestLookaheadScale(unittest.TestCase):
    """``lookahead_{s}_lat`` is scaled by the distance ``s`` checkpoints ahead (issue #716)."""

    @classmethod
    def setUpClass(cls):
        from games.car_racing.env import make_env

        cls.env = make_env(tempfile.mkdtemp())

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_scales_follow_the_lookahead_distance(self):
        self.assertAlmostEqual(CHECKPOINT_SPACING, car_racing.TRACK_DETAIL_STEP)
        self.assertEqual(CAR_RACING_OBS_SPEC.scales[_lat_columns()].tolist(), [17.5, 52.5, 105.0])
        custom = build_car_racing_obs_spec_from_steps([10, 40])
        self.assertEqual(custom.scales[custom.names.index("lookahead_40_lat")], 140.0)

    def _bend_lat(self, turn: int) -> np.ndarray:
        """Lookahead lats at the start of an arc; *turn* is +1 for left, -1 for right."""
        beta = turn * 0.03 * np.arange(60)
        xy = np.cumsum(CHECKPOINT_SPACING * np.stack([-np.sin(beta), np.cos(beta)], axis=1), axis=0)
        env = CarRacingEnv.__new__(CarRacingEnv)
        env._track_xy, env._track_beta, env._lookahead_steps = xy, beta, [5, 15, 30]
        return np.array([lat for lat, _ in env._track_features(xy[0], beta[0])[3]])

    def test_left_and_right_bends_mirror_each_other(self):
        left, right = self._bend_lat(+1), self._bend_lat(-1)
        self.assertTrue((left < 0).all(), left)
        np.testing.assert_allclose(right, -left, atol=1e-9)

    def test_sign_follows_the_bend_on_a_generated_track(self):
        self.env.reset(seed=3)
        beta, xy = self.env._track_beta, self.env._track_xy
        heading = np.unwrap(beta)
        turn = heading[15:] - heading[:-15]  # > 0: the road turns left over the next 15 checkpoints
        for i, sign in ((int(np.argmax(turn)), -1.0), (int(np.argmin(turn)), 1.0)):
            self.assertGreater(abs(turn[i]), 0.5)
            lat = self.env._track_features(xy[i], beta[i])[3][1][0]
            self.assertGreater(sign * lat, 5.0)

    def test_centreline_values_stay_within_the_scale_and_take_both_signs(self):
        rows = []
        for seed in range(5):
            self.env.reset(seed=seed)
            for xy, beta in zip(self.env._track_xy, self.env._track_beta):
                rows.append([lat for lat, _ in self.env._track_features(xy, beta)[3]])
        scaled = np.array(rows) / CAR_RACING_OBS_SPEC.scales[_lat_columns()]
        self.assertLess(np.abs(scaled).max(), 1.05)
        self.assertTrue((scaled.max(axis=0) > 0.1).all(), scaled.max(axis=0))
        self.assertTrue((scaled.min(axis=0) < -0.15).all(), scaled.min(axis=0))
        # Not so large a scale that the features vanish.
        self.assertTrue((np.abs(scaled).max(axis=0) > 0.6).all())

    def test_seeded_drive_stays_within_the_scale(self):
        """A driver aiming at the centreline, 600 steps of one track."""
        obs, _ = self.env.reset(seed=0)
        rows = []
        for _ in range(600):
            car = self.env._env.unwrapped.car
            pos, angle = np.array(car.hull.position), car.hull.angle
            nearest = int(np.argmin(((self.env._track_xy - pos) ** 2).sum(axis=1)))
            to = self.env._track_xy[(nearest + 5) % len(self.env._track_xy)] - pos
            error = np.arctan2(to @ [np.cos(angle), np.sin(angle)], to @ [-np.sin(angle), np.cos(angle)])
            action = [np.clip(2 * error, -1, 1), 0.3 if obs[0] < 30 else 0.0, 0.2 if obs[0] > 40 else 0.0]
            obs, _reward, terminated, truncated, _ = self.env.step(np.array(action, dtype=np.float32))
            self.assertFalse(terminated or truncated)
            rows.append(obs)
        scaled = (np.array(rows) / CAR_RACING_OBS_SPEC.scales)[:, _lat_columns()]
        self.assertLess(np.abs(scaled).max(), 1.0)
        self.assertTrue((scaled.max(axis=0) > 0.03).all(), scaled.max(axis=0))
        self.assertTrue((scaled.min(axis=0) < -0.08).all(), scaled.min(axis=0))


class TestOldWeightsRefused(unittest.TestCase):
    def test_weights_saved_with_the_old_scale_are_refused_then_discarded(self):
        folder = Path(tempfile.mkdtemp())
        weights = folder / "policy_weights.yaml"
        spec = make_adapter().build_game_spec(
            "x", str(folder), str(weights), str(folder / "reward_config.yaml"), {"in_game_episode_s": 1.0}, None
        )
        self.assertEqual(spec.io_encoding, IO_ENCODING)
        weights.write_text("old: 1\n")
        old = ObsSpec(
            [ObsDim(d.name, 5.0 if d.name.endswith("_lat") else d.scale, d.description) for d in spec.obs_spec.dims]
        )
        write_obs_fingerprint(str(weights), old)
        with self.assertRaisesRegex(ValueError, "encodes observations"):
            check_or_record_obs_fingerprint(str(weights), spec.obs_spec, io_encoding=spec.io_encoding)
        self.assertTrue(weights.exists())

        check_or_record_obs_fingerprint(str(weights), spec.obs_spec, io_encoding=spec.io_encoding, re_initialize=True)
        self.assertFalse(weights.exists())
        self.assertEqual(len(list(folder.glob("discarded/*/policy_weights.yaml"))), 1)


if __name__ == "__main__":
    unittest.main()
