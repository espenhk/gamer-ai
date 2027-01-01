"""Tests for the TORCS client observation/action mapping.

These tests validate the client's data transformation logic without
requiring TORCS to be installed.
"""

import sys
import tempfile
import unittest
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from framework.obs_fingerprint import check_or_record_obs_fingerprint, read_io_encoding, write_obs_fingerprint
from framework.run_config import RunConfig
from framework.training import train_rl
from games.torcs.adapter import TorcsAdapter
from games.torcs.client import TorcsClient
from games.torcs.obs_spec import BASE_OBS_DIM


def _raw(**kwargs) -> dict:
    """A parsed SCR sensor message, as snakeoil leaves it in ``client.S.d``."""
    raw = {
        "speedX": 90.0,  # km/h
        "trackPos": 0.0,
        "angle": 0.1,
        "distRaced": 500.0,
        "rpm": 3000.0,
        "wheelSpinVel": [10.0, 10.0, 10.0, 10.0],
        "track": [0.0] * 19,
    }
    raw.update(kwargs)
    return raw


class TestTorcsClientFlattenObs(unittest.TestCase):
    """Test the observation flattening logic."""

    def setUp(self):
        self.client = TorcsClient.__new__(TorcsClient)

    def test_output_shape(self):
        obs = self.client._flatten_obs(_raw())
        self.assertEqual(obs.shape, (BASE_OBS_DIM,))
        self.assertEqual(obs.dtype, np.float32)

    def test_speed_conversion(self):
        obs = self.client._flatten_obs(_raw(speedX=180.0))
        self.assertAlmostEqual(obs[0], 50.0, places=4)  # 180 km/h in m/s

    def test_lateral_offset(self):
        obs = self.client._flatten_obs(_raw(trackPos=0.5))
        # trackPos ∈ [-1, 1], multiplied by 5 → lateral_offset = 2.5
        self.assertAlmostEqual(obs[1], 2.5, places=1)

    def test_angle(self):
        obs = self.client._flatten_obs(_raw(angle=0.3))
        self.assertAlmostEqual(obs[2], 0.3, places=3)

    def test_progress(self):
        obs = self.client._flatten_obs(_raw(distRaced=1000.0, trackLength=5000.0))
        self.assertAlmostEqual(obs[3], 0.2, places=3)

    def test_progress_without_a_track_length_is_zero(self):
        # SCR sends none; distRaced % 1.0 would "finish" a lap every metre.
        obs = self.client._flatten_obs(_raw(distRaced=1000.7))
        self.assertEqual(obs[3], 0.0)

    def test_rpm(self):
        obs = self.client._flatten_obs(_raw(rpm=5000.0))
        self.assertAlmostEqual(obs[4], 5000.0, places=1)

    def test_wheel_spin(self):
        ws = np.array([1.0, 2.0, 3.0, 4.0])
        obs = self.client._flatten_obs(_raw(wheelSpinVel=ws))
        np.testing.assert_array_almost_equal(obs[5:9], ws)

    def test_track_position(self):
        obs = self.client._flatten_obs(_raw(trackPos=-0.3))
        self.assertAlmostEqual(obs[18], -0.3, places=3)


_RAW = _raw(
    speedX=180.0,
    trackPos=0.5,
    angle=0.3,
    rpm=5000.0,
    wheelSpinVel=[20.0, 40.0, 60.0, 80.0],
    track=[10.0 * (i + 1) for i in range(19)],
)


class _FakeGymTorcsEnv:
    """The parts of upstream ``gym_torcs.TorcsEnv`` (ugo-nama-kun/gym_torcs,
    ``gym_torcs.py``) that the client uses: the constructor, ``reset(relaunch)``,
    ``step(u)``, ``end()``, the raw dict ``client.S.d`` (``snakeoil3_gym.py``,
    ``ServerState``) and the scaled namedtuple of ``make_observaton``.

    As upstream: ``reset`` builds a client that exits on extra command-line
    arguments (``Client.parse_the_command_line``), ``step`` copies only steer and
    accel into ``client.R.d``, and the message is clipped (``clip_to_limits``)
    into ``sent``.
    """

    def __init__(self, vision=False, throttle=False, gear_change=False):
        self.raw = dict(_RAW)

    def reset(self, relaunch=False):
        if sys.argv[1:]:
            raise SystemExit(-1)  # "Superflous input?"
        self.client = SimpleNamespace(
            S=SimpleNamespace(d=self.raw), R=SimpleNamespace(d={"steer": 0.0, "accel": 0.2, "brake": 0.0})
        )
        return self._observation()

    def step(self, u):
        message = self.client.R.d
        message["steer"], message["accel"] = float(u[0]), float(u[1])
        limits = {"steer": (-1.0, 1.0), "accel": (0.0, 1.0), "brake": (0.0, 1.0)}
        self.sent = {k: float(np.clip(message[k], *limits[k])) for k in limits}
        return self._observation(), 1.0, False, {}

    def end(self):
        pass

    def _observation(self):
        scaled = {
            "focus": np.zeros(5),
            "speedX": np.float32(self.raw["speedX"]) / 50,
            "speedY": np.float32(0.0),
            "speedZ": np.float32(0.0),
            "opponents": np.ones(36),
            "rpm": np.float32(self.raw["rpm"]),
            "track": np.array(self.raw["track"], dtype=np.float32) / 200.0,
            "wheelSpinVel": np.array(self.raw["wheelSpinVel"], dtype=np.float32),
        }
        return namedtuple("Observaion", scaled)(**scaled)


def _spec(path):
    return TorcsAdapter().build_game_spec(
        "run",
        str(path),
        str(path / "policy_weights.yaml"),
        str(path / "reward_config.yaml"),
        {"in_game_episode_s": 60.0},
        None,
    )


@mock.patch.dict(sys.modules, {"gym_torcs": SimpleNamespace(TorcsEnv=_FakeGymTorcsEnv)})
class TestTorcsPolicyFacingObservation(unittest.TestCase):
    """Each feature reaches the policy as raw value / ObsSpec scale, once (issue #689)."""

    def test_every_feature_is_scaled_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec = _spec(Path(tmp))
            env = spec.make_env_fn()
        expected = np.array(
            [
                180.0 / 3.6 / 50.0,  # speed_ms
                0.5 * 5.0 / 5.0,  # lateral_offset_m
                0.3 / 3.14159,  # yaw_error_rad
                0.0,  # track_progress
                5000.0 / 10000.0,  # rpm
                *[v / 200.0 for v in (20.0, 40.0, 60.0, 80.0)],  # wheel spin
                *[10.0 * (i + 1) / 200.0 for i in (0, 3, 6, 8, 9, 10, 12, 15, 18)],  # track edges
                0.5,  # track_position
            ],
            dtype=np.float32,
        )
        first, _ = env.reset()
        np.testing.assert_allclose(first / spec.obs_spec.scales, expected, rtol=1e-6)
        stepped = env.step(np.array([0.0, 1.0, 0.0], dtype=np.float32))
        np.testing.assert_allclose(stepped[0] / spec.obs_spec.scales, expected, rtol=1e-6)
        self.assertAlmostEqual(stepped[4]["speed_ms"], 50.0, places=4)
        env.close()

    def test_brake_and_throttle_reach_the_message(self):
        client = TorcsClient()
        client.reset()
        for action, accel, brake in [
            ([0.5, 0.0, 1.0], 0.0, 1.0),
            ([0.5, 0.0, 0.5], 0.0, 0.5),
            ([0.5, 1.0, 0.0], 1.0, 0.0),  # the brake is released again
            ([0.5, 0.8, 0.3], 0.5, 0.0),
        ]:
            client.step(np.array(action, dtype=np.float32))
            sent = client._torcs_env.sent
            self.assertAlmostEqual(sent["accel"], accel, places=6, msg=action)
            self.assertAlmostEqual(sent["brake"], brake, places=6, msg=action)
            self.assertEqual(sent["steer"], 0.5)

    def test_resets_hide_the_command_line_of_main_py(self):
        argv = ["main.py", "my_torcs_run", "--game", "torcs"]
        with mock.patch.object(sys, "argv", list(argv)):
            client = TorcsClient()
            client.reset()
            client.reset(relaunch=True)
            self.assertEqual(sys.argv, argv)
            with mock.patch.object(_FakeGymTorcsEnv, "reset", side_effect=OSError), self.assertRaises(OSError):
                client.reset()
            self.assertEqual(sys.argv, argv)

    def test_saved_policy_from_before_the_change_is_refused_before_anything_is_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            spec = _spec(path)
            weights = Path(spec.weights_file)
            weights.write_text("steer_weights: {}\n")
            write_obs_fingerprint(spec.weights_file, spec.obs_spec)  # what an older version wrote
            before = {p.name: p.read_bytes() for p in path.iterdir()}
            config = RunConfig.from_training_params(
                {
                    "speed": 1.0,
                    "in_game_episode_s": 60.0,
                    "n_sims": 1,
                    "mutation_scale": 0.05,
                    "policy_type": "genetic",
                }
            )
            with self.assertRaisesRegex(ValueError, "torcs-raw-sensors"):
                train_rl(spec, config, no_interrupt=True)
            self.assertEqual({p.name: p.read_bytes() for p in path.iterdir()}, before)
            # --re-initialize starts over and tags the new record.
            check_or_record_obs_fingerprint(
                spec.weights_file, spec.obs_spec, re_initialize=True, io_encoding=spec.io_encoding
            )
            self.assertFalse(weights.exists())
            self.assertEqual(read_io_encoding(spec.weights_file), "torcs-raw-sensors")


class TestTorcsClientMapAction(unittest.TestCase):
    """Test the action mapping logic."""

    def test_full_throttle_straight(self):
        action = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        result = TorcsClient._map_action(action)
        self.assertAlmostEqual(result[0], 0.0)  # steer
        self.assertAlmostEqual(result[1], 1.0)  # net accel

    def test_full_brake(self):
        action = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        result = TorcsClient._map_action(action)
        self.assertAlmostEqual(result[0], 0.0)
        self.assertAlmostEqual(result[1], -1.0)  # net accel = 0 - 1

    def test_steer_clipped(self):
        action = np.array([2.0, 0.5, 0.0], dtype=np.float32)
        result = TorcsClient._map_action(action)
        self.assertAlmostEqual(result[0], 1.0)  # clipped to 1

    def test_combined_accel_brake(self):
        action = np.array([0.0, 0.8, 0.3], dtype=np.float32)
        result = TorcsClient._map_action(action)
        self.assertAlmostEqual(result[1], 0.5)  # 0.8 - 0.3


if __name__ == "__main__":
    unittest.main()
