"""Regression tests: the probe floor must be measured at the cold-start length.

The probe phase runs at ``probe_s`` (shorter than ``in_game_episode_s``) while
``_cold_start_search`` runs at the full length.  The fake env below returns a
reward proportional to the current episode length, so comparing a full-length
cold-start reward against a probe-length floor is wrong in either direction.
"""

import os
import tempfile
import unittest

import numpy as np

from framework.run_config import ProbeAction
from framework.training import ProbePhaseResult, _cold_start_search, _run_probes
from games.tmnf.obs_spec import BASE_OBS_DIM, TMNF_OBS_SPEC

FULL_S = 100.0
PROBE_S = 15.0
HEADS = ["steer", "accel", "brake"]


class _LengthEnv:
    """Single-step episodes; reward = sign * limit.  ``limit=None``: no adjustable limit."""

    def __init__(self, limit=FULL_S, sign=1.0) -> None:
        self._limit = limit
        self._sign = sign
        self.limits_seen: list = []

    def reset(self):
        return np.zeros(BASE_OBS_DIM, dtype=np.float32), {}

    def step(self, action):
        self.limits_seen.append(self._limit)
        scale = 1.0 if self._limit is None else self._limit
        info = {"track_progress": 0.5, "laps_completed": 0, "pos_x": 0.0, "pos_z": 0.0}
        return np.zeros(BASE_OBS_DIM, dtype=np.float32), self._sign * scale, True, False, info

    def get_episode_time_limit(self):
        return self._limit

    def set_episode_time_limit(self, value):
        if self._limit is not None:
            self._limit = value


ACTIONS = [ProbeAction(np.array([0.0, 1.0, 0.0], dtype=np.float32), "accel")]


class TestProbeFloorLength(unittest.TestCase):
    def test_floor_remeasured_at_full_length(self):
        env = _LengthEnv()
        res = _run_probes(env, ACTIONS, PROBE_S, 1.0)
        self.assertEqual(res.best_reward, PROBE_S)
        self.assertEqual(res.full_length_reward, FULL_S)
        self.assertEqual(res.floor_reward, FULL_S)
        # 1 probe at probe length + 1 re-measure at full length; limit restored.
        self.assertEqual(env.limits_seen, [PROBE_S, FULL_S])
        self.assertEqual(env.get_episode_time_limit(), FULL_S)

    def test_no_adjustable_limit_unchanged(self):
        env = _LengthEnv(limit=None)
        res = _run_probes(env, ACTIONS, PROBE_S, 1.0)
        self.assertEqual(len(env.limits_seen), len(ACTIONS))  # no extra episode
        self.assertIsNone(res.full_length_reward)
        self.assertEqual(res.floor_reward, res.best_reward)

    def test_probe_length_equal_to_full_length_skips_remeasure(self):
        env = _LengthEnv(limit=PROBE_S)
        res = _run_probes(env, ACTIONS, PROBE_S, 1.0)
        self.assertEqual(len(env.limits_seen), len(ACTIONS))
        self.assertIsNone(res.full_length_reward)

    def test_old_result_shape_still_constructs(self):
        res = ProbePhaseResult(best_reward=1.0, probe_results=[])
        self.assertEqual(res.floor_reward, 1.0)


class TestColdStartFloorComparison(unittest.TestCase):
    def _cold(self, env, floor):
        with tempfile.TemporaryDirectory() as d:
            return _cold_start_search(
                env,
                TMNF_OBS_SPEC,
                HEADS,
                floor,
                os.path.join(d, "w.yaml"),
                0.05,
                n_restarts=3,
                sims_per_restart=2,
            )

    def test_positive_reward_no_false_early_stop(self):
        """Every policy scores +FULL_S: nothing beats a like-for-like floor of FULL_S."""
        env = _LengthEnv()
        probe = _run_probes(env, ACTIONS, PROBE_S, 1.0)
        # Old behaviour compared against the probe-length floor (15) and stopped at restart 1.
        old = self._cold(_LengthEnv(), probe.best_reward)
        self.assertEqual(len(old.restart_results), 1)
        new = self._cold(_LengthEnv(), probe.floor_reward)
        self.assertEqual(len(new.restart_results), 3)
        self.assertFalse(any(r.beat_probe_floor for r in new.restart_results))

    def test_negative_reward_floor_comparable(self):
        env = _LengthEnv(sign=-1.0)
        probe = _run_probes(env, ACTIONS, PROBE_S, 1.0)
        self.assertEqual(probe.best_reward, -PROBE_S)
        self.assertEqual(probe.floor_reward, -FULL_S)
        # Old floor (-15) could never be beaten by a -100 cold-start; the new one is level.
        self.assertEqual(len(self._cold(_LengthEnv(sign=-1.0), probe.floor_reward).restart_results), 3)


if __name__ == "__main__":
    unittest.main()
