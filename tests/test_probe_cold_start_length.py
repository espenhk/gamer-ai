"""Regression tests: the probe floor must be measured at the cold-start length.

The probe phase runs at ``probe_s`` (shorter than ``in_game_episode_s``) while
``_cold_start_search`` runs at the full length.  The fake env below returns a
reward proportional to the current episode length, so comparing a full-length
cold-start reward against a probe-length floor is wrong in either direction.
"""

import os
import tempfile
import unittest
from unittest.mock import MagicMock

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

    def close(self):
        pass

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


class TestTrainRLWiring(unittest.TestCase):
    """``train_rl`` must hand the full-length floor to cold-start and the result."""

    def _run(self, env):
        """Return the full (unslimmed) ExperimentData handed to ``save_results_fn``."""
        from unittest.mock import patch

        from framework.run_config import GameSpec, ProbeSpec, RunConfig
        from framework.training import GreedyLoopResult, train_rl
        from games.tmnf.actions import DISCRETE_ACTIONS

        params = {
            "policy_type": "hill_climbing",
            "n_sims": 1,
            "speed": 1.0,
            "in_game_episode_s": FULL_S,
            "mutation_scale": 0.05,
            "mutation_share": 1.0,
            "adaptive_mutation": False,
            "patience": 0,
        }
        captured: list = []
        with tempfile.TemporaryDirectory() as d:
            game = GameSpec(
                experiment_name="probe_len",
                track="t",
                make_env_fn=lambda: env,
                obs_spec=TMNF_OBS_SPEC,
                head_names=HEADS,
                discrete_actions=DISCRETE_ACTIONS,
                weights_file=os.path.join(d, "w.yaml"),
                reward_config_file="",
                save_results_fn=lambda data, _results_dir: captured.append(data),
                game_name="tmnf",
            )
            probe = ProbeSpec(actions=ACTIONS, probe_in_game_s=PROBE_S, cold_start_restarts=3, cold_start_sims=2)
            with (
                patch("framework.training._greedy_loop") as loop,
                patch("framework.training._maybe_build_evaluator", return_value=None),
                patch("framework.training.make_live_monitor", return_value=None),
            ):
                loop.return_value = GreedyLoopResult(
                    policy=MagicMock(),
                    best_reward=0.0,
                    greedy_sims=[],
                    early_stopped=False,
                    early_stop_sim=None,
                )
                train_rl(game, RunConfig.from_training_params(params), probe=probe, no_interrupt=True)
        self.assertEqual(len(captured), 1)
        return captured[0]

    def test_floor_is_full_length_and_cold_start_runs_all_restarts(self):
        data = self._run(_LengthEnv())
        self.assertEqual(data.probe_floor, FULL_S)  # not PROBE_S
        self.assertEqual(len(data.cold_start_restarts), 3)  # no false stop after restart 1

    def test_no_adjustable_limit_unchanged(self):
        data = self._run(_LengthEnv(limit=None))
        # Both phases run at the same (unscaled) length: floor == probe reward == 1.0.
        self.assertEqual(data.probe_floor, 1.0)
        self.assertEqual(len(data.cold_start_restarts), 3)


class TestProbePlotLine(unittest.TestCase):
    def test_probe_plot_line_on_best_bar_cold_start_plot_uses_floor(self):
        import matplotlib

        matplotlib.use("Agg")
        from unittest.mock import patch

        import framework.analytics as an
        from framework.analytics import ColdStartRestartResult, ExperimentData, ProbeResult

        data = ExperimentData(
            experiment_name="x",
            probe_results=[
                ProbeResult(action_idx=0, action_name="a", reward=5.0, trace=None),
                ProbeResult(action_idx=1, action_name="b", reward=15.0, trace=None),
            ],
            cold_start_restarts=[ColdStartRestartResult(restart=1, sims=[], best_reward=90.0, beat_probe_floor=False)],
            greedy_sims=[],
            probe_floor=100.0,
            weights_file="",
            reward_config_file="",
            training_params={},
            timings={},
        )
        lines: list = []
        orig = an.plt.Axes.axhline

        def spy(self, y=0, *a, **k):
            lines.append((y, k.get("label")))
            return orig(self, y, *a, **k)

        with tempfile.TemporaryDirectory() as d, patch.object(an.plt.Axes, "axhline", spy):
            an.plot_probe_rewards(data, d)
            an.plot_cold_start_rewards(data, d)
        self.assertEqual(lines[0][0], 15.0)
        self.assertIn("best probe action", lines[0][1])
        self.assertEqual(lines[1][0], 100.0)
        self.assertIn("full length", lines[1][1])
        self.assertIn("full length", an._cold_start_table_md(data))


if __name__ == "__main__":
    unittest.main()
