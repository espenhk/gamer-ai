"""Per-episode weight snapshots stay bounded for large networks (issue #714).

Runs the q-learning loop with an ``sc2_neural_dqn`` of the size used on
MoveToBeacon over a fake environment; PySC2 is not needed.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from framework.analytics import ExperimentData, GreedySimResult, load_experiment_data, save_experiment_data_json
from framework.run_budget import RunBudget
from framework.training import (
    MAX_SIM_WEIGHT_VALUES,
    _greedy_loop_q_learning,
    _save_resume_state,
    _sim_weights,
    resume_weights_path,
)
from games.sc2.obs_spec import SC2_MINIGAME_OBS_SPEC
from games.sc2.sc2_policies import SC2NeuralDQNPolicy


class _Env:
    """Fixed-length episodes with random observations."""

    def __init__(self, steps: int = 4) -> None:
        self._rng = np.random.default_rng(0)
        self._steps = steps
        self._t = 0

    def get_episode_time_limit(self):
        return None

    def _obs(self) -> np.ndarray:
        return self._rng.random(SC2_MINIGAME_OBS_SPEC.dim).astype(np.float32)

    def reset(self):
        self._t = 0
        return self._obs(), {"available_fn_ids": {0, 1, 2}}

    def step(self, action):
        self._t += 1
        return self._obs(), 0.0, False, self._t >= self._steps, {"available_fn_ids": {0, 1, 2}}


def _policy(**kw) -> SC2NeuralDQNPolicy:
    defaults = dict(
        obs_spec=SC2_MINIGAME_OBS_SPEC,
        hidden_sizes=[32, 32],
        replay_buffer_size=16,
        min_replay_size=10**9,
        seed=1,
    )
    return SC2NeuralDQNPolicy(**{**defaults, **kw})


def _data(sims, policy_dir: str) -> ExperimentData:
    return ExperimentData(
        experiment_name="large",
        probe_results=[],
        cold_start_restarts=[],
        greedy_sims=sims,
        probe_floor=None,
        weights_file=os.path.join(policy_dir, "policy_weights.yaml"),
        reward_config_file=os.path.join(policy_dir, "reward_config.yaml"),
        training_params={},
        timings={"start": "-", "end": "-", "total_s": 1.0, "greedy_s": 1.0},
        track="MoveToBeacon",
    )


class TestSimWeights(unittest.TestCase):
    def test_small_cfg_is_kept_unchanged(self):
        cfg = {"policy_type": "x", "steer_weights": {f"o{i}": 0.5 for i in range(200)}}
        self.assertIs(_sim_weights(cfg), cfg)

    def test_limit_is_on_the_total_count_of_numbers(self):
        cfg = {"w": [[0.0] * 10 for _ in range(MAX_SIM_WEIGHT_VALUES // 10)]}
        self.assertIs(_sim_weights(cfg), cfg)
        self.assertIsNone(_sim_weights({**cfg, "extra": 1.0}))

    def test_large_arrays_are_dropped(self):
        self.assertIsNone(_sim_weights({"w": np.zeros(MAX_SIM_WEIGHT_VALUES + 1)}))
        self.assertIsNone(_sim_weights({"w": [0.0] * (MAX_SIM_WEIGHT_VALUES + 1)}))


class TestLargePolicyRun(unittest.TestCase):
    EPISODES = 500

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        policy = _policy()
        # The champion file is not under test and takes seconds to write at this size.
        policy.save = lambda path: None
        policy.save_trainer_state = lambda path: None
        with patch("framework.training._print_episode_summary"):
            cls.sims = _greedy_loop_q_learning(
                _Env(), policy, cls.EPISODES, os.path.join(cls.tmp.name, "policy_weights.yaml")
            ).greedy_sims

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_no_record_keeps_the_weights(self):
        self.assertEqual(len(self.sims), self.EPISODES)
        self.assertTrue(all(s.weights is None for s in self.sims))

    def test_chunk_data_for_500_episodes_is_under_one_megabyte(self):
        path = save_experiment_data_json(_data(self.sims, self.tmp.name), self.tmp.name, "chunk_data.json")
        self.assertLess(os.path.getsize(path), 1_000_000)

    def test_analytics_run_and_the_data_loads_back(self):
        from games.sc2.analytics import save_experiment_results

        with tempfile.TemporaryDirectory() as out:
            data = _data(self.sims[:20], out)
            results = os.path.join(out, "results")
            save_experiment_results(data, results)
            save_experiment_data_json(data, results)
            loaded = load_experiment_data(out)
        self.assertEqual(len(loaded.greedy_sims), 20)
        self.assertIsNone(loaded.greedy_sims[0].weights)


class TestWeightEvolutionPlot(unittest.TestCase):
    def test_skipped_with_one_log_line(self):
        from games.tmnf import analytics as tmnf
        from games.torcs import analytics as torcs

        sims = [
            GreedySimResult(sim=i, reward=0.0, improved=False, throttle_counts=[0, 0, 0], total_steps=1) for i in (1, 2)
        ]
        for module in (tmnf, torcs):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as out:
                with self.assertLogs(module.logger, "INFO") as logs:
                    module.plot_weight_evolution(_data(sims, out), out)
                self.assertEqual(len(logs.records), 1)
                self.assertEqual(os.listdir(out), [])

    def test_old_data_with_large_weights_still_loads(self):
        record = {
            "sim": 1,
            "reward": 1.0,
            "improved": True,
            "throttle_counts": [0, 0, 0],
            "total_steps": 1,
            "weights": {"online_weights": [[0.0] * (MAX_SIM_WEIGHT_VALUES + 1)]},
        }
        sim = GreedySimResult.from_dict(json.loads(json.dumps(record)))
        self.assertEqual(len(sim.weights["online_weights"][0]), MAX_SIM_WEIGHT_VALUES + 1)


class TestResume(unittest.TestCase):
    """What a budgeted ``sc2_neural_dqn`` chunk restores in the next one."""

    _PARAMS = dict(hidden_sizes=[8], replay_buffer_size=64, batch_size=8, min_replay_size=8, epsilon_decay_steps=100)

    def _train(self, policy, weights_file: str, done: int, upto: int) -> None:
        budget = RunBudget(os.path.join(os.path.dirname(weights_file), "progress.json"), stop_at=upto)
        budget.done = done
        with patch("framework.training._print_episode_summary"):
            _greedy_loop_q_learning(_Env(steps=10), policy, 100, weights_file, budget=budget)

    def test_training_continues_where_it_stopped(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights_file = os.path.join(tmp, "policy_weights.yaml")
            first = _policy(**self._PARAMS)
            self._train(first, weights_file, 0, 3)
            _save_resume_state(first, resume_weights_path(weights_file), weights=True)

            resumed = SC2NeuralDQNPolicy._construct_or_resume(
                obs_spec=SC2_MINIGAME_OBS_SPEC,
                head_names=[],
                discrete_actions=None,
                weights_file=resume_weights_path(weights_file),
                policy_params={},
                re_initialize=False,
            )
            self.assertEqual(resumed._total_steps, first._total_steps)
            self.assertEqual(resumed._grad_steps, first._grad_steps)
            self.assertAlmostEqual(resumed._eps, first._eps)
            self.assertEqual(len(resumed._replay), len(first._replay))
            for old, new in zip(first._replay._buf, resumed._replay._buf):
                for a, b in zip(old, new):
                    np.testing.assert_array_equal(a, b)

            before = [w.copy() for w in resumed._online["weights"]]
            eps, steps = resumed._eps, resumed._total_steps
            self._train(resumed, weights_file, 3, 6)
            self.assertEqual(resumed._total_steps, steps + 30)
            self.assertLess(resumed._eps, eps)
            self.assertFalse(all(np.array_equal(a, b) for a, b in zip(before, resumed._online["weights"])))

    def test_each_replay_array_is_read_once(self):
        # Reading inside the per-transition loop made loading quadratic.
        with tempfile.TemporaryDirectory() as tmp:
            state = os.path.join(tmp, "trainer_state.npz")
            policy = _policy(**self._PARAMS)
            self._train(policy, os.path.join(tmp, "policy_weights.yaml"), 0, 3)
            policy.save_trainer_state(state)
            reads: list[str] = []
            npz = np.lib.npyio.NpzFile
            getitem = npz.__getitem__

            def counting(archive, key):
                reads.append(key)
                return getitem(archive, key)

            with patch.object(npz, "__getitem__", counting):
                _policy(**self._PARAMS).load_trainer_state(state)
        replay = [key for key in reads if key.startswith("replay_")]
        self.assertEqual(sorted(replay), sorted(set(replay)))


if __name__ == "__main__":
    unittest.main()
