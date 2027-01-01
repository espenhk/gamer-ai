"""Per-episode weight snapshots stay bounded for large networks (issue #714).

Runs the q-learning loop with ``sc2_neural_dqn`` and ``sc2_reinforce`` of the
size used on MoveToBeacon over a fake environment; PySC2 is not needed.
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
from games.sc2.sc2_policies import SC2LSTMEvolutionPolicy, SC2NeuralDQNPolicy, SC2REINFORCEPolicy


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


def _reinforce(**kw) -> SC2REINFORCEPolicy:
    return SC2REINFORCEPolicy(SC2_MINIGAME_OBS_SPEC, **{"hidden_sizes": [32, 32], "seed": 1, **kw})


def _run(policy, env, directory: str, done: int, upto: int):
    """Episodes ``done + 1 .. upto`` of the q-learning loop under a run budget."""
    budget = RunBudget(os.path.join(directory, "progress.json"), stop_at=upto)
    budget.done = done
    # The champion file is not under test and takes seconds to write at this size.
    policy.save, save = (lambda path: None), policy.save
    try:
        with patch("framework.training._print_episode_summary"):
            weights_file = os.path.join(directory, "policy_weights.yaml")
            return _greedy_loop_q_learning(env, policy, 10_000, weights_file, budget=budget).greedy_sims
    finally:
        policy.save = save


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
        cls.runs = {}
        for make in (_policy, _reinforce):
            policy = make()
            cls.runs[policy.POLICY_TYPE] = _run(policy, _Env(), cls.tmp.name, 0, cls.EPISODES)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_no_record_keeps_the_weights(self):
        for name, sims in self.runs.items():
            with self.subTest(name):
                self.assertEqual(len(sims), self.EPISODES)
                self.assertTrue(all(s.weights is None for s in sims))

    def test_chunk_data_for_500_episodes_is_under_one_megabyte(self):
        for name, sims in self.runs.items():
            with self.subTest(name):
                path = save_experiment_data_json(_data(sims, self.tmp.name), self.tmp.name, "chunk_data.json")
                self.assertLess(os.path.getsize(path), 1_000_000)

    def test_analytics_run_and_the_data_loads_back(self):
        from games.sc2.analytics import save_experiment_results

        with tempfile.TemporaryDirectory() as out:
            data = _data(self.runs["sc2_neural_dqn"][:20], out)
            results = os.path.join(out, "results")
            save_experiment_results(data, results)
            save_experiment_data_json(data, results)
            loaded = load_experiment_data(out)
        self.assertEqual(len(loaded.greedy_sims), 20)
        self.assertIsNone(loaded.greedy_sims[0].weights)

    def test_sc2_lstm_record_holds_no_network(self):
        # Runs through the CMA-ES loop; its to_cfg() is only the search settings.
        self.assertIsNotNone(_sim_weights(SC2LSTMEvolutionPolicy(SC2_MINIGAME_OBS_SPEC, hidden_size=32).to_cfg()))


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
    """A budgeted chunk continued in a new process trains exactly like an uninterrupted run."""

    _DQN = dict(hidden_sizes=[8], replay_buffer_size=64, batch_size=8, min_replay_size=8, epsilon_decay_steps=100)

    def _resume_matches_uninterrupted(self, make):
        with tempfile.TemporaryDirectory() as tmp:
            whole, env = make(), _Env(steps=10)
            _run(whole, env, tmp, 0, 6)

            first, env = make(), _Env(steps=10)
            _run(first, env, tmp, 0, 3)
            weights_file = resume_weights_path(os.path.join(tmp, "policy_weights.yaml"))
            _save_resume_state(first, weights_file, weights=True)
            resumed = type(first)._construct_or_resume(
                obs_spec=SC2_MINIGAME_OBS_SPEC,
                head_names=[],
                discrete_actions=None,
                weights_file=weights_file,
                policy_params={},
                re_initialize=False,
            )
            self.assertIsNot(resumed, first)
            resumed._rng = first._rng  # the random stream is not saved
            _run(resumed, env, tmp, 3, 6)
        return whole, resumed

    def test_sc2_neural_dqn(self):
        whole, resumed = self._resume_matches_uninterrupted(lambda: _policy(**self._DQN))
        self.assertEqual(resumed._total_steps, 60)
        self.assertEqual(resumed._grad_steps, whole._grad_steps)
        self.assertAlmostEqual(resumed._eps, whole._eps, places=6)  # saved as float32
        self.assertEqual(len(resumed._replay), len(whole._replay))
        for name in ("weights", "biases"):
            for net in ("_online", "_target"):
                for a, b in zip(getattr(whole, net)[name], getattr(resumed, net)[name]):
                    np.testing.assert_array_equal(a, b)

    def test_sc2_reinforce(self):
        whole, resumed = self._resume_matches_uninterrupted(lambda: _reinforce(hidden_sizes=[8]))
        self.assertEqual(resumed._baseline_val, whole._baseline_val)
        for name in ("_fn_w", "_sp_w", "_value_w", "_value_a", "_value_b"):
            np.testing.assert_array_equal(getattr(resumed, name), getattr(whole, name), err_msg=name)
        for a, b in zip(resumed._trunk_w, whole._trunk_w):
            np.testing.assert_array_equal(a, b)

    def test_each_replay_array_is_read_once(self):
        # Reading inside the per-transition loop made loading quadratic.
        with tempfile.TemporaryDirectory() as tmp:
            state = os.path.join(tmp, "trainer_state.npz")
            policy = _policy(**self._DQN)
            _run(policy, _Env(steps=10), tmp, 0, 3)
            policy.save_trainer_state(state)
            reads: list[str] = []
            npz = np.lib.npyio.NpzFile
            getitem = npz.__getitem__

            def counting(archive, key):
                reads.append(key)
                return getitem(archive, key)

            with patch.object(npz, "__getitem__", counting):
                loaded = _policy(**self._DQN)
                loaded.load_trainer_state(state)
        replay = [key for key in reads if key.startswith("replay_")]
        self.assertEqual(sorted(replay), sorted(set(replay)))
        for old, new in zip(policy._replay._buf, loaded._replay._buf, strict=True):
            for a, b in zip(old, new, strict=True):
                np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
