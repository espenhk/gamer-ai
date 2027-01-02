"""Evaluation is greedy: ``set_evaluation`` switches exploration off (issue #666).

No game binaries: envs are fakes, and the SB3 model is a stub.
"""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import yaml

from framework.dqn import DQNPolicy
from framework.obs_spec import ObsDim, ObsSpec
from framework.policies import POLICY_REGISTRY, EpsilonGreedyPolicy, UCBQPolicy, start_evaluation

_SPEC = ObsSpec([ObsDim("a", 1.0, "a"), ObsDim("b", 1.0, "b")])
_ACTIONS = np.arange(5, dtype=np.float32).reshape(-1, 1)
_OBS = np.array([0.5, -0.5], dtype=np.float32)


def _actions(policy, obs=_OBS, n: int = 200) -> set[int]:
    return {int(policy(obs)[0]) for _ in range(n)}


def _dqn(mask: np.ndarray | None = None) -> DQNPolicy:
    mask_fn = None if mask is None else (lambda info: mask)
    policy = DQNPolicy(
        _SPEC,
        _ACTIONS,
        hidden_sizes=[4],
        min_replay_size=1,
        batch_size=1,
        epsilon_start=1.0,
        epsilon_end=1.0,
        available_actions_fn=mask_fn,
        seed=0,
    )
    if mask is not None:
        # The mask reaches the policy through update(), as in the training loop.
        policy._cached_mask = mask
    return policy


def _best_action(policy: DQNPolicy, mask: np.ndarray | None = None) -> int:
    q = policy._q_values(policy._online, _OBS / _SPEC.scales).copy()
    if mask is not None:
        q[~mask] = -np.inf
    return int(np.argmax(q))


class TestDQNEvaluation(unittest.TestCase):
    def test_greedy_although_the_saved_epsilon_is_one(self):
        for mask in (None, np.array([True, False, True, False, True])):
            with self.subTest(masked=mask is not None):
                policy = _dqn(mask)
                self.assertGreater(len(_actions(policy)), 1)  # training explores
                note = policy.set_evaluation()
                self.assertEqual(_actions(policy), {_best_action(policy, mask)})
                self.assertIn("greedy", note)
                self.assertIn("1.000", note)
                self.assertEqual(policy.to_cfg()["epsilon"], 1.0)

    def test_sc2_neural_dqn(self):
        from games.sc2.obs_spec import SC2_MINIGAME_OBS_SPEC
        from games.sc2.sc2_policies import SC2NeuralDQNPolicy

        policy = SC2NeuralDQNPolicy(SC2_MINIGAME_OBS_SPEC, hidden_sizes=[8], epsilon_end=1.0, seed=0)
        obs = np.ones(SC2_MINIGAME_OBS_SPEC.dim, dtype=np.float32)
        self.assertGreater(len({policy(obs).tobytes() for _ in range(100)}), 1)
        policy.set_evaluation()
        self.assertEqual(len({policy(obs).tobytes() for _ in range(100)}), 1)


class TestQTableEvaluation(unittest.TestCase):
    def test_epsilon_greedy(self):
        policy = EpsilonGreedyPolicy(_SPEC, _ACTIONS, epsilon=1.0, epsilon_min=0.0)
        policy.update(_OBS, _ACTIONS[3], 1.0, _OBS, True)
        self.assertGreater(len(_actions(policy)), 1)
        states = dict(policy._q_table)
        note = policy.set_evaluation()
        self.assertEqual(_actions(policy), {3})
        self.assertIn("1.000", note)

        # Nothing is learned: no update, no new state for an unseen observation, no decay.
        row = policy._q_table[next(iter(states))].copy()
        policy.update(_OBS, _ACTIONS[1], 100.0, _OBS, True)
        self.assertEqual(_actions(policy, np.array([9.0, 9.0], dtype=np.float32)), {0})
        policy.on_episode_end()
        self.assertEqual(list(policy._q_table), list(states))
        np.testing.assert_array_equal(policy._q_table[next(iter(states))], row)
        self.assertEqual(policy.to_cfg()["epsilon"], 1.0)

    def test_ucb_q_drops_the_bonus(self):
        policy = UCBQPolicy(_SPEC, _ACTIONS, c=100.0)
        unseen = np.array([9.0, 9.0], dtype=np.float32)
        self.assertGreater(len(_actions(policy, unseen)), 1)
        for _ in range(3):
            policy.update(_OBS, _ACTIONS[2], 1.0, _OBS, True)
        self.assertNotEqual(int(policy(_OBS)[0]), 2)  # the bonus prefers an untried action
        policy.set_evaluation()
        self.assertEqual(_actions(policy), {2})
        self.assertEqual(_actions(policy, unseen), {0})


class TestStochasticPoliciesSaySo(unittest.TestCase):
    def test_reinforce_samples_and_records_nothing(self):
        from framework.reinforce import REINFORCEPolicy

        policy = REINFORCEPolicy(_SPEC, lambda i: _ACTIONS[i], output_dim=len(_ACTIONS), seed=0)
        self.assertIn("sampled", start_evaluation(policy))
        self.assertGreater(len(_actions(policy)), 1)
        policy.update(_OBS, _ACTIONS[0], 1.0, _OBS, False)
        self.assertEqual((policy._ep_grads, policy._ep_rewards), ([], []))

    def test_sc2_lstm(self):
        from games.sc2.obs_spec import SC2_MINIGAME_OBS_SPEC
        from games.sc2.sc2_policies import SC2LSTMPolicy

        self.assertIn("sampled", start_evaluation(SC2LSTMPolicy(SC2_MINIGAME_OBS_SPEC, hidden_size=4)))


class _RecordingModel:
    """Stands in for an SB3 model: explores unless asked to be deterministic."""

    num_timesteps = 7

    def __init__(self) -> None:
        self.flags: list[bool] = []

    def predict(self, obs, state=None, episode_start=None, deterministic=False):
        self.flags.append(deterministic)
        return np.zeros(1, dtype=np.float32), state


class TestSB3Evaluation(unittest.TestCase):
    def test_every_sb3_policy_predicts_deterministically(self):
        from framework.sb3_policies import _SB3Policy

        classes = {name: cls for name, cls in POLICY_REGISTRY.items() if issubclass(cls, _SB3Policy)}
        self.assertIn("qr_dqn", classes)
        for name, cls in classes.items():
            with self.subTest(policy_type=name):
                policy = cls(obs_spec=_SPEC, discrete_actions=_ACTIONS, weights_file="unused.yaml", policy_params={})
                model = _RecordingModel()
                policy.set_model(model)
                self.assertIn("deterministic", start_evaluation(policy))
                policy.on_episode_start()
                policy(_OBS)
                policy(_OBS)
                self.assertEqual(model.flags, [True, True])

    def test_held_out_eval_states_the_action_selection(self):
        from framework.evaluate import load_saved_policy
        from framework.sb3_policies import QRDQNPolicy, _model_zip_path

        with tempfile.TemporaryDirectory() as d:
            weights_file = os.path.join(d, "policy_weights.yaml")
            open(_model_zip_path(weights_file), "wb").close()
            game_spec = SimpleNamespace(weights_file=weights_file, obs_spec=_SPEC, discrete_actions=_ACTIONS)
            algo = SimpleNamespace(load=lambda path, device: _RecordingModel())
            with patch.object(QRDQNPolicy, "_resolve_algo", return_value=algo):
                _, info = load_saved_policy(game_spec, "qr_dqn", {}, "best")
        self.assertIn("deterministic", info["action_selection"])


class _AtariEnv:
    """Three-step episodes on one constant observation; records the actions."""

    def __init__(self, obs: np.ndarray) -> None:
        self.obs = obs
        self.actions: list[int] = []
        self._steps = 0

    def reset(self, *, seed=None):
        self._steps = 0
        return self.obs, {}

    def step(self, action):
        self.actions.append(int(action[0]))
        self._steps += 1
        return self.obs, 0.0, self._steps >= 3, False, {}

    def close(self) -> None:
        pass


class TestAtariEval(unittest.TestCase):
    def test_saved_champions_play_greedily(self):
        from games.atari.actions import DISCRETE_ACTIONS
        from games.atari.adapter import AtariAdapter
        from games.atari.eval import eval_atari
        from games.atari.obs_spec import ATARI_OBS_SPEC

        for policy_type, params in (
            ("epsilon_greedy", {"epsilon": 1.0}),
            ("neural_dqn", {"epsilon_start": 1.0, "epsilon_end": 1.0, "hidden_sizes": [4]}),
            ("reinforce", {"hidden_sizes": [4]}),
        ):
            with self.subTest(policy_type=policy_type), tempfile.TemporaryDirectory() as d:
                weights_file = os.path.join(d, "policy_weights.yaml")
                saved = POLICY_REGISTRY[policy_type]._construct_or_resume(
                    obs_spec=ATARI_OBS_SPEC,
                    head_names=["action"],
                    discrete_actions=DISCRETE_ACTIONS,
                    weights_file=weights_file,
                    policy_params=params,
                    re_initialize=True,
                )
                saved.save(weights_file)
                with open(os.path.join(d, "training_params.yaml"), "w") as f:
                    yaml.safe_dump({"policy_type": policy_type, "policy_params": params}, f)
                env = _AtariEnv(np.ones(ATARI_OBS_SPEC.dim, dtype=np.float32))
                args = SimpleNamespace(track=None, num_episodes=10)
                with (
                    patch.object(AtariAdapter, "experiment_dir", return_value=d),
                    patch("games.atari.adapter.make_env", return_value=env),
                    patch("sys.stdout", new_callable=io.StringIO) as out,
                ):
                    eval_atari("x", args)
                if policy_type == "reinforce":
                    self.assertIn("Actions:  action sampled from the policy", out.getvalue())
                    continue
                self.assertEqual(len(set(env.actions)), 1)
                self.assertIn("Actions:  greedy (epsilon 0", out.getvalue())
                if policy_type == "epsilon_greedy":
                    self.assertIn("Unseen states: 30/30 steps (100%)", out.getvalue())


class TestSC2BenchmarkScore(unittest.TestCase):
    def test_score_file_states_the_action_selection(self):
        from games.sc2 import benchmark

        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "policy_weights.yaml"), "w").close()
            with open(os.path.join(d, "training_params.yaml"), "w") as f:
                yaml.safe_dump({"map_name": "MoveToBeacon", "policy_type": "sc2_neural_dqn"}, f)
            with (
                patch.object(benchmark, "_load_champion", return_value=_dqn()),
                patch.object(benchmark, "play_episode", return_value=1.0),
                patch("games.sc2.env.make_env"),
            ):
                benchmark.score_experiment(d, 2)
            with open(os.path.join(d, "results", benchmark.SCORE_FILE)) as f:
                self.assertIn("greedy (epsilon 0", json.load(f)["action_selection"])


if __name__ == "__main__":
    unittest.main()
