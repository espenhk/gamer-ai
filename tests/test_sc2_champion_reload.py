"""A saved SC2 champion reloads to the policy that was trained (issue #684).

PySC2 is not required.  Each policy is built the way training builds it, from a
config with a non-default agent race and non-default settings, trained a little,
saved and reloaded through the one loader of ``--eval``, ``--play`` and the
benchmark; both must then pick the same actions.
"""

import argparse
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import yaml

import games.sc2.cnn_policy
import games.sc2.sc2_policies  # noqa: F401 — registers the other sc2_* policy types
from framework.policies import POLICY_REGISTRY, start_evaluation
from games.sc2 import benchmark, play
from games.sc2 import eval as sc2_eval
from games.sc2.actions import (
    DISCRETE_ACTIONS,
    FUNCTION_IDS,
    SLOT_FUNCTION_IDS,
    SPREAD_LINE_FN_IDX,
    TARGET_FUNCTION_IDS,
)
from games.sc2.adapter import SC2Adapter
from games.sc2.belief_schema import extend_obs_spec, load_belief_config
from games.sc2.obs_spec import get_spec

N_OBS = 300
MAP = "MoveToBeacon"
_ALL_AVAILABLE = {
    "available_fn_ids": set(FUNCTION_IDS),
    "available_slot_fn_ids": set(SLOT_FUNCTION_IDS),
    "available_target_fn_ids": set(TARGET_FUNCTION_IDS),
    "available_spread_fn_ids": {SPREAD_LINE_FN_IDX},
}


def _params(policy_type, *, race="zerg", preset="move_attack", belief=False, **policy_params):
    """An experiment's training_params, as far as the loader and the policy read it."""
    return {
        "policy_type": policy_type,
        "map_name": MAP,
        "agent_race": race,
        "obs_spec_preset": preset,
        "enable_belief": belief,
        "policy_params": policy_params,
    }


_POPULATION = {"population_size": 4, "elite_k": 2, "eval_episodes": 1}
_BIAS = {"initial_fn_bias": {"move_target_0": 3.0}}
_TARGETS = {"preset": "move_attack_targets", "fn_subset": "minigame_targets"}

#: Every SC2 policy_type whose champion is loadable, with non-default settings.
CASES = {
    "sc2_genetic": _params("sc2_genetic", **_POPULATION),
    # belief adds hundreds of observations: a small subset keeps the weights file small
    "sc2_genetic/subset": _params("sc2_genetic", belief=True, **_TARGETS, **_POPULATION, **_BIAS),
    # CMA-ES keeps a full covariance matrix, so not the whole function set here
    "sc2_cmaes": _params("sc2_cmaes", population_size=4, initial_sigma=0.7, fn_subset=list(range(40))),
    "sc2_cmaes/subset": _params("sc2_cmaes", population_size=4, **_TARGETS, **_BIAS),
    "sc2_cmaes/spread": _params(
        "sc2_cmaes",
        preset="move_attack_spread",
        fn_subset="minigame_spread",
        population_size=4,
        initial_fn_bias={"spread_line": 4.0, "attack_target_0": 2.0},
    ),
    "sc2_hierarchical": _params("sc2_hierarchical", race="terran", **_POPULATION),
    "sc2_neural_net": _params("sc2_neural_net", hidden_sizes=[24]),
    "sc2_reinforce": _params("sc2_reinforce", hidden_sizes=[24], spatial_std=0.3, baseline="running_mean"),
    "sc2_lstm": _params("sc2_lstm", hidden_size=12, population_size=4, initial_sigma=1.0, reset_on_episode=False),
    "sc2_neural_dqn": _params("sc2_neural_dqn", hidden_sizes=[24], dueling=True),
    "epsilon_greedy": _params("epsilon_greedy", preset="minigame", n_bins=5, epsilon=0.7),
    "ucb_q": _params("ucb_q", preset="minigame", n_bins=5, c=0.5),
}
#: Policies whose weights file does not record the race: the config alone restores the mask.
RACE_FROM_CONFIG = [k for k in CASES if k.split("/")[0] in ("sc2_genetic", "sc2_cmaes", "sc2_hierarchical", "sc2_lstm")]
RACE_FROM_CONFIG.remove("sc2_genetic/subset")  # its subset holds no race-specific function
RACE_FROM_CONFIG.remove("sc2_cmaes/subset")
RACE_FROM_CONFIG.remove("sc2_cmaes/spread")


def _spec(params):
    spec = get_spec(MAP, preset=params["obs_spec_preset"])
    if params["enable_belief"]:
        cfg = load_belief_config(os.path.join(SC2Adapter.config_dir, "belief_config.yaml"))
        spec = extend_obs_spec(spec, cfg)
    return spec


def _observations(spec):
    rng = np.random.default_rng(1)
    return (rng.uniform(-1.0, 1.0, (N_OBS, spec.dim)) * spec.scales).astype(np.float32)


def _train_and_save(params, weights_file):
    """Build the policy as SC2Adapter and train_rl do, train it a little and save it."""
    np.random.seed(0)  # the Q-table policies explore with the global generator
    spec = _spec(params)
    policy_type = params["policy_type"]
    policy = POLICY_REGISTRY[policy_type].make(
        obs_spec=spec,
        head_names=["fn_idx", "x", "y", "queue"],
        discrete_actions=DISCRETE_ACTIONS,
        weights_file=weights_file,
        policy_params={**params["policy_params"], "_agent_race": params["agent_race"]},
        re_initialize=True,
    )
    rng = np.random.default_rng(2)
    if policy_type in ("sc2_genetic", "sc2_hierarchical"):
        policy.evaluate_and_evolve([float(i) for i in range(len(policy.population))])
    elif policy_type in ("sc2_cmaes", "sc2_lstm"):
        policy.update_distribution([float(i) for i in range(len(policy.sample_population()))])
    elif policy_type == "sc2_neural_net":
        policy = policy.mutated(scale=0.5)
    else:  # online learners
        policy.on_episode_start(info=_ALL_AVAILABLE)
        observations = _observations(spec)
        for obs, next_obs in zip(observations[:-1], observations[1:]):
            action = policy(obs)
            if policy_type in ("epsilon_greedy", "ucb_q"):
                action = DISCRETE_ACTIONS[rng.integers(len(DISCRETE_ACTIONS))]
            policy.update(obs, action, float(rng.random()), next_obs, False, info=_ALL_AVAILABLE)
        policy.on_episode_end()
    policy.save(weights_file)
    return policy


def _actions(policy, spec):
    """The policy's evaluation actions on the fixed observations."""
    start_evaluation(policy)
    # sc2_reinforce and sc2_lstm sample their function: give both sides the same stream.
    for holder in (policy, getattr(policy, "_champion", None)):
        if hasattr(holder, "_rng"):
            holder._rng = np.random.default_rng(3)
    policy.on_episode_start(info=_ALL_AVAILABLE)
    return np.stack([np.array(policy(obs)) for obs in _observations(spec)])


class TestReloadedChampionPlaysAsTrained(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "policy_weights.yaml")

    def test_every_loadable_policy_type_is_covered(self):
        registered = {n for n, c in POLICY_REGISTRY.items() if c.compatible_with("sc2")[0]}
        self.assertEqual(registered - {"sc2_cnn"} - {k.split("/")[0] for k in CASES}, set())

    def test_same_actions(self):
        for name, params in CASES.items():
            with self.subTest(name):
                trained = _train_and_save(params, self.path)
                loaded = play._load_champion_policy(self.path, MAP, params)
                np.testing.assert_array_equal(_actions(loaded, _spec(params)), _actions(trained, _spec(params)))

    def test_the_comparison_sees_a_lost_race_mask(self):
        for name in RACE_FROM_CONFIG:
            params = CASES[name]
            with self.subTest(name):
                trained = _train_and_save(params, self.path)
                unmasked = play._load_champion_policy(self.path, MAP, {**params, "agent_race": "random"})
                self.assertFalse(
                    np.array_equal(_actions(unmasked, _spec(params)), _actions(trained, _spec(params))),
                )

    def test_file_without_a_race_takes_the_config_race(self):
        for name in ("sc2_neural_net", "sc2_reinforce", "sc2_neural_dqn"):
            params = CASES[name]
            with self.subTest(name):
                trained = _train_and_save(params, self.path)
                with open(self.path) as f:
                    cfg = yaml.safe_load(f)
                del cfg["race"]
                with open(self.path, "w") as f:
                    yaml.dump(cfg, f)
                loaded = play._load_champion_policy(self.path, MAP, params)
                np.testing.assert_array_equal(_actions(loaded, _spec(params)), _actions(trained, _spec(params)))

    def test_configured_subset_that_does_not_fit_the_file_is_refused(self):
        _train_and_save(CASES["sc2_genetic/subset"], self.path)
        for configured in ({"fn_subset": "minigame_move"}, {}):  # {} means all functions
            params = _params("sc2_genetic", belief=True, preset="move_attack_targets", **configured)
            with self.subTest(configured), self.assertRaisesRegex(ValueError, "fn_subset"):
                play._load_champion_policy(self.path, MAP, params)


class _Loaded(Exception):
    pass


class TestEntryPointsPassTheExperimentConfig(unittest.TestCase):
    """``--eval``, ``--play`` and the benchmark hand the loader the experiment's config."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.params = _params("sc2_genetic", race="protoss")
        with open(os.path.join(self.dir, "training_params.yaml"), "w") as f:
            yaml.dump(self.params, f)
        self.weights = os.path.join(self.dir, "policy_weights.yaml")
        open(self.weights, "w").close()

    def _assert_loads_with_params(self, call):
        with (
            mock.patch.object(SC2Adapter, "experiment_dir", return_value=self.dir),
            mock.patch.object(play, "_load_champion_policy", side_effect=_Loaded) as load,
            self.assertRaises(_Loaded),
        ):
            call()
        load.assert_called_once_with(self.weights, MAP, self.params)

    def test_play(self):
        self._assert_loads_with_params(lambda: play.play_sc2("run", argparse.Namespace()))

    def test_eval(self):
        self._assert_loads_with_params(lambda: sc2_eval.eval_sc2("run", argparse.Namespace()))

    def test_benchmark(self):
        self._assert_loads_with_params(lambda: benchmark.score_experiment(self.dir, 1))

    def test_play_refuses_a_belief_champion(self):
        with open(os.path.join(self.dir, "training_params.yaml"), "w") as f:
            yaml.dump({**self.params, "enable_belief": True}, f)
        with (
            mock.patch.object(SC2Adapter, "experiment_dir", return_value=self.dir),
            self.assertRaisesRegex(SystemExit, "enable_belief"),
        ):
            play.play_sc2("run", argparse.Namespace())


if __name__ == "__main__":
    unittest.main()
