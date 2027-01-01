"""The tabular policies on the real Atari RAM: more than one state at the default n_bins (issue #679)."""

import os

import numpy as np
import pytest

from framework.policies import EpsilonGreedyPolicy, UCBQPolicy
from games.atari.actions import DISCRETE_ACTIONS
from games.atari.env import make_env
from games.atari.obs_spec import ATARI_OBS_SPEC

STEPS = 800


@pytest.mark.parametrize("map_name", ["Pong-v5", "Breakout-v5"])
@pytest.mark.parametrize("cls", [EpsilonGreedyPolicy, UCBQPolicy])
def test_short_training_run_visits_many_states(cls, map_name, tmp_path):
    pytest.importorskip("ale_py")
    np.random.seed(0)
    policy = cls(ATARI_OBS_SPEC, DISCRETE_ACTIONS)
    env = make_env(tmp_path, map_name, row_actions=True)
    obs, _ = env.reset(seed=0)
    for _ in range(STEPS):
        action = policy(obs)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        policy.update(obs, action, reward, next_obs, terminated)
        obs = next_obs
        if terminated or truncated:
            policy.on_episode_end()
            obs, _ = env.reset(seed=1)
    env.close()
    assert 10 < policy.n_states_visited < STEPS / 2
    weights = os.path.join(tmp_path, "policy_weights.yaml")
    policy.save(weights)
    assert os.path.exists(os.path.join(tmp_path, "policy_weights_qtable.npz"))
