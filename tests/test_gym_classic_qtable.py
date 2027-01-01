"""The tabular policies' states on the real Gymnasium envs under random play (issue #679)."""

import collections

import numpy as np
import pytest

from framework.gym_support import GymActionCodec
from framework.policies import DEFAULT_N_BINS, _discretize_obs
from games.gym_classic.env import make_env
from games.gym_classic.env_specs import resolve_env_spec
from games.gym_classic.obs_spec import build_obs_spec

STEPS = 2000


def _random_play(map_name, tmp_path):
    env = make_env(tmp_path, map_name)
    table = GymActionCodec(resolve_env_spec(map_name).action_space).discrete_actions
    rng = np.random.default_rng(0)
    scales = build_obs_spec(map_name).scales
    states: collections.Counter = collections.Counter()
    episode = 0
    obs, _ = env.reset(seed=0)
    for _ in range(STEPS):
        states[_discretize_obs(obs, scales, DEFAULT_N_BINS)] += 1
        obs, _reward, terminated, truncated, _ = env.step(table[rng.integers(len(table))].copy())
        if terminated or truncated:
            episode += 1
            obs, _ = env.reset(seed=episode)
    env.close()
    return states


# (map, fewest states, most states): the old binning gave MountainCar 2.
@pytest.mark.parametrize(
    ("map_name", "low", "high"),
    [
        ("CartPole-v1", 16, 256),
        ("MountainCar-v0", 3, 16),
        ("Acrobot-v1", 50, 1000),
        ("Pendulum-v1", 24, 64),
        ("LunarLander-v3", 40, 500),
    ],
)
def test_states_are_informative(map_name, low, high, tmp_path):
    if resolve_env_spec(map_name).requires_box2d:
        pytest.importorskip("Box2D")
    states = _random_play(map_name, tmp_path)
    assert low <= len(states) <= high
    assert states.most_common(1)[0][1] < 0.75 * STEPS
