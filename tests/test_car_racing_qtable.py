"""The tabular policies' states on CarRacing under random play (issue #679).  Needs Box2D."""

import collections

import numpy as np
import pytest

from framework.policies import DEFAULT_N_BINS, _discretize_obs

pytest.importorskip("Box2D")

from games.car_racing.actions import DISCRETE_ACTIONS
from games.car_racing.env import make_env
from games.car_racing.obs_spec import CAR_RACING_OBS_SPEC

STEPS = 2000


def test_states_are_informative(tmp_path):
    env = make_env(tmp_path, max_episode_time_s=20.0)
    rng = np.random.default_rng(0)
    states: collections.Counter = collections.Counter()
    obs, _ = env.reset(seed=0)
    for _ in range(STEPS):
        states[_discretize_obs(obs, CAR_RACING_OBS_SPEC.scales, DEFAULT_N_BINS)] += 1
        obs, _reward, terminated, truncated, _ = env.step(DISCRETE_ACTIONS[rng.integers(len(DISCRETE_ACTIONS))].copy())
        if terminated or truncated:
            obs, _ = env.reset(seed=1)
    env.close()
    assert 100 < len(states) < STEPS / 2
    assert states.most_common(1)[0][1] < 0.25 * STEPS
