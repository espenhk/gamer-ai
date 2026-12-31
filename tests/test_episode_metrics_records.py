"""A generation record's ``episode_metrics`` belong to the individual whose reward it holds (issue #655).

No game is needed: the env scripts each individual's reward and reports it back
in ``info["episode_metrics"]``.
"""

from __future__ import annotations

import numpy as np
import pytest

from framework.cmaes import CMAESPolicy
from framework.obs_spec import ObsDim, ObsSpec
from framework.policies import GeneticPolicy
from framework.training import _greedy_loop_cmaes, _greedy_loop_genetic

# The best individual is in the middle, so "the last one evaluated" is wrong.
_REWARDS = [1.0, 5.0, 2.0]
_OBS = ObsSpec([ObsDim("f", 1.0, "f")])


class _Env:
    def __init__(self) -> None:
        self.episodes = 0

    def get_episode_time_limit(self):
        return None

    def reset(self):
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        reward = _REWARDS[self.episodes % len(_REWARDS)]
        self.episodes += 1
        info = {"episode_metrics": {"standard_score": reward}, "termination_reason": f"score-{reward:g}"}
        return np.zeros(1, dtype=np.float32), reward, True, False, info


class _Individual:
    def on_episode_start(self, **kwargs):
        pass

    def on_episode_end(self):
        pass

    def update(self, *args, **kwargs):
        pass

    def __call__(self, obs):
        return np.zeros(1, dtype=np.float32)


def _genetic():
    policy = GeneticPolicy(obs_spec=_OBS, head_names=["a"], population_size=len(_REWARDS), elite_k=1)
    policy.initialize_random()
    return policy, _greedy_loop_genetic


def _cmaes():
    policy = CMAESPolicy(_OBS, lambda x, spec: _Individual(), n_params=2, population_size=len(_REWARDS), seed=0)
    policy.initialize_random()
    return policy, _greedy_loop_cmaes


@pytest.mark.parametrize("make", [_genetic, _cmaes], ids=["genetic", "cmaes"])
def test_record_metrics_come_from_the_best_individual(make, tmp_path):
    policy, loop = make()
    result = loop(env=_Env(), policy=policy, n_generations=2, weights_file=str(tmp_path / "policy_weights.yaml"))
    assert len(result.greedy_sims) == 2
    for sim in result.greedy_sims:
        assert sim.reward == 5.0
        assert sim.extra("standard_score") == 5.0
        assert sim.termination_reason == "score-5"
