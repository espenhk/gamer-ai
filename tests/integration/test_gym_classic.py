"""Integration tests for the gym_classic game.

These run the full stack — real Gymnasium classic-control environments, the
``GymClassicAdapter``, and the framework training loop — with no mocking.  The
classic-control envs are pure Python, so only ``gymnasium`` is required; the
LunarLander case additionally needs ``gymnasium[box2d]`` and skips without it.

Marked ``integration`` so they stay out of the fast unit-test run and execute
in the ``gym-classic`` job of ``.github/workflows/integration-tests.yml`` or on
demand via::

    pytest tests/integration/test_gym_classic.py -m integration
"""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from framework.game_adapter import GAME_ADAPTERS
from framework.run_config import RunConfig
from framework.training import train_rl

pytestmark = pytest.mark.integration

try:
    import Box2D  # noqa: F401

    _BOX2D_AVAILABLE = True
except ImportError:
    _BOX2D_AVAILABLE = False

# A random linear CartPole policy averages ~20 steps and rarely tops 60; CMA-ES reached the
# 500-step cap in 30 of 30 repeat runs of this exact config (best-of-run return), so 100 leaves
# a wide margin on both sides of that split.  (The population-based `genetic` policy, whose
# small fixed mutation scale can stall from a bad random start, failed to clear 100 in about
# 1 of 12 runs at the same budget, so it is not used for the learning assertion.)
_CARTPOLE_BEST_REWARD_THRESHOLD = 100.0


def _run(tmp_path, training_params: dict, reward_params: dict | None = None):
    """Drive train_rl through the real adapter, mirroring what main.py wires up."""
    adapter = GAME_ADAPTERS["gym_classic"]()
    exp_dir = tmp_path / "exp"
    exp_dir.mkdir()
    reward_file = exp_dir / "reward_config.yaml"
    reward_file.write_text(yaml.safe_dump(reward_params or {}))
    base = {"speed": 1.0, "mutation_scale": 0.05, "adaptive_mutation": True, "patience": 0}
    tp = {**base, **training_params}
    spec = adapter.build_game_spec(
        "integration", str(exp_dir), str(exp_dir / "policy_weights.yaml"), str(reward_file), tp, None
    )
    cfg = RunConfig.from_training_params(tp)
    data = train_rl(spec, cfg, probe=adapter.build_probe(tp), warmup=adapter.build_warmup(tp), no_interrupt=True)
    return data, exp_dir


def test_cartpole_cmaes_learns(tmp_path):
    data, exp_dir = _run(
        tmp_path,
        {
            "map_name": "CartPole-v1",
            "in_game_episode_s": 10.0,
            "n_sims": 15,
            "policy_type": "cmaes",
            "policy_params": {"population_size": 10},
        },
    )
    best = max(s.reward for s in data.greedy_sims)
    assert best >= _CARTPOLE_BEST_REWARD_THRESHOLD, f"best CartPole return {best} did not clear the smoke threshold"
    assert all(s.reward <= 500 for s in data.greedy_sims)  # CartPole pays +1/step, capped at 500 steps
    assert (exp_dir / "policy_weights.yaml").exists()
    assert data.track == "CartPole-v1"


def test_cartpole_episodes_keep_full_length(tmp_path):
    """No 25%->100% episode-length ramp: the first quarter of a run already gets full-length episodes."""
    data, _ = _run(
        tmp_path,
        {
            "map_name": "CartPole-v1",
            "max_episode_steps": 100,
            "in_game_episode_s": 10.0,
            "n_sims": 12,
            "policy_type": "genetic",
            "policy_params": {"population_size": 10, "elite_k": 3},
        },
    )
    # With the ramp on, sims 1-3 would be capped at 25 steps (a CartPole return of at most 25).  A
    # random linear policy survives longer than that in roughly a quarter of episodes, so across the
    # 30 first-quarter episodes at least one exceeding 25 is a near-certainty.
    first_quarter = [s for s in data.greedy_sims if s.sim <= 3]
    assert max(s.reward for s in first_quarter) > 25
    assert all(s.reward <= 100 for s in data.greedy_sims)  # the explicit step cap is honoured


@pytest.mark.parametrize(
    "env_id,episode_s",
    [("CartPole-v1", 2.0), ("MountainCar-v0", 2.0), ("Acrobot-v1", 2.0), ("Pendulum-v1", 2.0)],
)
@pytest.mark.parametrize("policy_type", ["hill_climbing", "epsilon_greedy"])
def test_every_classic_env_runs_end_to_end(tmp_path, env_id, episode_s, policy_type):
    data, exp_dir = _run(
        tmp_path,
        {"map_name": env_id, "in_game_episode_s": episode_s, "n_sims": 3, "policy_type": policy_type},
    )
    assert len(data.greedy_sims) == 3
    assert all(np.isfinite(s.reward) for s in data.greedy_sims)
    assert all(s.total_steps <= int(episode_s * 50) for s in data.greedy_sims)


def test_pendulum_action_extremes_apply_opposite_torques(tmp_path):
    adapter = GAME_ADAPTERS["gym_classic"]()
    spec = adapter.build_game_spec("x", str(tmp_path), "w.yaml", "r.yaml", {"map_name": "Pendulum-v1"}, None)
    env = spec.make_env_fn()
    try:
        env.reset(seed=0)
        obs_push_up, *_ = env.step(np.array([1.0], dtype=np.float32))
        env.reset(seed=0)
        obs_push_down, *_ = env.step(np.array([-1.0], dtype=np.float32))
        # Same start state; +max / -max torque must push theta_dot (obs[2]) in opposite directions.
        assert obs_push_up[2] > obs_push_down[2]
    finally:
        env.close()


@pytest.mark.skipif(not _BOX2D_AVAILABLE, reason="gymnasium[box2d] not installed")
def test_lunar_lander_runs_end_to_end(tmp_path):
    data, _ = _run(
        tmp_path,
        {"map_name": "LunarLander-v3", "in_game_episode_s": 2.0, "n_sims": 3, "policy_type": "hill_climbing"},
    )
    assert len(data.greedy_sims) == 3
    assert all(np.isfinite(s.reward) for s in data.greedy_sims)
