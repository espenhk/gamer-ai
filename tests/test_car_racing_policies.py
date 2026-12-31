"""Every registered policy the CarRacing README lists trains on the real env (issue #661).

Needs Box2D (skipped without it); the ``ppo`` / ``sac`` cases also need SB3.
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("Box2D", reason="CarRacing needs gymnasium[box2d]")

from framework.evaluate import evaluate_policy, held_out_seeds, load_saved_policy
from framework.game_adapter import GAME_ADAPTERS
from framework.run_config import RunConfig
from framework.training import train_rl

_CONFIG = Path(__file__).resolve().parents[1] / "games" / "car_racing" / "config"
_LINEAR = {"bias_term": True, "proportional_pedals": True}


def _spec(tmp_path: Path, **training_params):
    shutil.copy(_CONFIG / "reward_config.yaml", tmp_path / "reward_config.yaml")
    params = {"in_game_episode_s": 1.0, **training_params}
    return GAME_ADAPTERS["car_racing"]().build_game_spec(
        "t",
        str(tmp_path),
        str(tmp_path / "policy_weights.yaml"),
        str(tmp_path / "reward_config.yaml"),
        params,
        None,
    )


def _train(tmp_path: Path, policy_type: str, policy_params: dict, n_sims: int = 2, **training_params):
    np.random.seed(0)
    spec = _spec(tmp_path, **training_params)
    config = RunConfig(
        n_sims=n_sims,
        in_game_episode_s=1.0,
        policy_type=policy_type,
        policy_params=policy_params,
        training_params=training_params,
    )
    return spec, train_rl(spec, config, no_interrupt=True)


@pytest.fixture(autouse=True)
def _no_sleep_no_plots(monkeypatch):
    monkeypatch.setattr("framework.training.time.sleep", lambda _s: None)


@pytest.mark.parametrize(
    ("policy_type", "policy_params"),
    [
        ("hill_climbing", _LINEAR),
        ("neural_net", {"hidden_sizes": [4]}),
        ("epsilon_greedy", {}),
        ("ucb_q", {}),
        ("genetic", {"population_size": 4, "elite_k": 2, **_LINEAR}),
        ("cmaes", {"population_size": 4, "eval_episodes": 2, **_LINEAR}),
        ("neural_dqn", {"hidden_sizes": [8], "min_replay_size": 8, "batch_size": 4}),
        ("reinforce", {"hidden_sizes": [8]}),
        ("lstm", {"hidden_size": 4, "population_size": 4}),
    ],
)
def test_policy_trains(policy_type, policy_params, tmp_path):
    spec, data = _train(tmp_path, policy_type, policy_params)
    assert len(data.greedy_sims) == 2
    assert all(math.isfinite(sim.reward) for sim in data.greedy_sims)
    assert Path(spec.weights_file).exists()


@pytest.mark.parametrize("policy_type", ["ppo", "sac"])
def test_sb3_policy_trains(policy_type, tmp_path):
    pytest.importorskip("stable_baselines3")
    params = {"total_timesteps": 64, "seed": 0}
    params.update({"n_steps": 32, "batch_size": 16} if policy_type == "ppo" else {"learning_starts": 16})
    _, data = _train(tmp_path, policy_type, params, n_sims=1)
    assert data.greedy_sims


def test_cmaes_trains_on_two_workers_with_shared_seeds_and_evaluates(tmp_path):
    policy_params = {
        "population_size": 4,
        "eval_episodes": 2,
        "initial_sigma": 0.1,
        "initial_accel_bias": 0.5,
        "initial_brake_bias": -0.5,
        **_LINEAR,
    }
    spec, data = _train(
        tmp_path,
        "cmaes",
        policy_params,
        n_workers=2,
        worker_start_stagger_s=0,
        common_episode_seeds=True,
        champion_confirm_episodes=2,
    )
    assert len(data.greedy_sims) == 2
    assert all(math.isfinite(sim.reward) for sim in data.greedy_sims)
    saved = yaml.safe_load(Path(spec.weights_file).read_text())
    assert saved["proportional_pedals"] is True

    policy, info = load_saved_policy(spec, "cmaes", policy_params, None)
    assert info["model"] == "champion"
    rows = evaluate_policy(spec, policy, held_out_seeds(1))
    assert rows[0]["steps"] == 50


def test_episode_seed_fixes_the_track_and_is_used_once(tmp_path):
    env = _spec(tmp_path).make_env_fn()
    try:

        def track(**seed_args):
            if seed_args:
                env.set_episode_seed(**seed_args)
            env.reset()
            return np.array(env._env.unwrapped.track)

        first = track(seed=5, episode=0)
        np.testing.assert_array_equal(track(seed=5, episode=0), first)
        assert not np.array_equal(track(seed=5, episode=1), first)
        assert not np.array_equal(track(), first)
    finally:
        env.close()
