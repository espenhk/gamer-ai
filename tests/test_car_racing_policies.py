"""Every registered policy the CarRacing README lists trains on the real env (issue #661).

Needs Box2D (skipped without it); the ``ppo`` / ``sac`` cases also need SB3.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import os
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("Box2D", reason="CarRacing needs gymnasium[box2d]")

import grid_search
from framework.evaluate import (
    HELD_OUT_SEED_BASE,
    HELD_OUT_SEED_COUNT,
    evaluate_policy,
    held_out_seeds,
    load_saved_policy,
)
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
        second = track(seed=5, episode=1)
        assert not np.array_equal(second, first)
        # Unseeded again: the seed of the reset before is not reused.
        assert not np.array_equal(track(), second)
    finally:
        env.close()


def test_episode_seed_in_the_held_out_range_is_moved_out(tmp_path, monkeypatch):
    env = _spec(tmp_path).make_env_fn()

    class _HeldOut:
        def __init__(self, *_):
            pass

        def generate_state(self, _n):
            return np.array([HELD_OUT_SEED_BASE + 5])

    try:
        # Only around the call: gymnasium seeds its own generators with SeedSequence.
        with monkeypatch.context() as patch:
            patch.setattr(np.random, "SeedSequence", _HeldOut)
            env.set_episode_seed(1, 0)
        assert env._episode_seed == HELD_OUT_SEED_BASE + HELD_OUT_SEED_COUNT + 5
    finally:
        env.close()


class _RecordingFactory:
    """Picklable env factory that logs the track of every reset, one file per process."""

    def __init__(self, factory, log_dir: str):
        self.factory, self.log_dir = factory, log_dir

    def __call__(self):
        env = self.factory()
        reset = env.reset

        def recording_reset(**kwargs):
            out = reset(**kwargs)
            track = hashlib.sha1(np.array(env._env.unwrapped.track).tobytes()).hexdigest()
            with open(os.path.join(self.log_dir, f"{os.getpid()}.txt"), "a") as f:
                f.write(track + "\n")
            return out

        env.reset = recording_reset
        return env


def test_parallel_workers_drive_the_shared_tracks(tmp_path):
    log_dir = tmp_path / "tracks"
    log_dir.mkdir()
    training = {"n_workers": 2, "worker_start_stagger_s": 0, "common_episode_seeds": True}
    spec = _spec(tmp_path, **training)
    spec = dataclasses.replace(spec, make_env_fn=_RecordingFactory(spec.make_env_fn, str(log_dir)))
    config = RunConfig(
        n_sims=1,
        in_game_episode_s=1.0,
        policy_type="cmaes",
        policy_params={"population_size": 4, "eval_episodes": 2},
        training_params=training,
    )
    train_rl(spec, config, no_interrupt=True)

    tracks = [line for path in log_dir.iterdir() for line in path.read_text().split()]
    # One generation, 4 candidates x 2 episodes: two tracks, each driven by every candidate.
    assert sorted(Counter(tracks).values()) == [4, 4]


def test_incompatible_grid_rerun_leaves_the_old_folder_alone(tmp_path, monkeypatch):
    adapter = GAME_ADAPTERS["car_racing"]()
    folder = tmp_path / "old"
    monkeypatch.setattr(adapter, "experiment_dir", lambda *_: str(folder))
    monkeypatch.setattr(grid_search, "sleep", lambda _s: None)
    old = {
        "n_sims": 1,
        "in_game_episode_s": 1.0,
        "policy_type": "genetic",
        "policy_params": {"population_size": 4, "elite_k": 2},
    }
    combo = {"training_params": old, "reward_params": {}}
    grid_search._run_local(adapter, [combo], ["run"], None, True, False)

    def snapshot():
        return {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()}

    before = snapshot()
    new = {**old, "policy_params": {**old["policy_params"], **_LINEAR}}
    combo = {"training_params": new, "reward_params": {"step_penalty": -0.5}}
    with pytest.raises(ValueError, match="weights were saved with"):
        grid_search._run_local(adapter, [combo], ["run"], None, True, False)
    assert snapshot() == before

    spec = adapter.build_game_spec(
        "run",
        str(folder),
        str(folder / "policy_weights.yaml"),
        str(folder / "reward_config.yaml"),
        yaml.safe_load((folder / "training_params.yaml").read_text()),
        None,
    )
    policy, _ = load_saved_policy(spec, "genetic", old["policy_params"], None)
    assert evaluate_policy(spec, policy, held_out_seeds(1))[0]["steps"] == 50


def test_cmaes_search_mean_can_be_evaluated(tmp_path):
    policy_params = {"population_size": 4, "initial_sigma": 0.1, **_LINEAR}
    spec, _ = _train(tmp_path, "cmaes", policy_params, n_sims=1)
    policy, info = load_saved_policy(spec, "cmaes", policy_params, "mean")
    assert info == {"model": "mean", "model_file": str(tmp_path / "policy_weights_mean.yaml")}
    mean = yaml.safe_load((tmp_path / "policy_weights_mean.yaml").read_text())
    champion = yaml.safe_load(Path(spec.weights_file).read_text())
    assert policy._champion.to_cfg() == mean != champion
    assert evaluate_policy(spec, policy, held_out_seeds(1))[0]["steps"] == 50
    with pytest.raises(ValueError, match="does not apply"):
        load_saved_policy(spec, "cmaes", policy_params, "best")
