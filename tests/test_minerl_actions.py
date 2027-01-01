"""Every MineRL policy can reach every row of the action table (issue #682).

The actions are read from what the env sends to the (stubbed) MineRL env, so
the test covers the whole path: raw obs dict -> obs vector -> policy -> decode.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import yaml
from gymnasium import spaces
from test_readme_policies import _ROOT, build_game_spec, construct, listed_policies

from framework.base_env import BaseGameEnv
from framework.game_adapter import GAME_ADAPTERS

# A stub only so that games.minerl.env can be imported without Java/minerl.
if "minerl" not in sys.modules:
    sys.modules["minerl"] = mock.MagicMock()

from games.minerl.actions import _ACTION_OVERRIDES, DISCRETE_ACTIONS, N_ACTIONS
from games.minerl.env import MineRLEnv

_ALL_ROWS = set(range(N_ACTIONS))
_SB3 = ("ppo", "a2c")


class _Inner:
    """Stand-in MineRL env with random observations; keeps the last action sent."""

    action_space = SimpleNamespace()

    def __init__(self) -> None:
        self.rng = np.random.default_rng(7)
        self.zero_obs = False  # Treechop at the start: no compass, empty inventory
        self.sent: dict = {}

    def _obs(self) -> dict:
        if self.zero_obs:
            return {"inventory": {}}
        return {
            "compassAngle": self.rng.uniform(-180.0, 180.0),
            "inventory": {"dirt": self.rng.integers(0, 65), "log": self.rng.integers(0, 65)},
        }

    def reset(self, **_):
        return self._obs(), {}

    def step(self, action):
        self.sent = action
        return self._obs(), 0.0, False, False, {}

    def close(self) -> None:
        pass


def _make_env() -> tuple[MineRLEnv, _Inner]:
    inner = _Inner()
    with mock.patch("games.minerl.env.gym.make", return_value=inner):
        return MineRLEnv(max_episode_steps=10**9), inner


def _row_of(sent: dict) -> int:
    pressed = {k: v for k, v in sent.items() if v == 1}
    return _ACTION_OVERRIDES.index(pressed)


@pytest.fixture(autouse=True)
def _seeded(monkeypatch):
    """Seed the policies' unseeded generators and the legacy global one."""
    real = np.random.default_rng
    seeds = itertools.count(1000)
    monkeypatch.setattr(np.random, "default_rng", lambda seed=None: real(next(seeds) if seed is None else seed))
    np.random.seed(0)


def _actors(tmp_path, policy_type: str, policy_params: dict | None = None):
    """Randomly weighted individuals of *policy_type*, as training would build them."""
    for i in range(6):
        path = tmp_path / f"{i}"
        path.mkdir()
        spec, params = build_game_spec("minerl", path, policy_type)
        params["policy_params"] = dict(policy_params or {})
        policy = construct(spec, params, policy_type)
        if hasattr(policy, "initialize_random"):
            policy.initialize_random()
        if hasattr(policy, "sample_population"):
            yield from policy.sample_population()
        elif hasattr(policy, "population"):
            yield from policy.population
        else:
            yield policy


def _sample_rows(env: MineRLEnv, actors, steps: int = 100) -> set[int]:
    seen: set[int] = set()
    inner = env._env
    for actor in actors:
        obs, _ = env.reset()
        actor.on_episode_start(info={})
        for _ in range(steps):
            obs, *_ = env.step(actor(obs))
            seen.add(_row_of(inner.sent))
        if seen == _ALL_ROWS:
            break
    return seen


@pytest.mark.parametrize("policy_type", [p for p in listed_policies("minerl") if p not in _SB3])
def test_listed_policy_reaches_every_action(policy_type, tmp_path):
    env, _ = _make_env()
    # lstm: its network output stays within rows 2-7 near the initial weights
    # (default initial_sigma 0.05), so sample a wider spread of weights.
    params = {"initial_sigma": 0.3} if policy_type == "lstm" else {}
    assert _sample_rows(env, _actors(tmp_path, policy_type, params)) == _ALL_ROWS


def test_every_table_row_decodes_to_itself():
    env, inner = _make_env()
    env.reset()
    for row, action in enumerate(DISCRETE_ACTIONS):
        env.step(action)
        assert _row_of(inner.sent) == row


def test_integer_actions_are_row_indices():
    """PPO / A2C use the env's Discrete(9) space and send an integer."""
    env, inner = _make_env()
    env.reset()
    for row in range(N_ACTIONS):
        env.step(np.int64(row))
        assert _row_of(inner.sent) == row
    assert env.action_space.n == N_ACTIONS


def test_master_default_reaches_every_action_without_observations(tmp_path):
    """Treechop starts with an all-zero observation; only a bias term can act on it."""
    master = yaml.safe_load((_ROOT / "games/minerl/config/training_params.yaml").read_text())
    env, inner = _make_env()
    inner.zero_obs = True
    actors = _actors(tmp_path, master["policy_type"], master["policy_params"])
    assert _sample_rows(env, actors, steps=1) == _ALL_ROWS


@pytest.mark.parametrize("policy_type", [p for p in listed_policies("minerl") if p in _SB3])
def test_sb3_policy_reaches_every_action(policy_type, tmp_path):
    pytest.importorskip("stable_baselines3")
    from framework.sb3_support import wrap_env_for_sb3

    spec, params = build_game_spec("minerl", tmp_path, policy_type)
    params["policy_params"] = {"seed": 0}
    policy = construct(spec, params, policy_type)
    env, inner = _make_env()
    wrapped = wrap_env_for_sb3(env, policy, spec.obs_spec)
    model = policy.build_model(wrapped)
    obs, _ = wrapped.reset()
    seen = set()
    for _ in range(600):
        action, _ = model.predict(obs, deterministic=False)
        obs, *_ = wrapped.step(action)
        seen.add(_row_of(inner.sent))
    assert seen == _ALL_ROWS


def test_weights_saved_under_the_old_encoding_are_refused(tmp_path):
    from framework.obs_fingerprint import check_or_record_obs_fingerprint, write_obs_fingerprint

    spec, _ = build_game_spec("minerl", tmp_path, "genetic")
    weights = tmp_path / "policy_weights.yaml"
    weights.write_text("action_weights: {}\n")

    def check(**kwargs):
        check_or_record_obs_fingerprint(str(weights), spec.obs_spec, io_encoding=spec.io_encoding, **kwargs)

    with pytest.raises(ValueError, match="new experiment name"):
        check()  # no record at all
    write_obs_fingerprint(str(weights), spec.obs_spec)  # record from before the change
    with pytest.raises(ValueError, match="minerl-bins-rawobs"):
        check()
    check(re_initialize=True)  # moves the old weights aside and records the tag
    assert not weights.exists()
    [made] = (tmp_path / "discarded").iterdir()
    assert (made / weights.name).exists()
    weights.write_text("action_weights: {}\n")
    check()  # weights trained under the current encoding load


class _RacingEnv(BaseGameEnv):
    """Stand-in with the shape of a pedal-and-wheel game."""

    def __init__(self, obs_dim: int) -> None:
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)

    def _build_obs(self, step=None):
        return np.ones(self.observation_space.shape, np.float32)

    def reset(self, **_):
        return self._build_obs(), {}

    def step(self, action):
        return self._build_obs(), 0.0, False, False, {}


def _warm_start(tmp_path, name: str, source=None, game: str = "minerl"):
    """Train PPO for a few steps on a stub env through train_rl; returns the experiment dir."""
    from framework.run_config import RunConfig
    from framework.training import train_rl

    path = tmp_path / name
    path.mkdir()
    spec, params = build_game_spec(game, path, "ppo")
    params.update(n_sims=1, policy_params={"total_timesteps": 8, "n_steps": 8, "batch_size": 8, "seed": 0})
    if source is not None:
        params["policy_params"]["warm_start_from"] = str(source)
    (path / "reward_config.yaml").write_text((_ROOT / f"games/{game}/config/reward_config.yaml").read_text())
    env = _make_env()[0] if game == "minerl" else _RacingEnv(spec.obs_spec.dim)
    env.set_episode_time_limit = lambda seconds: None
    env.get_episode_time_limit = lambda: None
    spec = dataclasses.replace(spec, make_env_fn=lambda: env, save_results_fn=None)
    train_rl(spec, RunConfig.from_training_params(params), no_interrupt=True)
    return path


def test_warm_start_refuses_a_source_saved_under_the_old_encoding(tmp_path):
    pytest.importorskip("stable_baselines3")
    source = _warm_start(tmp_path, "source")
    _warm_start(tmp_path, "from_current", source)  # a current source is accepted

    record = source / "policy_weights_obs_scales.json"
    data = json.loads(record.read_text())
    del data["io_encoding"]  # what main wrote before issue #682: same names and scales
    record.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Cannot warm-start"):
        _warm_start(tmp_path, "from_old", source)
    record.unlink()
    with pytest.raises(ValueError, match="Cannot warm-start"):
        _warm_start(tmp_path, "from_unrecorded", source)
    assert not list((tmp_path / "from_old").glob("*.zip"))


def test_warm_start_of_an_untagged_game_ignores_the_tag(tmp_path):
    pytest.importorskip("stable_baselines3")
    source = _warm_start(tmp_path, "source", game="beamng")
    record = source / "policy_weights_obs_scales.json"
    assert set(json.loads(record.read_text())) == {"names", "scales"}  # the file main writes
    new = _warm_start(tmp_path, "warm", source, game="beamng")
    assert (new / "policy_weights_sb3_checkpoint.zip").exists()
    record.unlink()  # main only warns about a source without a record
    _warm_start(tmp_path, "warm_unrecorded", source, game="beamng")


def test_eval_loading_refuses_the_old_encoding(tmp_path):
    from framework.evaluate import load_saved_policy

    spec, _ = build_game_spec("minerl", tmp_path, "genetic")
    (tmp_path / "policy_weights.yaml").write_text("action_weights: {}\n")
    with pytest.raises(ValueError, match="would not behave as trained"):
        load_saved_policy(spec, "genetic", {}, None)


@pytest.mark.parametrize("distribute", [False, True], ids=["local", "distributed"])
def test_grid_rerun_over_an_untagged_folder_writes_nothing(distribute, tmp_path, monkeypatch):
    import grid_search

    (tmp_path / "games").symlink_to(_ROOT / "games")
    monkeypatch.chdir(tmp_path)
    training = {"n_sims": 1, "in_game_episode_s": 1.0, "policy_type": "genetic", "map_name": "MineRLNavigateDense-v0"}
    adapter = GAME_ADAPTERS["minerl"]()
    folder = Path(adapter.experiment_dir("g", training, None))
    folder.mkdir(parents=True)
    for name in ("policy_weights.yaml", "training_params.yaml", "reward_config.yaml"):
        (folder / name).write_text("old: 1\n")

    def snapshot():
        return {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()}

    before = snapshot()
    grid = tmp_path / "grid.yaml"
    grid.write_text(yaml.safe_dump({"base_name": "g", "game": "minerl", "training_params": training}))
    flags = ["--distribute"] if distribute else []
    monkeypatch.setattr(sys, "argv", ["grid_search.py", str(grid), "--no-interrupt", *flags])
    with pytest.raises(ValueError, match="encodes observations"):
        grid_search.main()
    # A distributed worker checks its own machine's folder the same way.
    with pytest.raises(ValueError, match="encodes observations"):
        grid_search._setup_experiment_dir(adapter, "g", training, {}, None)
    assert snapshot() == before
