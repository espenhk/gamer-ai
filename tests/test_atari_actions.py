"""Every Atari policy can reach every action of the game (issues #688, #699).

The actions are read from what the env sends to the emulator, with a stand-in
for ALE (random RAM) and, where ale-py is installed, with real games.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import itertools
import json
import sys
import types
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import yaml
from gymnasium import spaces
from test_readme_policies import _ROOT, build_game_spec, construct, listed_policies

from games.atari.actions import (
    CONTINUOUS_POLICY_TYPES,
    DISCRETE_ACTIONS,
    IO_ENCODING,
    ROW_POLICY_TYPES,
    io_encoding_for,
)
from games.atari.env import AtariEnv

# At import time, before test_atari_env.py can put its stub in sys.modules.
try:
    import ale_py  # noqa: F401

    _HAS_ALE = True
except ImportError:
    _HAS_ALE = False

_needs_ale = pytest.mark.skipif(not _HAS_ALE, reason="ale-py is not installed")

#: Action counts of Breakout, Pong and the full action set.
_SIZES = (4, 6, 18)
_SB3 = ("ppo", "a2c", "qr_dqn")
# Written out here, not read from games.atari.actions: a policy type moved to the
# other list there must fail.
_ROWS = frozenset({"epsilon_greedy", "ucb_q", "neural_dqn", "reinforce", "qr_dqn"})
_SCORED = frozenset({"hill_climbing", "neural_net", "genetic", "cmaes", "lstm"})
_HEADS = frozenset({"ppo", "a2c", "sac", "td3", "recurrent_ppo"})
_SCORED_TAG = "atari-argmax-reset-centred"
_LISTED = [p for p in listed_policies("atari") if p not in _SB3]
_VECTOR = [p for p in _LISTED if p in _SCORED]


class _Inner:
    """Stand-in ALE env with random RAM; keeps the last action sent.

    With *changing* only that many bytes vary; the others hold one value for the
    whole episode, as most of a real game's RAM does.
    """

    def __init__(self, n_actions: int, changing: int = 128) -> None:
        self.action_space = spaces.Discrete(n_actions)
        self.rng = np.random.default_rng(7)
        self.sent = -1
        self.changing = changing
        self.ram = self.rng.integers(0, 256, 128).astype(np.uint8)

    def _obs(self) -> np.ndarray:
        self.ram[: self.changing] = self.rng.integers(0, 256, self.changing)
        return self.ram.copy()

    def reset(self, **_):
        return self._obs(), {}

    def step(self, action):
        self.sent = int(action)
        return self._obs(), 0.0, False, False, {}

    def close(self) -> None:
        pass


@contextlib.contextmanager
def _fake_ale(inner: _Inner):
    stub = {} if _HAS_ALE else {"ale_py": sys.modules.get("ale_py") or types.ModuleType("ale_py")}
    with mock.patch.dict(sys.modules, stub), mock.patch("games.atari.env.gym.make", return_value=inner):
        yield


def _make_env(n_actions: int, **kwargs) -> tuple[AtariEnv, _Inner]:
    inner = _Inner(n_actions)
    with _fake_ale(inner):
        return AtariEnv(max_episode_steps=10**9, **kwargs), inner


def _spec(tmp_path, policy_type: str, n_actions: int):
    """The adapter's spec for a game with *n_actions* actions."""
    with _fake_ale(_Inner(n_actions)):
        return build_game_spec("atari", tmp_path, policy_type)


def _bin(value: float, n_actions: int) -> int:
    return min(int((value + 1.0) / 2.0 * n_actions), n_actions - 1)


@pytest.fixture(autouse=True)
def _seeded(monkeypatch):
    """Seed the policies' unseeded generators and the legacy global one."""
    real = np.random.default_rng
    seeds = itertools.count(1000)
    monkeypatch.setattr(np.random, "default_rng", lambda seed=None: real(next(seeds) if seed is None else seed))
    np.random.seed(0)


def _actors(tmp_path, policy_type: str, n_actions: int, policy_params: dict | None = None):
    """Randomly weighted individuals of *policy_type*, as training would build them.

    Lazy: the samplers stop taking more once every action has been seen.
    """
    for i in range(40):
        path = tmp_path / f"{i}"
        path.mkdir()
        spec, params = _spec(path, policy_type, n_actions)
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


def _sample(env: AtariEnv, actors, steps: int = 100) -> set[int]:
    n_actions = env.n_legal_actions
    seen: set[int] = set()
    for actor in actors:
        obs, _ = env.reset()
        actor.on_episode_start(info={})
        for _ in range(steps):
            action = actor(obs)
            obs, _, _, _, info = env.step(action)
            seen.add(info["action_index"])
        if len(seen) == n_actions:
            break
    return seen


# lstm: its output stays near the middle bins at the default initial_sigma of 0.05.
_PARAMS = {"lstm": {"initial_sigma": 0.5}}


@pytest.mark.parametrize("n_actions", _SIZES)
@pytest.mark.parametrize("policy_type", _LISTED)
def test_listed_policy_reaches_every_action(policy_type, n_actions, tmp_path):
    env, _ = _make_env(n_actions, row_actions=policy_type in _ROWS, centre_obs=policy_type in _SCORED)
    actors = _actors(tmp_path, policy_type, n_actions, _PARAMS.get(policy_type))
    assert _sample(env, actors) == set(range(n_actions))


@pytest.mark.parametrize("n_actions", _SIZES)
@pytest.mark.parametrize("policy_type", _VECTOR)
def test_score_head_output_is_one_bin_centre_and_sent_as_that_action(policy_type, n_actions, tmp_path):
    env, inner = _make_env(n_actions, centre_obs=True)
    obs, _ = env.reset()
    centres = (2.0 * np.arange(n_actions) + 1.0) / n_actions - 1.0
    for actor in itertools.islice(_actors(tmp_path, policy_type, n_actions), 20):
        actor.on_episode_start(info={})
        for _ in range(50):
            action = actor(obs)
            obs, *_ = env.step(action)
            assert action.shape == (1,)
            assert np.isclose(centres[inner.sent], action[0], atol=1e-6)


@pytest.mark.parametrize("n_actions", (4, 6, 18))
@pytest.mark.parametrize("policy_type", _VECTOR)
def test_random_policies_do_not_saturate_to_the_first_or_last_action(policy_type, n_actions, tmp_path):
    """Issue #699, with RAM that mostly holds still: linear outputs sat at -1 or 1 all episode.

    The first step is left out: its centred observation is all zeros, which forces action 0.
    """
    inner = _Inner(n_actions, changing=16)
    with _fake_ale(inner):
        spec, _ = build_game_spec("atari", tmp_path, policy_type)
        env = spec.make_env_fn()
    histogram = np.zeros(n_actions)
    one_action = 0
    for actor in itertools.islice(_actors(tmp_path, policy_type, n_actions), 40):
        obs, _ = env.reset()
        actor.on_episode_start(info={})
        seen = []
        for _ in range(100):
            obs, _, _, _, info = env.step(actor(obs))
            seen.append(info["action_index"])
        histogram += np.bincount(seen[1:], minlength=n_actions)
        one_action += len(set(seen[1:])) == 1
    share = histogram / histogram.sum()
    uniform = 2 / n_actions
    assert share[0] + share[-1] < uniform + 0.2, share.round(2)
    assert one_action <= 8, f"{one_action}/40 policies sent one action all episode"
    assert histogram.all()


def test_centred_observation_is_relative_to_the_reset_value():
    env, inner = _make_env(6, centre_obs=True)
    first, _ = env.reset()
    assert not first.any()
    start = inner.ram.astype(np.float32)
    obs, *_ = env.step(0)
    np.testing.assert_array_equal(obs, inner.ram.astype(np.float32) - start)
    assert env.observation_space.contains(obs)
    again, _ = env.reset()
    assert not again.any()


@pytest.mark.parametrize("n_actions", _SIZES)
def test_bins_are_equal_and_the_ends_are_the_first_and_last_action(n_actions):
    env, inner = _make_env(n_actions)
    env.reset()
    sent = []
    for value in np.linspace(-1.0, 1.0, 100 * n_actions + 1)[:-1] + 1.0 / (100 * n_actions):
        env.step(np.array([value], dtype=np.float32))
        sent.append(inner.sent)
    assert np.bincount(sent).tolist() == [100] * n_actions
    for value, index in ((-1.0, 0), (0.0, n_actions // 2), (1.0, n_actions - 1)):
        env.step(np.array([value], dtype=np.float32))
        assert inner.sent == index


@pytest.mark.parametrize("n_actions", _SIZES)
def test_table_rows_are_indices_and_missing_rows_are_noop(n_actions):
    """What main did for the row-emitting policies, unchanged."""
    env, inner = _make_env(n_actions, row_actions=True)
    env.reset()
    for row, action in enumerate(DISCRETE_ACTIONS):
        env.step(action)
        assert inner.sent == (row if row < n_actions else 0)
    assert env.action_space.high[0] == len(DISCRETE_ACTIONS) - 1


def test_integer_actions_are_indices():
    env, inner = _make_env(6)
    env.reset()
    for row in range(6):
        env.step(np.int64(row))
        assert inner.sent == row


@pytest.mark.parametrize("policy_type", sorted(_ROWS | _SCORED | _HEADS))
def test_adapter_picks_the_mapping_and_tag_by_policy_type(policy_type, tmp_path):
    spec, _ = _spec(tmp_path, policy_type, 6)
    rows = policy_type in _ROWS
    scored = policy_type in _SCORED
    assert spec.io_encoding == (None if rows else _SCORED_TAG if scored else IO_ENCODING)
    assert len(spec.discrete_actions) == (6 if scored else len(DISCRETE_ACTIONS))
    inner = _Inner(6)
    with _fake_ale(inner):
        env = spec.make_env_fn()
    obs, _ = env.reset()
    assert (not obs.any()) == scored
    env.step(np.array([1.0], dtype=np.float32))
    assert inner.sent == (1 if rows else 5)


def test_every_policy_atari_accepts_is_in_exactly_one_list(tmp_path):
    from framework.game_adapter import GAME_ADAPTERS
    from framework.policies import POLICY_REGISTRY
    from games.atari.actions import SCORE_HEAD_POLICY_TYPES

    for game in GAME_ADAPTERS:  # some games register policy types of their own
        GAME_ADAPTERS[game]()
    build_game_spec("atari", tmp_path, "genetic")
    accepted = {
        name
        for name, cls in POLICY_REGISTRY.items()
        if cls.__module__.startswith(("framework.", "games.")) and cls.compatible_with("atari")[0]
    }
    assert ROW_POLICY_TYPES == _ROWS
    assert SCORE_HEAD_POLICY_TYPES == _SCORED
    assert CONTINUOUS_POLICY_TYPES == _HEADS
    assert not _ROWS & _HEADS and not _ROWS & _SCORED and not _HEADS & _SCORED
    assert accepted == _ROWS | _SCORED | _HEADS


def test_unlisted_policy_type_raises(tmp_path):
    with pytest.raises(ValueError, match="ROW_POLICY_TYPES.*CONTINUOUS_POLICY_TYPES"):
        build_game_spec("atari", tmp_path, "invented_policy")
    # A type Atari rejects keeps its own reason.
    with pytest.raises(ValueError, match="cloneable"):
        io_encoding_for("alphazero_mcts")


@pytest.mark.parametrize("policy_type", _SB3)
def test_sb3_policy_reaches_every_action(policy_type, tmp_path):
    pytest.importorskip("stable_baselines3")
    pytest.importorskip("sb3_contrib")
    from framework.sb3_support import wrap_env_for_sb3

    spec, params = build_game_spec("atari", tmp_path, policy_type)
    params["policy_params"] = {"seed": 0}
    if policy_type == "qr_dqn":
        params["policy_params"]["buffer_size"] = 10
    policy = construct(spec, params, policy_type)
    env, inner = _make_env(6, row_actions=policy_type in _ROWS)
    wrapped = wrap_env_for_sb3(env, policy, spec.obs_spec)
    model = policy.build_model(wrapped)
    obs, _ = wrapped.reset()
    seen = set()
    for _ in range(600):
        action, _ = model.predict(obs, deterministic=False)
        if policy_type == "qr_dqn":
            action = model.action_space.sample()  # exploration; the greedy head is one row
        obs, *_ = wrapped.step(action)
        seen.add(inner.sent)
    assert seen == set(range(6))


# ---------------------------------------------------------------------------
# Saved weights
# ---------------------------------------------------------------------------


def _write_old_folder(path, spec, record: str) -> None:
    """A saved run as main left it: weights and, optionally, an untagged record."""
    from framework.obs_fingerprint import write_obs_fingerprint

    weights = path / "policy_weights.yaml"
    weights.write_text("action_weights: {}\n")
    if record == "untagged":
        write_obs_fingerprint(str(weights), spec.obs_spec)
    if record == "bins":  # what main wrote between issue #688 and issue #699
        write_obs_fingerprint(str(weights), spec.obs_spec, io_encoding=IO_ENCODING)


def _train(spec, params):
    from framework.run_config import RunConfig
    from framework.training import train_rl

    train_rl(spec, RunConfig.from_training_params(params), no_interrupt=True)


@pytest.mark.parametrize("record", ["untagged", "none", "bins"])
@pytest.mark.parametrize("policy_type", ["hill_climbing", "neural_net", "genetic", "cmaes", "lstm", "ppo"])
def test_old_weights_are_refused_before_the_game_starts(policy_type, record, tmp_path):
    if policy_type == "ppo" and record == "bins":
        pytest.skip("ppo still uses the bins")
    if policy_type == "ppo":
        pytest.importorskip("stable_baselines3")
    from framework.evaluate import load_saved_policy

    spec, params = build_game_spec("atari", tmp_path, policy_type)
    _write_old_folder(tmp_path, spec, record)
    started = mock.Mock(side_effect=AssertionError("the game was started"))
    with pytest.raises(ValueError, match="new experiment name"):
        _train(dataclasses.replace(spec, make_env_fn=started), params)
    with pytest.raises(ValueError, match="would not behave as trained"):
        load_saved_policy(spec, policy_type, {}, None)
    started.assert_not_called()


@pytest.mark.parametrize("policy_type", sorted(_ROWS))
def test_old_row_policy_weights_still_load(policy_type, tmp_path):
    from framework.obs_fingerprint import check_or_record_obs_fingerprint

    spec, _ = build_game_spec("atari", tmp_path, policy_type)
    _write_old_folder(tmp_path, spec, "untagged")
    record = tmp_path / "policy_weights_obs_scales.json"
    before = record.read_text()
    check_or_record_obs_fingerprint(spec.weights_file, spec.obs_spec, io_encoding=spec.io_encoding)
    assert record.read_text() == before


def test_re_initialize_moves_old_weights_aside_and_tags_the_new_record(tmp_path):
    from framework.obs_fingerprint import check_or_record_obs_fingerprint

    spec, _ = build_game_spec("atari", tmp_path, "genetic")
    _write_old_folder(tmp_path, spec, "untagged")
    check_or_record_obs_fingerprint(spec.weights_file, spec.obs_spec, re_initialize=True, io_encoding=spec.io_encoding)
    [made] = (tmp_path / "discarded").iterdir()
    assert (made / "policy_weights.yaml").exists()
    record = json.loads((tmp_path / "policy_weights_obs_scales.json").read_text())
    assert record["io_encoding"] == _SCORED_TAG


def _tree(root) -> dict:
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("entry", ["main", "setup"])
def test_refused_grid_leaves_the_old_folders_as_they_were(entry, tmp_path, monkeypatch):
    import grid_search
    from framework.game_adapter import GAME_ADAPTERS
    from framework.obs_fingerprint import write_obs_fingerprint
    from games.atari.obs_spec import ATARI_OBS_SPEC

    (tmp_path / "games").symlink_to(_ROOT / "games")
    monkeypatch.chdir(tmp_path)
    training = {"map_name": "Breakout-v5", "policy_type": "genetic", "in_game_episode_s": 2.0, "n_sims": 7}
    training["mutation_scale"] = [0.1, 0.2]
    combos, varied = grid_search._expand_grid(training, {})
    adapter = GAME_ADAPTERS["atari"]()
    names = [grid_search._make_experiment_name("g", c["_flat"], varied) for c in combos]
    # Only the second combo's folder is old: the first must not be written before the refusal either.
    weights = grid_search._experiment_paths(adapter, names[1], combos[1]["training_params"], None)[1]
    folder = (tmp_path / weights).parent
    folder.mkdir(parents=True)
    (folder / "policy_weights.yaml").write_text("action_weights: {}\n")
    (folder / "training_params.yaml").write_text("n_sims: 2\n")
    write_obs_fingerprint(weights, ATARI_OBS_SPEC, io_encoding=IO_ENCODING)
    before = _tree(tmp_path / "experiments")
    # Nothing may be trained; without this a missing check would train on the stand-in for ever.
    monkeypatch.setattr(grid_search, "train_rl", mock.Mock(side_effect=AssertionError("training started")))

    with _fake_ale(_Inner(4)), pytest.raises(ValueError, match="would not behave as trained"):
        if entry == "setup":  # what a distributed worker runs on its own machine
            grid_search._setup_experiment_dir(adapter, names[1], combos[1]["training_params"], {}, None)
        else:
            config = {"base_name": "g", "game": "atari", "training_params": training, "reward_params": {}}
            (tmp_path / "grid.yaml").write_text(yaml.dump(config))
            monkeypatch.setattr(sys, "argv", ["grid_search.py", "grid.yaml", "--no-interrupt"])
            grid_search.main()
    assert _tree(tmp_path / "experiments") == before


def _warm_start(tmp_path, name: str, policy_type: str, source=None):
    path = tmp_path / name
    path.mkdir()
    spec, params = build_game_spec("atari", path, policy_type)
    extra = {"ppo": {"n_steps": 8, "batch_size": 8}, "qr_dqn": {"buffer_size": 16, "learning_starts": 4}}
    params.update(n_sims=1, policy_params={"total_timesteps": 8, "seed": 0, **extra[policy_type]})
    if source is not None:
        params["policy_params"]["warm_start_from"] = str(source)
    (path / "reward_config.yaml").write_text((_ROOT / "games/atari/config/reward_config.yaml").read_text())
    env, _ = _make_env(6, row_actions=policy_type in _ROWS)
    env.set_episode_time_limit = lambda seconds: None
    env.get_episode_time_limit = lambda: None
    _train(dataclasses.replace(spec, make_env_fn=lambda: env, save_results_fn=None), params)
    return path


def test_warm_start_refuses_an_old_continuous_source(tmp_path):
    pytest.importorskip("stable_baselines3")
    source = _warm_start(tmp_path, "source", "ppo")
    _warm_start(tmp_path, "from_current", "ppo", source)
    record = source / "policy_weights_obs_scales.json"
    data = json.loads(record.read_text())
    del data["io_encoding"]  # what main wrote: same names and scales
    record.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Cannot warm-start"):
        _warm_start(tmp_path, "from_old", "ppo", source)


def test_warm_start_accepts_an_old_row_policy_source(tmp_path):
    pytest.importorskip("stable_baselines3")
    pytest.importorskip("sb3_contrib")
    source = _warm_start(tmp_path, "source", "qr_dqn")
    assert "io_encoding" not in json.loads((source / "policy_weights_obs_scales.json").read_text())
    _warm_start(tmp_path, "warm", "qr_dqn", source)


@pytest.mark.parametrize(("policy_type", "refused"), [("genetic", True), ("neural_dqn", False)])
def test_eval_applies_the_same_check_and_mapping(policy_type, refused, tmp_path, monkeypatch):
    import games.atari.adapter as atari_adapter
    from framework.obs_fingerprint import write_obs_fingerprint
    from games.atari.adapter import AtariAdapter
    from games.atari.eval import eval_atari
    from games.atari.obs_spec import ATARI_OBS_SPEC

    monkeypatch.setattr(AtariAdapter, "config_dir", str(_ROOT / "games/atari/config"))
    monkeypatch.setattr(AtariAdapter, "experiment_dir", lambda *_: str(tmp_path))
    (tmp_path / "training_params.yaml").write_text(f"policy_type: {policy_type}\n")
    spec, params = build_game_spec("atari", tmp_path, policy_type)
    construct(spec, params, policy_type).save(spec.weights_file)
    write_obs_fingerprint(spec.weights_file, ATARI_OBS_SPEC)  # untagged, as main wrote it
    make_env = mock.Mock(side_effect=KeyboardInterrupt("env built"))
    monkeypatch.setattr(atari_adapter, "make_env", make_env)
    args = SimpleNamespace(track=None, num_episodes=1)
    if refused:
        with pytest.raises(ValueError, match="would not behave as trained"):
            eval_atari("x", args)
        make_env.assert_not_called()
    else:
        with pytest.raises(KeyboardInterrupt):
            eval_atari("x", args)
        assert make_env.call_args.kwargs["row_actions"] is True


# ---------------------------------------------------------------------------
# Real ALE games
# ---------------------------------------------------------------------------


@_needs_ale
def test_trained_score_head_champion_reloads_and_evaluates(tmp_path, monkeypatch):
    import games.atari.adapter as atari_adapter
    from games.atari.adapter import AtariAdapter
    from games.atari.eval import eval_atari

    monkeypatch.setattr(AtariAdapter, "config_dir", str(_ROOT / "games/atari/config"))
    monkeypatch.setattr(AtariAdapter, "experiment_dir", lambda *_: str(tmp_path))
    (tmp_path / "training_params.yaml").write_text("policy_type: genetic\n")
    (tmp_path / "reward_config.yaml").write_text((_ROOT / "games/atari/config/reward_config.yaml").read_text())
    spec, params = _spec(tmp_path, "genetic", 6)
    params.update(n_sims=2, policy_params={"population_size": 4})
    env, _ = _make_env(6, centre_obs=True)
    env.set_episode_time_limit = lambda seconds: None
    env.get_episode_time_limit = lambda: None
    env.step = _truncating(env.step, 20)
    _train(dataclasses.replace(spec, make_env_fn=lambda: env, save_results_fn=None), params)
    assert "action_5_weights" in (tmp_path / "policy_weights.yaml").read_text()

    seen = {}

    def _make(**kwargs):
        seen.update(kwargs)
        raise KeyboardInterrupt("env built")

    monkeypatch.setattr(atari_adapter, "make_env", _make)
    monkeypatch.setattr(atari_adapter, "legal_action_count", lambda _: 6)
    with pytest.raises(KeyboardInterrupt):
        eval_atari("x", SimpleNamespace(track=None, num_episodes=1))
    assert seen["centre_obs"] is True and seen["row_actions"] is False


def _truncating(step, limit: int):
    """*step* with the episode cut off after *limit* steps."""
    count = itertools.count(1)

    def _step(action):
        obs, reward, terminated, _, info = step(action)
        return obs, reward, terminated, next(count) % limit == 0, info

    return _step


@_needs_ale
@pytest.mark.parametrize(("map_name", "n_actions"), [("Breakout-v5", 4), ("Pong-v5", 6), ("Seaquest-v5", 18)])
def test_real_game_head_has_one_output_per_action(map_name, n_actions, tmp_path):
    spec, _ = build_game_spec("atari", tmp_path, "genetic")
    assert len(spec.discrete_actions) == 6  # the master config's Pong
    from games.atari.env import legal_action_count

    assert legal_action_count(map_name) == n_actions


@_needs_ale
@pytest.mark.parametrize(("map_name", "n_actions"), [("Breakout-v5", 4), ("Pong-v5", 6), ("Seaquest-v5", 18)])
def test_real_game_gets_every_action_from_random_linear_policies(map_name, n_actions, tmp_path):
    sent: list[int] = []
    env = AtariEnv(map_name=map_name, max_episode_steps=200, centre_obs=True)
    try:
        assert env.n_legal_actions == n_actions
        real_step = env._env.step
        env._env.step = lambda action: sent.append(int(action)) or real_step(action)
        obs, _ = env.reset(seed=0)
        for actor in itertools.islice(_actors(tmp_path, "genetic", n_actions), 30):
            for _ in range(20):
                action = actor(obs)
                obs, _, terminated, truncated, _ = env.step(action)
                assert sent[-1] == _bin(float(action[0]), n_actions)  # the row's own bin
                if terminated or truncated:
                    obs, _ = env.reset(seed=0)
        assert set(sent) == set(range(n_actions))
    finally:
        env.close()
