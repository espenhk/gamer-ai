"""Every Rocket League policy can use the whole action space (issue #682).

The actions are read from what the env sends to the (stubbed) RLGym env: every
signed dimension must take both signs and every button both states.
"""

from __future__ import annotations

import itertools
from unittest import mock

import numpy as np
import pytest
import yaml
from test_readme_policies import _ROOT, build_game_spec, construct, listed_policies
from test_rocket_league_env import fake_rlgym

_SIGNED = ("throttle", "steer", "pitch", "yaw", "roll")
_BUTTONS = ("jump", "boost", "handbrake")
_ALL = {f"{n}{s}" for n in _SIGNED for s in "+-"} | {f"{n}={v}" for n in _BUTTONS for v in (0, 1)}


def _make_env():
    """The env on the fake RLGym, seeing a car and ball somewhere new each step."""
    rng = np.random.default_rng(7)

    def move(state):
        for obj in (state.players[0].car_data, state.ball):
            obj.position = rng.uniform(-1.0, 1.0, 3) * (4096.0, 5120.0, 2044.0)
            obj.linear_velocity = rng.uniform(-2300.0, 2300.0, 3)

    with fake_rlgym() as (env_module, rlgym):
        env = env_module.RocketLeagueEnv(max_episode_time_s=1e9)
    inner = rlgym.last
    inner.on_step = move
    return env, inner


def _used(sent: np.ndarray) -> set[str]:
    assert sent.shape == (8,)
    assert np.all(np.abs(sent[:5]) <= 1.0)
    assert np.all((sent[5:] >= 0.0) & (sent[5:] <= 1.0))
    used = {f"{n}{'+' if v > 0 else '-'}" for n, v in zip(_SIGNED, sent[:5]) if v != 0}
    return used | {f"{n}={int(v > 0.5)}" for n, v in zip(_BUTTONS, sent[5:])}


@pytest.fixture(autouse=True)
def _seeded(monkeypatch):
    """Seed the policies' unseeded generators and the legacy global one."""
    real = np.random.default_rng
    seeds = itertools.count(1000)
    monkeypatch.setattr(np.random, "default_rng", lambda seed=None: real(next(seeds) if seed is None else seed))
    np.random.seed(0)


def _actors(tmp_path, policy_type: str, policy_params: dict | None = None):
    for i in range(4):
        path = tmp_path / f"{i}"
        path.mkdir()
        spec, params = build_game_spec("rocket_league", path, policy_type)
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


def _sample(actors, steps: int = 100) -> tuple[set[str], list[float]]:
    env, inner = _make_env()
    used: set[str] = set()
    steer: list[float] = []
    for actor in actors:
        obs, _ = env.reset()
        actor.on_episode_start(info={})
        for _ in range(steps):
            obs, *_ = env.step(actor(obs))
            used |= _used(inner.sent[0])
            steer.append(float(inner.sent[0, 1]))
        if used == _ALL:
            break
    return used, steer


@pytest.mark.parametrize("policy_type", listed_policies("rocket_league"))
def test_listed_policy_uses_the_whole_action_space(policy_type, tmp_path):
    used, _ = _sample(_actors(tmp_path, policy_type))
    assert _ALL - used == set()


def test_master_default_steers_continuously(tmp_path):
    master = yaml.safe_load((_ROOT / "games/rocket_league/config/training_params.yaml").read_text())
    used, steer = _sample(_actors(tmp_path, master["policy_type"], master["policy_params"]))
    assert _ALL - used == set()
    assert any(0.0 < abs(v) < 1.0 for v in steer)


def test_lstm_rejection_gives_the_real_reason(tmp_path):
    spec, params = build_game_spec("rocket_league", tmp_path, "lstm")
    with pytest.raises(ValueError, match="three outputs") as exc:
        construct(spec, params, "lstm")
    assert "'genetic'" in str(exc.value)
    assert "steer/accel/brake action encoding" not in str(exc.value)


def test_heads_decode_to_the_game_action():
    from games.rocket_league.actions import DISCRETE_ACTIONS, DISCRETE_HEAD_ACTIONS, POLICY_HEADS, decode_action

    heads = dict.fromkeys(POLICY_HEADS, 0.0) | {"throttle": -0.5, "steer_left": 1.0, "pitch_up": 0.75, "boost": 0.6}
    heads["pitch_down"] = 0.25
    sent = decode_action(np.array([heads[n] for n in POLICY_HEADS], dtype=np.float32))
    assert sent.tolist() == [-0.5, -1.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.0]
    team = decode_action(np.zeros((3, len(POLICY_HEADS)), dtype=np.float32))
    assert team.shape == (3, 8)
    np.testing.assert_array_equal(decode_action(DISCRETE_HEAD_ACTIONS), DISCRETE_ACTIONS)
    with pytest.raises(ValueError, match="expected 8 or 12"):
        decode_action(np.zeros(3))


def test_weights_tagged_before_the_observation_change_are_refused(tmp_path):
    """neural_dqn trained on the old three-car observation; its folder must not load."""
    from framework.obs_fingerprint import write_obs_fingerprint
    from framework.run_config import RunConfig
    from framework.training import train_rl

    spec, params = build_game_spec("rocket_league", tmp_path, "neural_dqn")
    (tmp_path / "policy_weights.yaml").write_text("policy_type: neural_dqn\n")
    write_obs_fingerprint(spec.weights_file, spec.obs_spec, io_encoding="rocket_league-paired-heads")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="would not behave as trained"):
        train_rl(spec, RunConfig.from_training_params(params), no_interrupt=True)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize("game", ["rocket_league", "minerl"])
def test_train_rl_refuses_weights_saved_before_the_change(game, tmp_path):
    """The refusal comes before the game is started."""
    import dataclasses

    from framework.run_config import RunConfig
    from framework.training import train_rl

    spec, params = build_game_spec(game, tmp_path, "genetic")
    (tmp_path / "policy_weights.yaml").write_text("throttle_weights: {}\n")
    env_factory = mock.Mock()
    spec = dataclasses.replace(spec, make_env_fn=env_factory)
    with pytest.raises(ValueError, match="would not behave as trained"):
        train_rl(spec, RunConfig.from_training_params(params), no_interrupt=True)
    env_factory.assert_not_called()
