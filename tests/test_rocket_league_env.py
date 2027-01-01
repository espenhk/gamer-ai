"""Rocket League env and observation builder on a fake of RLGym 1.2.0.

Neither Rocket League nor rlgym is needed.  ``FakeGym`` and friends follow the
signatures and call order of the ``rlgym==1.2.0`` sdist on PyPI (file named at
each); nothing here shows that the real game behaves the same.
"""

from __future__ import annotations

import contextlib
import dataclasses
import sys
from pathlib import Path
from types import ModuleType
from unittest import mock

import numpy as np
import pytest
import yaml

import framework.base_env  # noqa: F401  (imported before sys.modules is patched)
from framework.run_config import RunConfig
from framework.training import train_rl
from games.rocket_league.actions import DISCRETE_ACTIONS, PROBE_ACTIONS, WARMUP_ACTION
from games.rocket_league.adapter import RocketLeagueAdapter
from games.rocket_league.obs_spec import BASE_OBS_DIM, OBS_NAMES, OBS_SCALES
from games.rocket_league.reward import RocketLeagueRewardConfig

_ROOT = Path(__file__).resolve().parents[1]


# --- rlgym/utils/gamestates/{physics_object,player_data,game_state}.py ---------
class FakePhysics:
    def __init__(self, position=(0, 0, 0), velocity=(0, 0, 0), angular=(0, 0, 0), forward=(1, 0, 0), up=(0, 0, 1)):
        self.position = np.array(position, dtype=np.float64)
        self.linear_velocity = np.array(velocity, dtype=np.float64)
        self.angular_velocity = np.array(angular, dtype=np.float64)
        self._forward, self._up = np.array(forward, dtype=np.float64), np.array(up, dtype=np.float64)

    def forward(self):
        return self._forward

    def up(self):
        return self._up


class FakePlayer:
    def __init__(self, car_id=1, team_num=0, car=None, inverted=None, boost=0.33, on_ground=True, has_flip=True):
        self.car_id, self.team_num = car_id, team_num
        self.car_data = car or FakePhysics()
        self.inverted_car_data = inverted or FakePhysics()
        self.boost_amount, self.on_ground, self.has_flip = boost, on_ground, has_flip
        self.is_demoed = False
        self.ball_touched = False


class FakeState:
    def __init__(self, players=None):
        self.players = [FakePlayer()] if players is None else players
        self.ball, self.inverted_ball = FakePhysics(), FakePhysics()
        self.boost_pads = np.ones(34, dtype=np.float32)
        self.inverted_boost_pads = np.ones(34, dtype=np.float32)
        self.blue_score, self.orange_score = 0, 0
        self.last_touch = -1


# --- rlgym/utils/terminal_conditions/common_conditions.py ----------------------
class FakeGoalScoredCondition:
    def __init__(self):
        self.blue_score = 0
        self.orange_score = 0

    def reset(self, initial_state):
        pass

    def is_terminal(self, current_state):
        score = (current_state.blue_score, current_state.orange_score)
        changed = score != (self.blue_score, self.orange_score)
        self.blue_score, self.orange_score = score
        return changed


# --- rlgym/gym.py and rlgym/envs/match.py --------------------------------------
class FakeGym:
    def __init__(self, obs_builder, terminal_conditions):
        self.obs_builder, self.conditions = obs_builder, terminal_conditions
        self.state = FakeState()
        self.sent: np.ndarray | None = None
        self.closed = False
        #: Called with the state before each step is observed; tests script the game with it.
        self.on_step = lambda state: None
        # Match._auto_detect_obs_space: build_obs on an all-default state.
        assert obs_builder.get_obs_space() is None
        empty = FakeState([FakePlayer(car_id=0, team_num=-1, boost=-1)])
        empty.boost_pads = np.zeros(34, dtype=np.float32)
        obs_builder.reset(empty)
        obs_builder.pre_step(empty)
        self.obs_shape = np.shape(obs_builder.build_obs(empty.players[0], empty, np.zeros(8)))

    def _observations(self):
        self.obs_builder.pre_step(self.state)
        obs = [self.obs_builder.build_obs(p, self.state, np.zeros(8)) for p in self.state.players]
        return obs[0] if len(obs) == 1 else obs

    def reset(self, return_info=False):
        for condition in self.conditions:
            condition.reset(self.state)
        self.obs_builder.reset(self.state)
        obs = self._observations()
        return (obs, {"state": self.state, "result": 0}) if return_info else obs

    def step(self, actions):
        # DefaultAction.parse_actions, then Gym._send_actions' checks.
        actions = np.asarray(actions).copy()
        if actions.ndim == 1:
            actions = actions.reshape((-1, 8))
        actions[..., :5] = actions[..., :5].clip(-1, 1)
        actions[..., 5:] = actions[..., 5:] > 0
        assert actions.shape == (len(self.state.players), 8)
        self.sent = actions
        self.on_step(self.state)
        obs = self._observations()
        done = any(condition.is_terminal(self.state) for condition in self.conditions)
        return obs, 0.0, done, {"state": self.state, "result": 0}

    def close(self):
        self.closed = True


def _fake_modules():
    """``rlgym`` and the one submodule the env imports."""
    names = [
        "rlgym",
        "rlgym.utils",
        "rlgym.utils.terminal_conditions",
        "rlgym.utils.terminal_conditions.common_conditions",
    ]
    modules = {name: ModuleType(name) for name in names}
    rlgym = modules["rlgym"]
    rlgym.made = []

    # rlgym/make.py (defaults that matter here; the rest of the keywords are left out)
    def make(
        game_speed=100,
        tick_skip=8,
        spawn_opponents=False,
        self_play=None,
        team_size=1,
        terminal_conditions=(),
        obs_builder=None,
    ):
        rlgym.made.append({"tick_skip": tick_skip, "team_size": team_size, "spawn_opponents": spawn_opponents})
        assert self_play is None and team_size == 1 and not spawn_opponents
        gym = FakeGym(obs_builder, list(terminal_conditions))
        rlgym.last = gym
        return gym

    rlgym.make = make
    modules[names[-1]].GoalScoredCondition = FakeGoalScoredCondition
    return modules


@contextlib.contextmanager
def fake_rlgym():
    """Yields ``(env_module, fake_rlgym_module)``."""
    modules = _fake_modules()
    with mock.patch.dict(sys.modules, modules):
        import games.rocket_league.env as env_module

        with (
            mock.patch.object(env_module, "rlgym", modules["rlgym"]),
            mock.patch.dict(sys.modules, {"games.rocket_league.env": env_module}),
        ):
            yield env_module, modules["rlgym"]


@pytest.fixture
def rl():
    with fake_rlgym() as pair:
        yield pair


def _env(rl, **kwargs):
    env = rl[0].RocketLeagueEnv(**kwargs)
    return env, rl[1].last


def _named(obs) -> dict[str, float]:
    return dict(zip(OBS_NAMES, map(float, obs), strict=True))


def _vec(prefix: str, values) -> dict[str, float]:
    return {f"{prefix}_{axis}": float(v) for axis, v in zip("xyz", values)}


def _car_values(prefix: str, car: FakePhysics, flags: tuple) -> dict[str, float]:
    out = {
        **_vec(f"{prefix}pos", car.position),
        **_vec(f"{prefix}vel", car.linear_velocity),
        **_vec(f"{prefix}ang_vel", car.angular_velocity),
        **_vec(f"{prefix}forward", car.forward()),
        **_vec(f"{prefix}up", car.up()),
    }
    names = ("is_on_ground", "has_flip", "boost_amount")
    return out | {n: float(v) for n, v in zip(names, flags)}


def _car(seed: int) -> FakePhysics:
    return FakePhysics((100 * seed, -200 * seed, 17), (10 * seed, 20, 30), (0.1 * seed, 0.2, 0.3), (0, 1, 0), (0, 0, 1))


# --- observation ---------------------------------------------------------------


def test_every_feature_is_raw_and_in_spec_order(rl):
    env, gym = _env(rl)
    car = _car(1)
    gym.state.players = [FakePlayer(car=car, boost=0.5, on_ground=True, has_flip=False)]
    gym.state.ball = FakePhysics((1100, 2000, 93), (500, -600, 700), (1, 2, 3))
    obs, _ = env.reset()
    rel = gym.state.ball.position - car.position
    rel_vel = gym.state.ball.linear_velocity - car.linear_velocity
    goal_z = 642.775 / 2
    expected = {
        **_car_values("car_", car, (1.0, 0.0, 0.5)),
        **_vec("ball_pos", (1100, 2000, 93)),
        **_vec("ball_vel", (500, -600, 700)),
        **_vec("ball_ang_vel", (1, 2, 3)),
        **_vec("rel_ball_pos", rel),
        **_vec("rel_ball_vel", rel_vel),
        "dist_to_ball": np.linalg.norm(rel),
        "vel_towards_ball": np.dot(car.linear_velocity, rel) / np.linalg.norm(rel),
        "ball_to_opp_goal_dist": np.linalg.norm(np.array((0, 5120, goal_z)) - (1100, 2000, 93)),
        "ball_to_own_goal_dist": np.linalg.norm(np.array((0, -5120, goal_z)) - (1100, 2000, 93)),
        "car_to_opp_goal_dist": np.linalg.norm(np.array((0, 5120, goal_z)) - car.position),
        "car_to_own_goal_dist": np.linalg.norm(np.array((0, -5120, goal_z)) - car.position),
        **{f"boost_pad_{i}": 1.0 for i in range(10)},
    }
    got = _named(obs)
    for name in OBS_NAMES:
        assert got[name] == pytest.approx(expected.get(name, 0.0), rel=1e-5), name
    # What a policy sees: raw / scale, once.
    assert (obs / OBS_SCALES)[OBS_NAMES.index("car_pos_x")] == pytest.approx(100 / 4096)
    assert obs.shape == gym.obs_shape == env.observation_space.shape


def test_boost_pads_are_the_nearest_ten_nearest_first(rl):
    env, gym = _env(rl)
    # At the first pad (0, -4240): next come (0, -2816)'s neighbourhood pads.
    gym.state.players = [FakePlayer(car=FakePhysics((0, -4240, 17)))]
    gym.state.boost_pads = np.arange(34, dtype=np.float32)
    obs, _ = env.reset()
    pads = obs[-10:].astype(int).tolist()
    assert pads[0] == 0
    assert sorted(pads) == [0, 1, 2, 3, 4, 5, 6, 7, 10, 11]


def test_teammates_opponents_and_the_orange_mirror(rl):
    builder = sys.modules["games.rocket_league.obs_builder"].RocketLeagueObsBuilder()
    me = FakePlayer(car_id=5, team_num=1, car=_car(9), inverted=_car(1))
    mate = FakePlayer(car_id=6, team_num=1, inverted=_car(2), boost=0.6)
    opp = FakePlayer(car_id=1, team_num=0, inverted=_car(3), boost=0.7)
    state = FakeState([opp, me, mate])
    state.ball, state.inverted_ball = FakePhysics((9, 9, 9)), FakePhysics((1, 2, 3))
    got = _named(builder.build_obs(me, state, np.zeros(8)))
    assert got["car_pos_x"] == 100 and got["ball_pos_y"] == 2
    assert got["mate1_pos_x"] == 200 and got["mate1_boost"] == pytest.approx(0.6)
    assert got["mate2_pos_x"] == 0
    assert got["opp1_pos_x"] == 300 and got["opp1_boost"] == pytest.approx(0.7)
    assert got["rel_opp1_pos_x"] == 200 and got["rel_opp1_pos_y"] == -400


def test_an_observation_of_another_shape_is_refused(rl):
    """RLGym's DefaultObs would give 70 values for one car; they were once cut or padded."""
    env, gym = _env(rl)
    gym.obs_builder = mock.Mock(build_obs=mock.Mock(return_value=np.zeros(70)))
    with pytest.raises(ValueError, match=r"\(70,\)"):
        env.reset()


# --- env -----------------------------------------------------------------------


def test_rlgym_is_started_with_one_car_and_no_opponents(rl):
    _env(rl, tick_skip=12)
    assert rl[1].made == [{"tick_skip": 12, "team_size": 1, "spawn_opponents": False}]
    assert [type(c) for c in rl[1].last.conditions] == [FakeGoalScoredCondition]  # no 225-step timeout


def test_spaces_time_limit_and_close(rl):
    env, gym = _env(rl, max_episode_time_s=60.0)
    assert env.observation_space.shape == (BASE_OBS_DIM,)
    np.testing.assert_array_equal(env.action_space.low, [-1] * 5 + [0] * 3)
    np.testing.assert_array_equal(env.action_space.high, [1] * 8)
    env.set_episode_time_limit(120.0)
    assert env.get_episode_time_limit() == 120.0
    env.close()
    assert gym.closed


def test_one_row_of_actions_and_buttons_need_more_than_half(rl):
    env, gym = _env(rl)
    env.reset()
    *_, info = env.step(np.array([1.0, -1.0, 0.5, 0.0, 0.0, 0.3, 0.9, 0.0], dtype=np.float32))
    np.testing.assert_allclose(gym.sent, [[1.0, -1.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.0]])
    assert info["boosting"]


def _score(attr: str):
    def on_step(state):
        setattr(state, attr, getattr(state, attr) + 1)

    return on_step


@pytest.mark.parametrize(
    "attr, reason, reward",
    [("blue_score", "goal_scored", 10.0), ("orange_score", "goal_conceded", -5.0)],
)
def test_goals_are_read_from_the_score_and_end_the_episode(rl, attr, reason, reward):
    env, gym = _env(rl, reward_config=RocketLeagueRewardConfig(vel_to_ball_weight=0.0, step_penalty=0.0))
    for _ in range(2):  # the match score carries over to the next episode
        gym.on_step = lambda state: None
        env.reset()
        _, quiet, terminated, _, _ = env.step(np.zeros(8))
        assert quiet == 0.0 and not terminated
        gym.on_step = _score(attr)
        _, got, terminated, truncated, info = env.step(np.zeros(8))
        assert (got, terminated, truncated, info["termination_reason"]) == (reward, True, False, reason)


def test_a_touch_is_read_from_the_player_and_rewarded_once(rl):
    env, gym = _env(rl, reward_config=RocketLeagueRewardConfig(vel_to_ball_weight=0.0, step_penalty=0.0))
    env.reset()
    gym.on_step = lambda state: setattr(state.players[0], "ball_touched", True)
    rewards = [env.step(np.zeros(8))[1] for _ in range(2)]
    assert rewards == [1.0, 0.0]


def test_the_time_limit_counts_game_time(rl):
    env, _ = _env(rl, max_episode_time_s=1.0, tick_skip=8)  # 15 steps of 8 ticks at 120 Hz
    env.reset()
    for _ in range(14):
        assert not env.step(np.zeros(8))[3]
    _, _, terminated, truncated, info = env.step(np.zeros(8))
    assert truncated and not terminated
    assert info["termination_reason"] == "timeout" and info["elapsed_s"] == pytest.approx(1.0)


def test_terminal_info_carries_averages_and_a_bounded_heatmap(rl):
    env, gym = _env(rl, max_episode_time_s=2 * 8 / 120)
    gym.state.players = [FakePlayer(car=FakePhysics((3000, -4000, 17)), boost=0.6)]
    gym.on_step = lambda state: setattr(state.players[0], "ball_touched", True)
    for _ in range(2):  # the accumulators start again each episode
        env.reset()
        assert "episode_obs_averages" not in env.step(np.zeros(8))[4]
        info = env.step(np.zeros(8))[4]
        averages = info["episode_obs_averages"]
        assert averages["boost_amount"] == pytest.approx(0.6)
        assert averages["ball_touches"] == 2.0
        hist = np.array(info["episode_xy_hist"])
        assert hist.shape == (10, 8) and hist[1, 6] == 2 and hist.sum() == 2


@pytest.mark.parametrize("pos, cell", [((0, 6000, 0), (9, 4)), ((-9000, 0, 0), (5, 0)), ((9000, -9000, 0), (0, 7))])
def test_heatmap_clamps_positions_outside_the_field(rl, pos, cell):
    env, gym = _env(rl, max_episode_time_s=0.0)
    gym.state.players = [FakePlayer(car=FakePhysics(pos))]
    env.reset()
    hist = np.array(env.step(np.zeros(8))[4]["episode_xy_hist"])
    assert hist[cell] == 1


# --- end to end ----------------------------------------------------------------


def test_training_through_the_adapter_runs_on_the_fake(rl, tmp_path):
    params = yaml.safe_load((_ROOT / "games/rocket_league/config/training_params.yaml").read_text())
    params.update(n_sims=1, in_game_episode_s=1.0, policy_params={"population_size": 2, "elite_k": 1})
    (tmp_path / "reward_config.yaml").write_text((_ROOT / "games/rocket_league/config/reward_config.yaml").read_text())
    spec = RocketLeagueAdapter().build_game_spec(
        "smoke",
        str(tmp_path),
        str(tmp_path / "policy_weights.yaml"),
        str(tmp_path / "reward_config.yaml"),
        params,
        None,
    )
    spec = dataclasses.replace(spec, save_results_fn=None)
    data = train_rl(spec, RunConfig.from_training_params(params), no_interrupt=True)
    assert len(data.greedy_sims) == 1
    assert (tmp_path / "policy_weights.yaml").exists()
    assert rl[1].last.sent.shape == (1, 8)


# --- actions -------------------------------------------------------------------


def test_action_definitions_stay_in_bounds():
    assert DISCRETE_ACTIONS.shape[1] == 8
    assert len(PROBE_ACTIONS) == 6 and all(p.action.shape == (8,) for p in PROBE_ACTIONS)
    assert WARMUP_ACTION.shape == (8,)
    assert np.all(np.abs(DISCRETE_ACTIONS) <= 1.0) and np.all(DISCRETE_ACTIONS[:, 5:] >= 0.0)
