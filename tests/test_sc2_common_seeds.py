"""Common random numbers for population evaluation (issue #583).

No SC2 or PySC2 needed: the client runs against a mocked PySC2 env, and the
greedy loops against a fake env that records which episode each reset played.
"""

from __future__ import annotations

import itertools
import multiprocessing as mp
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from framework.parallel_eval import Candidate, EpisodeResult, _worker_main
from framework.run_config import RunConfig
from framework.training import EpisodeResult as LoopEpisodeResult
from framework.training import (
    _generation_seed,
    _greedy_loop_cmaes,
    _greedy_loop_genetic,
    _split_champion_reward,
    _with_champion,
    train_rl,
)
from games.sc2.adapter import SC2Adapter
from games.sc2.client import EPISODE_SEED_OFFSETS, EPISODE_SEED_STRIDE, SC2Client
from games.sc2.sc2_policies import SC2CMAESPolicy, SC2GeneticPolicy

_POP = 4
_EVAL_EPISODES = 2
_GENERATIONS = 3


# ---------------------------------------------------------------------------
# SC2Client.set_episode_seed
# ---------------------------------------------------------------------------


@pytest.fixture
def sc_pb(monkeypatch):
    """Stand in for ``s2clientprotocol.sc2api_pb2``."""
    module = ModuleType("s2clientprotocol")
    module.sc2api_pb2 = SimpleNamespace(RequestQuickSave=lambda: "save", RequestQuickLoad=lambda: "load")
    monkeypatch.setitem(sys.modules, "s2clientprotocol", module)


def _client_with_fake_env(**kwargs) -> tuple[SC2Client, MagicMock]:
    """Client whose PySC2 env is a mock that logs, in order, the calls made on it."""
    client = SC2Client(map_name="MoveToBeacon", **kwargs)
    env = MagicMock()
    log = MagicMock()
    controller = env._controllers[0]
    log.attach_mock(env._create_join, "create")
    log.attach_mock(controller._client.send, "send")
    log.attach_mock(controller.restart, "restart")

    def make(random_seed=None):
        log.launch(random_seed)
        return env

    client._make_sc2_env = make
    return client, log


def _calls(log: MagicMock) -> list:
    out = [(name, *args, *kwargs) for name, args, kwargs in log.mock_calls]
    log.reset_mock()
    return out


def _restarts(calls: list) -> int:
    return calls.count(("restart",))


def test_game_is_created_once_per_seed_and_rewound_for_every_episode(sc_pb):
    client, log = _client_with_fake_env()

    client.set_episode_seed(11, 0)
    calls = _calls(log)
    offset = _restarts(calls)
    assert offset < EPISODE_SEED_OFFSETS
    assert calls == [("launch", 11), ("send", "quick_save"), ("send", "quick_load")] + [("restart",)] * offset

    # Same seed: no new game, only a rewind; episode k is k strides of restarts further on.
    client.set_episode_seed(11, 2)
    assert _calls(log) == [("send", "quick_load")] + [("restart",)] * (2 * EPISODE_SEED_STRIDE + offset)
    # A stride has to clear a whole episode's worth of the random stream.
    assert EPISODE_SEED_STRIDE >= 30

    # New seed: a new game on the running binary, then saved.
    client.set_episode_seed(12, 0)
    assert _calls(log)[:3] == [("create",), ("send", "quick_save"), ("send", "quick_load")]
    assert client._sc2_env._random_seed == 12
    # reset() restarts once more rather than reusing the loaded game.
    assert client._sc2_env._episode_count == 1


def test_first_episodes_of_the_seeds_do_not_all_start_from_the_same_unit_slots(sc_pb):
    """The restart count after the quickload sets which unit the game draws on top (issue #734)."""
    client, log = _client_with_fake_env()
    counts = []
    for seed in [*range(40), *range(40)]:
        client.set_episode_seed(seed, 0)
        counts.append(_restarts(_calls(log)))

    assert counts[:40] == counts[40:]  # the seed alone fixes it
    assert len(set(counts)) >= 8  # main before issue #734: always 0
    assert max(counts) < EPISODE_SEED_OFFSETS


def test_close_forgets_the_saved_game(sc_pb):
    client, log = _client_with_fake_env()
    client.set_episode_seed(11)
    client.close()
    log.reset_mock()
    client.set_episode_seed(11)
    assert _calls(log)[0] == ("launch", 11)


@pytest.mark.parametrize("kwargs", [{"self_play": True}, {"play_mode": True}])
def test_seeding_rejects_two_agent_games(kwargs):
    client, _ = _client_with_fake_env(**kwargs)
    with pytest.raises(ValueError, match="minigames"):
        client.set_episode_seed(1)


def test_seeding_rejects_ladder_maps():
    with pytest.raises(ValueError, match="minigames"):
        SC2Client(map_name="Simple64").set_episode_seed(1)


def _fake_pysc2(monkeypatch, *, supported: bool = True) -> None:
    """Stand in for the PySC2 modules the support check looks at."""

    class _Env:
        def _create_join(self):
            return self._controllers

    class _OtherEnv:
        def _create_join(self):
            return None

    class _Controller:
        def restart(self):
            pass

    for name, attrs in {
        "pysc2": {},
        "pysc2.env": {},
        "pysc2.env.sc2_env": {"SC2Env": _Env if supported else _OtherEnv},
        "pysc2.lib": {},
        "pysc2.lib.remote_controller": {"RemoteController": _Controller},
        "s2clientprotocol": {},
        "s2clientprotocol.sc2api_pb2": {"RequestQuickSave": object, "RequestQuickLoad": object},
    }.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(sys.modules[parent], child, module)


def test_support_check_accepts_a_minigame_without_launching_it(monkeypatch):
    _fake_pysc2(monkeypatch)
    client, log = _client_with_fake_env()

    client.check_episode_seed_support()

    assert _calls(log) == []


def test_support_check_rejects_a_pysc2_without_the_internals(monkeypatch):
    _fake_pysc2(monkeypatch, supported=False)
    with pytest.raises(ValueError, match="internals"):
        SC2Client(map_name="MoveToBeacon").check_episode_seed_support()


@pytest.mark.parametrize(
    "overrides",
    [{"map_name": "Simple64"}, {"map_name": "MoveToBeacon", "self_play": True}],
    ids=["ladder", "self_play"],
)
def test_train_rl_rejects_unsupported_games_before_spawning_workers(overrides, tmp_path, monkeypatch):
    """A worker that raises dies and the parent hangs, so this must fail in the parent."""
    monkeypatch.setattr("framework.training._maybe_build_evaluator", lambda **kwargs: pytest.fail("workers spawned"))
    params = {
        "policy_type": "sc2_cmaes",
        "common_episode_seeds": True,
        "n_workers": 2,
        "n_sims": 1,
        "population_size": 4,
        "in_game_episode_s": 60.0,
        "policy_params": {"population_size": 4},
        **overrides,
    }
    spec = SC2Adapter().build_game_spec(
        "seeds", str(tmp_path), str(tmp_path / "weights.yaml"), str(tmp_path / "reward_config.yaml"), params, None
    )

    with pytest.raises(ValueError, match="minigames"):
        train_rl(spec, RunConfig.from_training_params(params), no_interrupt=True)


# ---------------------------------------------------------------------------
# Greedy loops and parallel worker
# ---------------------------------------------------------------------------


class _SeedEnv:
    """One-step episodes; logs the ``(seed, episode)`` each reset played."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.played: list[tuple | None] = []
        self._next: tuple | None = None

    def set_episode_seed(self, seed: int, episode: int = 0) -> None:
        self._next = (seed, episode)

    def get_episode_time_limit(self):
        return None

    def set_episode_time_limit(self, seconds) -> None:
        pass

    def reset(self):
        self.played.append(self._next)
        self._next = None
        return np.zeros(self.dim, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(self.dim, dtype=np.float32), float(self.played[-1] is not None), True, False, {}

    def save_replay(self, *args, **kwargs):
        return None


def _make_policy(kind: str):
    if kind == "cmaes":
        policy = SC2CMAESPolicy(population_size=_POP, eval_episodes=_EVAL_EPISODES, fn_subset="minigame_move")
        return policy, _greedy_loop_cmaes, policy._obs_spec.dim
    policy = SC2GeneticPolicy(population_size=_POP, elite_k=2, eval_episodes=_EVAL_EPISODES, fn_subset="minigame_move")
    policy.initialize_random()
    return policy, _greedy_loop_genetic, policy._obs_spec.dim


def test_generation_seed_is_stable_nonzero_and_new_each_generation():
    seeds = [_generation_seed(0, g) for g in range(1, 200)]
    assert seeds == [_generation_seed(0, g) for g in range(1, 200)]
    assert len(set(seeds)) == len(seeds)
    assert all(0 < s < 2**31 for s in seeds)
    assert _generation_seed(1, 1) != _generation_seed(0, 1)


@pytest.mark.parametrize("kind", ["cmaes", "genetic"])
def test_every_candidate_and_the_champion_play_the_generation_episodes(kind, tmp_path):
    policy, loop, dim = _make_policy(kind)
    env = _SeedEnv(dim)
    saved: list = []  # one entry per replay the loop asked for
    env.save_replay = lambda *args, **kwargs: saved.append(args)

    result = loop(env, policy, _GENERATIONS, str(tmp_path / "weights.yaml"), episode_seed_base=5)

    played = iter(env.played)
    for generation in range(1, _GENERATIONS + 1):
        seed = _generation_seed(5, generation)
        n_scored = result.greedy_sims[generation - 1].total_steps // _EVAL_EPISODES  # one step each
        assert n_scored in (_POP, _POP + 1)
        for _ in range(n_scored):
            assert [next(played) for _ in range(_EVAL_EPISODES)] == [(seed, e) for e in range(_EVAL_EPISODES)]
    assert next(played, None) is None
    # The champion was scored again: as an extra candidate, or as an elite in the population.
    assert policy._champion is not None
    assert not saved
    assert (tmp_path / "weights.yaml").exists()


def _scripted_episodes(monkeypatch, score) -> None:
    """Make every episode worth ``score(policy)``, and say so in its info."""

    def run(env, policy, obs, **kwargs):
        reward = float(score(policy))
        info = {"episode_reward_components": {"score": reward}}
        return LoopEpisodeResult(reward=reward, info=info, throttle_counts=[0, 0, 0], total_steps=1, trace=None)

    monkeypatch.setattr("framework.training._run_episode", run)


class _FakeEvaluator:
    """Parallel path: the champion is the candidate appended after the generation."""

    n_workers = 2

    def evaluate(self, candidates, **kwargs):
        out = []
        for c in candidates:
            reward = 100.0 if c.individual_idx == _POP else float(c.individual_idx)
            info = {"episode_reward_components": {"score": reward}}
            out.append(EpisodeResult(c.individual_idx, reward, info, None, 1))
        return out


@pytest.mark.parametrize("parallel", [False, True], ids=["serial", "parallel"])
@pytest.mark.parametrize("kind", ["cmaes", "genetic"])
def test_record_describes_the_individual_whose_reward_it_holds(kind, parallel, tmp_path, monkeypatch):
    """A champion outside the generation that beats all of it must not lend the record its info."""
    policy, loop, dim = _make_policy(kind)
    champion = SC2GeneticPolicy(population_size=2, elite_k=1, fn_subset="minigame_move")
    champion.initialize_random()
    champion = champion.population[0]
    policy._champion, policy._champion_reward = champion, 50.0
    order = itertools.count()
    scores: dict[int, int] = {}  # one score per individual, so both its episodes agree
    _scripted_episodes(monkeypatch, lambda p: 100.0 if p is champion else scores.setdefault(id(p), next(order)))

    result = loop(
        _SeedEnv(dim),
        policy,
        1,
        str(tmp_path / "weights.yaml"),
        episode_seed_base=0,
        evaluator=_FakeEvaluator() if parallel else None,
    )

    [sim] = result.greedy_sims
    assert sim.reward < 100.0
    assert sim.reward_components["score"] == sim.reward
    assert policy.champion_reward == 100.0 and policy._champion is champion
    assert sim.game_extras["champion_reward"] == 100.0


@pytest.mark.parametrize("seed_base", [None, 0], ids=["unseeded", "seeded"])
def test_genetic_mutation_scale_is_not_adapted_under_shared_seeds(seed_base, tmp_path, monkeypatch):
    """Every generation "improves" here; only the unseeded loop may read that as success."""
    policy, loop, dim = _make_policy("genetic")
    start = policy.mutation_scale
    order = itertools.count()
    _scripted_episodes(monkeypatch, lambda p: next(order))

    result = loop(_SeedEnv(dim), policy, 12, str(tmp_path / "weights.yaml"), episode_seed_base=seed_base)

    assert sum(s.improved for s in result.greedy_sims) > 12 / 5
    if seed_base is None:
        assert policy.mutation_scale > start
    else:
        assert policy.mutation_scale == start


def test_champion_is_added_once_and_scored_on_the_shared_episodes():
    champion, a, b = object(), object(), object()
    policy = SimpleNamespace(_champion=champion, champion_reward=9.0)
    policy._champion_reward = 9.0

    assert _with_champion(policy, [a, b], 1) == [a, b, champion]
    assert _with_champion(policy, [champion, b], 1) == [champion, b]
    assert _with_champion(policy, [a, b], None) == [a, b]

    assert _split_champion_reward(policy, [1.0, 2.0, 3.0], [a, b, champion], 2) == [1.0, 2.0]
    assert policy._champion_reward == 3.0
    assert _split_champion_reward(policy, [4.0, 5.0], [champion, b], 2) == [4.0, 5.0]
    assert policy._champion_reward == 4.0


def test_placeholder_champion_in_the_population_keeps_no_reward():
    """The genetic loop starts with population[0] as champion; a tie must not block the first save."""
    member = object()
    policy = SimpleNamespace(_champion=member, champion_reward=float("-inf"), _champion_reward=float("-inf"))

    _split_champion_reward(policy, [0.0], [member], 1)

    assert policy._champion_reward == float("-inf")


@pytest.mark.parametrize("kind", ["cmaes", "genetic"])
def test_champion_reward_is_replaced_by_its_score_on_the_new_episodes(kind, tmp_path):
    policy, loop, dim = _make_policy(kind)
    env = _SeedEnv(dim)
    loop(env, policy, 1, str(tmp_path / "weights.yaml"), episode_seed_base=0)
    policy._champion_reward = 1000.0  # a lucky score from an easier sequence

    loop(env, policy, 1, str(tmp_path / "weights.yaml"), episode_seed_base=0)

    assert policy.champion_reward < 1000.0


@pytest.mark.parametrize("kind", ["cmaes", "genetic"])
def test_loops_do_not_seed_by_default(kind, tmp_path):
    policy, loop, dim = _make_policy(kind)
    env = _SeedEnv(dim)

    result = loop(env, policy, 2, str(tmp_path / "weights.yaml"))

    assert env.played == [None] * (2 * _POP * _EVAL_EPISODES)
    assert all("champion_reward" not in (s.game_extras or {}) for s in result.greedy_sims)


def test_parallel_worker_seeds_each_episode_of_a_candidate(monkeypatch):
    monkeypatch.setattr("framework.parallel_eval.np.random.seed", lambda seed: None)
    policy, _, dim = _make_policy("genetic")
    env = _SeedEnv(dim)
    jobs: mp.Queue = mp.Queue()
    results: mp.Queue = mp.Queue()
    member = policy.population[0]
    jobs.put((Candidate(0, member.to_flat(), eval_episodes=3, episode_seed=77), None, 0, None))
    jobs.put("__shutdown__")

    _worker_main(jobs, results, lambda: env, member, 0, 0)

    assert env.played == [(77, 0), (77, 1), (77, 2)]
    assert results.get(timeout=5).reward == 1.0
