"""Common random numbers for population evaluation (issue #583).

No SC2 or PySC2 needed: the client runs against a mocked PySC2 env, and the
greedy loops against a fake env that records which episode each reset played.
"""

from __future__ import annotations

import multiprocessing as mp
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from framework.parallel_eval import Candidate, _worker_main
from framework.training import (
    _generation_seed,
    _greedy_loop_cmaes,
    _greedy_loop_genetic,
    _split_champion_reward,
    _with_champion,
)
from games.sc2.client import SC2Client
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


def test_game_is_created_once_per_seed_and_rewound_for_every_episode(sc_pb):
    client, log = _client_with_fake_env()

    client.set_episode_seed(11, 0)
    assert _calls(log) == [("launch", 11), ("send", "quick_save"), ("send", "quick_load")]

    # Same seed: no new game, only a rewind; episode k is k restarts further on.
    client.set_episode_seed(11, 2)
    assert _calls(log) == [("send", "quick_load"), ("restart",), ("restart",)]

    # New seed: a new game on the running binary, then saved.
    client.set_episode_seed(12, 0)
    assert _calls(log) == [("create",), ("send", "quick_save"), ("send", "quick_load")]
    assert client._sc2_env._random_seed == 12
    # reset() restarts once more rather than reusing the loaded game.
    assert client._sc2_env._episode_count == 1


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

    loop(env, policy, 2, str(tmp_path / "weights.yaml"))

    assert env.played == [None] * (2 * _POP * _EVAL_EPISODES)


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
