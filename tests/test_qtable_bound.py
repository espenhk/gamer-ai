"""Q-table size cap and LRU eviction (#536)."""

import logging

import numpy as np
import pytest

from framework.obs_spec import ObsDim, ObsSpec
from framework.policies import EpsilonGreedyPolicy, UCBQPolicy

N_ACTIONS = 3


def _build(cls, max_states):
    spec = ObsSpec([ObsDim("a", 1.0, ""), ObsDim("b", 1.0, "")])
    # 1000 bins over [-1, 1] makes obs spaced 0.05 apart map to distinct states
    return cls(spec, np.eye(N_ACTIONS, dtype=np.float32), n_bins=1000, max_states=max_states)


def _step(p, i):
    obs = np.array([-0.99 + 0.05 * i, 0.0], dtype=np.float32)
    p.update(obs, 0, 1.0, obs, False)


def _fill(p, n):
    for i in range(n):
        _step(p, i)


@pytest.mark.parametrize("cls", [EpsilonGreedyPolicy, UCBQPolicy])
def test_tables_stay_capped_and_in_sync(cls, caplog):
    p = _build(cls, 4)
    with caplog.at_level(logging.WARNING):
        _fill(p, 30)
    assert len(p._q_table) == 4
    assert set(p._n_sa) <= set(p._q_table) and set(p._n_s) <= set(p._q_table)
    assert p.n_evictions > 0
    assert sum("max_states" in r.message for r in caplog.records) == 1


def test_recently_used_state_survives():
    p = _build(EpsilonGreedyPolicy, 3)
    _step(p, 0)
    hot = next(iter(p._q_table))
    for i in range(1, 12):
        _step(p, i)
        _step(p, 0)
    assert hot in p._q_table


def test_over_cap_table_saves_and_reloads(tmp_path):
    p = _build(EpsilonGreedyPolicy, 5)
    _fill(p, 20)
    path = str(tmp_path / "w.yaml")
    p.save(path)
    assert (tmp_path / "w_qtable.npz").exists()
    q = _build(EpsilonGreedyPolicy, 5)
    q._load_table(path)
    assert q._q_table.keys() == p._q_table.keys()


def test_load_into_smaller_cap_trims_loudly(tmp_path, caplog):
    p = _build(EpsilonGreedyPolicy, 10)
    _fill(p, 10)
    path = str(tmp_path / "w.yaml")
    p.save(path)
    q = _build(EpsilonGreedyPolicy, 4)
    with caplog.at_level(logging.WARNING):
        q._load_table(path)
    assert len(q._q_table) == 4 and len(q._n_sa) <= 4 and len(q._n_s) <= 4
    assert any("max_states=4" in r.message for r in caplog.records)


def test_max_states_validated():
    with pytest.raises(ValueError):
        _build(EpsilonGreedyPolicy, 1)


@pytest.mark.parametrize("cls", [EpsilonGreedyPolicy, UCBQPolicy])
def test_max_states_policy_param(cls, tmp_path):
    spec = ObsSpec([ObsDim("a", 1.0, ""), ObsDim("b", 1.0, "")])
    p = cls._construct_or_resume(
        obs_spec=spec,
        head_names=None,
        discrete_actions=np.eye(N_ACTIONS, dtype=np.float32),
        weights_file=str(tmp_path / "w.yaml"),
        policy_params={"max_states": 7},
        re_initialize=False,
    )
    assert p._max_states == 7 and p.to_cfg()["max_states"] == 7
