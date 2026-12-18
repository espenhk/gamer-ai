"""Pickle-free Q-table persistence and the legacy .pkl migration script."""

import os
import pickle
import sys

import numpy as np
import pytest

from framework.policies import load_qtable_npz, save_qtable_npz

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import migrate_qtable_pkl  # noqa: E402


def _tables():
    q = {
        (0, 1, 2): np.array([1.0, 2.0, 3.0], dtype=np.float32),
        (2, 2, 0): np.array([0.5, 0.0, -1.0], dtype=np.float32),
    }
    n_sa = {k: np.array([1.0, 0.0, 2.0], dtype=np.float32) for k in q}
    n_s = {(0, 1, 2): 3, (2, 2, 0): 7}
    return q, n_sa, n_s


def _assert_equal(a, b):
    assert a[0].keys() == b[0].keys() and a[1].keys() == b[1].keys()
    for i in (0, 1):
        for k in a[i]:
            np.testing.assert_array_equal(a[i][k], b[i][k])
    assert a[2] == b[2]


def test_round_trip(tmp_path):
    t = _tables()
    p = str(tmp_path / "q.npz")
    save_qtable_npz(p, *t, n_actions=3)
    _assert_equal(load_qtable_npz(p), t)


def test_empty_round_trip(tmp_path):
    p = str(tmp_path / "q.npz")
    save_qtable_npz(p, {}, {}, {}, n_actions=3)
    assert load_qtable_npz(p) == ({}, {}, {})


def test_file_has_no_pickled_objects(tmp_path):
    p = str(tmp_path / "q.npz")
    save_qtable_npz(p, *_tables(), n_actions=3)
    with np.load(p, allow_pickle=False) as data:
        assert all(data[k].dtype != object for k in data.files)


def test_loader_rejects_pickled_npz(tmp_path):
    p = str(tmp_path / "evil.npz")
    np.savez(p, q_keys=np.array([{"a": 1}], dtype=object))
    with pytest.raises(ValueError):
        load_qtable_npz(p)


def test_migrate_pkl(tmp_path):
    t = _tables()
    pkl = tmp_path / "policy_weights_qtable.pkl"
    pkl.write_bytes(pickle.dumps(t))
    out = migrate_qtable_pkl.migrate(pkl)
    assert out.suffix == ".npz"
    _assert_equal(load_qtable_npz(str(out)), t)


def test_width_mismatch_rejected(tmp_path):
    p = str(tmp_path / "q.npz")
    save_qtable_npz(p, *_tables(), n_actions=3)
    with pytest.raises(ValueError):
        load_qtable_npz(p, n_actions=5)


def test_save_leaves_no_tmp_file(tmp_path):
    save_qtable_npz(str(tmp_path / "q.npz"), *_tables(), n_actions=3)
    assert sorted(os.listdir(tmp_path)) == ["q.npz"]


def test_legacy_pkl_only_warns(tmp_path, caplog):
    from framework.policies import EpsilonGreedyPolicy

    (tmp_path / "w_qtable.pkl").write_bytes(b"not read")
    policy = EpsilonGreedyPolicy.__new__(EpsilonGreedyPolicy)
    with caplog.at_level("WARNING"):
        policy._load_table(str(tmp_path / "w.yaml"))
    assert "migrate_qtable_pkl.py" in caplog.text and "w_qtable.pkl" in caplog.text
