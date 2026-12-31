"""Observation-scale record saved next to weights (issue #602)."""

import logging
from unittest.mock import MagicMock

import pytest

from framework import obs_fingerprint as fp
from framework.obs_spec import ObsDim, ObsSpec
from framework.run_config import GameSpec, RunConfig
from framework.training import train_rl

LOGGER = "framework.obs_fingerprint"


def _spec(**scales):
    return ObsSpec([ObsDim(name, scale, "") for name, scale in scales.items()])


OLD = _spec(speed=50.0, turning_rate=65536.0)
NEW = _spec(speed=50.0, turning_rate=1.0)


@pytest.fixture
def weights(tmp_path):
    return str(tmp_path / "policy_weights.yaml")


def _touch(path):
    with open(path, "w") as fh:
        fh.write("x: 1\n")


def test_silent_without_saved_weights(weights, caplog):
    caplog.set_level(logging.INFO, LOGGER)
    fp.check_obs_fingerprint(weights, NEW)
    assert not caplog.records


def test_matching_record_is_silent(weights, caplog):
    caplog.set_level(logging.INFO, LOGGER)
    fp.check_or_record_obs_fingerprint(weights, NEW)
    _touch(weights)
    fp.check_or_record_obs_fingerprint(weights, NEW)
    assert not caplog.records


def test_changed_scale_warns_on_every_resume(weights, caplog):
    fp.write_obs_fingerprint(weights, OLD)
    _touch(weights)
    for _ in range(2):
        caplog.clear()
        fp.check_or_record_obs_fingerprint(weights, NEW)
        [record] = caplog.records
        assert record.levelno == logging.WARNING
        assert "turning_rate: 65536 -> 1" in record.getMessage()
        assert "speed" not in record.getMessage()


def test_legacy_weights_get_one_notice_and_no_record(weights, caplog):
    caplog.set_level(logging.INFO, LOGGER)
    _touch(weights)
    fp.check_or_record_obs_fingerprint(weights, NEW)
    [record] = caplog.records
    assert record.levelno == logging.INFO
    assert not fp.os.path.exists(fp.fingerprint_path(weights))


def test_re_initialize_replaces_record(weights, caplog):
    fp.write_obs_fingerprint(weights, OLD)
    _touch(weights)
    fp.check_or_record_obs_fingerprint(weights, NEW, re_initialize=True)
    fp.check_obs_fingerprint(weights, NEW)
    assert not caplog.records


@pytest.mark.parametrize("suffix", ["_sb3_checkpoint.zip", "_sb3_model.zip", ".npz", "_qtable.npz"])
def test_checks_models_saved_without_yaml(weights, caplog, suffix):
    fp.write_obs_fingerprint(weights, OLD)
    _touch(weights.removesuffix(".yaml") + suffix)
    fp.check_or_record_obs_fingerprint(weights, NEW)
    assert "turning_rate" in caplog.text


def test_sb3_checkpoint_keeps_record_on_re_initialize(weights, caplog):
    fp.write_obs_fingerprint(weights, OLD)
    _touch(weights.removesuffix(".yaml") + "_sb3_checkpoint.zip")
    fp.check_or_record_obs_fingerprint(weights, NEW, re_initialize=True)
    assert "turning_rate" in caplog.text


def test_added_and_removed_features_are_bounded(weights, caplog):
    fp.write_obs_fingerprint(weights, _spec(**{f"a{i}": 1.0 for i in range(20)}))
    _touch(weights)
    fp.check_obs_fingerprint(weights, _spec(b=1.0))
    assert "b: added" in caplog.text
    assert "and 13 more" in caplog.text


@pytest.mark.parametrize("content", ["not json", "[]", "{}", '{"names": ["a"], "scales": []}'])
def test_unreadable_record_does_not_raise(weights, caplog, content):
    _touch(weights)
    with open(fp.fingerprint_path(weights), "w") as fh:
        fh.write(content)
    fp.check_obs_fingerprint(weights, NEW)
    assert "Unreadable" in caplog.text


def test_train_rl_checks_before_connecting(weights, caplog):
    fp.write_obs_fingerprint(weights, OLD)
    _touch(weights)
    make_env = MagicMock(side_effect=RuntimeError("no game"))
    game = GameSpec(
        experiment_name="x",
        track="t",
        make_env_fn=make_env,
        obs_spec=NEW,
        head_names=["steer", "accel", "brake"],
        discrete_actions=None,
        weights_file=weights,
        reward_config_file="",
        game_name="tmnf",
    )
    config = RunConfig(speed=1.0, n_sims=1, in_game_episode_s=1.0, mutation_scale=0.1, policy_type="hill_climbing")
    with pytest.raises(RuntimeError, match="no game"):
        train_rl(game=game, config=config, no_interrupt=True)
    assert "turning_rate" in caplog.text
