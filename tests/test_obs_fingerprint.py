"""Observation-scale record saved next to weights (issue #602)."""

import json
import logging
import os
from unittest.mock import MagicMock

import pytest

from framework import obs_fingerprint as fp
from framework.discard import DiscardError
from framework.obs_spec import ObsDim, ObsSpec
from framework.run_config import GameSpec, RunConfig
from framework.training import train_rl
from games.sc2 import benchmark
from games.sc2.obs_spec import get_spec
from games.sc2.sc2_policies import SC2MultiHeadLinearPolicy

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


@pytest.mark.parametrize(
    "name",
    [
        "policy_weights.yaml",
        "policy_weights.npz",
        "policy_weights_qtable.npz",
        "policy_weights_sb3_model.zip",
        "resume/policy_weights.yaml",
    ],
)
@pytest.mark.parametrize("had_record", [True, False])
def test_interrupted_re_initialize_leaves_no_old_weights(tmp_path, weights, caplog, name, had_record):
    if had_record:
        fp.write_obs_fingerprint(weights, OLD)
    (tmp_path / "resume").mkdir()
    _touch(tmp_path / name)
    _touch(tmp_path / "trainer_state.npz")
    fp.check_or_record_obs_fingerprint(weights, NEW, re_initialize=True)
    # The run stops here, before saving anything; the next one is a normal run.
    fp.check_or_record_obs_fingerprint(weights, NEW)
    assert not (tmp_path / name).exists()
    assert not (tmp_path / "trainer_state.npz").exists()
    [made] = (tmp_path / "discarded").iterdir()
    assert (made / name).exists()
    assert (made / "trainer_state.npz").exists()
    assert not caplog.records


def test_re_initialize_replaces_record(weights):
    fp.write_obs_fingerprint(weights, OLD)
    _touch(weights)
    fp.check_or_record_obs_fingerprint(weights, NEW, re_initialize=True)
    with open(fp.fingerprint_path(weights)) as fh:
        assert json.load(fh)["scales"] == [50.0, 1.0]


def test_failed_move_keeps_old_record(weights, caplog, monkeypatch):
    fp.write_obs_fingerprint(weights, OLD)
    _touch(weights)
    monkeypatch.setattr(os, "replace", MagicMock(side_effect=OSError("locked")))
    with pytest.raises(DiscardError):
        fp.check_or_record_obs_fingerprint(weights, NEW, re_initialize=True)
    monkeypatch.undo()
    fp.check_obs_fingerprint(weights, NEW)
    assert "turning_rate: 65536 -> 1" in caplog.text


def test_record_is_written_although_the_file_is_open_for_a_moment(weights, monkeypatch):
    # Windows raises PermissionError while another process has the record open (issue #623).
    fp.write_obs_fingerprint(weights, OLD)
    real, failures = os.replace, [PermissionError("open elsewhere")]

    def replace(src, dst):
        if failures:
            raise failures.pop()
        real(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr("framework.fsio.time.sleep", lambda _s: None)
    fp.write_obs_fingerprint(weights, NEW)
    assert not failures
    assert fp.read_record_scales(fp.fingerprint_path(weights)) == {"speed": 50.0, "turning_rate": 1.0}


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan"), float("inf")])
def test_record_with_an_unusable_scale_counts_as_unreadable(weights, scale):
    fp.write_obs_fingerprint(weights, OLD)
    with open(fp.fingerprint_path(weights), "w") as fh:
        json.dump({"names": ["speed", "turning_rate"], "scales": [50.0, scale]}, fh)
    _touch(weights)
    with pytest.raises(ValueError, match="unreadable .*turning_rate"):
        fp.obs_spec_as_trained(weights, NEW, {"turning_rate": 65536.0})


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
    assert "will not behave as trained" in caplog.text


def test_added_only_features_get_softer_warning(weights, caplog):
    fp.write_obs_fingerprint(weights, _spec(speed=50.0))
    _touch(weights)
    fp.check_obs_fingerprint(weights, NEW)
    assert "turning_rate: added" in caplog.text
    assert "behave as before" in caplog.text
    assert "will not behave as trained" not in caplog.text


@pytest.mark.parametrize("policy_type", ["sc2_genetic", "sc2_cmaes"])
def test_benchmark_loader_checks_record(weights, caplog, policy_type):
    spec = get_spec("MoveToBeacon")
    SC2MultiHeadLinearPolicy(spec).save(weights)
    fp.write_obs_fingerprint(weights, ObsSpec([ObsDim(d.name, d.scale * 7, "") for d in spec.dims]))
    benchmark._load_champion(weights, {"map_name": "MoveToBeacon", "policy_type": policy_type})
    assert "different observation scales" in caplog.text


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
