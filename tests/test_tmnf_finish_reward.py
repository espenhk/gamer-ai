"""TMNF finish reward: par time from the track registry and the clipped finish-time term (#576)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from games.tmnf.adapter import TMNFAdapter
from games.tmnf.reward import RewardCalculator, RewardConfig, track_par_time_s
from tests.helpers import make_state_data

_TMNF = Path(__file__).resolve().parents[1] / "games" / "tmnf"
_MASTER = _TMNF / "config" / "reward_config.yaml"
_REGISTRY_PARS = {"a01": 30.0, "a02": 30.0, "a03": 60.0, "a04": 10.0, "a05": 25.0}


def _finish_reward(cfg: RewardConfig, lap_s: float) -> float:
    state = make_state_data(track_progress=1.0)
    _, comps = RewardCalculator(cfg).compute_with_components(state, state, True, lap_s, {})
    return comps["finish_bonus"] + comps["finish_time"]


def _master_config(tmp_path: Path, **overrides) -> RewardConfig:
    data = yaml.safe_load(_MASTER.read_text())
    data.update(overrides)
    path = tmp_path / "reward_config.yaml"
    path.write_text(yaml.safe_dump(data))
    return RewardConfig.from_yaml(str(path))


@pytest.mark.parametrize("track, par", _REGISTRY_PARS.items())
@pytest.mark.parametrize("suffix", ["", "_centerline"])
def test_master_config_takes_par_from_registry(tmp_path, track, par, suffix):
    assert _master_config(tmp_path, track_name=track + suffix).par_time_s == par


def test_explicit_par_overrides_registry(tmp_path):
    assert _master_config(tmp_path, track_name="a01_centerline", par_time_s=60.0).par_time_s == 60.0


def test_absent_par_key_takes_registry(tmp_path):
    path = tmp_path / "reward_config.yaml"
    path.write_text("track_name: a05_centerline\n")
    assert RewardConfig.from_yaml(str(path)).par_time_s == 25.0


@pytest.mark.parametrize("registry", ["{}\n", "b05_centerline:\n  default_par_time_s: null\n"])
def test_track_without_par_falls_back_and_logs(tmp_path, caplog, registry):
    path = tmp_path / "registry.yaml"
    path.write_text(registry)
    assert track_par_time_s("b05_centerline", path) == 60.0
    assert "b05_centerline" in caplog.text


@pytest.mark.parametrize(
    "lap_s, expected",
    [(20.0, 7000.0), (50.0, 5500.0), (60.0, 5000.0), (70.0, 4500.0), (110.0, 2500.0), (600.0, 2500.0)],
)
def test_finish_reward_on_a03(tmp_path, lap_s, expected):
    assert _finish_reward(_master_config(tmp_path, track_name="a03_centerline"), lap_s) == pytest.approx(expected)


@pytest.mark.parametrize("track", _REGISTRY_PARS)
def test_slowest_finishing_step_pays_half_the_bonus(tmp_path, track):
    cfg = _master_config(tmp_path, track_name=track)
    assert _finish_reward(cfg, 1e6) == pytest.approx(0.5 * cfg.finish_bonus)


def test_experiment_copy_keeps_the_resolved_par(monkeypatch):
    adapter = TMNFAdapter()
    cfg = yaml.safe_load(_MASTER.read_text())
    adapter.decorate_reward_cfg(cfg, {"track": "a05_centerline"}, None)
    assert cfg["par_time_s"] == 25.0

    # A later registry correction must not reach an already written copy.
    monkeypatch.setattr("games.tmnf.reward.track_par_time_s", lambda _name: 99.0)
    adapter.decorate_reward_cfg(cfg, {"track": "a05_centerline"}, None)
    assert cfg["par_time_s"] == 25.0


def test_no_clip_without_finish_bonus():
    cfg = RewardConfig(finish_bonus=0.0, finish_time_weight=-5.0, par_time_s=60.0)
    assert _finish_reward(cfg, 100.0) == pytest.approx(-200.0)
