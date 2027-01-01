"""Tests for grid_search.py — grid expansion and name generation."""

from __future__ import annotations

import glob
import os
import subprocess
import tempfile
from collections import Counter
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from framework.policies import POLICY_REGISTRY
from framework.run_config import RunConfig
from framework.sb3_policies import SACPolicy
from games.tmnf.reward import RewardCalculator, RewardConfig
from grid_search import (
    _ABBREV,
    _BC_COMPATIBLE_POLICY_TYPES,
    _MAP_AXIS_KEYS,
    _POLICY_PARAM_MAP,
    _build_policy_params,
    _copy_bc_weights,
    _expand_grid,
    _extract_map_axis,
    _fmt_value,
    _launch_local_workers,
    _load_grid_config,
    _make_experiment_name,
    _parse_non_negative_int,
    _split_grid_run_name,
    _stop_local_workers,
    _validate_bc_warmstart_combos,
)


class TestExpandGrid:
    def test_no_variation_returns_single_combo(self):
        t = {"speed": 10.0, "n_sims": 50, "mutation_scale": 0.05}
        r = {"progress_weight": 10000.0}
        combos, varied_keys = _expand_grid(t, r)
        assert len(combos) == 1
        assert varied_keys == []
        assert combos[0]["training_params"]["speed"] == 10.0

    def test_single_training_axis(self):
        t = {"mutation_scale": [0.05, 0.1, 0.2], "n_sims": 50}
        r = {"progress_weight": 10000.0}
        combos, varied_keys = _expand_grid(t, r)
        assert len(combos) == 3
        assert varied_keys == ["mutation_scale"]
        scales = [c["training_params"]["mutation_scale"] for c in combos]
        assert scales == [0.05, 0.1, 0.2]

    def test_single_reward_axis(self):
        t = {"n_sims": 50}
        r = {"centerline_weight": [-0.1, -0.5]}
        combos, varied_keys = _expand_grid(t, r)
        assert len(combos) == 2
        assert varied_keys == ["centerline_weight"]

    def test_cartesian_product(self):
        t = {"mutation_scale": [0.05, 0.1]}
        r = {"centerline_weight": [-0.1, -0.5, -1.0]}
        combos, varied_keys = _expand_grid(t, r)
        assert len(combos) == 6  # 2 × 3
        assert set(varied_keys) == {"mutation_scale", "centerline_weight"}

    def test_fixed_params_preserved_across_combos(self):
        t = {"speed": 10.0, "mutation_scale": [0.05, 0.1]}
        r = {"progress_weight": 9999.0}
        combos, _ = _expand_grid(t, r)
        for c in combos:
            assert c["training_params"]["speed"] == 10.0
            assert c["reward_params"]["progress_weight"] == 9999.0

    def test_flat_dict_contains_varied_values(self):
        t = {"mutation_scale": [0.05, 0.2]}
        r = {}
        combos, _ = _expand_grid(t, r)
        assert combos[0]["_flat"]["mutation_scale"] == 0.05
        assert combos[1]["_flat"]["mutation_scale"] == 0.2

    def test_no_variation_has_no_flat_key(self):
        t = {"n_sims": 50}
        r = {}
        combos, _ = _expand_grid(t, r)
        # Single-combo result has no _flat since it's not added
        assert "_flat" not in combos[0]


class TestMakeExperimentName:
    def test_no_varied_keys(self):
        name = _make_experiment_name("gs_v1", {}, [])
        assert name == "gs_v1"

    def test_single_varied_key(self):
        name = _make_experiment_name("gs_v1", {"mutation_scale": 0.05}, ["mutation_scale"])
        assert name == "gs_v1__ms0.05"

    def test_negative_float_uses_n_prefix(self):
        name = _make_experiment_name("gs", {"centerline_weight": -0.1}, ["centerline_weight"])
        assert "n0.1" in name

    def test_multiple_varied_keys(self):
        flat = {"mutation_scale": 0.1, "centerline_weight": -0.5}
        name = _make_experiment_name("gs", flat, ["mutation_scale", "centerline_weight"])
        assert name == "gs__ms0.1__cwn0.5"

    def test_unknown_key_uses_key_itself(self):
        name = _make_experiment_name("gs", {"my_custom_param": 42}, ["my_custom_param"])
        assert "my_custom_param42" in name


class TestSplitGridRunName:
    def test_name_without_param_suffix(self):
        base, suffix = _split_grid_run_name("gs_v1")
        assert base == "gs_v1"
        assert suffix is None

    def test_name_with_param_suffix(self):
        base, suffix = _split_grid_run_name("gs_v1__ms0.1__cwn0.5")
        assert base == "gs_v1"
        assert suffix == "ms0.1__cwn0.5"


class TestBuildPolicyParams:
    def test_nested_policy_params_passed_through(self):
        t = {"policy_params": {"hidden_sizes": [64, 64], "gamma": 0.99}}
        pp = _build_policy_params(t)
        assert pp["hidden_sizes"] == [64, 64]
        assert pp["gamma"] == 0.99

    def test_top_level_key_promoted_to_policy_params(self):
        t = {"learning_rate": 0.001, "batch_size": 32}
        pp = _build_policy_params(t)
        assert pp["learning_rate"] == 0.001
        assert pp["batch_size"] == 32

    def test_top_level_overrides_nested(self):
        t = {"learning_rate": 0.005, "policy_params": {"learning_rate": 0.001}}
        pp = _build_policy_params(t)
        assert pp["learning_rate"] == 0.005

    def test_all_new_policy_param_keys_are_mapped(self):
        new_keys = {
            "hidden_sizes",
            "hidden_size",
            "learning_rate",
            "entropy_coeff",
            "baseline",
            "batch_size",
            "target_update_freq",
            "epsilon_decay_steps",
        }
        assert new_keys.issubset(_POLICY_PARAM_MAP.keys())

    def test_promoted_keys_have_correct_target_names(self):
        identity_mapped = {
            "hidden_sizes",
            "hidden_size",
            "learning_rate",
            "entropy_coeff",
            "baseline",
            "batch_size",
            "target_update_freq",
            "epsilon_decay_steps",
        }
        for key in identity_mapped:
            assert _POLICY_PARAM_MAP[key] == key, (
                f"_POLICY_PARAM_MAP[{key!r}] = {_POLICY_PARAM_MAP[key]!r}, expected {key!r}"
            )

    def test_no_policy_params_key_returns_empty(self):
        t = {"speed": 10.0, "n_sims": 50}
        pp = _build_policy_params(t)
        assert pp == {}

    @pytest.mark.parametrize("policy_type", ["neural_net", "sc2_neural_net"])
    def test_mutation_scale_is_not_promoted_to_a_hill_climbing_policy_without_it(self, policy_type):
        assert _build_policy_params({"policy_type": policy_type, "mutation_scale": 0.1}) == {}

    @pytest.mark.parametrize(
        ("policy_type", "key"),
        [
            ("cmaes", "mutation_scale"),
            ("epsilon_greedy", "mutation_scale"),
            ("sc2_cmaes", "mutation_scale"),
            ("neural_net", "mutation_share"),
            ("sc2_neural_net", "mutation_share"),
        ],
    )
    def test_a_key_that_nothing_reads_is_still_refused(self, policy_type, key):
        params = _build_policy_params({"policy_type": policy_type, key: 0.1})
        assert params == {key: 0.1}
        with pytest.raises(ValueError, match="no effect"):
            POLICY_REGISTRY[policy_type]._validate_params(params)

    @pytest.mark.parametrize("policy_type", ["genetic", "sc2_genetic", "hill_climbing"])
    def test_mutation_keys_are_promoted_to_policies_that_take_them(self, policy_type):
        t = {"policy_type": policy_type, "mutation_scale": 0.1, "mutation_share": 0.5}
        assert _build_policy_params(t) == {"mutation_scale": 0.1, "mutation_share": 0.5}

    def test_nested_training_loop_key_is_left_for_the_policy_to_reject(self):
        t = {"policy_type": "neural_net", "policy_params": {"mutation_scale": 0.1}}
        assert _build_policy_params(t) == {"mutation_scale": 0.1}

    def test_lstm_hidden_size_promoted(self):
        t = {"hidden_size": 64}
        pp = _build_policy_params(t)
        assert pp["hidden_size"] == 64

    def test_reinforce_baseline_promoted(self):
        t = {"baseline": "none", "entropy_coeff": 0.05}
        pp = _build_policy_params(t)
        assert pp["baseline"] == "none"
        assert pp["entropy_coeff"] == 0.05

    def test_genetic_mutation_scale_promoted(self):
        """mutation_scale top-level key should be forwarded into policy_params."""
        t = {"mutation_scale": 0.2}
        pp = _build_policy_params(t)
        assert pp["mutation_scale"] == 0.2

    def test_genetic_mutation_share_promoted(self):
        """mutation_share top-level key should be forwarded into policy_params."""
        t = {"mutation_share": 0.5}
        pp = _build_policy_params(t)
        assert pp["mutation_share"] == 0.5

    def test_genetic_mutation_params_can_be_grid_axes(self):
        """Ensure mutation_scale and mutation_share are in _POLICY_PARAM_MAP."""
        assert "mutation_scale" in _POLICY_PARAM_MAP
        assert "mutation_share" in _POLICY_PARAM_MAP
        assert _POLICY_PARAM_MAP["mutation_scale"] == "mutation_scale"
        assert _POLICY_PARAM_MAP["mutation_share"] == "mutation_share"


class TestFmtValue:
    def test_integer(self):
        assert _fmt_value(50) == "50"

    def test_float_strips_trailing_zeros(self):
        assert _fmt_value(10.0) == "10"
        assert _fmt_value(0.050) == "0.05"

    def test_negative_float(self):
        assert _fmt_value(-0.1) == "n0.1"

    def test_string(self):
        assert _fmt_value("hill_climbing") == "hill_climbing"


class TestLoadGridConfig:
    def test_default_game_is_tmnf(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump({"base_name": "test", "training_params": {"n_sims": 10}}, f)
            f.flush()
            base_name, game, track, t, r, d, bc = _load_grid_config(f.name)
        os.unlink(f.name)
        assert game == "tmnf"

    def test_game_field_honoured(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump({"base_name": "test", "game": "torcs", "training_params": {"n_sims": 10}}, f)
            f.flush()
            base_name, game, track, t, r, d, bc = _load_grid_config(f.name)
        os.unlink(f.name)
        assert game == "torcs"

    def test_track_field_honoured(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump({"base_name": "test", "track": "aalborg", "training_params": {"n_sims": 10}}, f)
            f.flush()
            base_name, game, track, t, r, d, bc = _load_grid_config(f.name)
        os.unlink(f.name)
        assert track == "aalborg"

    def test_track_default_is_none(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump({"base_name": "test", "training_params": {"n_sims": 10}}, f)
            f.flush()
            base_name, game, track, t, r, d, bc = _load_grid_config(f.name)
        os.unlink(f.name)
        assert track is None

    def test_grid_expansion_unaffected_by_game_field(self):
        """Adding game: field should not affect grid expansion."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(
                {
                    "base_name": "test",
                    "game": "torcs",
                    "training_params": {"mutation_scale": [0.05, 0.1]},
                    "reward_params": {},
                },
                f,
            )
            f.flush()
            _, _, _, t, r, _, _ = _load_grid_config(f.name)
        os.unlink(f.name)
        combos, varied = _expand_grid(t, r)
        assert len(combos) == 2
        assert varied == ["mutation_scale"]


class TestAbbreviationCoverage:
    def test_all_default_training_and_reward_keys_have_abbreviations(self):
        config_paths = glob.glob("games/**/config/training_params.yaml", recursive=True)
        config_paths += glob.glob("games/**/config/reward_config.yaml", recursive=True)

        keys = set()
        for path in config_paths:
            with open(path, encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            keys.update(data.keys())

        missing = sorted(k for k in keys if k not in _ABBREV)
        assert missing == []

    def test_all_promoted_policy_params_have_abbreviations(self):
        missing = sorted(k for k in _POLICY_PARAM_MAP if k not in _ABBREV)
        assert missing == []

    def test_every_abbreviation_is_unique(self):
        # Two keys with one abbreviation give two different grids the same run names.
        counts = Counter(_ABBREV.values())
        shared = {a: sorted(k for k, v in _ABBREV.items() if v == a) for a, n in counts.items() if n > 1}
        assert shared == {}


class TestLocalDistributedWorkers:
    def test_launch_local_workers_uses_configured_coordinator_host(self, monkeypatch):
        calls = []

        class _DummyProc:
            def __init__(self, cmd):
                self.cmd = cmd

        def _fake_popen(cmd, **_kwargs):
            calls.append(cmd)
            return _DummyProc(cmd)

        monkeypatch.setattr("grid_search.subprocess.Popen", _fake_popen)
        _launch_local_workers(
            coordinator_host="192.168.1.50",
            coordinator_port=6000,
            token="tok",
            game_name="tmnf",
            local_workers=1,
            no_interrupt=False,
            re_initialize=False,
            start_stagger_s=0,
        )
        assert len(calls) == 1
        assert "http://192.168.1.50:6000" in calls[0]

    def test_launch_local_workers_spawns_expected_commands(self, monkeypatch):
        calls = []

        class _DummyProc:
            def __init__(self, cmd):
                self.cmd = cmd

        def _fake_popen(cmd, **_kwargs):
            calls.append(cmd)
            return _DummyProc(cmd)

        monkeypatch.setattr("grid_search.subprocess.Popen", _fake_popen)

        procs = _launch_local_workers(
            coordinator_host="127.0.0.1",
            coordinator_port=5555,
            token="tok",
            game_name="sc2",
            local_workers=2,
            no_interrupt=True,
            re_initialize=True,
            start_stagger_s=0,
        )

        assert len(procs) == 2
        assert len(calls) == 2
        for i, cmd in enumerate(calls, 1):
            assert cmd[1:4] == ["-m", "distributed.worker", "--coordinator"]
            assert "http://127.0.0.1:5555" in cmd
            assert "--token" in cmd
            assert "--game" in cmd
            assert "--no-interrupt" in cmd
            assert "--re-initialize" in cmd
            assert f"local-{i}" in cmd
            assert "--bc-warmstart-dir" not in cmd

    def test_local_workers_are_given_the_bc_warmstart_dir(self, monkeypatch):
        calls = []
        monkeypatch.setattr("grid_search.subprocess.Popen", lambda cmd, **_kwargs: calls.append(cmd))

        _launch_local_workers(
            coordinator_host="127.0.0.1",
            coordinator_port=5555,
            token="tok",
            game_name="sc2",
            local_workers=1,
            no_interrupt=True,
            re_initialize=False,
            start_stagger_s=0,
            bc_warmstart_dir="/bc dir",
        )

        [cmd] = calls
        assert cmd[cmd.index("--bc-warmstart-dir") + 1] == "/bc dir"

    def test_launch_local_workers_cascading_stagger_between_spawns(self, monkeypatch):
        """Issue #254: each worker after the first waits ``start_stagger_s``
        seconds before launching, so SC2 binaries don't race on the same
        ``.SC2Map`` file at boot."""
        spawn_order: list[tuple[str, object]] = []

        class _DummyProc:
            def __init__(self, cmd):
                self.cmd = cmd

        def _fake_popen(cmd, **_kwargs):
            spawn_order.append(("popen", cmd[cmd.index("--worker-id") + 1]))
            return _DummyProc(cmd)

        sleep_calls: list[float] = []

        def _fake_sleep(s):
            spawn_order.append(("sleep", s))
            sleep_calls.append(s)

        monkeypatch.setattr("grid_search.subprocess.Popen", _fake_popen)
        monkeypatch.setattr("grid_search.sleep", _fake_sleep)

        procs = _launch_local_workers(
            coordinator_host="127.0.0.1",
            coordinator_port=5555,
            token="tok",
            game_name="sc2",
            local_workers=3,
            no_interrupt=False,
            re_initialize=False,
            start_stagger_s=5.0,
        )

        assert len(procs) == 3
        # 3 spawns + 2 sleeps (no sleep after the last spawn)
        assert sleep_calls == [5.0, 5.0]
        assert spawn_order == [
            ("popen", "local-1"),
            ("sleep", 5.0),
            ("popen", "local-2"),
            ("sleep", 5.0),
            ("popen", "local-3"),
        ]

    def test_launch_local_workers_no_sleep_when_stagger_zero(self, monkeypatch):
        monkeypatch.setattr("grid_search.subprocess.Popen", lambda cmd, **_kwargs: type("P", (), {"cmd": cmd})())

        sleep_calls: list[float] = []
        monkeypatch.setattr("grid_search.sleep", lambda s: sleep_calls.append(s))

        _launch_local_workers(
            coordinator_host="127.0.0.1",
            coordinator_port=5555,
            token="tok",
            game_name="sc2",
            local_workers=3,
            no_interrupt=False,
            re_initialize=False,
            start_stagger_s=0.0,
        )
        assert sleep_calls == []

    def test_launch_local_workers_cleans_up_started_procs_on_launch_error(self, monkeypatch):
        started = []

        class _FakeProc:
            def __init__(self):
                self.terminated = False
                self.pid = 999

            def poll(self):
                return None

            def terminate(self):
                self.terminated = True

            def wait(self, timeout=None):
                return 0

            def kill(self):
                pass

        calls = {"n": 0}

        def _fake_popen(cmd, **_kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                p = _FakeProc()
                started.append(p)
                return p
            raise OSError("boom")

        monkeypatch.setattr("grid_search.subprocess.Popen", _fake_popen)

        with pytest.raises(OSError):
            _launch_local_workers(
                coordinator_host="127.0.0.1",
                coordinator_port=5555,
                token="tok",
                game_name="sc2",
                local_workers=2,
                no_interrupt=False,
                re_initialize=False,
                start_stagger_s=0,
            )
        assert len(started) == 1
        assert started[0].terminated is True

    def test_stop_local_workers_terminates_and_kills_on_timeout(self):
        class _Proc:
            def __init__(self, already_done=False, timeout=False):
                self._already_done = already_done
                self._timeout = timeout
                self.terminated = False
                self.killed = False
                self.wait_calls = 0
                self.pid = 123

            def poll(self):
                return 0 if self._already_done else None

            def terminate(self):
                self.terminated = True

            def wait(self, timeout=None):
                self.wait_calls += 1
                if self._timeout and self.wait_calls == 1:
                    raise subprocess.TimeoutExpired(cmd="x", timeout=timeout)
                return 0

            def kill(self):
                self.killed = True

        done = _Proc(already_done=True)
        graceful = _Proc()
        needs_kill = _Proc(timeout=True)
        _stop_local_workers([done, graceful, needs_kill])

        assert done.terminated is False
        assert graceful.terminated is True
        assert graceful.killed is False
        assert needs_kill.terminated is True
        assert needs_kill.killed is True


class TestLocalWorkerParsing:
    def test_parse_non_negative_int_accepts_numeric_values(self):
        assert _parse_non_negative_int(0, "x") == 0
        assert _parse_non_negative_int("3", "x") == 3

    def test_parse_non_negative_int_rejects_negative(self):
        with pytest.raises(ValueError, match="must be >= 0"):
            _parse_non_negative_int(-1, "x")

    def test_parse_non_negative_int_rejects_non_integer(self):
        with pytest.raises(ValueError, match="must be an integer >= 0"):
            _parse_non_negative_int("abc", "x")


class TestExtractMapAxis:
    def test_map_name_list_returns_key_and_values(self):
        t = {"map_name": ["MoveToBeacon", "Simple64"], "n_sims": 10}
        key, values = _extract_map_axis(t)
        assert key == "map_name"
        assert values == ["MoveToBeacon", "Simple64"]

    def test_track_list_returns_key_and_values(self):
        t = {"track": ["aalborg", "a03_centerline"], "n_sims": 10}
        key, values = _extract_map_axis(t)
        assert key == "track"
        assert values == ["aalborg", "a03_centerline"]

    def test_scalar_map_name_returns_none(self):
        t = {"map_name": "MoveToBeacon", "n_sims": 10}
        key, values = _extract_map_axis(t)
        assert key is None
        assert values is None

    def test_no_map_key_returns_none(self):
        t = {"n_sims": 10, "mutation_scale": [0.05, 0.1]}
        key, values = _extract_map_axis(t)
        assert key is None
        assert values is None

    def test_map_axis_keys_constant_contains_expected_keys(self):
        assert "map_name" in _MAP_AXIS_KEYS
        assert "track" in _MAP_AXIS_KEYS

    def test_multimap_not_in_inner_varied_keys(self):
        """After extracting the map axis, each inner expansion has a scalar map value."""
        t = {"map_name": ["BuildMarines", "Simple64"], "n_sims": 10, "mutation_scale": [0.05, 0.1]}
        map_key, map_values = _extract_map_axis(t)
        assert map_key == "map_name"
        for map_val in map_values:
            inner_spec = dict(t)
            inner_spec[map_key] = map_val
            combos, varied_keys = _expand_grid(inner_spec, {})
            assert map_key not in varied_keys
            assert len(combos) == 2  # 2 mutation_scale values
            assert all(c["training_params"]["map_name"] == map_val for c in combos)

    def test_each_map_produces_independent_combos(self):
        """Two maps × two inner values → 2 independent combo sets of 2 each."""
        t = {"map_name": ["MapA", "MapB"], "n_sims": 5, "mutation_scale": [0.1, 0.2]}
        map_key, map_values = _extract_map_axis(t)
        for map_val in map_values:
            inner = dict(t)
            inner[map_key] = map_val
            combos, varied_keys = _expand_grid(inner, {})
            assert len(combos) == 2
            maps_seen = {c["training_params"]["map_name"] for c in combos}
            assert maps_seen == {map_val}

    def test_both_map_axis_keys_list_raises(self):
        """Ambiguous config with both map_name and track as lists raises ValueError."""
        t = {"map_name": ["MapA", "MapB"], "track": ["t1", "t2"], "n_sims": 5}
        with pytest.raises(ValueError, match="Multiple map-axis keys"):
            _extract_map_axis(t)

    def test_empty_map_axis_list_raises(self):
        """An empty map-axis list raises ValueError instead of silently skipping."""
        t = {"map_name": [], "n_sims": 5}
        with pytest.raises(ValueError, match="empty list"):
            _extract_map_axis(t)


class TestGridSearchCliFlags:
    def test_help_includes_live_gui_flag(self):
        proc = subprocess.run(
            ["python", "grid_search.py", "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        assert "--live-gui" in proc.stdout


class TestSc2NeuralNetTemplate:
    def test_template_reward_params_are_valid_config_keys(self):
        """Every reward_params key in the template must be a real SC2RewardConfig
        field, so template tweaks can't silently introduce typo'd keys.  The
        template's tuning *values* are intentionally not pinned — they change
        between runs (e.g. early_random_action_bonus was enabled and later
        disabled again)."""
        import dataclasses

        from games.sc2.reward import SC2RewardConfig

        path = "games/sc2/config/gs_sc2_neural_net_template.yaml"
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        reward = data.get("reward_params") or {}
        assert isinstance(reward, dict), "reward_params must be a mapping when set"
        valid = {f.name for f in dataclasses.fields(SC2RewardConfig)}
        unknown = set(reward) - valid
        assert not unknown, f"unknown SC2RewardConfig keys in template: {sorted(unknown)}"


class TestSpatialLayerLists:
    """screen_layers / minimap_layers are sets of layers, not sweeps (#673)."""

    def test_flat_list_is_a_value_and_list_of_lists_is_a_sweep(self):
        layers = ["player_relative", "selected"]
        combos, varied = _expand_grid({"screen_layers": layers, "minimap_layers": []}, {})
        assert varied == []
        assert combos == [{"training_params": {"screen_layers": layers, "minimap_layers": []}, "reward_params": {}}]

        combos, varied = _expand_grid({"screen_layers": [["player_relative"], layers]}, {})
        assert varied == ["screen_layers"]
        assert [c["training_params"]["screen_layers"] for c in combos] == [["player_relative"], layers]

    def test_sc2_cnn_template_trains_every_listed_layer_together(self):
        from games.sc2.client import _LAYER_SCALE

        *_, training, reward, _d, _b = _load_grid_config("games/sc2/config/gs_sc2_cnn_template.yaml")
        combos, varied = _expand_grid(training, reward)
        assert varied == ["population_size", "initial_sigma"]
        assert len(combos) == 6
        for combo in combos:
            t = combo["training_params"]
            assert len(t["screen_layers"]) == 9 and len(t["minimap_layers"]) == 2
            # A name the client does not know would silently become an all-zero channel.
            assert set(t["screen_layers"] + t["minimap_layers"]) <= set(_LAYER_SCALE)


class TestLoadGridConfigBcSection:
    """_load_grid_config returns bc_cfg as the 7th element."""

    def test_no_bc_section_returns_empty_dict(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump({"base_name": "test", "training_params": {}}, f)
            f.flush()
            *_, bc = _load_grid_config(f.name)
        os.unlink(f.name)
        assert bc == {}

    def test_bc_section_is_returned(self):
        cfg = {
            "base_name": "test",
            "training_params": {},
            "bc": {"replay_dir": "/replays", "bc_target": "sc2_genetic"},
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(cfg, f)
            f.flush()
            *_, bc = _load_grid_config(f.name)
        os.unlink(f.name)
        assert bc["replay_dir"] == "/replays"
        assert bc["bc_target"] == "sc2_genetic"

    def test_existing_six_element_destructuring_still_works(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump({"base_name": "test", "game": "sc2", "training_params": {}}, f)
            f.flush()
            base_name, game, track, t, r, d, bc = _load_grid_config(f.name)
        os.unlink(f.name)
        assert base_name == "test"
        assert game == "sc2"
        assert bc == {}


class TestBcCompatiblePolicyTypes:
    """_BC_COMPATIBLE_POLICY_TYPES encodes the correct cross-compatibility."""

    def test_sc2_genetic_and_sc2_cmaes_are_cross_compatible(self):
        assert "sc2_cmaes" in _BC_COMPATIBLE_POLICY_TYPES["sc2_genetic"]
        assert "sc2_genetic" in _BC_COMPATIBLE_POLICY_TYPES["sc2_cmaes"]

    def test_sc2_reinforce_only_compatible_with_itself(self):
        assert _BC_COMPATIBLE_POLICY_TYPES["sc2_reinforce"] == frozenset({"sc2_reinforce"})

    def test_tabular_policies_only_compatible_with_themselves(self):
        assert _BC_COMPATIBLE_POLICY_TYPES["epsilon_greedy"] == frozenset({"epsilon_greedy"})
        assert _BC_COMPATIBLE_POLICY_TYPES["ucb_q"] == frozenset({"ucb_q"})

    def test_all_supported_bc_targets_are_keys(self):
        expected = {
            "sc2_genetic",
            "sc2_cmaes",
            "sc2_reinforce",
            "sc2_neural_net",
            "sc2_neural_dqn",
            "sc2_lstm",
            "sc2_cnn",
            "epsilon_greedy",
            "ucb_q",
        }
        assert set(_BC_COMPATIBLE_POLICY_TYPES.keys()) == expected


class TestValidateBcWarmstartCombos:
    """_validate_bc_warmstart_combos raises ValueError on incompatibility."""

    def _make_bc_dir(self, tmp_dir: str, bc_target: str) -> str:
        import json

        bc_dir = os.path.join(tmp_dir, "bc_warmstart")
        os.makedirs(bc_dir, exist_ok=True)
        with open(os.path.join(bc_dir, "bc_summary.json"), "w") as f:
            json.dump({"bc_target": bc_target, "final_bc_loss": 0.5}, f)
        open(os.path.join(bc_dir, "policy_weights.yaml"), "w").close()
        return bc_dir

    def _make_combos(self, policy_type: str) -> tuple[list, list]:
        combos = [{"training_params": {"policy_type": policy_type}, "reward_params": {}}]
        names = [f"gs__{policy_type}"]
        return combos, names

    def test_compatible_target_passes(self, tmp_path):
        bc_dir = self._make_bc_dir(str(tmp_path), "sc2_genetic")
        combos, names = self._make_combos("sc2_genetic")
        result = _validate_bc_warmstart_combos(str(bc_dir), combos, names)
        assert result == "sc2_genetic"

    def test_sc2_genetic_warmstarts_sc2_cmaes(self, tmp_path):
        bc_dir = self._make_bc_dir(str(tmp_path), "sc2_genetic")
        combos, names = self._make_combos("sc2_cmaes")
        result = _validate_bc_warmstart_combos(str(bc_dir), combos, names)
        assert result == "sc2_genetic"

    def test_incompatible_target_raises(self, tmp_path):
        bc_dir = self._make_bc_dir(str(tmp_path), "sc2_reinforce")
        combos, names = self._make_combos("sc2_genetic")
        with pytest.raises(ValueError, match="incompatible"):
            _validate_bc_warmstart_combos(str(bc_dir), combos, names)

    def test_error_message_lists_all_incompatible_combos(self, tmp_path):
        bc_dir = self._make_bc_dir(str(tmp_path), "sc2_reinforce")
        combos = [
            {"training_params": {"policy_type": "sc2_genetic"}, "reward_params": {}},
            {"training_params": {"policy_type": "sc2_reinforce"}, "reward_params": {}},
            {"training_params": {"policy_type": "sc2_neural_net"}, "reward_params": {}},
        ]
        names = ["gs__pt_genetic", "gs__pt_reinforce", "gs__pt_neural_net"]
        with pytest.raises(ValueError) as exc_info:
            _validate_bc_warmstart_combos(str(bc_dir), combos, names)
        msg = str(exc_info.value)
        assert "gs__pt_genetic" in msg
        assert "gs__pt_neural_net" in msg
        # sc2_reinforce combo should NOT appear in the error
        assert "gs__pt_reinforce" not in msg

    def test_missing_bc_summary_raises(self, tmp_path):
        bc_dir = str(tmp_path / "empty_bc")
        os.makedirs(bc_dir)
        combos, names = self._make_combos("sc2_genetic")
        with pytest.raises(ValueError, match="bc_summary.json"):
            _validate_bc_warmstart_combos(bc_dir, combos, names)

    def test_missing_bc_target_field_raises(self, tmp_path):
        import json

        bc_dir = str(tmp_path / "bad_bc")
        os.makedirs(bc_dir)
        with open(os.path.join(bc_dir, "bc_summary.json"), "w") as f:
            json.dump({"final_bc_loss": 0.1}, f)  # no bc_target key
        combos, names = self._make_combos("sc2_genetic")
        with pytest.raises(ValueError, match="bc_target"):
            _validate_bc_warmstart_combos(bc_dir, combos, names)


class TestCopyBcWeights:
    """_copy_bc_weights copies the correct files."""

    def test_copies_weights_yaml(self, tmp_path):
        src_dir = tmp_path / "bc"
        dst_dir = tmp_path / "combo"
        src_dir.mkdir()
        dst_dir.mkdir()
        (src_dir / "policy_weights.yaml").write_text("weights: {}")
        _copy_bc_weights(str(src_dir), str(dst_dir))
        assert (dst_dir / "policy_weights.yaml").exists()

    def test_copies_trainer_state_when_present(self, tmp_path):
        src_dir = tmp_path / "bc"
        dst_dir = tmp_path / "combo"
        src_dir.mkdir()
        dst_dir.mkdir()
        (src_dir / "policy_weights.yaml").write_text("weights: {}")
        (src_dir / "trainer_state.npz").write_bytes(b"\x93NUMPY")
        _copy_bc_weights(str(src_dir), str(dst_dir))
        assert (dst_dir / "trainer_state.npz").exists()

    def test_copies_qtable_npz_when_present(self, tmp_path):
        src_dir = tmp_path / "bc"
        dst_dir = tmp_path / "combo"
        src_dir.mkdir()
        dst_dir.mkdir()
        (src_dir / "policy_weights.yaml").write_text("weights: {}")
        (src_dir / "policy_weights_qtable.npz").write_bytes(b"PK")
        _copy_bc_weights(str(src_dir), str(dst_dir))
        assert (dst_dir / "policy_weights_qtable.npz").exists()

    def test_skips_missing_optional_files(self, tmp_path):
        src_dir = tmp_path / "bc"
        dst_dir = tmp_path / "combo"
        src_dir.mkdir()
        dst_dir.mkdir()
        (src_dir / "policy_weights.yaml").write_text("weights: {}")
        _copy_bc_weights(str(src_dir), str(dst_dir))
        assert not (dst_dir / "trainer_state.npz").exists()
        assert not (dst_dir / "policy_weights_qtable.npz").exists()

    def test_copies_weights_npz_for_cnn(self, tmp_path):
        src_dir = tmp_path / "bc"
        dst_dir = tmp_path / "combo"
        src_dir.mkdir()
        dst_dir.mkdir()
        (src_dir / "policy_weights.npz").write_bytes(b"\x93NUMPY")
        _copy_bc_weights(str(src_dir), str(dst_dir))
        assert (dst_dir / "policy_weights.npz").exists()

    def test_copies_obs_scale_record_and_drops_stale_one(self, tmp_path):
        src_dir = tmp_path / "bc"
        dst_dir = tmp_path / "combo"
        src_dir.mkdir()
        dst_dir.mkdir()
        record = "policy_weights_obs_scales.json"
        (src_dir / "policy_weights.yaml").write_text("weights: {}")
        (src_dir / record).write_text("{}")
        _copy_bc_weights(str(src_dir), str(dst_dir))
        assert (dst_dir / record).exists()
        (src_dir / record).unlink()
        _copy_bc_weights(str(src_dir), str(dst_dir))
        assert not (dst_dir / record).exists()

    def test_raises_when_no_weight_files(self, tmp_path):
        src_dir = tmp_path / "bc"
        dst_dir = tmp_path / "combo"
        src_dir.mkdir()
        dst_dir.mkdir()
        with pytest.raises(FileNotFoundError, match="policy_weights"):
            _copy_bc_weights(str(src_dir), str(dst_dir))

    def test_does_not_copy_bc_summary(self, tmp_path):
        import json

        src_dir = tmp_path / "bc"
        dst_dir = tmp_path / "combo"
        src_dir.mkdir()
        dst_dir.mkdir()
        (src_dir / "policy_weights.yaml").write_text("weights: {}")
        with open(src_dir / "bc_summary.json", "w") as f:
            json.dump({"bc_target": "sc2_genetic"}, f)
        _copy_bc_weights(str(src_dir), str(dst_dir))
        assert not (dst_dir / "bc_summary.json").exists()


class TestContinuousGameGridTemplates:
    """The ready-made gs_*.yaml templates for the continuous-action games
    (issue #446) parse through _load_grid_config and expand to the combo
    count documented in each file's header comment."""

    TEMPLATES = [
        ("games/car_racing/config/gs_genetic.yaml", "car_racing", 6),
        ("games/car_racing/config/gs_hill_climbing.yaml", "car_racing", 6),
        ("games/beamng/config/gs_genetic.yaml", "beamng", 6),
        ("games/beamng/config/gs_cmaes.yaml", "beamng", 6),
        ("games/beamng/config/gs_hill_climbing.yaml", "beamng", 6),
        ("games/iracing/config/gs_genetic.yaml", "iracing", 6),
        ("games/iracing/config/gs_cmaes.yaml", "iracing", 6),
        ("games/iracing/config/gs_hill_climbing.yaml", "iracing", 6),
        ("games/assetto_corsa/config/gs_genetic.yaml", "assetto", 6),
        ("games/assetto_corsa/config/gs_cmaes.yaml", "assetto", 6),
        ("games/assetto_corsa/config/gs_hill_climbing.yaml", "assetto", 6),
        ("games/gym_classic/config/gs_genetic.yaml", "gym_classic", 6),
        ("games/gym_classic/config/gs_cmaes.yaml", "gym_classic", 4),
        ("games/gym_classic/config/gs_neural_dqn.yaml", "gym_classic", 6),
        ("games/gym_mujoco/config/gs_sac.yaml", "gym_mujoco", 4),
        ("games/gym_mujoco/config/gs_ppo.yaml", "gym_mujoco", 4),
    ]

    #: Configs for one long run: no axis, so scripts/long_run.py can drive them.
    SINGLE_RUNS = [("games/car_racing/config/gs_cmaes.yaml", "car_racing", 1)]

    @staticmethod
    def _header_combo_count(path):
        """Parse the '# Combos: N x M = K' line from a template's header."""
        import re

        with open(path, encoding="utf-8") as f:
            for line in f:
                m = re.match(r"#\s*Combos:.*?=\s*(\d+)\s*$", line)
                if m:
                    return int(m.group(1))
        return None

    @pytest.mark.parametrize("path,game,n_combos", TEMPLATES)
    def test_template_parses_and_expands(self, path, game, n_combos):
        base_name, loaded_game, _track, training, reward, _dist, _bc = _load_grid_config(path)
        assert base_name
        assert loaded_game == game
        combos, varied_keys = _expand_grid(training, reward)
        assert len(combos) == n_combos
        assert varied_keys, f"{path} should sweep at least one axis"
        header_count = self._header_combo_count(path)
        assert header_count is not None, f"{path} is missing a '# Combos: ... = N' header line"
        assert header_count == len(combos), (
            f"{path} header documents {header_count} combos but the grid expands to {len(combos)}"
        )

    @pytest.mark.parametrize("path,game,n_combos", SINGLE_RUNS)
    def test_single_run_config_is_one_unswept_combination(self, path, game, n_combos):
        _, loaded_game, _track, training, reward, _dist, _bc = _load_grid_config(path)
        assert loaded_game == game
        combos, varied_keys = _expand_grid(training, reward)
        assert len(combos) == n_combos == self._header_combo_count(path)
        assert varied_keys == []

    @pytest.mark.parametrize("path,game,n_combos", TEMPLATES + SINGLE_RUNS)
    def test_template_reward_keys_are_valid_for_game(self, path, game, n_combos):
        """Every reward_params key must be accepted by the game's RewardConfig."""
        import dataclasses

        config_cls = {
            "car_racing": ("games.car_racing.reward", "CarRacingRewardConfig"),
            "beamng": ("games.beamng.reward", "BeamNGRewardConfig"),
            "iracing": ("games.iracing.reward", "IRacingRewardConfig"),
            "assetto": ("games.assetto_corsa.reward", "RewardConfig"),
            "gym_classic": ("games.gym_classic.reward", "GymClassicRewardConfig"),
            "gym_mujoco": ("games.gym_mujoco.reward", "GymMujocoRewardConfig"),
        }
        module_name, cls_name = config_cls[game]
        module = __import__(module_name, fromlist=[cls_name])
        cls = getattr(module, cls_name)
        valid = {f.name for f in dataclasses.fields(cls)}
        _, _, _, _training, reward, _, _ = _load_grid_config(path)
        unknown = set(reward) - valid
        assert not unknown, f"unknown reward keys in {path}: {sorted(unknown)}"


@pytest.mark.parametrize("name", ["gs_sac_long_horizon.yaml", "gs_sac_long_horizon_headless.yaml"])
def test_tmnf_sac_long_horizon_configs_build_a_run_config(name):
    root = Path(__file__).resolve().parent.parent / "games/tmnf/config"
    _, game, track, training, reward, _, _ = _load_grid_config(str(root / name))
    combos, varied = _expand_grid(training, reward)
    assert (game, track, len(combos), varied) == ("tmnf", "a03_centerline", 1, [])
    config = RunConfig.from_training_params(combos[0]["training_params"])
    assert config.policy_type == "sac" and config.policy_params["total_timesteps"] == 3_000_000
    assert set(reward) <= set(yaml.safe_load((root / "reward_config.yaml").read_text()))
    assert set(config.policy_params) <= SACPolicy.VALID_POLICY_PARAMS
    if "headless" in name:
        assert training["n_lidar_rays"] == 0 and reward["lidar_wall_weight"] == 0.0
        assert reward["no_progress_patience_ticks"] == 600 and reward["no_progress_min_ticks"] == 1000


# The headless long run scales every reward weight by 0.2; the values before scaling.
_UNSCALED_TMNF_WEIGHTS = {
    "progress_weight": 10000.0,
    "centerline_weight": -0.005,
    "speed_weight": 0.042,
    "step_penalty": -0.05,
    "finish_bonus": 5000.0,
    "finish_time_weight": -50.0,
    "accel_bonus": 0.5,
    "airborne_penalty": -0.83,
    "lidar_wall_weight": 0.0,
}
_TMNF_NON_WEIGHTS = {
    "centerline_exp",
    "par_time_s",
    "crash_threshold_m",
    "no_progress_patience_ticks",
    "no_progress_min_ticks",
    "centerline_path",
    "curiosity_type",
    "curiosity_weight",
    "curiosity_feature_dim",
    "curiosity_hidden_size",
    "curiosity_lr",
    "curiosity_beta",
    "curiosity_seed",
}


def _car(speed, lateral, progress, vertical=0.0, contact=True):
    return SimpleNamespace(
        track_progress=progress,
        lateral_offset=lateral,
        vertical_offset=vertical,
        velocity=SimpleNamespace(magnitude=lambda: speed),
        wheels=[SimpleNamespace(contact=contact)] * 4,
    )


def test_tmnf_headless_sac_reward_is_a_fifth_of_the_unscaled_one():
    # A new reward key must be classified above, and scaled in the grid file if it is a weight.
    assert {f.name for f in fields(RewardConfig)} - {"track_name"} == set(_UNSCALED_TMNF_WEIGHTS) | _TMNF_NON_WEIGHTS
    root = Path(__file__).resolve().parent.parent / "games/tmnf/config"
    master = yaml.safe_load((root / "reward_config.yaml").read_text())
    reward = _load_grid_config(str(root / "gs_sac_long_horizon_headless.yaml"))[4]
    resolved = {**master, **reward, "par_time_s": 30.0}
    assert resolved["curiosity_type"] == "none"
    unscaled = {**resolved, **_UNSCALED_TMNF_WEIGHTS}
    scaled_calc, unscaled_calc = (
        RewardCalculator(RewardConfig(**{f.name: cfg[f.name] for f in fields(RewardConfig) if f.name in cfg}))
        for cfg in (resolved, unscaled)
    )
    steps = [  # (previous state, current state, finished, lap time)
        (_car(0, 0, 0.5), _car(0, 0, 0.5), False, 0.0),
        (_car(9, 0, 0.5), _car(10, 0, 0.503), False, 0.0),
        (_car(20, 5, 0.5), _car(20, 5, 0.506), False, 0.0),
        (_car(20, 15, 0.5), _car(20, 15, 0.506), False, 0.0),
        (_car(10, 2, 0.5, -1.0, False), _car(10, 2, 0.501, -1.0, False), False, 0.0),
        (_car(10, 0, 0.99), _car(10, 0, 1.0), True, 25.0),
        (_car(10, 0, 0.99), _car(10, 0, 1.0), True, 45.0),
        (_car(10, 0, 0.99), _car(10, 0, 1.0), True, 120.0),  # finish-time penalty clipped
    ]
    for prev, curr, finished, lap_s in steps:
        args = (prev, curr, finished, lap_s, {"accelerating": True, "lidar_rays": [0.2]}, 4)
        assert scaled_calc.compute(*args) == pytest.approx(0.2 * unscaled_calc.compute(*args))
