"""One experiment folder means the same to every entry point (issues #697, #701).

Policy settings swept at the top level of a grid config are saved so that
``main.py`` reads them, folders written before that still load them, and an
experiment is found by name or directory whatever its ``policy_type`` and track.
No game is started: ``train_rl`` is captured and environments are faked.
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import gzip
import json
import lzma
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import yaml

import grid_search
import main
from framework import experiment
from framework.experiment import (
    ExperimentLookupError,
    find_experiment,
    new_training_params,
    saved_training_params,
)
from framework.game_adapter import GAME_ADAPTERS
from framework.training import _make_policy

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "scripts"))

import long_run
import run_supervised


def _adapter(game: str):
    adapter = GAME_ADAPTERS[game]()
    adapter.config_dir = str(_ROOT / adapter.config_dir)
    return adapter


@pytest.fixture(autouse=True)
def _in_tmp_dir(tmp_path, monkeypatch):
    """``experiments/`` is looked up in the current directory."""
    monkeypatch.chdir(tmp_path)


def _args(experiment: str, **kwargs) -> SimpleNamespace:
    base = {"experiment": experiment, "game": "gym_classic", "track": None, "no_interrupt": True}
    base.update(re_initialize=False, restore_discarded=None, bc_target=None)
    base.update(kwargs)
    return SimpleNamespace(**base)


class _Captured(Exception):
    def __init__(self, kwargs):
        super().__init__("train_rl")
        self.game, self.config = kwargs["game"], kwargs["config"]


def _capture(*args, **kwargs):
    raise _Captured(kwargs)


def _via_grid(adapter, t: dict, name: str) -> _Captured:
    combo = {"training_params": dict(t), "reward_params": {}}
    with mock.patch.object(grid_search, "train_rl", _capture), pytest.raises(_Captured) as info:
        grid_search._run_local(adapter, [combo], [name], None, no_interrupt=True, re_initialize=False)
    return info.value


def _via_main(adapter, experiment: str, **kwargs) -> _Captured:
    with mock.patch.object(main, "train_rl", _capture), pytest.raises(_Captured) as info:
        main._run_one(adapter, _args(experiment, **kwargs))
    return info.value


# ---------------------------------------------------------------------------
# A grid folder resumed through main.py builds the policy grid_search built
# ---------------------------------------------------------------------------

_GENETIC = {"population_size": 4, "elite_k": 2, "mutation_scale": 0.31, "mutation_share": 0.4, "eval_episodes": 3}
_CMAES = {"population_size": 5, "initial_sigma": 0.77, "eval_episodes": 3, "covariance": "diagonal"}
_LSTM = {"hidden_size": 5, "population_size": 4, "initial_sigma": 0.07}
_CNN = {"population_size": 4, "initial_sigma": 0.07, "eval_episodes": 3}
_DQN = {
    "hidden_sizes": [5],
    "learning_rate": 0.0123,
    "batch_size": 7,
    "target_update_freq": 11,
    "epsilon_decay_steps": 13,
    "gamma": 0.5,
    "dueling": True,
    "max_grad_norm": 3.5,
}
_REINFORCE = {"hidden_sizes": [5], "learning_rate": 0.0123, "entropy_coeff": 0.07, "baseline": "none", "gamma": 0.5}
_EPSILON = {"epsilon": 0.4, "epsilon_decay": 0.7, "epsilon_min": 0.02, "alpha": 0.33, "gamma": 0.5, "n_bins": 5}
_UCB = {"mcts_c": 2.5, "alpha": 0.33, "gamma": 0.5, "n_bins": 5}

# (game, policy_type, map_name, top-level keys)
_FAMILIES = [
    ("car_racing", "neural_net", None, {"hidden_sizes": [5]}),
    ("car_racing", "genetic", None, _GENETIC),
    ("car_racing", "cmaes", None, _CMAES),
    ("car_racing", "lstm", None, _LSTM),
    ("gym_classic", "neural_dqn", "CartPole-v1", _DQN),
    ("gym_classic", "reinforce", "CartPole-v1", _REINFORCE),
    ("gym_classic", "epsilon_greedy", "CartPole-v1", _EPSILON),
    ("gym_classic", "ucb_q", "CartPole-v1", _UCB),
    ("sc2", "sc2_genetic", "MoveToBeacon", _GENETIC),
    ("sc2", "sc2_cmaes", "MoveToBeacon", _CMAES),
    ("sc2", "sc2_lstm", "MoveToBeacon", _LSTM),
    ("sc2", "sc2_neural_net", "MoveToBeacon", {"hidden_sizes": [5]}),
    ("sc2", "sc2_neural_dqn", "MoveToBeacon", _DQN),
    ("sc2", "sc2_reinforce", "MoveToBeacon", _REINFORCE),
]


def _training(policy_type: str, map_name: str | None, keys: dict) -> dict:
    t = {"n_sims": 2, "in_game_episode_s": 1.0, "policy_type": policy_type, **keys}
    if map_name:
        t["map_name"] = map_name
    return t


def _policy(captured: _Captured):
    """The policy ``train_rl`` would build from what an entry point handed it, with every RNG fixed."""
    real = np.random.default_rng
    np.random.seed(0)
    with mock.patch("numpy.random.default_rng", lambda seed=None: real(0 if seed is None else seed)):
        config, game = captured.config, captured.game
        policy = _make_policy(
            config.policy_type,
            obs_spec=game.obs_spec,
            head_names=game.head_names,
            discrete_actions=game.discrete_actions,
            weights_file=game.weights_file,
            policy_params={**config.policy_params, "_mutation_scale_fallback": config.mutation_scale},
            re_initialize=False,
            game_name=game.game_name,
        )
        return policy, _next_update(policy)


def _next_update(policy):
    """The next population (or update), for the policies that have one."""
    if hasattr(policy, "sample_population"):
        policy.sample_population()
        policy.update_distribution([float(i) for i in range(policy.population_size)])
    elif hasattr(policy, "evaluate_and_evolve"):
        policy.evaluate_and_evolve([float(i) for i in range(len(policy.population))])
    return policy


def _state(obj, depth: int = 0):
    """Everything a policy holds, as comparable values."""
    if isinstance(obj, np.ndarray):
        return ("array", obj.shape, obj.tobytes())
    if isinstance(obj, bool | int | float | str | type(None) | np.generic):
        return obj
    if isinstance(obj, dict):
        return {str(k): _state(v, depth + 1) for k, v in obj.items()} if depth < 5 else len(obj)
    if isinstance(obj, list | tuple | collections.deque):
        return [getattr(obj, "maxlen", None), *(_state(v, depth + 1) for v in obj)] if depth < 5 else len(obj)
    if isinstance(obj, np.random.Generator | functools.partial) or (callable(obj) and not hasattr(obj, "__dict__")):
        return type(obj).__name__
    if hasattr(obj, "__dict__") and depth < 5:
        skip = ("rng", "obs_spec", "weights_file", "decoder", "noise")  # noise: uninitialised scratch
        return {k: _state(v, depth + 1) for k, v in vars(obj).items() if not any(s in k for s in skip)}
    return type(obj).__name__


def _save_state(captured: _Captured) -> None:
    """Leave a trained-once champion and trainer state in the folder."""
    policy, _ = _policy(captured)
    weights = captured.game.weights_file
    policy.save(weights)
    policy.save_trainer_state(os.path.join(os.path.dirname(weights), "trainer_state.npz"))


@pytest.mark.parametrize("saved_by", ["this version", "an earlier version", "an earlier version, with a record"])
@pytest.mark.parametrize(
    ("game", "policy_type", "map_name", "keys"), _FAMILIES, ids=[family[1] for family in _FAMILIES]
)
def test_main_resumes_a_grid_folder_with_the_grid_policy(game, policy_type, map_name, keys, saved_by):
    adapter = _adapter(game)
    t = _training(policy_type, map_name, keys)
    _save_state(_via_grid(adapter, t, "gs"))
    grid = _via_grid(adapter, t, "gs")  # grid_search resuming the folder
    params_file = Path(os.path.dirname(grid.game.weights_file)) / "training_params.yaml"
    assert "*id" not in params_file.read_text(encoding="utf-8")  # each value written out, not aliased
    if saved_by != "this version":  # the combo as it was: top level only
        params_file.write_text(_grid_dump(t), encoding="utf-8")
    if saved_by.endswith("with a record"):
        _record(params_file.parent, _as_grid_trained(t))
    before = params_file.read_bytes()
    if saved_by == "an earlier version":  # no record: the two readings differ, so neither is picked
        with pytest.raises(SystemExit, match="settings_format: 2"):
            _via_main(adapter, "gs")
        assert params_file.read_bytes() == before
        return

    resumed = _via_main(adapter, "gs")  # found although the master config has another policy_type

    assert resumed.game.weights_file == grid.game.weights_file
    public = {k: v for k, v in grid.config.policy_params.items() if not k.startswith("_")}
    assert {k: v for k, v in resumed.config.policy_params.items() if not k.startswith("_")} == public
    assert _state(_policy(resumed)[1]) == _state(_policy(grid)[1])
    assert params_file.read_bytes() == before  # main.py does not rewrite it


@pytest.mark.parametrize("policy_type", ["ppo", "a2c", "sac", "td3", "qr_dqn", "recurrent_ppo"])
def test_sb3_settings_reach_a_resume_without_a_checkpoint(policy_type):
    """With a checkpoint SB3 takes these from the zip; without one it takes them from policy_params."""
    keys = {"learning_rate": 0.0123, "gamma": 0.5, "hidden_sizes": [5]}
    adapter = _adapter("gym_classic")
    env = "CartPole-v1" if policy_type == "qr_dqn" else "Pendulum-v1"
    t = _training(policy_type, env, keys)
    grid = _via_grid(adapter, t, "gs")
    folder = Path(os.path.dirname(grid.game.weights_file))
    (folder / "training_params.yaml").write_text(_grid_dump(t))
    _record(folder, _as_grid_trained(t))
    resumed = _via_main(adapter, "gs")
    assert resumed.config.policy_params == grid.config.policy_params == keys


def test_a_key_in_both_places_is_saved_as_trained():
    """grid_search trains the top-level value, so that is what both places hold."""
    t = _training("cmaes", None, {"population_size": 4})
    t["policy_params"] = {"population_size": 30, "initial_sigma": 0.2}
    adapter = _adapter("car_racing")
    trained = _via_grid(adapter, t, "gs")
    saved = yaml.safe_load(Path(os.path.dirname(trained.game.weights_file), "training_params.yaml").read_text())
    assert trained.config.policy_params["population_size"] == 4
    assert saved["population_size"] == saved["policy_params"]["population_size"] == 4
    assert t["policy_params"]["population_size"] == 30  # the combo itself is untouched


@pytest.mark.parametrize("policy_type", ["neural_dqn", "ppo", "cmaes"])
def test_loop_keys_of_a_master_copy_are_not_given_to_a_policy_without_them(policy_type, tmp_path):
    """An experiment copy switched to another policy_type keeps top-level mutation_scale / mutation_share."""
    path = tmp_path / "training_params.yaml"
    path.write_text(f"policy_type: {policy_type}\nmutation_scale: 0.05\nmutation_share: 1.0\n")
    master = str(_ROOT / "games/gym_classic/config/training_params.yaml")
    assert experiment.load_training_params(str(path), master).get("policy_params") is None


def test_every_shipped_grid_config_saves_only_added_policy_params():
    configs = sorted((_ROOT / "games").glob("*/config/*.yaml"))
    checked = unchanged = 0
    for path in configs:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        if "_template" in path.parts or not isinstance(cfg, dict) or "base_name" not in cfg:
            continue
        combos, _ = grid_search._expand_grid(cfg.get("training_params", {}), {})
        for combo in combos:
            t = combo["training_params"]
            saved = saved_training_params(t)
            checked += 1
            if not set(t) & set(grid_search._POLICY_PARAM_MAP):
                assert saved is t, path
            unchanged += saved is t
            added = ("policy_params", "settings_format")
            assert {k: v for k, v in saved.items() if k not in added} == {
                k: v for k, v in t.items() if k not in added
            }, path
            assert ("settings_format" in saved) == (saved is not t), path
            # A folder written before the marker is not taken for a main.py copy.
            assert not experiment._is_master_copy(_grid_dump(t), str(path.parent / "training_params.yaml")), path
            # Saved as trained: what grid_search.py gives the policy.
            built = grid_search._build_policy_params(t)
            for key, value in (saved.get("policy_params") or {}).items():
                assert built[key] == value, (path, key)
    assert checked > unchanged > 0


# ---------------------------------------------------------------------------
# What an unmarked folder was trained with
# ---------------------------------------------------------------------------

_SC2_MASTER = _ROOT / "games/sc2/config/training_params.yaml"


def _grid_dump(t: dict) -> str:
    """``training_params.yaml`` as ``grid_search.py`` wrote it before ``settings_format``."""
    return yaml.dump(t, default_flow_style=False, sort_keys=False)


def _as_grid_trained(t: dict) -> dict:
    """The parameters ``grid_search.py`` handed ``train_rl``, and so recorded."""
    return {**t, "policy_params": grid_search._build_policy_params(t)}


def _record(folder: Path, training_params: dict, name: str = "results/experiment_data.json") -> None:
    path = folder / name
    path.parent.mkdir(exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as f:
        json.dump({"training_params": training_params, "greedy_sims": []}, f)


def _snapshot(folder: str) -> dict:
    return {str(p): p.read_bytes() for p in sorted(Path(folder).rglob("*")) if p.is_file()}


_BOTH = {
    "n_sims": 2,
    "in_game_episode_s": 1.0,
    "policy_type": "cmaes",
    "map_name": "CartPole-v1",
    "population_size": 4,
    "policy_params": {"population_size": 30},
}


def _old_grid_folder(t: dict, path: str = "experiments/gym_classic/cmaes/CartPole-v1/run") -> str:
    os.makedirs(path)
    Path(path, "training_params.yaml").write_text(_grid_dump(t), encoding="utf-8")
    Path(path, "reward_config.yaml").write_text("{}\n", encoding="utf-8")
    return path


def test_old_grid_folder_with_two_values_uses_the_recorded_one():
    path = _old_grid_folder(_BOTH)
    _record(Path(path), _as_grid_trained(_BOTH))
    assert _via_main(_adapter("gym_classic"), "run").config.policy_params == {"population_size": 4}


@pytest.mark.parametrize("name", ["results/chunk_data.json", "chunks/chunk_00002.json.gz"])
def test_the_chunk_records_of_a_long_run_count(name):
    path = _old_grid_folder(_BOTH)
    _record(Path(path), _as_grid_trained(_BOTH), name)
    assert _via_main(_adapter("gym_classic"), "run").config.policy_params == {"population_size": 4}


@pytest.mark.parametrize(
    "record",
    [
        None,
        {"policy_type": "genetic", "policy_params": {"population_size": 4}},  # of an earlier policy_type
        {"policy_type": "cmaes", "policy_params": {"population_size": 12}},  # neither of the two
    ],
    ids=["no record", "record of another policy_type", "record of a third value"],
)
def test_two_values_that_nothing_settles_are_refused_before_anything(record):
    path = _old_grid_folder(_BOTH)
    if record:
        _record(Path(path), record)
    before = _snapshot(path)
    for given in ("run", path):
        with pytest.raises(SystemExit) as info:
            _via_main(_adapter("gym_classic"), given)
        message = str(info.value)
        for part in ("population_size", "4", "30", "policy_params.population_size", "settings_format: 2"):
            assert part in message
    assert _snapshot(path) == before
    assert not os.path.exists("experiments/gym_classic/genetic")
    # Settled as the message says.
    Path(path, "training_params.yaml").write_text(
        _grid_dump({**_BOTH, "policy_params": {"population_size": 4}, "settings_format": 2})
    )
    assert _via_main(_adapter("gym_classic"), "run").config.policy_params == {"population_size": 4}


def test_a_hand_written_file_with_a_top_level_setting_is_refused_with_both_readings():
    path = _folder(_CMAES_DIR, population_size=4)
    before = _snapshot(path)
    with pytest.raises(SystemExit) as info:
        _via_main(_adapter("gym_classic"), "run")
    assert "population_size: 4 if grid_search.py wrote the file, the policy's default" in str(info.value)
    assert _snapshot(path) == before


@pytest.mark.parametrize("reading", ["grid", "main"])
def test_the_lines_the_refusal_gives_settle_it(reading):
    path = _old_grid_folder(_BOTH)
    with pytest.raises(SystemExit) as info:
        _via_main(_adapter("gym_classic"), "run")
    top_reading, main_reading = (
        str(info.value)
        .split("replace the policy_params block (or add one) with these lines:")[1]
        .split("add this line:")
    )
    params = Path(path, "training_params.yaml")
    t = yaml.safe_load(params.read_text())
    if reading == "grid":
        pasted = yaml.safe_load(top_reading.split("If it got only")[0])
        t.update(pasted)
        params.write_text(_grid_dump(t))
    else:
        params.write_text(params.read_text() + main_reading.strip() + "\n")
    expected = 4 if reading == "grid" else 30
    assert _via_main(_adapter("gym_classic"), "run").config.policy_params == {"population_size": expected}


@pytest.mark.parametrize(
    "t",
    [
        # train_rl hands the loop's mutation_scale to a genetic policy; 1.0 is its default share.
        {"policy_type": "genetic", "mutation_scale": 0.05, "mutation_share": 1.0},
        {"policy_type": "genetic", "mutation_scale": 0.2},
        {"policy_type": "sc2_genetic", "mutation_scale": 0.1, "mutation_share": 0.3},
        {"policy_type": "cmaes", "population_size": 4, "policy_params": {"population_size": 4}},
    ],
)
def test_a_file_whose_two_readings_agree_is_not_refused(t, tmp_path):
    path = tmp_path / "training_params.yaml"
    path.write_text(_grid_dump(t))  # no comments, no record, no marker
    assert experiment.load_training_params(str(path), str(_SC2_MASTER)) == t


def test_a_hand_value_the_record_outranks_is_warned_about(caplog):
    t = {**_BOTH, "policy_params": {"population_size": 16}}
    path = _old_grid_folder(t)
    _record(Path(path), _as_grid_trained({**_BOTH, "policy_params": {}}))
    assert _via_main(_adapter("gym_classic"), "run").config.policy_params == {"population_size": 4}
    [message] = [r.getMessage() for r in caplog.records if r.levelname == "WARNING" and "NOT used" in r.getMessage()]
    assert "population_size=4" in message and "population_size=16" in message and "settings_format: 2" in message


def test_an_edited_value_in_a_main_copy_beats_the_record_with_a_warning(caplog):
    path = _sc2_main_folder("sc2_genetic", None)
    _record_main_run(path)
    params = Path(path, "training_params.yaml")
    params.write_text(params.read_text().replace("  mutation_scale: 0.1\n", "  mutation_scale: 0.2\n"))
    assert _via_main(_adapter("sc2"), "run").config.policy_params["mutation_scale"] == 0.2
    [message] = [r.getMessage() for r in caplog.records if r.levelname == "WARNING" and "recorded" in r.getMessage()]
    assert "mutation_scale=0.2" in message and "0.1" in message


def _sc2_main_folder(policy_type: str, block: dict | None) -> str:
    """An experiment as ``main.py`` wrote it before ``settings_format``: a copy of the master, edited."""
    path = f"experiments/sc2/{policy_type}/MoveToBeacon/run"
    os.makedirs(path)
    text = _SC2_MASTER.read_text(encoding="utf-8")
    text = text.replace("\npolicy_type: sc2_genetic\n", f"\npolicy_type: {policy_type}\n")
    if block is not None:
        start = text.index("\npolicy_params:\n")
        end = text.index("\n# Recommended sc2_reinforce")
        text = text[:start] + "\n" + yaml.safe_dump({"policy_params": block}) + text[end:]
    Path(path, "training_params.yaml").write_text(text, encoding="utf-8")
    shutil.copy(_ROOT / "games/sc2/config/reward_config.yaml", path)
    return path


def _record_main_run(path: str) -> None:
    saved = yaml.safe_load(Path(path, "training_params.yaml").read_text())
    _record(Path(path), saved, "results/chunk_data.json")


@pytest.mark.parametrize("with_record", [False, True])
@pytest.mark.parametrize("policy_type", ["sc2_genetic", "sc2_hierarchical"])
def test_main_sc2_folder_with_a_replaced_block_keeps_the_policy_defaults(policy_type, with_record):
    """The master's top-level mutation_scale / mutation_share are the loop's; main.py never passed them on."""
    path = _sc2_main_folder(policy_type, {"population_size": 10, "elite_k": 3})
    if with_record:
        _record_main_run(path)
    captured = _via_main(_adapter("sc2"), "run")
    policy = _make_policy(
        policy_type,
        obs_spec=captured.game.obs_spec,
        head_names=captured.game.head_names,
        discrete_actions=captured.game.discrete_actions,
        weights_file=captured.game.weights_file,
        policy_params=captured.config.policy_params,
        re_initialize=False,
        game_name="sc2",
    )
    assert (policy.mutation_scale, policy._mutation_share, policy._pop_size) == (0.1, 0.3, 10)


@pytest.mark.parametrize("with_record", [False, True])
def test_an_untouched_sc2_master_copy_keeps_its_nested_values(with_record):
    path = _sc2_main_folder("sc2_genetic", None)  # 0.05 / 1.0 at the top, 0.1 / 0.3 nested
    if with_record:
        _record_main_run(path)
    params = _via_main(_adapter("sc2"), "run").config.policy_params
    assert (params["mutation_scale"], params["mutation_share"]) == (0.1, 0.3)


def test_a_new_main_folder_is_marked_and_follows_edits_under_policy_params():
    adapter = _adapter("sc2")
    first = _via_main(adapter, "run")
    path = Path(os.path.dirname(first.game.weights_file), "training_params.yaml")
    text = path.read_text(encoding="utf-8")
    assert yaml.safe_load(text)["settings_format"] == 2
    assert text.startswith(_SC2_MASTER.read_text(encoding="utf-8"))
    path.write_text(text.replace("  mutation_scale: 0.1\n", "  mutation_scale: 0.2\n"))
    assert _via_main(adapter, "run").config.policy_params["mutation_scale"] == 0.2


@pytest.mark.parametrize(
    "master", sorted((_ROOT / "games").glob("*/config/training_params.yaml")), ids=lambda p: p.parts[-3]
)
def test_every_master_copy_is_recognised_as_made_by_main(master, tmp_path):
    new_training_params(str(master), str(tmp_path / "training_params.yaml"))
    text = (tmp_path / "training_params.yaml").read_text(encoding="utf-8")
    old = text.split("\n# The policy reads policy_params only.")[0]  # as it was copied before
    assert experiment._is_master_copy(old, str(master))
    assert not experiment._is_master_copy(_grid_dump(yaml.safe_load(old)), str(master))


# Every version of every master config in git history (tests/fixtures/make_master_config_history.py).
_HISTORY = json.loads(lzma.decompress((_ROOT / "tests/fixtures/master_config_history.json.xz").read_bytes()))
_REPLACED_BLOCK = {"population_size": 10, "elite_k": 3}


def _master_of(row: dict) -> str:
    """Today's master config of the game a historical one belonged to."""
    parts = row["path"].split("/")
    game = "tmnf" if parts[0] == "config" else {"assetto": "assetto_corsa"}.get(parts[1], parts[1])
    return str(_ROOT / "games" / game / "config" / "training_params.yaml")


def _replace_policy_params(text: str, block: dict) -> str:
    """*text* with its policy_params block replaced (or added), every other line kept."""
    kept, inside = [], False
    for line in text.splitlines():
        if line.startswith("policy_params:"):
            inside = True
        elif inside and line[:1] not in ("", " ", "#"):
            inside = False
        if not inside:
            kept.append(line)
    return "\n".join(kept) + "\n" + yaml.safe_dump({"policy_params": block})


@pytest.mark.parametrize("edit", ["untouched", "block replaced", "re-saved", "block replaced and re-saved"])
def test_no_version_of_a_master_copy_is_read_as_anything_main_did_not_build(edit, tmp_path):
    """main.py passed ``policy_params`` only: the head gives the policy that, or refuses."""
    refused = []
    for row in _HISTORY:
        text = row["text"]
        if "block replaced" in edit:
            text = _replace_policy_params(text, _REPLACED_BLOCK)
        if "re-saved" in edit:
            text = _grid_dump(yaml.safe_load(text))
        path = tmp_path / "training_params.yaml"
        path.write_text(text, encoding="utf-8")
        try:
            loaded = experiment.load_training_params(str(path), _master_of(row))
        except experiment.SettingsError:
            refused.append((row["path"], row["commit"]))
            continue
        assert loaded.get("policy_params") == yaml.safe_load(text).get("policy_params"), (row["path"], row["commit"])
    if "re-saved" not in edit:
        assert not refused  # comments kept, or two readings that agree
    elif edit == "block replaced and re-saved":
        assert any("sc2" in p for p, _ in refused)


def _sc2_variant(edit: str) -> str:
    current = yaml.safe_load(_SC2_MASTER.read_text(encoding="utf-8"))
    if edit == "an old master, re-saved":
        rows = [yaml.safe_load(r["text"]) for r in _HISTORY if r["path"].startswith("games/sc2/")]
        t = min((r for r in rows if r.get("policy_type") == "sc2_genetic"), key=len)
        assert set(current) - set(t)  # lacks keys today's master has
    else:
        keys = ("map_name", "n_sims", "in_game_episode_s", "step_mul", "policy_type", "agent_race")
        t = {k: current[k] for k in (*keys, "mutation_scale", "mutation_share")}
    return _grid_dump({**t, "policy_params": _REPLACED_BLOCK})


@pytest.mark.parametrize("policy_type", ["sc2_genetic", "sc2_hierarchical"])
@pytest.mark.parametrize("edit", ["an old master, re-saved", "hand-trimmed"])
def test_a_commentless_sc2_copy_is_never_given_the_top_level_values(edit, policy_type):
    path = f"experiments/sc2/{policy_type}/MoveToBeacon/run"
    os.makedirs(path)
    text = _sc2_variant(edit).replace("policy_type: sc2_genetic", f"policy_type: {policy_type}")
    Path(path, "training_params.yaml").write_text(text, encoding="utf-8")
    shutil.copy(_ROOT / "games/sc2/config/reward_config.yaml", path)
    before = _snapshot(path)
    with pytest.raises(SystemExit, match="mutation_scale: 0.05 if grid_search.py wrote the file"):
        _via_main(_adapter("sc2"), "run")
    assert _snapshot(path) == before


# ---------------------------------------------------------------------------
# Finding the folder
# ---------------------------------------------------------------------------


def _folder(path: str, **params) -> str:
    os.makedirs(path)
    t = {"n_sims": 2, "in_game_episode_s": 1.0, "policy_type": "cmaes", "map_name": "CartPole-v1", **params}
    Path(path, "training_params.yaml").write_text(yaml.safe_dump(t), encoding="utf-8")
    Path(path, "reward_config.yaml").write_text("{}\n", encoding="utf-8")
    return path


_CMAES_DIR = "experiments/gym_classic/cmaes/CartPole-v1/run"


@pytest.mark.parametrize("given", ["run", _CMAES_DIR, _CMAES_DIR + "/"])
def test_training_resumes_the_folder_of_another_policy_type(given, caplog):
    _folder(_CMAES_DIR, policy_params={"population_size": 4})
    caplog.set_level("INFO")
    resumed = _via_main(_adapter("gym_classic"), given)
    assert resumed.game.weights_file == f"{_CMAES_DIR}/policy_weights.yaml"
    assert resumed.game.experiment_name == "run"
    assert resumed.config.policy_type == "cmaes"
    assert resumed.config.policy_params == {"population_size": 4}
    assert _CMAES_DIR in caplog.text or given != "run"
    assert not os.path.exists("experiments/gym_classic/genetic")


def test_a_new_name_still_starts_a_new_run_under_the_master_policy():
    _folder(_CMAES_DIR)
    new = _via_main(_adapter("gym_classic"), "other")
    assert new.game.weights_file == "experiments/gym_classic/genetic/CartPole-v1/other/policy_weights.yaml"
    assert new.config.policy_type == "genetic"


def test_several_folders_of_one_name_are_refused_and_listed():
    other = "experiments/gym_classic/genetic/CartPole-v1/run"
    _folder(_CMAES_DIR)
    _folder(other, policy_type="genetic")
    with pytest.raises(SystemExit) as info:
        _via_main(_adapter("gym_classic"), "run")
    assert _CMAES_DIR in str(info.value) and other in str(info.value)
    assert _via_main(_adapter("gym_classic"), other).config.policy_type == "genetic"


def test_a_grid_base_folder_is_refused_and_its_runs_listed():
    base = "experiments/gym_classic/cmaes/CartPole-v1/gs"
    _folder(f"{base}/pop4")
    for given in ("gs", base):
        with pytest.raises(SystemExit, match="grid-search folder") as info:
            _via_main(_adapter("gym_classic"), given)
        assert f"{base}/pop4" in str(info.value)
    assert _via_main(_adapter("gym_classic"), "gs/pop4").game.weights_file == f"{base}/pop4/policy_weights.yaml"


def test_a_path_that_does_not_exist_is_not_taken_for_a_name():
    with pytest.raises(ExperimentLookupError, match="No experiment directory"):
        find_experiment(_adapter("gym_classic"), "experiments/gym_classic/cmaes/CartPole-v1/nope", None)


def test_the_track_a_folder_was_made_on_is_used():
    """``main.py --track`` is not saved in training_params.yaml."""
    path = _folder("experiments/gym_classic/cmaes/Acrobot-v1/run")  # file says CartPole-v1
    adapter = _adapter("gym_classic")
    for given in ("run", path):
        assert find_experiment(adapter, given, None).track == "Acrobot-v1"
        assert _via_main(adapter, given).game.track == "Acrobot-v1"


def test_an_edited_map_in_the_experiment_copy_is_kept():
    _folder("experiments/gym_classic/genetic/CartPole-v1/run", policy_type="genetic", map_name="Acrobot-v1")
    found = find_experiment(_adapter("gym_classic"), "run", None)
    assert found.track is None
    assert _via_main(_adapter("gym_classic"), "run").game.track == "Acrobot-v1"


def test_continuing_another_policy_type_warns(caplog):
    _folder(_CMAES_DIR)
    _via_main(_adapter("gym_classic"), "run")
    [warning] = [r.getMessage() for r in caplog.records if r.levelname == "WARNING" and "Continuing" in r.getMessage()]
    assert "'cmaes' run" in warning and "'genetic'" in warning and "--re-initialize" in warning


def test_a_symlink_to_the_same_folder_is_one_experiment():
    _folder(_CMAES_DIR)
    os.makedirs("experiments/gym_classic/genetic/CartPole-v1")
    os.symlink(os.path.abspath(_CMAES_DIR), "experiments/gym_classic/genetic/CartPole-v1/run")
    assert find_experiment(_adapter("gym_classic"), "run", None).exists


def test_read_only_modes_refuse_a_name_that_does_not_exist():
    adapter = _adapter("gym_classic")
    with pytest.raises(ExperimentLookupError, match="Experiment directory not found"):
        find_experiment(adapter, "nothing", None, must_exist=True)
    assert not find_experiment(adapter, "nothing", None).exists


def _champion_only(path: str) -> dict:
    os.makedirs(path)
    Path(path, "policy_weights.yaml").write_text("champion: 1\n")
    return _snapshot(path)


def test_a_champion_without_a_config_is_not_trained_over():
    path = "experiments/gym_classic/cmaes/CartPole-v1/run"
    before = _champion_only(path)
    for given in ("run", path):
        with pytest.raises(SystemExit, match="no training_params.yaml|No experiment directory"):
            _via_main(_adapter("gym_classic"), given)
    assert _snapshot(path) == before
    assert not os.path.exists("experiments/gym_classic/genetic")


def test_bc_does_not_touch_a_champion_without_a_config():
    path = "experiments/sc2/sc2_cmaes/MoveToBeacon/run"
    before = _champion_only(path)
    with mock.patch("framework.bc.run") as bc_run, pytest.raises(SystemExit, match="no training_params.yaml"):
        main._run_bc(_adapter("sc2"), _bc_args("run"))
    bc_run.assert_not_called()
    assert _snapshot(path) == before


def test_no_master_config_is_copied_into_a_folder_found_elsewhere():
    path = _folder(_CMAES_DIR)
    os.remove(Path(path, "reward_config.yaml"))
    with pytest.raises(SystemExit, match="no reward_config.yaml"):
        _via_main(_adapter("gym_classic"), "run")
    assert not os.path.exists(Path(path, "reward_config.yaml"))


@pytest.mark.parametrize("game", ["gym_classic", "car_racing"])
def test_a_directory_of_another_game_is_refused_before_anything_is_written(game):
    path = _folder(f"experiments/{game}/cmaes/somewhere/run")
    before = _snapshot(path)
    for given in (path, os.path.abspath(path)):
        with pytest.raises(SystemExit, match=f"pass --game {game}"):
            _via_main(_adapter("tmnf"), given)
    with mock.patch("framework.bc.run") as bc_run, pytest.raises(SystemExit, match=f"pass --game {game}"):
        main._run_bc(_adapter("tmnf"), _args(path, game="tmnf"))
    bc_run.assert_not_called()
    assert _snapshot(path) == before


def test_a_directory_outside_experiments_saved_by_another_game_is_refused():
    path = _folder("elsewhere/run", game="sc2")
    with pytest.raises(ExperimentLookupError, match="pass --game sc2"):
        find_experiment(_adapter("tmnf"), path, None)


def _decorating(adapter):
    adapter.decorate_reward_cfg = lambda cfg, t, track: cfg.update(track_name="x")
    return adapter


def test_a_refused_run_leaves_the_reward_config_as_it_was():
    path = _folder(_CMAES_DIR)
    Path(path, "reward_config.yaml").write_text("# kept\n{}\n")
    before = _snapshot(path)
    adapter = _decorating(_adapter("gym_classic"))
    adapter.build_game_spec = mock.Mock(side_effect=ValueError("refused"))
    with pytest.raises(ValueError, match="refused"):
        main._run_one(adapter, _args("run"))
    assert _snapshot(path) == before


def test_a_run_that_changes_nothing_in_the_reward_config_does_not_rewrite_it():
    path = _folder(_CMAES_DIR)
    Path(path, "reward_config.yaml").write_text("# my note\nfinish_bonus: 1\n")
    with mock.patch.object(main, "train_rl"):
        main._run_one(_adapter("gym_classic"), _args("run"))
    assert Path(path, "reward_config.yaml").read_text() == "# my note\nfinish_bonus: 1\n"


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
@pytest.mark.parametrize("decorates", [True, False])
def test_an_edit_of_the_reward_config_during_a_run_that_fails_survives(decorates, error):
    path = _folder(_CMAES_DIR)
    reward = Path(path, "reward_config.yaml")
    adapter = _decorating(_adapter("gym_classic")) if decorates else _adapter("gym_classic")

    def _edit_then_fail(**kwargs):
        reward.write_text("finish_bonus: 777\n")
        raise error

    with mock.patch.object(main, "train_rl", _edit_then_fail), pytest.raises(error):
        main._run_one(adapter, _args("run"))
    assert reward.read_text() == "finish_bonus: 777\n"


def test_the_decorated_config_is_written_once_the_run_is_sure_to_start():
    """The env reads the staged copy before that; an edit made meanwhile is kept."""
    path = _folder(_CMAES_DIR)
    reward = Path(path, "reward_config.yaml")
    seen = {}

    def _train(**kwargs):
        staged = adapter.build_game_spec.call_args.args[3]
        seen["staged"] = yaml.safe_load(Path(staged).read_text())
        seen["before"] = reward.read_text()
        seen["recorded"] = kwargs["game"].reward_config_file
        reward.write_text("finish_bonus: 777\n")
        kwargs["game"].before_first_write()
        seen["after"] = yaml.safe_load(reward.read_text())

    adapter = _decorating(_adapter("gym_classic"))
    adapter.build_game_spec = mock.Mock(wraps=adapter.build_game_spec)
    with mock.patch.object(main, "train_rl", _train):
        main._run_one(adapter, _args("run"))
    assert seen["staged"] == {"track_name": "x"} and seen["before"] == "{}\n"
    assert seen["recorded"] == f"{path}/reward_config.yaml"
    assert seen["after"] == {"finish_bonus": 777, "track_name": "x"}


@pytest.mark.parametrize("fails", [True, False])
def test_train_rl_commits_only_after_the_env_and_policy_exist(fails, monkeypatch):
    from framework.training import train_rl

    monkeypatch.setattr("framework.training.time.sleep", lambda _s: None)
    adapter = _adapter("gym_classic")
    t = _training("genetic", "CartPole-v1", {"policy_params": {"population_size": 2, "elite_k": 1}})
    t.update(n_sims=1, in_game_episode_s=1.0)
    captured = _via_grid(adapter, t, "run")
    game = captured.game
    if fails:
        game = dataclasses.replace(game, make_env_fn=mock.Mock(side_effect=OSError("no game")))
    seen: list = []
    commit = mock.Mock(side_effect=lambda: seen.append(os.path.exists(game.weights_file)))
    game = dataclasses.replace(game, before_first_write=commit)
    if fails:
        with pytest.raises(OSError, match="no game"):
            train_rl(game, captured.config, no_interrupt=True)
        commit.assert_not_called()
    else:
        train_rl(game, captured.config, no_interrupt=True)
        assert seen == [False]  # once, before the first champion


def test_the_tmnf_env_reads_the_reward_config_it_is_given(tmp_path):
    adapter = _adapter("tmnf")
    t = yaml.safe_load(Path(adapter.config_dir, "training_params.yaml").read_text())
    spec = adapter.build_game_spec("run", str(tmp_path), "w.yaml", "/staged/reward_config.yaml", t, None)
    make_env = mock.Mock()
    with mock.patch.dict(sys.modules, {"games.tmnf.env": SimpleNamespace(make_env=make_env)}):
        spec.make_env_fn()
    assert make_env.call_args.kwargs["reward_config_file"] == "/staged/reward_config.yaml"


def test_make_env_loads_the_reward_config_file_it_is_given(tmp_path):
    import test_env_termination  # noqa: F401 -- stubs the Windows-only TMNF dependencies

    from games.tmnf import env as tmnf_env

    master = yaml.safe_load((_ROOT / "games/tmnf/config/reward_config.yaml").read_text())
    staged = tmp_path / "staged.yaml"
    for path, value in ((tmp_path / "reward_config.yaml", "own"), (staged, "staged")):
        path.write_text(yaml.safe_dump({**master, "centerline_path": f"{value}.npy"}))
    with mock.patch.object(tmnf_env, "TMNFEnv") as env:
        for given, expected in ((staged, "staged.npy"), (None, "own.npy")):
            tmnf_env.make_env(tmp_path, reward_config_file=given)
            assert env.call_args.kwargs["centerline_file"] == expected
            assert env.call_args.kwargs["reward_config"].centerline_path == expected


def test_bc_stages_the_reward_config_until_it_saves():
    seen = {}

    def _bc_run(*args, training_params, before_save, **kwargs):
        experiment_dir = Path(args[2])
        seen["env"] = yaml.safe_load(Path(training_params["_bc_reward_config"]).read_text())
        seen["before"] = yaml.safe_load((experiment_dir / "reward_config.yaml").read_text())
        before_save()
        seen["after"] = yaml.safe_load((experiment_dir / "reward_config.yaml").read_text())

    adapter = _adapter("tmnf")
    adapter.decorate_reward_cfg = lambda cfg, t, track: cfg.update(track_name="x")
    with mock.patch("framework.bc.run", _bc_run):
        main._run_bc(adapter, _args("run", game="tmnf", replay_dir=None, bc_race=None, bc_player=None))
    assert seen["before"].get("track_name") != "x"
    assert seen["env"]["track_name"] == seen["after"]["track_name"] == "x"


def test_track_narrows_the_search():
    _folder(_CMAES_DIR)
    acrobot = _folder("experiments/gym_classic/cmaes/Acrobot-v1/run", map_name="Acrobot-v1")
    adapter = _adapter("gym_classic")
    with pytest.raises(ExperimentLookupError, match="Several"):
        find_experiment(adapter, "run", None)
    assert find_experiment(adapter, "run", "Acrobot-v1").path == acrobot


def test_another_track_does_not_start_a_default_run_beside_another_policy():
    _folder(_CMAES_DIR)
    with pytest.raises(ExperimentLookupError, match="there is one elsewhere"):
        find_experiment(_adapter("gym_classic"), "run", "Acrobot-v1")


def test_the_same_name_on_another_track_under_the_default_policy_is_a_new_run():
    _folder("experiments/gym_classic/genetic/CartPole-v1/run", policy_type="genetic")
    new = find_experiment(_adapter("gym_classic"), "run", "Acrobot-v1")
    assert (new.path, new.exists) == ("experiments/gym_classic/genetic/Acrobot-v1/run", False)


# ---------------------------------------------------------------------------
# Evaluation and the other modes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("given", ["run", _CMAES_DIR])
def test_seeded_eval_of_another_policy_type(given, capsys):
    from framework.evaluate import eval_saved_policy

    adapter = _adapter("gym_classic")
    t = _training("cmaes", "CartPole-v1", {"population_size": 4})
    captured = _via_grid(adapter, t, "run")
    policy, _ = _policy(captured)
    policy.save(captured.game.weights_file)
    args = _args(given, num_episodes=1, eval_model=None, eval_output=None)
    result = eval_saved_policy(adapter, args)
    assert (result["experiment_dir"], result["policy_type"]) == (_CMAES_DIR, "cmaes")


@pytest.mark.parametrize("given", ["run", "experiments/atari/neural_dqn/Pong-v5/run"])
def test_atari_eval_of_a_neural_dqn_folder(given, monkeypatch, capsys):
    import games.atari.adapter as atari_adapter
    from games.atari.actions import DISCRETE_ACTIONS
    from games.atari.adapter import AtariAdapter
    from games.atari.eval import eval_atari
    from games.atari.obs_spec import ATARI_OBS_SPEC

    monkeypatch.setattr(AtariAdapter, "config_dir", str(_ROOT / "games/atari/config"))
    path = _folder("experiments/atari/neural_dqn/Pong-v5/run", policy_type="neural_dqn", map_name="Pong-v5")
    weights = f"{path}/policy_weights.yaml"
    _make_policy(
        "neural_dqn",
        obs_spec=ATARI_OBS_SPEC,
        head_names=["action"],
        discrete_actions=DISCRETE_ACTIONS,
        weights_file=weights,
        policy_params={"hidden_sizes": [4]},
        re_initialize=True,
        game_name="atari",
    ).save(weights)
    make_env = mock.Mock(side_effect=KeyboardInterrupt("env built"))
    monkeypatch.setattr(atari_adapter, "make_env", make_env)
    with pytest.raises(KeyboardInterrupt):
        eval_atari(given, SimpleNamespace(track=None, num_episodes=1))
    assert make_env.call_args.kwargs["experiment_dir"] == path
    assert weights in capsys.readouterr().out


@pytest.mark.parametrize("module", ["eval", "play"])
@pytest.mark.parametrize("given", ["run", "experiments/sc2/sc2_cmaes/DefeatRoaches/run"])
def test_sc2_modes_load_a_folder_of_another_policy_type(module, given, monkeypatch):
    import importlib

    from games.sc2.adapter import SC2Adapter

    monkeypatch.setattr(SC2Adapter, "config_dir", str(_ROOT / "games/sc2/config"))
    path = _folder("experiments/sc2/sc2_cmaes/DefeatRoaches/run", policy_type="sc2_cmaes", population_size=4)
    Path(path, "training_params.yaml").write_text("policy_type: sc2_cmaes\npopulation_size: 4\n")
    _record(Path(path), {"policy_type": "sc2_cmaes", "policy_params": {"population_size": 4}})
    mode = importlib.import_module(f"games.sc2.{module}")
    play = importlib.import_module("games.sc2.play")
    entry = getattr(mode, f"{module}_sc2")
    with mock.patch.object(play, "_load_champion_policy", side_effect=_Captured({"game": 0, "config": 0})) as load:
        with pytest.raises(_Captured):
            entry(given, SimpleNamespace(track=None, num_episodes=1))
    weights, map_name, params = load.call_args.args
    assert (weights, map_name) == (f"{path}/policy_weights.yaml", "DefeatRoaches")  # the folder's map
    assert params["policy_params"] == {"population_size": 4}


def test_restore_discarded_finds_a_folder_of_another_policy_type():
    _folder(_CMAES_DIR)
    _folder(f"{_CMAES_DIR}/discarded/20260101T000000.000000Z")
    Path(_CMAES_DIR, "discarded/20260101T000000.000000Z/policy_weights.yaml").write_text("{}\n")
    with pytest.raises(SystemExit, match="Sets in .*20260101T000000"):
        main._restore_discarded(_adapter("gym_classic"), _args("run", restore_discarded=""))


def _bc_args(experiment: str, **kwargs) -> SimpleNamespace:
    kwargs.setdefault("bc_target", "sc2_reinforce")
    return _args(experiment, game="sc2", replay_dir="replays", bc_race=None, bc_player=None, **kwargs)


def test_bc_does_not_overwrite_the_champion_of_another_policy_type():
    path = _folder("experiments/sc2/sc2_cmaes/MoveToBeacon/run", policy_type="sc2_cmaes", map_name="MoveToBeacon")
    Path(path, "policy_weights.yaml").write_text("champion: 1\n")
    adapter = _adapter("sc2")
    with mock.patch("framework.bc.run") as bc_run:
        with pytest.raises(SystemExit, match="would write a 'sc2_reinforce' policy"):
            main._run_bc(adapter, _bc_args("run"))
        bc_run.assert_not_called()
        main._run_bc(adapter, _bc_args("run", bc_target="sc2_genetic"))  # same weight format
        assert bc_run.call_args.args[2] == path


# ---------------------------------------------------------------------------
# The long-run harness and the supervisor open the folder main.py opens
# ---------------------------------------------------------------------------


def _fake_repo_root(root: Path, monkeypatch) -> None:
    """Experiments under *root*; the master configs stay the repository's."""
    from games.gym_classic.adapter import GymClassicAdapter

    monkeypatch.setattr(run_supervised, "REPO_ROOT", root)
    monkeypatch.setattr(GymClassicAdapter, "config_dir", str(_ROOT / "games/gym_classic/config"))


def test_harnesses_resolve_a_name_and_a_directory_as_main_does(tmp_path, monkeypatch):
    path = _folder(_CMAES_DIR)
    _fake_repo_root(tmp_path, monkeypatch)
    expected = (tmp_path / path).resolve()
    for given in ("run", path):
        assert run_supervised.resolve_experiment_dir(game="gym_classic", experiment=given) == expected
        assert long_run.experiment_label(given) == "run"
    assert long_run.is_directory(path) and not long_run.is_directory("run")
    # A directory about to be restored from a snapshot does not exist yet.
    missing = "experiments/gym_classic/cmaes/CartPole-v1/later"
    with pytest.raises(SystemExit):
        run_supervised.resolve_experiment_dir(game="gym_classic", experiment=missing)
    assert run_supervised.resolve_experiment_dir(game="gym_classic", experiment=missing, missing_ok=True) == (
        tmp_path / missing
    )


def test_a_grid_config_resume_keeps_its_folder_beside_a_same_named_one(tmp_path, monkeypatch):
    """``long_run.py --grid-config`` never searches by name, and rewrites the same bytes."""
    adapter = _adapter("gym_classic")
    t = _training("cmaes", "CartPole-v1", {"population_size": 4, "initial_sigma": 0.5})
    trained = _via_grid(adapter, t, "run")
    _folder("experiments/gym_classic/genetic/CartPole-v1/run", policy_type="genetic")
    params_file = Path(_CMAES_DIR, "training_params.yaml")
    before = params_file.read_bytes()
    assert _via_grid(adapter, t, "run").game.weights_file == trained.game.weights_file
    assert params_file.read_bytes() == before

    config = tmp_path / "grid.yaml"
    config.write_text(yaml.safe_dump({"base_name": "run", "game": "gym_classic", "training_params": t}))
    _fake_repo_root(tmp_path, monkeypatch)
    with mock.patch.object(run_supervised.sys, "path", [*sys.path, str(_ROOT)]):
        exp_dir = run_supervised.resolve_experiment_dir(game="gym_classic", grid_config=config)
    assert exp_dir == (tmp_path / _CMAES_DIR).resolve()
