"""One experiment folder means the same to every entry point (issues #697, #701).

Policy settings swept at the top level of a grid config are saved so that
``main.py`` reads them, folders written before that still load them, and an
experiment is found by name or directory whatever its ``policy_type`` and track.
No game is started: ``train_rl`` is captured and environments are faked.
"""

from __future__ import annotations

import collections
import functools
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import yaml

import grid_search
import main
from framework.experiment import (
    ExperimentLookupError,
    find_experiment,
    load_training_params,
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


@pytest.mark.parametrize("saved_by", ["this version", "an earlier version"])
@pytest.mark.parametrize(
    ("game", "policy_type", "map_name", "keys"), _FAMILIES, ids=[family[1] for family in _FAMILIES]
)
def test_main_resumes_a_grid_folder_with_the_grid_policy(game, policy_type, map_name, keys, saved_by):
    adapter = _adapter(game)
    t = _training(policy_type, map_name, keys)
    _save_state(_via_grid(adapter, t, "gs"))
    grid = _via_grid(adapter, t, "gs")  # grid_search resuming the folder
    params_file = Path(os.path.dirname(grid.game.weights_file)) / "training_params.yaml"
    if saved_by == "an earlier version":  # the combo as it was: top level only
        params_file.write_text(yaml.dump(t, sort_keys=False), encoding="utf-8")
    before = params_file.read_bytes()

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
    Path(os.path.dirname(grid.game.weights_file), "training_params.yaml").write_text(yaml.dump(t))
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


def test_policy_params_wins_when_a_saved_file_disagrees(tmp_path):
    """The SC2 master config sets mutation_scale in both places; main.py has always used the nested one."""
    path = tmp_path / "training_params.yaml"
    path.write_text("policy_type: sc2_genetic\nmutation_scale: 0.05\npolicy_params:\n  mutation_scale: 0.1\n")
    assert load_training_params(str(path))["policy_params"] == {"mutation_scale": 0.1}


@pytest.mark.parametrize("policy_type", ["neural_dqn", "ppo", "cmaes"])
def test_loop_keys_of_a_master_copy_are_not_given_to_a_policy_without_them(policy_type, tmp_path):
    """An experiment copy switched to another policy_type keeps top-level mutation_scale / mutation_share."""
    path = tmp_path / "training_params.yaml"
    path.write_text(f"policy_type: {policy_type}\nmutation_scale: 0.05\nmutation_share: 1.0\n")
    assert load_training_params(str(path)).get("policy_params") is None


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
            assert {k: v for k, v in saved.items() if k != "policy_params"} == {
                k: v for k, v in t.items() if k != "policy_params"
            }, path
            # Saved as trained: what grid_search.py gives the policy.
            built = grid_search._build_policy_params(t)
            for key, value in (saved.get("policy_params") or {}).items():
                assert built[key] == value, (path, key)
    assert checked > unchanged > 0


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
    _folder(_CMAES_DIR, population_size=4)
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
    import games.atari.env as atari_env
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
    monkeypatch.setattr(atari_env, "make_env", make_env)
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
