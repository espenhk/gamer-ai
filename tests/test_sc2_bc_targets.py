"""``--bc`` only writes what the training run that follows can load (issue #645).

``main.py --bc`` runs for real up to the replay reading, which is replaced by a
made-up dataset, and the policy is then built as the training run builds it.
No PySC2 or SC2 binary is needed.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import yaml

import grid_search
import main
from framework.discard import discard_saved_policy, orphaned_progress
from framework.experiment import new_training_params
from framework.game_adapter import GAME_ADAPTERS
from framework.training import _make_policy
from games.sc2.actions import DISCRETE_ACTIONS
from games.sc2.bc_adapter import SUPPORTED_TARGETS, SC2BCAdapter
from games.sc2.obs_spec import get_spec
from games.sc2.per_unit import SC2PerUnitPolicy
from games.sc2.replay_bc import REPLAY_EXTRACTION_VERSION, stale_clone_warning
from games.sc2.sc2_policies import SC2CMAESPolicy, SC2GeneticPolicy, SC2MultiHeadLinearPolicy

_ROOT = Path(__file__).resolve().parents[1]
_SMALL = {"population_size": 4, "elite_k": 2}
_PARAMS = {
    "sc2_genetic": _SMALL,
    "sc2_cmaes": {"population_size": 4},
    "sc2_lstm": {"population_size": 4, "hidden_size": 8},
    "sc2_cnn": {"population_size": 4},
    "sc2_reinforce": {"hidden_sizes": [8]},
    "sc2_neural_net": {"hidden_sizes": [8]},
    "sc2_neural_dqn": {"hidden_sizes": [8], "replay_buffer_size": 100},
}


@pytest.fixture(autouse=True)
def _in_tmp_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shutil.copytree(_ROOT / "games/sc2/config", tmp_path / "config")


def _adapter():
    adapter = GAME_ADAPTERS["sc2"]()
    adapter.config_dir = "config"
    return adapter


def _set_params(path: str | Path = "config/training_params.yaml", **changes) -> None:
    path = Path(path)
    params = yaml.safe_load(path.read_text()) if path.exists() else {}
    params.update(changes)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(params))


def _use_policy(policy_type: str) -> None:
    extra = {"screen_layers": ["player_relative"]} if policy_type == "sc2_cnn" else {}
    _set_params(policy_type=policy_type, policy_params=dict(_PARAMS.get(policy_type, {})), bc_epochs=2, **extra)


def _args(**kwargs) -> SimpleNamespace:
    base = {"experiment": "run", "game": "sc2", "track": None, "no_interrupt": True, "re_initialize": False}
    base.update(replay_dir="replays", bc_race=None, bc_player=None, bc_target=None, restore_discarded=None)
    base.update(kwargs)
    return SimpleNamespace(**base)


def _build_dataset(self, replay_dir, save_path, *, obs_spec, **kwargs) -> dict:
    rng = np.random.default_rng(0)
    n = 40
    obs = (rng.random((n, obs_spec.dim)) * obs_spec.scales).astype(np.float32)
    actions = np.zeros((n, 4), np.float32)
    actions[:, 0] = rng.choice([1, 2], size=n)
    actions[:, 1:3] = rng.random((n, 2))
    np.savez(
        save_path,
        obs=obs,
        actions=actions,
        episode_starts=np.array([0]),
        episode_lengths=np.array([n]),
        episode_id=np.zeros(n, np.int64),
        meta=np.array(json.dumps({"n_episodes": 1, "n_steps": n})),
    )
    return {"n_episodes": 1, "n_steps": n}


def _bc(**kwargs) -> None:
    with (
        mock.patch.object(SC2BCAdapter, "build_dataset", _build_dataset),
        mock.patch.object(SC2BCAdapter, "validate_replay_dir", lambda *a, **k: None),
    ):
        main._run_bc(_adapter(), _args(**kwargs))


class _Started(Exception):
    pass


def _training_policy(**kwargs):
    """The policy ``python main.py run --game sc2`` starts from, and its GameSpec."""
    seen = {}

    def _capture(**train_kwargs):
        seen.update(train_kwargs)
        raise _Started

    with mock.patch.object(main, "train_rl", _capture), pytest.raises(_Started):
        main._run_one(_adapter(), _args(**kwargs))
    game, config = seen["game"], seen["config"]
    policy = _make_policy(
        config.policy_type,
        obs_spec=game.obs_spec,
        head_names=game.head_names,
        discrete_actions=game.discrete_actions,
        weights_file=game.weights_file,
        policy_params=dict(config.policy_params),
        re_initialize=False,
        game_name="sc2",
    )
    return policy, game


def _tree() -> dict[str, bytes | None]:
    return {str(p): p.read_bytes() if p.is_file() else None for p in sorted(Path().rglob("*"))}


def _summary(experiment_dir: Path) -> dict:
    return json.loads((experiment_dir / "bc_summary.json").read_text())


def test_default_config_clones_into_its_own_policy_type_and_the_champion_loads():
    _bc()

    experiment = Path("experiments/sc2/sc2_genetic/MoveToBeacon/run")
    assert _summary(experiment)["bc_target"] == "sc2_genetic"
    assert _summary(experiment)["extras"]["replay_extraction"] == REPLAY_EXTRACTION_VERSION
    saved = yaml.safe_load((experiment / "policy_weights.yaml").read_text())

    policy, game = _training_policy()

    assert np.any(policy._champion.to_flat())
    assert policy._champion.to_cfg()["fn_idx_2_weights"] == pytest.approx(saved["fn_idx_2_weights"])


@pytest.mark.parametrize("policy_type", SUPPORTED_TARGETS)
def test_the_clone_of_every_policy_type_loads_in_the_following_run(policy_type):
    _use_policy(policy_type)

    _bc()
    experiment = Path(f"experiments/sc2/{policy_type}/MoveToBeacon/run")
    assert _summary(experiment)["bc_target"] == policy_type
    _training_policy()


def test_track_chooses_the_observation_of_the_clone_as_it_does_for_training():
    _use_policy("sc2_reinforce")

    _bc(track="Simple64")

    experiment = Path("experiments/sc2/sc2_reinforce/Simple64/run")
    saved = yaml.safe_load((experiment / "policy_weights.yaml").read_text())
    policy, game = _training_policy(track="Simple64")
    assert game.obs_spec.dim == 46 == np.asarray(saved["trunk_weights"][0]).shape[1]
    assert policy._trunk_w[0].shape[1] == 46


@pytest.mark.parametrize(("bc_step_mul", "read_at"), [(None, 8), (2, 2)])
def test_replays_are_read_at_step_mul_unless_bc_step_mul_says_otherwise(bc_step_mul, read_at):
    params = yaml.safe_load(Path("config/training_params.yaml").read_text())
    assert params["bc_step_mul"] is None  # the shipped default
    params.update(step_mul=8, **({"bc_step_mul": bc_step_mul} if bc_step_mul else {}))

    with mock.patch("games.sc2.replay_bc.build_dataset") as build:
        SC2BCAdapter().build_dataset("replays", "demos.npz", obs_spec=get_spec("MoveToBeacon"), training_params=params)

    assert build.call_args.kwargs["step_mul"] == read_at


def test_starting_over_moves_the_summary_of_the_old_clone_aside():
    _bc()
    experiment = Path("experiments/sc2/sc2_genetic/MoveToBeacon/run")
    summary = _summary(experiment)
    del summary["extras"]["replay_extraction"]
    (experiment / "bc_summary.json").write_text(json.dumps(summary))

    moved = discard_saved_policy(str(experiment / "policy_weights.yaml"))

    assert (Path(moved) / "bc_summary.json").exists()
    assert stale_clone_warning(experiment) is None


def test_a_bc_summary_does_not_count_as_a_saved_policy_beside_a_progress_record(tmp_path):
    (tmp_path / "run_progress.json").write_text(json.dumps({"iterations_done": 3, "best_reward": 1.0}))
    (tmp_path / "bc_summary.json").write_text("{}")

    assert orphaned_progress(str(tmp_path / "policy_weights.yaml"))


@pytest.mark.parametrize(
    ("policy_type", "target"),
    [(["sc2_genetic"], "sc2_genetic"), (["sc2_genetic", "sc2_cmaes"], "sc2_genetic"), (["sc2_lstm"], "sc2_lstm")],
)
def test_inline_grid_bc_takes_the_target_from_listed_policy_types(policy_type, target):
    training_spec = {"policy_type": policy_type, "map_name": "MoveToBeacon"}

    with mock.patch("games.sc2.replay_bc.run") as bc_run:
        bc_dir = grid_search._run_inline_bc({"replay_dir": "replays"}, _adapter(), "gs", training_spec, None, "sc2")

    assert bc_run.call_args.kwargs["target"] == target
    assert bc_dir == f"experiments/sc2/{policy_type[0]}/MoveToBeacon/gs__bc_warmstart"


@pytest.mark.parametrize(
    ("policy_type", "bc_target"),
    [
        (["sc2_genetic", "sc2_reinforce"], None),
        (["sc2_hierarchical"], None),
        (["sc2_genetic", "sc2_cmaes"], "sc2_reinforce"),
    ],
)
def test_inline_grid_bc_refuses_before_cloning_when_no_target_serves_every_policy_type(policy_type, bc_target):
    training_spec = {"policy_type": policy_type, "bc_target": bc_target, "map_name": "MoveToBeacon"}
    before = _tree()

    with mock.patch("games.sc2.replay_bc.run") as bc_run, pytest.raises(ValueError, match="one BC clone"):
        grid_search._run_inline_bc({"replay_dir": "replays"}, _adapter(), "gs", training_spec, None, "sc2")

    bc_run.assert_not_called()
    assert _tree() == before


@pytest.mark.parametrize("re_initialize", [False, True])
@pytest.mark.parametrize(
    ("policy_type", "flag", "config_target", "message"),
    [
        ("sc2_genetic", "sc2_reinforce", None, "set policy_type: sc2_reinforce"),
        ("sc2_genetic", None, "sc2_reinforce", "bc_target in"),
        ("sc2_hierarchical", None, None, "cannot clone into policy_type 'sc2_hierarchical'"),
        ("sc2_hierarchical", "sc2_genetic", None, "set policy_type: sc2_genetic"),
    ],
)
def test_a_target_the_run_could_not_load_is_refused_before_anything_is_written(
    policy_type, flag, config_target, message, re_initialize
):
    _set_params(policy_type=policy_type, bc_target=config_target)
    for existing in (False, True):
        if existing:
            folder = Path(f"experiments/sc2/{policy_type}/MoveToBeacon/run")
            folder.mkdir(parents=True)
            new_training_params("config/training_params.yaml", str(folder / "training_params.yaml"))
            (folder / "policy_weights.yaml").write_text("champion: 1\n")
        before = _tree()

        with mock.patch("framework.bc.run") as bc_run, pytest.raises(SystemExit, match=message):
            main._run_bc(_adapter(), _args(bc_target=flag, re_initialize=re_initialize))

        bc_run.assert_not_called()
        assert _tree() == before


_FOREIGN = {
    "sc2_reinforce": {"policy_type": "sc2_reinforce", "trunk_weights": []},
    "linear": {"fn_idx_0_weights": {"selected_count": 1.0}},
    "empty": {},
}


@pytest.mark.parametrize(
    ("policy_type", "saved"),
    [
        ("sc2_genetic", "sc2_reinforce"),
        ("sc2_genetic", "empty"),
        ("sc2_cmaes", "sc2_reinforce"),
        ("sc2_hierarchical", "sc2_reinforce"),
        ("sc2_reinforce", "linear"),
        ("sc2_neural_net", "sc2_reinforce"),
        ("sc2_neural_dqn", "linear"),
        ("sc2_lstm", "linear"),
        ("sc2_cnn", "linear"),
    ],
)
def test_weights_of_another_format_are_refused_and_left_alone(policy_type, saved):
    _use_policy(policy_type)
    folder = Path(f"experiments/sc2/{policy_type}/MoveToBeacon/run")
    folder.mkdir(parents=True)
    new_training_params("config/training_params.yaml", str(folder / "training_params.yaml"))
    text = yaml.safe_dump(_FOREIGN[saved])
    (folder / "policy_weights.yaml").write_text(text)

    with pytest.raises(ValueError, match="cannot load"):
        _training_policy()

    assert (folder / "policy_weights.yaml").read_text() == text
    assert not (folder / "policy_weights.npz").exists()


def _champion_file(per_unit_format: bool) -> str:
    """Save a champion of one of the two linear formats; return its path."""
    if per_unit_format:
        champion = SC2PerUnitPolicy(get_spec("DefeatRoaches", preset="per_unit"))
    else:
        champion = SC2MultiHeadLinearPolicy(get_spec("DefeatRoaches"))
    champion.save("champion.yaml")
    return "champion.yaml"


def _resume(cls, path: str, *, per_unit_run: bool):
    spec = get_spec("DefeatRoaches", preset="per_unit" if per_unit_run else None)
    return cls.make(
        obs_spec=spec,
        head_names=["fn_idx", "x", "y", "queue"],
        discrete_actions=DISCRETE_ACTIONS,
        weights_file=path,
        policy_params={"population_size": 4},
        re_initialize=False,
    )


@pytest.mark.parametrize("cls", [SC2CMAESPolicy, SC2GeneticPolicy])
@pytest.mark.parametrize("per_unit_run", [True, False])
def test_a_champion_of_the_runs_own_format_resumes(cls, per_unit_run):
    path = _champion_file(per_unit_run)
    saved = yaml.safe_load(Path(path).read_text())

    champion = _resume(cls, path, per_unit_run=per_unit_run)._champion

    assert type(champion) is (SC2PerUnitPolicy if per_unit_run else SC2MultiHeadLinearPolicy)
    row = "order_attack_nearest_weights" if per_unit_run else "fn_idx_2_weights"
    assert champion.to_cfg()[row] == pytest.approx(saved[row])


@pytest.mark.parametrize("cls", [SC2CMAESPolicy, SC2GeneticPolicy])
@pytest.mark.parametrize("per_unit_run", [True, False])
def test_a_champion_of_the_other_format_is_refused_by_name(cls, per_unit_run):
    path = _champion_file(not per_unit_run)
    before = Path(path).read_bytes()

    with pytest.raises(ValueError, match="champion.yaml"):
        _resume(cls, path, per_unit_run=per_unit_run)

    assert Path(path).read_bytes() == before


def test_inline_grid_bc_refuses_per_unit_before_anything_is_written():
    training_spec = {"policy_type": "sc2_cmaes", "obs_spec_preset": "per_unit", "map_name": "DefeatRoaches"}
    before = _tree()

    with mock.patch("games.sc2.replay_bc.run") as bc_run, pytest.raises(ValueError, match="per_unit"):
        grid_search._run_inline_bc({"replay_dir": "replays"}, _adapter(), "gs", training_spec, None, "sc2")

    bc_run.assert_not_called()
    assert _tree() == before


@pytest.mark.parametrize(
    ("summary", "stale"),
    [
        ({"game": "sc2", "bc_target": "sc2_genetic", "extras": {}}, True),
        ({"bc_target": "sc2_reinforce"}, True),  # written by replay_bc.run
        ({"game": "sc2", "extras": {"replay_extraction": REPLAY_EXTRACTION_VERSION}}, False),
        ({"bc_target": "sc2_genetic", "replay_extraction": REPLAY_EXTRACTION_VERSION}, False),
        ({"game": "tmnf", "extras": {}}, False),
    ],
)
def test_clones_fitted_on_the_old_extraction_are_recognised(tmp_path, summary, stale):
    (tmp_path / "bc_summary.json").write_text(json.dumps(summary))

    assert (stale_clone_warning(tmp_path) is not None) == stale


def test_a_run_and_a_grid_warm_start_warn_about_an_old_clone(caplog):
    _bc()
    experiment = Path("experiments/sc2/sc2_genetic/MoveToBeacon/run")
    summary = _summary(experiment)
    del summary["extras"]["replay_extraction"]
    (experiment / "bc_summary.json").write_text(json.dumps(summary))
    combos = [{"training_params": {"policy_type": "sc2_genetic"}}]
    caplog.set_level(logging.WARNING)

    _training_policy()
    assert "older version of --bc" in caplog.text

    caplog.clear()
    grid_search._validate_bc_warmstart_combos(str(experiment), combos, ["a"])
    assert "older version of --bc" in caplog.text


@pytest.mark.parametrize("policy_type", ["sc2_genetic", "sc2_reinforce"])
def test_inline_grid_bc_follows_the_policy_type_when_no_target_is_set(policy_type):
    training_spec = {"policy_type": policy_type, "bc_target": None, "map_name": "MoveToBeacon"}

    with mock.patch("games.sc2.replay_bc.run") as bc_run:
        grid_search._run_inline_bc({"replay_dir": "replays"}, _adapter(), "gs", training_spec, None, "sc2")

    assert bc_run.call_args.kwargs["target"] == policy_type
