"""Every registered policy the CarRacing README lists trains on the real env (issue #661).

Needs Box2D (skipped without it); the ``ppo`` / ``sac`` cases also need SB3.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("Box2D", reason="CarRacing needs gymnasium[box2d]")

import grid_search
from framework.evaluate import (
    HELD_OUT_SEED_BASE,
    HELD_OUT_SEED_COUNT,
    evaluate_policy,
    held_out_seeds,
    load_saved_policy,
)
from framework.game_adapter import GAME_ADAPTERS
from framework.obs_fingerprint import fingerprint_path, obs_spec_as_trained
from framework.obs_spec import ObsSpec
from framework.run_config import RunConfig
from framework.training import train_rl

_CONFIG = Path(__file__).resolve().parents[1] / "games" / "car_racing" / "config"
_LINEAR = {"bias_term": True, "proportional_pedals": True}


def _spec(tmp_path: Path, **training_params):
    shutil.copy(_CONFIG / "reward_config.yaml", tmp_path / "reward_config.yaml")
    params = {"in_game_episode_s": 1.0, **training_params}
    return GAME_ADAPTERS["car_racing"]().build_game_spec(
        "t",
        str(tmp_path),
        str(tmp_path / "policy_weights.yaml"),
        str(tmp_path / "reward_config.yaml"),
        params,
        None,
    )


def _train(tmp_path: Path, policy_type: str, policy_params: dict, n_sims: int = 2, **training_params):
    np.random.seed(0)
    spec = _spec(tmp_path, **training_params)
    config = RunConfig(
        n_sims=n_sims,
        in_game_episode_s=1.0,
        policy_type=policy_type,
        policy_params=policy_params,
        training_params=training_params,
    )
    return spec, train_rl(spec, config, no_interrupt=True)


@pytest.fixture(autouse=True)
def _no_sleep_no_plots(monkeypatch):
    monkeypatch.setattr("framework.training.time.sleep", lambda _s: None)


@pytest.mark.parametrize(
    ("policy_type", "policy_params"),
    [
        ("hill_climbing", _LINEAR),
        ("neural_net", {"hidden_sizes": [4]}),
        ("epsilon_greedy", {}),
        ("ucb_q", {}),
        ("genetic", {"population_size": 4, "elite_k": 2, **_LINEAR}),
        ("cmaes", {"population_size": 4, "eval_episodes": 2, **_LINEAR}),
        ("neural_dqn", {"hidden_sizes": [8], "min_replay_size": 8, "batch_size": 4}),
        ("reinforce", {"hidden_sizes": [8]}),
        ("lstm", {"hidden_size": 4, "population_size": 4}),
    ],
)
def test_policy_trains(policy_type, policy_params, tmp_path):
    spec, data = _train(tmp_path, policy_type, policy_params)
    assert len(data.greedy_sims) == 2
    assert all(math.isfinite(sim.reward) for sim in data.greedy_sims)
    assert Path(spec.weights_file).exists()


@pytest.mark.parametrize("policy_type", ["ppo", "sac"])
def test_sb3_policy_trains(policy_type, tmp_path):
    pytest.importorskip("stable_baselines3")
    params = {"total_timesteps": 64, "seed": 0}
    params.update({"n_steps": 32, "batch_size": 16} if policy_type == "ppo" else {"learning_starts": 16})
    _, data = _train(tmp_path, policy_type, params, n_sims=1)
    assert data.greedy_sims


def test_cmaes_trains_on_two_workers_with_shared_seeds_and_evaluates(tmp_path):
    policy_params = {
        "population_size": 4,
        "eval_episodes": 2,
        "initial_sigma": 0.1,
        "initial_accel_bias": 0.5,
        "initial_brake_bias": -0.5,
        **_LINEAR,
    }
    spec, data = _train(
        tmp_path,
        "cmaes",
        policy_params,
        n_workers=2,
        worker_start_stagger_s=0,
        common_episode_seeds=True,
        champion_confirm_episodes=2,
    )
    assert len(data.greedy_sims) == 2
    assert all(math.isfinite(sim.reward) for sim in data.greedy_sims)
    saved = yaml.safe_load(Path(spec.weights_file).read_text())
    assert saved["proportional_pedals"] is True

    policy, info = load_saved_policy(spec, "cmaes", policy_params, None)
    assert info["model"] == "champion"
    rows = evaluate_policy(spec, policy, held_out_seeds(1))
    assert rows[0]["steps"] == 50


def test_episode_seed_fixes_the_track_and_is_used_once(tmp_path):
    env = _spec(tmp_path).make_env_fn()
    try:

        def track(**seed_args):
            if seed_args:
                env.set_episode_seed(**seed_args)
            env.reset()
            return np.array(env._env.unwrapped.track)

        first = track(seed=5, episode=0)
        np.testing.assert_array_equal(track(seed=5, episode=0), first)
        second = track(seed=5, episode=1)
        assert not np.array_equal(second, first)
        # Unseeded again: the seed of the reset before is not reused.
        assert not np.array_equal(track(), second)
    finally:
        env.close()


def test_episode_seed_in_the_held_out_range_is_moved_out(tmp_path, monkeypatch):
    env = _spec(tmp_path).make_env_fn()

    class _HeldOut:
        def __init__(self, *_):
            pass

        def generate_state(self, _n):
            return np.array([HELD_OUT_SEED_BASE + 5])

    try:
        # Only around the call: gymnasium seeds its own generators with SeedSequence.
        with monkeypatch.context() as patch:
            patch.setattr(np.random, "SeedSequence", _HeldOut)
            env.set_episode_seed(1, 0)
        assert env._episode_seed == HELD_OUT_SEED_BASE + HELD_OUT_SEED_COUNT + 5
    finally:
        env.close()


class _RecordingFactory:
    """Picklable env factory that logs the track of every reset, one file per process."""

    def __init__(self, factory, log_dir: str):
        self.factory, self.log_dir = factory, log_dir

    def __call__(self):
        env = self.factory()
        reset = env.reset

        def recording_reset(**kwargs):
            out = reset(**kwargs)
            track = hashlib.sha1(np.array(env._env.unwrapped.track).tobytes()).hexdigest()
            with open(os.path.join(self.log_dir, f"{os.getpid()}.txt"), "a") as f:
                f.write(track + "\n")
            return out

        env.reset = recording_reset
        return env


def test_parallel_workers_drive_the_shared_tracks(tmp_path):
    log_dir = tmp_path / "tracks"
    log_dir.mkdir()
    training = {"n_workers": 2, "worker_start_stagger_s": 0, "common_episode_seeds": True}
    spec = _spec(tmp_path, **training)
    spec = dataclasses.replace(spec, make_env_fn=_RecordingFactory(spec.make_env_fn, str(log_dir)))
    config = RunConfig(
        n_sims=1,
        in_game_episode_s=1.0,
        policy_type="cmaes",
        policy_params={"population_size": 4, "eval_episodes": 2},
        training_params=training,
    )
    train_rl(spec, config, no_interrupt=True)

    tracks = [line for path in log_dir.iterdir() for line in path.read_text().split()]
    # One generation, 4 candidates x 2 episodes: two tracks, each driven by every candidate.
    assert sorted(Counter(tracks).values()) == [4, 4]


def test_incompatible_grid_rerun_leaves_the_old_folder_alone(tmp_path, monkeypatch):
    adapter = GAME_ADAPTERS["car_racing"]()
    folder = tmp_path / "old"
    monkeypatch.setattr(adapter, "experiment_dir", lambda *_: str(folder))
    monkeypatch.setattr(grid_search, "sleep", lambda _s: None)
    old = {
        "n_sims": 1,
        "in_game_episode_s": 1.0,
        "policy_type": "genetic",
        "policy_params": {"population_size": 4, "elite_k": 2},
    }
    combo = {"training_params": old, "reward_params": {}}
    grid_search._run_local(adapter, [combo], ["run"], None, True, False)

    def snapshot():
        return {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()}

    before = snapshot()
    new = {**old, "policy_params": {**old["policy_params"], **_LINEAR}}
    combo = {"training_params": new, "reward_params": {"step_penalty": -0.5}}
    with pytest.raises(ValueError, match="weights were saved with"):
        grid_search._run_local(adapter, [combo], ["run"], None, True, False)
    assert snapshot() == before

    spec = adapter.build_game_spec(
        "run",
        str(folder),
        str(folder / "policy_weights.yaml"),
        str(folder / "reward_config.yaml"),
        yaml.safe_load((folder / "training_params.yaml").read_text()),
        None,
    )
    policy, _ = load_saved_policy(spec, "genetic", old["policy_params"], None)
    assert evaluate_policy(spec, policy, held_out_seeds(1))[0]["steps"] == 50


def test_cmaes_search_mean_can_be_evaluated(tmp_path):
    policy_params = {"population_size": 4, "initial_sigma": 0.1, **_LINEAR}
    spec, _ = _train(tmp_path, "cmaes", policy_params, n_sims=1)
    policy, info = load_saved_policy(spec, "cmaes", policy_params, "mean")
    assert info == {"model": "mean", "model_file": str(tmp_path / "policy_weights_mean.yaml")}
    mean = yaml.safe_load((tmp_path / "policy_weights_mean.yaml").read_text())
    champion = yaml.safe_load(Path(spec.weights_file).read_text())
    assert policy._champion.to_cfg() == mean != champion
    assert evaluate_policy(spec, policy, held_out_seeds(1))[0]["steps"] == 50
    with pytest.raises(ValueError, match="does not apply"):
        load_saved_policy(spec, "cmaes", policy_params, "best")


# --- policies saved before the lookahead scales changed (issue #716) ---------

_LATS = [f"lookahead_{s}_lat" for s in (5, 15, 30)]
_RESUMED = {
    "genetic": {"population_size": 4, "elite_k": 2, **_LINEAR},
    "epsilon_greedy": {},
    "sac": {"total_timesteps": 64, "seed": 0, "learning_starts": 16, "buffer_size": 1000},
}


def _as_before(spec):
    """*spec* as the code before issue #716 built it: every lookahead lat scaled by 5."""
    dims = [dataclasses.replace(d, scale=5.0) if d.name in _LATS else d for d in spec.obs_spec.dims]
    return dataclasses.replace(spec, obs_spec=ObsSpec(dims), former_obs_scales=None)


def _run(spec, policy_type: str, policy_params: dict, **kwargs):
    np.random.seed(0)
    config = RunConfig(
        n_sims=2, in_game_episode_s=4.0, policy_type=policy_type, policy_params=policy_params, training_params={}
    )
    return train_rl(spec, config, no_interrupt=True, **kwargs)


def _recorded_scales(folder: Path) -> list[float] | None:
    record = Path(fingerprint_path(str(folder / "policy_weights.yaml")))
    if not record.exists():
        return None
    data = yaml.safe_load(record.read_text())
    return [data["scales"][data["names"].index(name)] for name in _LATS]


def _old_folder(folder: Path, policy_type: str, *, recorded: bool) -> None:
    """A folder as a run of the code before issue #716 left it."""
    folder.mkdir()
    spec = _as_before(_spec(folder, in_game_episode_s=4.0))
    _run(spec, policy_type, _RESUMED[policy_type])
    assert _recorded_scales(folder) == [5.0, 5.0, 5.0]
    if not recorded:
        Path(fingerprint_path(spec.weights_file)).unlink()


@pytest.fixture
def actions(monkeypatch):
    """Every action sent to a CarRacing env; all episodes drive one track."""
    from games.car_racing.env import CarRacingEnv

    sent: list[list[float]] = []
    reset, step = CarRacingEnv.reset, CarRacingEnv.step

    def recording_step(env, action):
        sent.append(np.asarray(action, dtype=float).tolist())
        return step(env, action)

    monkeypatch.setattr(CarRacingEnv, "reset", lambda env, *, seed=None, options=None: reset(env, seed=seed or 3))
    monkeypatch.setattr(CarRacingEnv, "step", recording_step)
    # The evolutionary policies draw from unseeded generators: seed them from np.random (see _run).
    rng = np.random.default_rng
    monkeypatch.setattr(
        np.random, "default_rng", lambda seed=None: rng(np.random.randint(2**31) if seed is None else seed)
    )
    return sent


def _taken(actions: list) -> list:
    out = list(actions)
    actions.clear()
    return out


def _need(policy_type: str) -> None:
    if policy_type == "sac":
        pytest.importorskip("stable_baselines3")


@pytest.mark.parametrize("recorded", [True, False], ids=["recorded", "unrecorded"])
@pytest.mark.parametrize("policy_type", sorted(_RESUMED))
def test_old_policy_resumes_with_its_own_scales(policy_type, recorded, tmp_path, actions):
    _need(policy_type)
    _old_folder(tmp_path / "old", policy_type, recorded=recorded)
    shutil.copytree(tmp_path / "old", tmp_path / "before")
    shutil.copytree(tmp_path / "old", tmp_path / "after")
    params = _RESUMED[policy_type]

    actions.clear()
    before = _run(_as_before(_spec(tmp_path / "before", in_game_episode_s=4.0)), policy_type, params)
    before_actions = _taken(actions)
    after = _run(_spec(tmp_path / "after", in_game_episode_s=4.0), policy_type, params)

    assert _taken(actions) == before_actions
    assert [sim.reward for sim in after.greedy_sims] == [sim.reward for sim in before.greedy_sims]
    name = "policy_weights.yaml" if policy_type == "genetic" else "policy_weights_qtable.npz"
    saved = [tmp_path / folder / name for folder in ("before", "after")]
    if policy_type == "genetic":
        assert saved[1].read_bytes() == saved[0].read_bytes()
    elif policy_type == "epsilon_greedy":
        with np.load(saved[0]) as a, np.load(saved[1]) as b:
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key])
    # Resuming does not stamp the folder with scales it was not trained with.
    assert _recorded_scales(tmp_path / "after") == ([5.0] * 3 if recorded else None)


@pytest.mark.parametrize("recorded", [True, False], ids=["recorded", "unrecorded"])
@pytest.mark.parametrize("policy_type", ["genetic", "sac"])
def test_old_policy_evaluates_as_before(policy_type, recorded, tmp_path, actions):
    from framework.evaluate import eval_saved_policy
    from main import _build_arg_parser

    _need(policy_type)
    folder = tmp_path / "old"
    _old_folder(folder, policy_type, recorded=recorded)
    params = _RESUMED[policy_type]
    (folder / "training_params.yaml").write_text(
        yaml.safe_dump({"in_game_episode_s": 4.0, "policy_type": policy_type, "policy_params": params})
    )

    def rows(spec):
        actions.clear()
        policy, _ = load_saved_policy(spec, policy_type, params, None)
        return evaluate_policy(spec, policy, held_out_seeds(2)), _taken(actions)

    spec = _spec(folder, in_game_episode_s=4.0)
    before, before_actions = rows(_as_before(spec))
    assert rows(spec)[1] != before_actions  # the current scales would drive this policy differently

    args = _build_arg_parser().parse_args(
        [str(folder), "--game", "car_racing", "--eval", "--num-episodes", "2", "--eval-output", str(folder / "e.json")]
    )
    actions.clear()
    eval_saved_policy(GAME_ADAPTERS["car_racing"](), args)
    assert _taken(actions) == before_actions
    assert yaml.safe_load((folder / "e.json").read_text())["episodes"] == before


def test_new_and_restarted_runs_use_the_current_scales(tmp_path):
    current = [17.5, 52.5, 105.0]
    new = tmp_path / "new"
    new.mkdir()
    _run(_spec(new), "genetic", _RESUMED["genetic"])
    assert _recorded_scales(new) == current

    _old_folder(tmp_path / "old", "genetic", recorded=True)
    _run(_spec(tmp_path / "old"), "genetic", _RESUMED["genetic"], re_initialize=True)
    assert _recorded_scales(tmp_path / "old") == current


def test_scales_are_taken_from_the_record_only_when_a_policy_is_saved(tmp_path):
    spec = _spec(tmp_path)

    def scales():
        resolved = obs_spec_as_trained(spec.weights_file, spec.obs_spec, spec.former_obs_scales)
        return [resolved.scales[resolved.names.index(name)] for name in _LATS]

    assert scales() == [17.5, 52.5, 105.0]  # nothing saved
    Path(spec.weights_file).write_text("x: 1\n")
    assert scales() == [5.0, 5.0, 5.0]  # saved without a record
    # Features the former scales do not name keep the current ones.
    assert obs_spec_as_trained(spec.weights_file, spec.obs_spec, spec.former_obs_scales).scales[0] == 100.0


def _snapshot(folder: Path) -> dict:
    return {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_unreadable_record_is_refused_before_any_write(tmp_path):
    folder = tmp_path / "old"
    _old_folder(folder, "genetic", recorded=True)
    Path(fingerprint_path(str(folder / "policy_weights.yaml"))).write_text("{")
    spec = _spec(folder)
    before = _snapshot(folder)
    with pytest.raises(ValueError, match="Cannot tell which observation scales"):
        _run(spec, "genetic", _RESUMED["genetic"])
    assert _snapshot(folder) == before
    # --re-initialize discards the policy, so its scales do not matter.
    _run(spec, "genetic", _RESUMED["genetic"], re_initialize=True)
    assert _recorded_scales(folder) == [17.5, 52.5, 105.0]


@pytest.mark.parametrize("distribute", [False, True], ids=["local", "distributed"])
def test_grid_rerun_over_an_unreadable_record_writes_nothing(distribute, tmp_path, monkeypatch):
    (tmp_path / "games").symlink_to(_CONFIG.parents[1])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(grid_search, "sleep", lambda _s: None)
    training = {"n_sims": 1, "in_game_episode_s": 1.0, "policy_type": "genetic", **_RESUMED["genetic"]}
    grid = tmp_path / "grid.yaml"
    argv = ["grid_search.py", str(grid), "--no-interrupt"]
    grid.write_text(yaml.safe_dump({"base_name": "g", "game": "car_racing", "training_params": training}))
    monkeypatch.setattr(sys, "argv", argv)
    grid_search.main()
    root = tmp_path / "experiments"
    [weights] = root.rglob("policy_weights.yaml")
    Path(fingerprint_path(str(weights))).write_text("{")

    training["n_sims"] = 3
    grid.write_text(yaml.safe_dump({"base_name": "g", "game": "car_racing", "training_params": training}))
    before = _snapshot(root)
    monkeypatch.setattr(sys, "argv", [*argv, *(["--distribute"] if distribute else [])])
    with pytest.raises(ValueError, match="Cannot tell which observation scales"):
        grid_search.main()
    assert _snapshot(root) == before
    # A distributed worker checks its own machine's folder the same way.
    with pytest.raises(ValueError, match="Cannot tell which observation scales"):
        grid_search._setup_experiment_dir(GAME_ADAPTERS["car_racing"](), "g", training, {}, None)
    assert _snapshot(root) == before


@pytest.mark.parametrize("recorded", [True, False], ids=["recorded", "unrecorded"])
def test_warm_start_from_an_old_source_is_refused(recorded, tmp_path):
    pytest.importorskip("stable_baselines3")
    params = {"total_timesteps": 32, "seed": 0, "n_steps": 32, "batch_size": 16}
    source, new = tmp_path / "source", tmp_path / "new"
    source.mkdir()
    new.mkdir()
    spec = _as_before(_spec(source))
    _run(spec, "ppo", params)
    if not recorded:
        Path(fingerprint_path(spec.weights_file)).unlink()
    with pytest.raises(ValueError, match="different observations .*lookahead_5_lat"):
        _run(_spec(new), "ppo", {**params, "warm_start_from": str(source)})


def test_grid_rerun_continues_an_old_q_table(tmp_path, monkeypatch):
    _old_folder(tmp_path / "old", "epsilon_greedy", recorded=True)
    adapter = GAME_ADAPTERS["car_racing"]()
    monkeypatch.setattr(adapter, "experiment_dir", lambda *_: str(tmp_path / "old"))
    monkeypatch.setattr(grid_search, "sleep", lambda _s: None)
    training = {"n_sims": 1, "in_game_episode_s": 4.0, "policy_type": "epsilon_greedy"}
    combo = {"training_params": training, "reward_params": {}}
    grid_search._check_combo_qtable(adapter, "run", training, None)  # the check before any write
    [(_, data)] = grid_search._run_local(adapter, [combo], ["run"], None, True, False)
    assert len(data.greedy_sims) == 1
    assert _recorded_scales(tmp_path / "old") == [5.0] * 3
