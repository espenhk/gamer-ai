"""``long_run.py`` measures a chunk from where the trainer really starts (issue #748)."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml

import main
from framework.sb3_policies import resume_model_path, saved_timesteps

_REPO = Path(__file__).resolve().parent.parent
_SPEC = importlib.util.spec_from_file_location("long_run_restart", _REPO / "scripts" / "long_run.py")
lr = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(lr)

# Stands in for main.py: counts from the saved model (SB3) or the record, up to the stop step.
_FAKE_MAIN = """
import json, os, sys, time, zipfile
from pathlib import Path
from framework.discard import orphaned_progress  # the rule train_rl applies
path = Path(os.environ["GAMER_AI_PROGRESS_FILE"])
exp = path.parent
behaviour = os.environ.get("FAKE_BEHAVIOUR", "")
if behaviour.startswith("hang"):  # stuck before the leftover record is moved
    time.sleep(1.5)
    sys.exit(int(behaviour == "hang-then-fail"))
model = exp / "policy_weights_sb3_checkpoint.zip"
record = json.loads(path.read_text()) if path.exists() else {}
if "policy_type: ppo" in (exp / "training_params.yaml").read_text():
    start = json.loads(zipfile.ZipFile(model).read("data"))["num_timesteps"] if model.exists() else 0
else:
    start = 0 if orphaned_progress(str(exp / "policy_weights.yaml")) else record.get("iterations_done", 0)
done = int(os.environ["GAMER_AI_STOP_AT"])
if behaviour.endswith("-late"):
    done = start + 100  # the deadline stopped it short of the stop step
(exp / "trained").write_text(str(done - start))
path.write_text(json.dumps({"iterations_done": done, "target": 100000}))
if behaviour.endswith("-late"):
    time.sleep(1.5)
    sys.exit(int(behaviour == "fail-late"))
"""


def _model(path: Path, steps: int) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("data", json.dumps({"num_timesteps": steps}))


@pytest.fixture
def harness(tmp_path, monkeypatch):
    remote, repo = tmp_path / "remote.git", tmp_path / "repo"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "main.py").write_text(_FAKE_MAIN)
    monkeypatch.setenv("PYTHONPATH", str(_REPO))
    exp = repo / "experiments" / "e"
    exp.mkdir(parents=True)
    monkeypatch.setattr(lr, "REPO_ROOT", repo)
    monkeypatch.setattr(lr.rs, "REPO_ROOT", repo)
    monkeypatch.setattr(lr.rs, "resolve_experiment_dir", lambda **kw: exp)

    def setup(policy_type, **record):
        (exp / "training_params.yaml").write_text(f"policy_type: {policy_type}\n")
        (exp / "run_progress.json").write_text(json.dumps({"target": 100000, **record}))

    def run(*extra):
        code = lr.main(["e", "--game", "gym_classic", "--remote", str(remote), "--max-iterations", "500", *extra])
        show = ["git", "-C", str(remote), "show", "runs/gym_classic-e:status.json"]
        status = json.loads(subprocess.run(show, check=True, capture_output=True).stdout)
        return code, status["state"]

    return setup, run, exp


def _trained(exp: Path) -> int:
    return int((exp / "trained").read_text())


def test_resume_model_is_the_checkpoint_else_the_best_model(tmp_path):
    weights = str(tmp_path / "policy_weights.yaml")
    assert resume_model_path(weights) is None
    _model(tmp_path / "policy_weights_sb3_model.zip", 100)
    assert saved_timesteps(resume_model_path(weights)) == 100
    _model(tmp_path / "policy_weights_sb3_checkpoint.zip", 300)
    assert saved_timesteps(resume_model_path(weights)) == 300
    (tmp_path / "policy_weights_sb3_checkpoint.zip").write_bytes(b"torn")
    assert saved_timesteps(resume_model_path(weights)) is None


@pytest.mark.parametrize(
    ("policy_type", "model_steps", "done_after"),
    [
        ("ppo", None, 500),  # a leftover record and no model: a fresh run
        ("ppo", 2000, 2500),  # the model the record describes
        ("ppo", 1500, 2000),  # the record is ahead of the model
        ("cmaes", None, 500),  # a leftover record and no learner state: a fresh run
        ("genetic", None, 500),
        ("hill_climbing", None, 500),
    ],
)
def test_a_chunk_trains_the_asked_number_of_iterations(harness, policy_type, model_steps, done_after):
    setup, run, exp = harness
    setup(policy_type, iterations_done=2000)
    if model_steps is not None:
        _model(exp / "policy_weights_sb3_checkpoint.zip", model_steps)
    assert run() == (0, "paused")
    assert _trained(exp) == 500
    assert json.loads((exp / "run_progress.json").read_text())["iterations_done"] == done_after


@pytest.mark.parametrize(
    "state",
    [
        "policy_weights.yaml",
        "policy_weights_mean.yaml",
        "trainer_state.npz",
        "es_theta.npy",
        "resume/policy_weights.yaml",
    ],
)
def test_a_framework_run_with_any_learner_state_counts_on(harness, state):
    setup, run, exp = harness
    setup("cmaes", iterations_done=2000)
    (exp / state).parent.mkdir(exist_ok=True)
    with open(exp / state, "wb") as fh:  # must read back, or the harness refuses the folder
        if state.endswith(".npz"):
            np.savez(fh, a=np.zeros(1))
        elif state.endswith(".npy"):
            np.save(fh, np.zeros(1))
        else:
            fh.write(b"a: 1")
    assert run() == (0, "paused")
    assert json.loads((exp / "run_progress.json").read_text())["iterations_done"] == 2500


@pytest.mark.parametrize("policy_type", ["genetic", "neural_net", "cmaes", "epsilon_greedy", "hill_climbing"])
def test_a_framework_run_does_not_inherit_a_leftover_score(tmp_path, monkeypatch, policy_type):
    """The real train_rl on CartPole: a leftover best of 900 no episode can beat, nothing saved."""
    exp = tmp_path / "e"
    exp.mkdir()
    config = _REPO / "games" / "gym_classic" / "config"
    params = yaml.safe_load((config / "training_params.yaml").read_text())
    params.update(map_name="CartPole-v1", policy_type=policy_type, n_sims=100_000, policy_params={})
    if policy_type in ("genetic", "cmaes"):
        params["policy_params"] = {"population_size": 4}
    (exp / "training_params.yaml").write_text(yaml.safe_dump(params))
    shutil.copy(config / "reward_config.yaml", exp)
    record = exp / "run_progress.json"
    record.write_text(json.dumps({"iterations_done": 10, "episodes": 10, "best_reward": 900.0}))
    monkeypatch.chdir(_REPO)
    monkeypatch.setenv("GAMER_AI_PROGRESS_FILE", str(record))
    for stop_at in (3, 5):  # the second chunk counts on from the first
        monkeypatch.setenv("GAMER_AI_STOP_AT", str(stop_at))
        monkeypatch.setattr(sys, "argv", ["main.py", str(exp), "--game", "gym_classic", "--no-interrupt"])
        main.main()
        progress = json.loads(record.read_text())
        assert progress["iterations_done"] == stop_at
        assert progress["best_reward"] < 900
        assert (exp / "policy_weights.yaml").exists() or (exp / "resume" / "policy_weights.yaml").exists()
    assert (exp / "policy_weights.yaml").exists()
    assert len(list((exp / "discarded").glob("*-leftovers"))) == 1


@pytest.mark.parametrize(("behaviour", "grace"), [("fail-late", "1"), ("overrun-late", "0")])
def test_a_fresh_chunk_that_ends_late_after_progress_is_not_failed(harness, monkeypatch, behaviour, grace):
    setup, run, exp = harness
    setup("ppo", iterations_done=2000)
    monkeypatch.setenv("FAKE_BEHAVIOUR", behaviour)
    assert run("--max-minutes", "0.01", "--grace-minutes", grace) == (0, "paused")
    assert _trained(exp) == 100


@pytest.mark.parametrize("behaviour", ["hang", "hang-then-fail"])
@pytest.mark.parametrize("record", [{"iterations_done": 2000}, {"iterations_done": 2000, "complete": True}])
def test_a_stuck_fresh_chunk_is_not_taken_for_the_earlier_run(harness, monkeypatch, behaviour, record):
    setup, run, exp = harness
    setup("ppo", **record)
    monkeypatch.setenv("FAKE_BEHAVIOUR", behaviour)
    # "hang" exits 0 after the grace period ended; "hang-then-fail" exits 1 after the budget.
    grace = "0" if behaviour == "hang" else "1"
    assert run("--max-minutes", "0.01", "--grace-minutes", grace) == (1, "failed")
    assert not (exp / lr.rs.MARKER_NAME).exists()


def test_the_real_trainer_agrees_with_the_harness(tmp_path):
    """SB3 on CartPole: a leftover record at step 2,000, no model, 500 asked for."""
    pytest.importorskip("stable_baselines3")
    repo, remote = tmp_path / "repo", tmp_path / "remote.git"
    for name in ("distributed", "framework", "games", "scripts"):
        shutil.copytree(_REPO / name, repo / name, ignore=shutil.ignore_patterns("__pycache__", "tracks", "replays"))
    for name in ("main.py", "grid_search.py"):
        shutil.copy(_REPO / name, repo / name)
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    exp = repo / "experiments" / "gym_classic" / "ppo" / "CartPole-v1" / "e"
    exp.mkdir(parents=True)
    config = repo / "games" / "gym_classic" / "config"
    params = yaml.safe_load((config / "training_params.yaml").read_text())
    params.update(map_name="CartPole-v1", policy_type="ppo", n_sims=1)
    params["policy_params"] = {"n_steps": 128, "batch_size": 64, "total_timesteps": 100_000}
    (exp / "training_params.yaml").write_text(yaml.safe_dump(params))
    shutil.copy(config / "reward_config.yaml", exp)
    (exp / "run_progress.json").write_text(json.dumps({"iterations_done": 2000, "episodes": 60}))

    command = [sys.executable, "scripts/long_run.py", "e", "--game", "gym_classic", "--track", "CartPole-v1"]
    command += ["--remote", str(remote), "--max-iterations", "500", "--max-restarts", "0"]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONPATH": str(repo)}
    subprocess.run(command, cwd=repo, env=env, check=True, timeout=300)
    assert json.loads((exp / "run_progress.json").read_text())["iterations_done"] == 500
    assert saved_timesteps(resume_model_path(str(exp / "policy_weights.yaml"))) == 500
