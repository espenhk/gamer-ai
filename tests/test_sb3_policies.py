"""Tests for the Stable-Baselines3-backed gradient deep-RL policies.

Skipped unless ``stable-baselines3`` / ``sb3-contrib`` are installed
(``poetry install --with deep_rl``).  The end-to-end tests run a handful of
SB3 timesteps on a tiny dummy environment — no game binary required.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import pathlib
import shutil
import signal
import zipfile

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")
pytest.importorskip("sb3_contrib")

import gymnasium as gym
from stable_baselines3.common.monitor import Monitor

from framework import sb3_support
from framework.base_env import BaseGameEnv
from framework.obs_fingerprint import fingerprint_path
from framework.obs_spec import ObsDim, ObsSpec
from framework.policies import POLICY_REGISTRY
from framework.run_config import GameSpec, RunConfig
from framework.sb3_policies import _best_record_path, _checkpoint_zip_path, _model_zip_path, _replay_buffer_path
from framework.sb3_support import wrap_env_for_sb3
from framework.training import train_rl
from games.tmnf.best_lap import BestLapTracker, LapCapture, read_best_lap

_OBS_DIM = 3
_ACT_DIM = 2
_EP_LEN = 8
# Two-row discrete action table for the QR-DQN wrapper.
_DISCRETE = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)


class _DummyEnv(BaseGameEnv):
    """Tiny continuous-control env: fixed-length episodes, smooth reward."""

    def __init__(self) -> None:
        self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(_OBS_DIM,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(_ACT_DIM,), dtype=np.float32)
        self._step = 0
        self._state = np.zeros(_OBS_DIM, dtype=np.float32)

    def _build_obs(self, step):  # abstract hook; unused directly here
        return self._state.copy()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._step = 0
        self._state = np.zeros(_OBS_DIM, dtype=np.float32)
        return self._state.copy(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        self._step += 1
        self._state = np.clip(
            self._state + 0.1 * action[:_OBS_DIM] if _ACT_DIM >= _OBS_DIM else np.pad(action, (0, _OBS_DIM - _ACT_DIM)),
            -1.0,
            1.0,
        ).astype(np.float32)
        reward = float(-np.sum(np.abs(self._state)))
        terminated = False
        truncated = self._step >= _EP_LEN
        return self._state.copy(), reward, terminated, truncated, {}


def _game_spec(tmp_path) -> GameSpec:
    weights = str(tmp_path / "policy_weights.yaml")
    obs_spec = ObsSpec([ObsDim(f"f{i}", 1.0, "dummy") for i in range(_OBS_DIM)])
    return GameSpec(
        experiment_name="sb3_test",
        track="dummy",
        make_env_fn=_DummyEnv,
        obs_spec=obs_spec,
        head_names=["a", "b"],
        discrete_actions=_DISCRETE,
        weights_file=weights,
        reward_config_file=str(tmp_path / "reward_config.yaml"),
        game_name="dummy",
    )


def _run_config(policy_type: str, **params) -> RunConfig:
    return RunConfig(
        n_sims=2,
        in_game_episode_s=10.0,
        policy_type=policy_type,
        policy_params={"total_timesteps": 64, **params},
    )


# --------------------------------------------------------------------------- #
# Registry / metadata                                                          #
# --------------------------------------------------------------------------- #

_SB3_TYPES = ["ppo", "a2c", "sac", "td3", "qr_dqn", "recurrent_ppo"]


def test_all_sb3_policies_registered():
    for t in _SB3_TYPES:
        assert t in POLICY_REGISTRY, f"{t} not registered"
        assert POLICY_REGISTRY[t].LOOP_TYPE == "sb3"


def test_sb3_policies_incompatible_with_sc2():
    for t in _SB3_TYPES:
        ok, hint = POLICY_REGISTRY[t].compatible_with("sc2")
        assert ok is False
        assert hint and "sc2" in hint.lower()


def test_sb3_policies_compatible_with_racing_games():
    for t in _SB3_TYPES:
        ok, _ = POLICY_REGISTRY[t].compatible_with("tmnf")
        assert ok is True


def test_unknown_policy_param_rejected():
    with pytest.raises(ValueError, match="no effect"):
        POLICY_REGISTRY["ppo"]._validate_params({"not_a_real_knob": 1})


def test_total_timesteps_resolution(tmp_path):
    spec = _game_spec(tmp_path)
    p = POLICY_REGISTRY["ppo"].make(
        obs_spec=spec.obs_spec,
        head_names=spec.head_names,
        discrete_actions=spec.discrete_actions,
        weights_file=spec.weights_file,
        policy_params={"steps_per_sim": 100},
        re_initialize=True,
    )
    assert p.total_timesteps(5) == 500  # n_sims * steps_per_sim
    p2 = POLICY_REGISTRY["ppo"].make(
        obs_spec=spec.obs_spec,
        head_names=spec.head_names,
        discrete_actions=spec.discrete_actions,
        weights_file=spec.weights_file,
        policy_params={"total_timesteps": 321},
        re_initialize=True,
    )
    assert p2.total_timesteps(5) == 321  # explicit overrides


# --------------------------------------------------------------------------- #
# Observation normalisation                                                    #
# --------------------------------------------------------------------------- #


def test_normalize_obs_wrapper_divides_by_scales():
    """NormalizeObsWrapper must divide raw observations by ObsSpec.scales,
    matching the convention numpy-native policies apply internally
    (framework/policies.py: ``norm_obs = obs / self._obs_spec.scales``).
    Regression guard for the SB3 loop training on raw, unnormalised
    observations spanning wildly different magnitudes."""
    from framework.sb3_support import NormalizeObsWrapper

    scales = np.array([1.0, 10.0, 100.0], dtype=np.float32)
    # Separate env instances (both deterministic: _DummyEnv.reset() always
    # zeros the state) so raw_obs and norm_obs correspond to the same
    # transition, rather than advancing one shared env twice.
    raw_env = _DummyEnv()
    wrapped = NormalizeObsWrapper(_DummyEnv(), scales)

    raw_obs, _ = raw_env.reset()
    norm_obs, _ = wrapped.reset()
    np.testing.assert_array_equal(norm_obs, raw_obs / scales)

    action = np.array([0.5, -0.5], dtype=np.float32)
    raw_obs, *_ = raw_env.step(action)
    norm_obs, *_ = wrapped.step(action)
    np.testing.assert_allclose(norm_obs, raw_obs / scales, atol=1e-6)


def test_run_sb3_loop_applies_obs_spec_scale(tmp_path, monkeypatch):
    """End-to-end: passing a non-unit-scale obs_spec through train_rl() must
    actually reach the SB3 model as normalised, not raw, observations."""
    import framework.sb3_support as sb3_support
    from framework.obs_spec import ObsDim, ObsSpec

    scale = 10.0
    seen: list[tuple[np.ndarray, np.ndarray]] = []
    _RealNormalizeObsWrapper = sb3_support.NormalizeObsWrapper

    class _SpyNormalizeObsWrapper(_RealNormalizeObsWrapper):
        def observation(self, observation):
            raw = np.asarray(observation, dtype=np.float32).copy()
            norm = super().observation(observation)
            seen.append((raw, np.asarray(norm, dtype=np.float32).copy()))
            return norm

    # run_sb3_loop references NormalizeObsWrapper as a module-level name
    # inside framework.sb3_support, so patching the module attribute is
    # enough to intercept every observation it wraps.
    monkeypatch.setattr(sb3_support, "NormalizeObsWrapper", _SpyNormalizeObsWrapper)

    spec = _game_spec(tmp_path)
    spec = GameSpec(
        experiment_name=spec.experiment_name,
        track=spec.track,
        make_env_fn=spec.make_env_fn,
        obs_spec=ObsSpec([ObsDim(f"f{i}", scale, "dummy") for i in range(_OBS_DIM)]),
        head_names=spec.head_names,
        discrete_actions=spec.discrete_actions,
        weights_file=spec.weights_file,
        reward_config_file=spec.reward_config_file,
        game_name=spec.game_name,
    )
    cfg = _run_config("ppo", n_steps=8, batch_size=8)
    data = train_rl(spec, cfg, no_interrupt=True, re_initialize=True)
    assert data.greedy_sims, "no episodes recorded"

    assert seen, "NormalizeObsWrapper.observation() was never called during training"
    for raw, norm in seen:
        np.testing.assert_allclose(norm, raw / scale, atol=1e-6)


# --------------------------------------------------------------------------- #
# End-to-end training                                                          #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "policy_type,params",
    [
        ("a2c", {"n_steps": 8}),
        ("ppo", {"n_steps": 32, "batch_size": 16}),
    ],
)
def test_continuous_policy_end_to_end(tmp_path, policy_type, params):
    import os

    spec = _game_spec(tmp_path)
    cfg = _run_config(policy_type, **params)
    data = train_rl(spec, cfg, no_interrupt=True, re_initialize=True)

    assert data.greedy_sims, "no episodes recorded"
    assert os.path.exists(spec.weights_file)
    base = os.path.splitext(spec.weights_file)[0]
    assert os.path.exists(base + "_sb3_model.zip"), "SB3 model zip not saved"

    # Resume from saved model and run inference.
    resumed = POLICY_REGISTRY[policy_type].make(
        obs_spec=spec.obs_spec,
        head_names=spec.head_names,
        discrete_actions=spec.discrete_actions,
        weights_file=spec.weights_file,
        policy_params={},
        re_initialize=False,
    )
    resumed.build_model(_DummyEnv())
    action = resumed(np.zeros(_OBS_DIM, dtype=np.float32))
    assert action.shape == (_ACT_DIM,)


def test_sb3_loop_records_env_termination_reason(tmp_path):
    """``info["termination_reason"]`` from the terminal step reaches ``GreedySimResult`` (None when the env sets none)."""

    class _ClassifyingEnv(_DummyEnv):
        def step(self, action):
            obs, reward, terminated, truncated, info = super().step(action)
            info["termination_reason"] = "timeout" if truncated else None
            return obs, reward, terminated, truncated, info

    spec = _game_spec(tmp_path)
    spec = dataclasses.replace(spec, make_env_fn=_ClassifyingEnv)
    data = train_rl(spec, _run_config("ppo", n_steps=32, batch_size=16), no_interrupt=True, re_initialize=True)
    assert data.greedy_sims
    assert {s.termination_reason for s in data.greedy_sims} == {"timeout"}


def test_sb3_loop_leaves_termination_reason_none_without_env_support(tmp_path):
    spec = _game_spec(tmp_path)
    data = train_rl(spec, _run_config("ppo", n_steps=32, batch_size=16), no_interrupt=True, re_initialize=True)
    assert data.greedy_sims
    assert all(s.termination_reason is None for s in data.greedy_sims)


def test_qr_dqn_discrete_end_to_end(tmp_path):
    import os

    spec = _game_spec(tmp_path)
    cfg = _run_config(
        "qr_dqn",
        learning_starts=8,
        buffer_size=200,
        batch_size=8,
        train_freq=1,
        target_update_interval=8,
    )
    data = train_rl(spec, cfg, no_interrupt=True, re_initialize=True)
    assert data.greedy_sims
    assert os.path.exists(os.path.splitext(spec.weights_file)[0] + "_sb3_model.zip")


# --------------------------------------------------------------------------- #
# Resume / crash-recovery checkpointing (issue #483)                          #
# --------------------------------------------------------------------------- #


def test_checkpoint_and_replay_buffer_saved_for_off_policy(tmp_path):
    """SAC (off-policy) leaves a resume checkpoint + replay buffer on disk."""
    import os

    spec = _game_spec(tmp_path)
    cfg = _run_config(
        "sac",
        learning_starts=8,
        buffer_size=200,
        batch_size=8,
        train_freq=1,
        checkpoint_freq=8,
    )
    train_rl(spec, cfg, no_interrupt=True, re_initialize=True)

    base = os.path.splitext(spec.weights_file)[0]
    assert os.path.exists(base + "_sb3_checkpoint.zip"), "resume checkpoint not saved"
    assert os.path.exists(base + "_sb3_replay_buffer.pkl"), "replay buffer not persisted"


def test_on_policy_checkpoint_has_no_replay_buffer(tmp_path):
    """PPO (on-policy) checkpoints the model for resume but has no replay buffer."""
    import os

    spec = _game_spec(tmp_path)
    cfg = _run_config("ppo", n_steps=32, batch_size=16, checkpoint_freq=16)
    train_rl(spec, cfg, no_interrupt=True, re_initialize=True)

    base = os.path.splitext(spec.weights_file)[0]
    assert os.path.exists(base + "_sb3_checkpoint.zip")
    assert not os.path.exists(base + "_sb3_replay_buffer.pkl")


def test_resume_continues_step_count_instead_of_restarting(tmp_path):
    """Resuming a run must continue the cumulative timestep count, not restart at 0."""
    spec = _game_spec(tmp_path)
    first_target = 64
    cfg = _run_config("sac", learning_starts=8, buffer_size=200, batch_size=8, train_freq=1)
    cfg.policy_params["total_timesteps"] = first_target
    data = train_rl(spec, cfg, no_interrupt=True, re_initialize=True)
    assert data.greedy_sims

    resumed_policy = POLICY_REGISTRY["sac"].make(
        obs_spec=spec.obs_spec,
        head_names=spec.head_names,
        discrete_actions=spec.discrete_actions,
        weights_file=spec.weights_file,
        policy_params={"learning_starts": 8, "buffer_size": 200, "batch_size": 8, "train_freq": 1},
        re_initialize=False,
    )
    assert resumed_policy._resume is True
    model = resumed_policy.build_model(_DummyEnv())
    assert model.num_timesteps >= first_target
    # Replay buffer state carried over rather than starting empty.
    assert model.replay_buffer.size() > 0


def test_re_initialize_is_ignored_when_a_checkpoint_exists(tmp_path):
    """--re-initialize must not silently discard a crash-safe checkpoint.

    A periodic resume checkpoint exists specifically to be resumed after an
    interruption; re-running the same launch command (which may still carry
    --re-initialize from the original fresh launch) must resume from it
    rather than wipe it — the flag would otherwise contradict the
    checkpoint's own purpose. Regression test for exactly this incident.
    """
    spec = _game_spec(tmp_path)
    first_target = 64
    cfg = _run_config("sac", learning_starts=8, buffer_size=200, batch_size=8, train_freq=1)
    cfg.policy_params["total_timesteps"] = first_target
    data = train_rl(spec, cfg, no_interrupt=True, re_initialize=True)
    assert data.greedy_sims

    # Re-running with re_initialize=True again (as if the launch command was
    # copy-pasted verbatim to resume after a crash) must still resume.
    resumed_policy = POLICY_REGISTRY["sac"].make(
        obs_spec=spec.obs_spec,
        head_names=spec.head_names,
        discrete_actions=spec.discrete_actions,
        weights_file=spec.weights_file,
        policy_params={"learning_starts": 8, "buffer_size": 200, "batch_size": 8, "train_freq": 1},
        re_initialize=True,
    )
    assert resumed_policy._resume is True
    model = resumed_policy.build_model(_DummyEnv())
    assert model.num_timesteps >= first_target
    assert model.replay_buffer.size() > 0


def test_resume_skips_training_once_target_reached(tmp_path):
    """Re-running with the same total_timesteps target after completion is a no-op."""
    spec = _game_spec(tmp_path)
    cfg = _run_config("sac", learning_starts=8, buffer_size=200, batch_size=8, train_freq=1)
    cfg.policy_params["total_timesteps"] = 64
    train_rl(spec, cfg, no_interrupt=True, re_initialize=True)

    # Re-invoke with the same config (simulating a re-run after the process
    # already reached the target); the second run should record no new episodes
    # beyond what a fresh `remaining_timesteps == 0` run would produce.
    data2 = train_rl(spec, cfg, no_interrupt=True, re_initialize=False)
    assert data2 is not None


def test_resume_with_no_new_episode_does_not_clobber_best_snapshot(tmp_path):
    """A resume that completes zero new episodes must not overwrite the
    genuine best-reward *_sb3_model.zip with the (possibly worse) checkpoint
    state it resumed from."""
    import os

    spec = _game_spec(tmp_path)
    cfg = _run_config("sac", learning_starts=8, buffer_size=200, batch_size=8, train_freq=1)
    cfg.policy_params["total_timesteps"] = 64
    train_rl(spec, cfg, no_interrupt=True, re_initialize=True)

    best_path = os.path.splitext(spec.weights_file)[0] + "_sb3_model.zip"
    assert os.path.exists(best_path)
    before = open(best_path, "rb").read()

    # Re-run at the same target: remaining_timesteps == 0, so no episode
    # completes and recorder.best_sim stays None this invocation.
    train_rl(spec, cfg, no_interrupt=True, re_initialize=False)

    after = open(best_path, "rb").read()
    assert before == after, "best-reward snapshot was overwritten despite no new episode completing"


def test_checkpoint_save_leaves_no_tmp_file(tmp_path):
    """Atomic checkpoint writes must not leave a `.tmp` sibling behind."""
    import os

    spec = _game_spec(tmp_path)
    cfg = _run_config(
        "sac",
        learning_starts=8,
        buffer_size=200,
        batch_size=8,
        train_freq=1,
        checkpoint_freq=8,
    )
    train_rl(spec, cfg, no_interrupt=True, re_initialize=True)

    base = os.path.splitext(spec.weights_file)[0]
    assert not os.path.exists(base + "_sb3_checkpoint.zip.tmp")
    assert not os.path.exists(base + "_sb3_replay_buffer.pkl.tmp")
    assert not os.path.exists(base + "_sb3_model.zip.tmp")


def test_sb3_loop_records_progress_finish_and_trace(tmp_path):
    """Track telemetry from the terminal info reaches GreedySimResult (issue #560)."""

    class _TrackEnv(_DummyEnv):
        def step(self, action):
            obs, reward, terminated, truncated, _ = super().step(action)
            info = {
                "pos_x": float(self._step),
                "pos_z": 1.0,
                "speed_ms": 3.0,
                "track_progress": 1.0,
                "finished": truncated,
                "elapsed_s": 12.5,
                "finish_time_s": 31.0,
                "laps_completed": 1,
                "mean_abs_lateral_offset": 0.5,
            }
            return obs, reward, terminated, truncated, info

    saved = []
    spec = dataclasses.replace(
        _game_spec(tmp_path), make_env_fn=_TrackEnv, save_results_fn=lambda data, _dir: saved.append(data)
    )
    train_rl(spec, _run_config("ppo", n_steps=32, batch_size=16), no_interrupt=True, re_initialize=True)

    # The full data (train_rl's return value is slimmed and has no traces).
    sim = saved[0].greedy_sims[0]
    assert sim.final_track_progress == 1.0
    # The env's lap time wins over elapsed_s (wall-clock, cumulative over laps).
    assert sim.finish_time_s == 31.0
    assert sim.extra("finish_time_clock") == "race"
    assert sim.canonical_score is not None
    assert sim.trace is not None and sim.trace.speed_trace


# --------------------------------------------------------------------------- #
# Graceful stop (issue #662)                                                   #
# --------------------------------------------------------------------------- #


class _SignalEnv(_DummyEnv):
    """Sends this process *sig* during its *at*-th step (counted across episodes)."""

    def __init__(self, sig: int, at: int) -> None:
        super().__init__()
        self._sig, self._at, self._total = sig, at, 0

    def step(self, action):
        self._total += 1
        if self._total == self._at:
            os.kill(os.getpid(), self._sig)
        return super().step(action)


def _checkpoint_steps(weights_file: str) -> int:
    with zipfile.ZipFile(_checkpoint_zip_path(weights_file)) as zf:
        return json.loads(zf.read("data"))["num_timesteps"]


_SAC = {"total_timesteps": 200, "buffer_size": 500, "learning_starts": 10, "batch_size": 8, "seed": 0}


@pytest.mark.skipif(os.name != "posix", reason="signals")
@pytest.mark.parametrize(("sig", "ignored"), [(signal.SIGTERM, False), (signal.SIGINT, False), (signal.SIGINT, True)])
def test_stopped_run_saves_and_resumes_at_the_same_step(tmp_path, monkeypatch, caplog, sig, ignored):
    """A stop between checkpoints saves everything; SIGINT ignored is how a background job starts."""
    progress = tmp_path / "run_progress.json"
    monkeypatch.setenv("GAMER_AI_PROGRESS_FILE", str(progress))
    spec = _game_spec(tmp_path)
    config = _run_config("sac", **_SAC, checkpoint_freq=1000)  # no periodic checkpoint before the stop
    previous = signal.signal(sig, signal.SIG_IGN) if ignored else signal.getsignal(sig)
    try:
        train_rl(dataclasses.replace(spec, make_env_fn=lambda: _SignalEnv(sig, 37)), config, no_interrupt=True)
        assert signal.getsignal(sig) == (signal.SIG_IGN if ignored else previous)
    finally:
        signal.signal(sig, previous)

    assert _checkpoint_steps(spec.weights_file) == 37
    record = json.loads(progress.read_text())
    assert (record["iterations_done"], record["last_step"], record["complete"]) == (37, 32, False)
    assert os.path.exists(_replay_buffer_path(spec.weights_file))

    monkeypatch.setenv("GAMER_AI_STOP_AT", "50")
    with caplog.at_level(logging.INFO):
        train_rl(spec, config, no_interrupt=True)
    assert "resuming at 37/200 timesteps" in caplog.text
    assert _checkpoint_steps(spec.weights_file) == 50


@pytest.mark.skipif(os.name != "posix", reason="signals")
@pytest.mark.parametrize("budgeted", [True, False])
def test_a_second_signal_during_the_save(tmp_path, monkeypatch, budgeted):
    """A container stop signals harness and trainer alike; the harness then signals the trainer again."""
    progress = tmp_path / "run_progress.json"
    if budgeted:
        monkeypatch.setenv("GAMER_AI_PROGRESS_FILE", str(progress))
    else:
        monkeypatch.delenv("GAMER_AI_PROGRESS_FILE", raising=False)
    real_save, hit = sb3_support._atomic_save, []

    def _save_while_signalled(save_fn, final_path):
        if final_path.endswith(("_sb3_checkpoint.zip", "_sb3_replay_buffer.pkl")):
            hit.append(final_path)
            os.kill(os.getpid(), signal.SIGINT)
            os.kill(os.getpid(), signal.SIGTERM)
        real_save(save_fn, final_path)

    monkeypatch.setattr(sb3_support, "_atomic_save", _save_while_signalled)
    spec = _game_spec(tmp_path)
    stopping = dataclasses.replace(spec, make_env_fn=lambda: _SignalEnv(signal.SIGTERM, 37))
    config = _run_config("sac", **_SAC, checkpoint_freq=1000)
    previous = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)

    if budgeted:
        train_rl(stopping, config, no_interrupt=True)
        assert len(hit) == 2
        assert _checkpoint_steps(spec.weights_file) == 37
        assert os.path.exists(_replay_buffer_path(spec.weights_file))
        assert json.loads(progress.read_text())["iterations_done"] == 37
    else:
        with pytest.raises(KeyboardInterrupt):  # a second Ctrl+C gives up
            train_rl(stopping, config, no_interrupt=True)
        assert not os.path.exists(_checkpoint_zip_path(spec.weights_file))
    assert (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)) == previous


def test_resume_after_a_save_cut_short_between_model_and_buffer(tmp_path, monkeypatch, caplog):
    progress = tmp_path / "run_progress.json"
    monkeypatch.setenv("GAMER_AI_PROGRESS_FILE", str(progress))
    spec = _game_spec(tmp_path)
    config = _run_config("sac", **_SAC, checkpoint_freq=20)
    monkeypatch.setenv("GAMER_AI_STOP_AT", "20")
    train_rl(spec, config, no_interrupt=True)
    real_save = sb3_support._atomic_save

    def _die_on_the_buffer(save_fn, final_path):
        if final_path.endswith("_sb3_replay_buffer.pkl"):
            raise OSError("killed here")
        real_save(save_fn, final_path)

    monkeypatch.setattr(sb3_support, "_atomic_save", _die_on_the_buffer)
    monkeypatch.setenv("GAMER_AI_STOP_AT", "100")
    with pytest.raises(OSError, match="killed here"):
        train_rl(spec, config, no_interrupt=True)
    # The model is one checkpoint ahead of the buffer; the progress record follows the model.
    assert _checkpoint_steps(spec.weights_file) == 40
    assert json.loads(progress.read_text())["iterations_done"] == 40

    monkeypatch.setattr(sb3_support, "_atomic_save", real_save)
    progress.write_text(json.dumps({"iterations_done": 20}))  # as if killed before the record was written
    monkeypatch.setenv("GAMER_AI_STOP_AT", "50")
    with caplog.at_level(logging.INFO):
        train_rl(spec, config, no_interrupt=True)
    assert "progress record says step 20 but the model is at 40" in caplog.text
    assert "replay buffer was saved at step 20 but the model at step 40" in caplog.text
    assert "resuming at 40/200 timesteps" in caplog.text
    assert json.loads(progress.read_text())["iterations_done"] == 50


@pytest.mark.skipif(os.name != "posix", reason="signals")
@pytest.mark.parametrize("policy_type", ["sac", "ppo"])
def test_stop_without_a_run_budget_saves_then_interrupts(tmp_path, policy_type):
    params = _SAC if policy_type == "sac" else {"total_timesteps": 200, "n_steps": 16, "batch_size": 8}
    spec = _game_spec(tmp_path)
    stopping = dataclasses.replace(spec, make_env_fn=lambda: _SignalEnv(signal.SIGINT, 21))
    with pytest.raises(KeyboardInterrupt):
        train_rl(stopping, _run_config(policy_type, **params), no_interrupt=True)
    assert _checkpoint_steps(spec.weights_file) == 21


# --------------------------------------------------------------------------- #
# The best-reward model across resumes (issue #703)                            #
# --------------------------------------------------------------------------- #


class _ScriptedEnv(_DummyEnv):
    """Episode *n* of this env is worth ``rewards[n]`` in total; dies at step *dies_at*."""

    def __init__(self, rewards, dies_at: int | None = None) -> None:
        super().__init__()
        self._rewards = list(rewards)
        self._steps_left = dies_at
        self._episode = -1
        self._value = 0.0

    def reset(self, **kwargs):
        # SB3 resets once more after the last episode of a run.
        self._episode += 1
        self._value = self._rewards[min(self._episode, len(self._rewards) - 1)]
        return super().reset(**kwargs)

    def step(self, action):
        if self._steps_left is not None:
            self._steps_left -= 1
            if self._steps_left == 0:
                raise OSError("killed")  # unwinds without the final checkpoint, as a kill does
        obs, _, terminated, truncated, info = super().step(action)
        return obs, self._value / _EP_LEN, terminated, truncated, info


class _Resumable:
    """One SB3 experiment, trained in episodes of chosen rewards."""

    def __init__(self, tmp_path, policy_type="sac") -> None:
        self.spec = _game_spec(tmp_path)
        self.policy_type = policy_type
        self.episodes = 0
        self.best = pathlib.Path(_model_zip_path(self.spec.weights_file))
        self.record = pathlib.Path(_best_record_path(self.spec.weights_file))
        self.progress = tmp_path / "run_progress.json"
        self.extra: dict = {}  # further policy_params

    def run(self, *rewards):
        """Train one more episode per reward; returns the run's data."""
        self.episodes += len(rewards)
        params = dict(_SAC) if self.policy_type == "sac" else {"n_steps": _EP_LEN, "batch_size": _EP_LEN, "seed": 0}
        params["total_timesteps"] = self.episodes * _EP_LEN
        params.update(self.extra)
        env = _ScriptedEnv(rewards)
        spec = dataclasses.replace(self.spec, make_env_fn=lambda: env)
        return train_rl(spec, _run_config(self.policy_type, **params), no_interrupt=True)

    def train(self, rewards, *, steps, checkpoint_freq, dies_at=None):
        """Train to *steps* in all, checkpointing every *checkpoint_freq* steps."""
        env = _ScriptedEnv(rewards, dies_at)
        spec = dataclasses.replace(self.spec, make_env_fn=lambda: env)
        params = {**_SAC, "total_timesteps": steps, "checkpoint_freq": checkpoint_freq}
        train_rl(spec, _run_config("sac", **params), no_interrupt=True)

    def score(self):
        return json.loads(self.record.read_text())["best_reward"]


@pytest.mark.parametrize("policy_type", ["sac", "ppo"])
def test_resume_replaces_the_best_model_only_with_a_better_episode(tmp_path, policy_type):
    run = _Resumable(tmp_path, policy_type)
    run.run(5.0, 9.0, 2.0)
    assert run.score() == pytest.approx(9.0)
    before = run.best.read_bytes()

    data = run.run(1.0, 8.0)

    assert run.best.read_bytes() == before
    assert [sim.improved for sim in data.greedy_sims] == [False, False]

    run.run(4.0, 20.0)
    assert run.best.read_bytes() != before
    assert run.score() == pytest.approx(20.0)


@pytest.mark.parametrize("policy_type", ["sac", "ppo"])
def test_resume_of_a_folder_without_a_record_reads_the_score_from_its_history(tmp_path, policy_type):
    run = _Resumable(tmp_path, policy_type)
    run.run(5.0, 9.0, 2.0)
    run.record.unlink()  # as a folder written before there was one
    before = run.best.read_bytes()

    run.run(1.0, 8.0)

    assert run.best.read_bytes() == before
    assert run.score() == pytest.approx(9.0)


def test_best_model_of_unknown_score_is_kept_until_moved_away(tmp_path, caplog):
    run = _Resumable(tmp_path)
    run.run(5.0, 9.0, 2.0)
    run.record.unlink()
    # Without a checkpoint the resume loads the best model, whose history lacks its own episode.
    os.remove(_checkpoint_zip_path(run.spec.weights_file))
    os.remove(_replay_buffer_path(run.spec.weights_file))
    before = run.best.read_bytes()

    run.run(*[100.0] * 4)
    run.run(200.0)  # remembered: the history now holds other episodes at the same places

    assert run.best.read_bytes() == before
    assert "nothing records what it scored" in caplog.text

    run.best.rename(tmp_path / "kept.zip")
    run.run(3.0)
    assert run.best.exists()
    assert run.score() == pytest.approx(3.0)


def test_first_budgeted_resume_of_a_folder_keeps_the_better_model(tmp_path, monkeypatch):
    run = _Resumable(tmp_path)
    run.run(5.0, 9.0, 2.0)
    run.record.unlink()
    before = run.best.read_bytes()

    monkeypatch.setenv("GAMER_AI_PROGRESS_FILE", str(run.progress))
    run.run(1.0, 8.0)

    assert run.best.read_bytes() == before
    assert json.loads(run.progress.read_text())["best_reward"] == pytest.approx(9.0)


def test_a_stale_progress_record_does_not_beat_the_models_own_episode(tmp_path, monkeypatch):
    run = _Resumable(tmp_path)
    monkeypatch.setenv("GAMER_AI_PROGRESS_FILE", str(run.progress))
    run.run(5.0, 10.0)
    monkeypatch.delenv("GAMER_AI_PROGRESS_FILE")
    run.run(30.0)
    run.record.unlink()  # a run without a budget, by the code before there was a score record
    assert json.loads(run.progress.read_text())["best_reward"] == pytest.approx(10.0)
    before = run.best.read_bytes()

    run.run(15.0)

    assert run.best.read_bytes() == before
    assert run.score() == pytest.approx(30.0)


def test_the_progress_record_counts_when_the_history_cannot_say(tmp_path, monkeypatch):
    run = _Resumable(tmp_path)
    monkeypatch.setenv("GAMER_AI_PROGRESS_FILE", str(run.progress))
    run.run(5.0, 10.0)
    monkeypatch.delenv("GAMER_AI_PROGRESS_FILE")
    os.remove(_checkpoint_zip_path(run.spec.weights_file))  # resume from the best model itself
    before = run.best.read_bytes()

    run.run(8.0)
    assert run.best.read_bytes() == before
    run.run(12.0)
    assert run.score() == pytest.approx(12.0)


@pytest.mark.parametrize("budgeted", [False, True])
@pytest.mark.parametrize(
    "rewards, freq, dies_at",
    # Checkpoint at step 10; the second episode (best) ends at 16.
    [((5.0, 20.0), 10, 17), ((20.0,), 6, 10)],  # or at step 6; the first episode (best) ends at 8
    ids=["second episode", "first episode"],
)
def test_a_kill_before_the_next_checkpoint_keeps_the_best_model(
    budgeted, rewards, freq, dies_at, tmp_path, monkeypatch
):
    run = _Resumable(tmp_path)
    if budgeted:
        monkeypatch.setenv("GAMER_AI_PROGRESS_FILE", str(run.progress))
    with pytest.raises(OSError, match="killed"):
        run.train(rewards, steps=40, checkpoint_freq=freq, dies_at=dies_at)
    before = run.best.read_bytes()

    # Each resume starts at the last checkpoint and plays one other episode.
    run.train([3.0], steps=freq + _EP_LEN, checkpoint_freq=freq)
    run.train([8.0], steps=freq + 2 * _EP_LEN, checkpoint_freq=freq)

    assert run.best.read_bytes() == before
    score = json.loads(run.progress.read_text())["best_reward"] if budgeted else run.score()
    assert score == pytest.approx(20.0)


def test_a_score_record_left_behind_does_not_hide_a_better_model(tmp_path):
    run = _Resumable(tmp_path)
    run.run(10.0)
    run.run(30.0)
    run.record.write_text('{"best_reward": 10.0, "keep": false}')  # a later run did not update it
    before = run.best.read_bytes()

    run.run(15.0)

    assert run.best.read_bytes() == before
    assert run.score() == pytest.approx(30.0)


def test_a_reset_without_a_budget_is_not_undone_by_an_older_progress_record(tmp_path, monkeypatch):
    run = _Resumable(tmp_path)
    monkeypatch.setenv("GAMER_AI_PROGRESS_FILE", str(run.progress))
    run.run(5.0, 20.0)
    monkeypatch.delenv("GAMER_AI_PROGRESS_FILE")
    run.best.rename(tmp_path / "kept.zip")

    run.run(3.0)
    run.run(10.0)

    assert run.score() == pytest.approx(10.0)


@pytest.mark.parametrize("budgeted", [False, True])
def test_moving_the_best_model_away_voids_the_recorded_best(budgeted, tmp_path, monkeypatch, caplog):
    run = _Resumable(tmp_path)
    if budgeted:
        monkeypatch.setenv("GAMER_AI_PROGRESS_FILE", str(run.progress))
    run.run(5.0, 20.0)
    run.best.rename(tmp_path / "kept.zip")
    caplog.set_level(logging.INFO)

    data = run.run(3.0, 10.0, 4.0)

    assert "no best-reward model at" in caplog.text
    assert [sim.improved for sim in data.greedy_sims] == [True, True, False]
    score = json.loads(run.progress.read_text())["best_reward"] if budgeted else run.score()
    assert score == pytest.approx(10.0)


def test_a_model_saved_before_any_episode_finished_has_no_score(tmp_path):
    run = _Resumable(tmp_path)
    # Stopped in the first episode: the best model is just the state at that step.
    env = _ScriptedEnv([50.0])
    spec = dataclasses.replace(run.spec, make_env_fn=lambda: env)
    train_rl(spec, _run_config("sac", **{**_SAC, "total_timesteps": 5}), no_interrupt=True)
    run.record.unlink()  # as the code before there was one left it
    before = run.best.read_bytes()

    run.run(50.0, 60.0, 70.0)  # 19 steps are left: two episodes finish

    assert run.best.read_bytes() != before
    assert run.score() == pytest.approx(60.0)


def test_best_score_passes_between_runs_with_and_without_a_budget(tmp_path, monkeypatch):
    run = _Resumable(tmp_path)
    monkeypatch.setenv("GAMER_AI_PROGRESS_FILE", str(run.progress))
    run.run(5.0, 9.0)
    assert not run.record.exists()  # a budgeted run keeps the score in its progress file only
    before = run.best.read_bytes()

    monkeypatch.delenv("GAMER_AI_PROGRESS_FILE")
    run.run(1.0)
    assert run.best.read_bytes() == before
    run.run(12.0)
    assert run.score() == pytest.approx(12.0)
    before = run.best.read_bytes()

    monkeypatch.setenv("GAMER_AI_PROGRESS_FILE", str(run.progress))
    run.run(10.0)  # better than the progress file's 9, not than the record's 12
    assert run.best.read_bytes() == before
    assert json.loads(run.progress.read_text())["best_reward"] == pytest.approx(12.0)
    run.run(15.0)
    assert run.best.read_bytes() != before
    assert not run.record.exists()
    assert json.loads(run.progress.read_text())["best_reward"] == pytest.approx(15.0)


# --------------------------------------------------------------------------- #
# Records a fresh run must not inherit, and the kill window (issue #717)       #
# --------------------------------------------------------------------------- #

_TINY = {"hidden_sizes": [8], "buffer_size": 100}


def _discarded(root) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in (root / "discarded").rglob("*") if p.is_file()}


@pytest.mark.parametrize("budgeted", [False, True])
def test_a_fresh_start_does_not_inherit_leftover_records(budgeted, tmp_path, monkeypatch):
    run = _Resumable(tmp_path)
    run.extra = _TINY
    if budgeted:
        monkeypatch.setenv("GAMER_AI_PROGRESS_FILE", str(run.progress))
    run.run(5.0, 500.0)
    # Model, checkpoint and buffer removed by hand; the progress file (and, unbudgeted, the score record) left.
    os.remove(run.best)
    os.remove(_checkpoint_zip_path(run.spec.weights_file))
    leftovers = {p.name: p.read_bytes() for p in (run.progress, run.record) if p.exists()}
    buffer = pathlib.Path(_replay_buffer_path(run.spec.weights_file))
    if not budgeted:
        run.progress.write_text('{"best_reward": 500.0}')  # from an earlier budgeted run
        leftovers[run.progress.name] = run.progress.read_bytes()
    leftovers[buffer.name] = buffer.read_bytes()
    run.episodes = 0

    data = run.run(6.0)

    assert _discarded(tmp_path) == leftovers  # moved aside untouched
    assert [(sim.sim, sim.improved) for sim in data.greedy_sims] == [(0, True)]
    before = run.best.read_bytes()

    run.run(9.0)  # the first resume

    assert run.best.read_bytes() != before
    score = json.loads(run.progress.read_text())["best_reward"] if budgeted else run.score()
    assert score == pytest.approx(9.0)


def test_a_fresh_start_does_not_load_a_leftover_replay_buffer_later(tmp_path):
    run = _Resumable(tmp_path)
    run.extra = _TINY
    run.run(5.0, 500.0)
    os.remove(run.best)
    os.remove(_checkpoint_zip_path(run.spec.weights_file))

    with pytest.raises(OSError, match="killed"):  # after the first best model, before any checkpoint
        run.train([20.0], steps=40, checkpoint_freq=1000, dies_at=_EP_LEN + 2)

    assert run.best.exists()
    assert not os.path.exists(_replay_buffer_path(run.spec.weights_file))


@pytest.mark.parametrize("budgeted", [False, True])
def test_a_warm_started_run_does_not_inherit_a_recorded_best(budgeted, tmp_path, monkeypatch):
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    target.mkdir()
    theirs = _Resumable(source)
    theirs.extra = _TINY
    theirs.run(1000.0)
    untouched = _tree_bytes(source)
    run = _Resumable(target)
    run.extra = {**_TINY, "warm_start_from": str(source)}
    if budgeted:
        monkeypatch.setenv("GAMER_AI_PROGRESS_FILE", str(run.progress))
    # Records left in the target folder by an earlier run whose model is gone.
    run.progress.write_text('{"iterations_done": 400, "episodes": 50, "best_reward": 500.0}')
    run.record.write_text('{"best_reward": 500.0, "keep": false}')

    data = run.run(6.0)

    assert [(sim.sim, sim.improved) for sim in data.greedy_sims] == [(0, True)]
    before = run.best.read_bytes()
    run.run(9.0)
    assert run.best.read_bytes() != before
    score = json.loads(run.progress.read_text())["best_reward"] if budgeted else run.score()
    assert score == pytest.approx(9.0)
    assert set(_discarded(target)) == {run.progress.name, run.record.name}
    assert _tree_bytes(source) == untouched


class _LapEnv(_ScriptedEnv):
    """Every episode is one lap of *lap_ms*, offered to a real best-lap tracker as TMNF does."""

    def __init__(self, directory, lap_ms: int) -> None:
        super().__init__([1.0])
        self._tracker, self._lap_ms = BestLapTracker(directory), lap_ms

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        self._tracker.step()
        if terminated or truncated:
            self._tracker.end_episode()
            lap = LapCapture()
            lap.add(0, 0.0, 0.0, 0.0, 0.0, (1, 0, 0), 1)
            lap.finish_time_ms = self._lap_ms
            self._tracker.offer(lap)
        return obs, reward, terminated, truncated, info


def test_a_fresh_start_does_not_inherit_a_best_lap(tmp_path):
    spec = _game_spec(tmp_path)
    params = {**_SAC, **_TINY, "total_timesteps": 2 * _EP_LEN}
    train_rl(
        dataclasses.replace(spec, make_env_fn=lambda: _LapEnv(tmp_path, 30_000)),
        _run_config("sac", **params),
        no_interrupt=True,
    )
    os.remove(_model_zip_path(spec.weights_file))
    os.remove(_checkpoint_zip_path(spec.weights_file))

    train_rl(
        dataclasses.replace(spec, make_env_fn=lambda: _LapEnv(tmp_path, 40_000)),
        _run_config("sac", **params),
        no_interrupt=True,
    )

    assert read_best_lap(tmp_path)["lap_time_ms"] == 40_000
    assert json.loads((tmp_path / "best_lap_state.json").read_text())["episodes"] == 2
    assert {"best_lap_trace.json.gz", "best_lap_state.json"} <= set(_discarded(tmp_path))


# Where a budgeted run is cut while it persists a new best: around the model's serialisation, the
# progress record, the rename of the model and the removal of an unbudgeted run's score record.
_KILL_POINTS = [
    "before-serialise",
    "after-serialise",
    "before-record",
    "after-record",
    "before-rename",
    "after-rename",
    "before-drop",
]


@pytest.mark.parametrize("point", _KILL_POINTS)
def test_a_kill_while_a_budgeted_run_saves_a_new_best(point, tmp_path, monkeypatch):
    """A kill is simulated by an exception at that point, which skips every later write."""
    run = _Resumable(tmp_path)
    run.extra = _TINY
    run.run(5.0, 9.0)  # unbudgeted: leaves a score record of 9
    old = run.best.read_bytes()
    when, _, what = point.partition("-")
    from stable_baselines3.common.base_class import BaseAlgorithm

    real = {
        "serialise": (BaseAlgorithm, "save"),
        "record": (sb3_support.RunBudget, "flush"),
        "rename": (sb3_support, "replace"),
        "drop": (sb3_support, "_drop_best_record"),
    }
    owner, name = real[what]
    original, step, training = getattr(owner, name), _ScriptedEnv.step, []

    def _step(env, action):
        training.append(True)
        return step(env, action)

    def _killing(*args, **kwargs):
        if not training:  # the resume's own writes, before the first step
            return original(*args, **kwargs)
        if when == "after":
            original(*args, **kwargs)
        raise OSError("killed")

    monkeypatch.setenv("GAMER_AI_PROGRESS_FILE", str(run.progress))
    with monkeypatch.context() as patch:
        patch.setattr(owner, name, _killing)
        patch.setattr(_ScriptedEnv, "step", _step)
        with pytest.raises(OSError, match="killed"):
            run.run(20.0)
    at_kill = run.best.read_bytes()

    # Better than the old best, worse than the one being saved.
    run.run(15.0)

    if at_kill != old:  # the new best reached the disk: nothing worse may replace it
        assert run.best.read_bytes() == at_kill
        expected = 20.0
    elif point in ("before-serialise", "after-serialise", "before-record"):  # nothing persisted: 15 beats 9
        assert run.best.read_bytes() != old
        expected = 15.0
    else:  # the record is ahead of the model: too high a score, which only delays the next save
        assert run.best.read_bytes() == old
        expected = 20.0
    assert json.loads(run.progress.read_text())["best_reward"] == pytest.approx(expected)

    run.run(25.0)
    assert run.best.read_bytes() not in (old, at_kill)
    assert json.loads(run.progress.read_text())["best_reward"] == pytest.approx(25.0)


# --------------------------------------------------------------------------- #
# Warm start (issue #657)                                                      #
# --------------------------------------------------------------------------- #


def _tree_bytes(root) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _trained(tmp_path, policy_type: str = "sac", **params):
    source = tmp_path / "source"
    source.mkdir()
    spec = _game_spec(source)
    params = params or (dict(_SAC, total_timesteps=64) if policy_type == "sac" else {"seed": 0})
    train_rl(spec, _run_config(policy_type, **params), no_interrupt=True)
    return source, spec


def _built(tmp_path, spec, policy_type: str = "sac", **params):
    """A policy of a new experiment under *tmp_path*/new with its model built."""
    new = tmp_path / "new"
    new.mkdir(exist_ok=True)
    policy = POLICY_REGISTRY[policy_type].make(
        obs_spec=spec.obs_spec,
        head_names=spec.head_names,
        discrete_actions=spec.discrete_actions,
        weights_file=str(new / "policy_weights.yaml"),
        policy_params=params,
        re_initialize=False,
    )
    env = Monitor(wrap_env_for_sb3(_DummyEnv(), policy, spec.obs_spec))
    return policy, policy.build_model(env)


_PROBE_OBS = np.random.default_rng(0).uniform(-1.0, 1.0, size=(16, _OBS_DIM)).astype(np.float32)


def _actions(model) -> np.ndarray:
    return model.predict(_PROBE_OBS, deterministic=True)[0]


@pytest.mark.parametrize("policy_type", ["sac", "td3", "ppo", "a2c", "qr_dqn", "recurrent_ppo"])
def test_warm_start_acts_like_the_source_and_leaves_it_untouched(tmp_path, policy_type):
    params = {
        "sac": dict(_SAC, total_timesteps=64),
        "td3": dict(_SAC, total_timesteps=64),
        "qr_dqn": {"seed": 0, "buffer_size": 200, "learning_starts": 10, "batch_size": 8, "n_quantiles": 5},
        "ppo": {"seed": 0, "n_steps": 16, "batch_size": 8},
        "a2c": {"seed": 0, "n_steps": 8},
        "recurrent_ppo": {"seed": 0, "n_steps": 16, "batch_size": 8, "hidden_sizes": [8]},
    }[policy_type]
    source, spec = _trained(tmp_path, policy_type, **params)
    before = _tree_bytes(source)
    old = POLICY_REGISTRY[policy_type]._resolve_algo().load(_checkpoint_zip_path(spec.weights_file))

    _, model = _built(tmp_path, spec, policy_type, warm_start_from=str(source), seed=5)

    np.testing.assert_array_equal(_actions(model), _actions(old))
    assert model.num_timesteps == 0
    if POLICY_REGISTRY[policy_type].OFF_POLICY:
        assert model.replay_buffer.size() == 0
    if policy_type == "sac":
        assert model.log_ent_coef.item() == old.log_ent_coef.item() != 0.0
        assert not model.actor.optimizer.state  # optimisers start afresh
    if policy_type == "qr_dqn":
        assert model.exploration_initial_eps == model.exploration_final_eps
    assert _tree_bytes(source) == before


@pytest.mark.parametrize(
    ("source_type", "new_type", "optimiser"),
    [("a2c", "ppo", "Adam"), ("ppo", "a2c", "RMSprop")],
)
def test_warm_start_across_ppo_and_a2c_uses_the_new_algorithms_optimiser(tmp_path, source_type, new_type, optimiser):
    source, spec = _trained(tmp_path, source_type, seed=0, n_steps=8)
    _, model = _built(tmp_path, spec, new_type, warm_start_from=str(source), n_steps=8)
    assert type(model.policy.optimizer).__name__ == optimiser
    if new_type == "ppo":
        assert model.policy.optimizer.defaults["eps"] == 1e-5
        assert "optimizer_kwargs" not in model.policy_kwargs
    old = POLICY_REGISTRY[source_type]._resolve_algo().load(_checkpoint_zip_path(spec.weights_file))
    np.testing.assert_array_equal(_actions(model), _actions(old))


def test_warm_start_does_not_carry_the_sources_optimiser_eps(tmp_path):
    params = {"seed": 0, "buffer_size": 200, "learning_starts": 10, "n_quantiles": 5}
    source, spec = _trained(tmp_path, "qr_dqn", **params, batch_size=8)
    _, model = _built(tmp_path, spec, "qr_dqn", warm_start_from=str(source), batch_size=16)
    assert model.policy.optimizer.defaults["eps"] == 0.01 / 16
    assert model.policy.quantile_net.n_quantiles == 5  # part of the network's shape


def test_warm_start_warm_up_is_filled_by_the_policy(tmp_path, monkeypatch):
    source, spec = _trained(tmp_path)
    _, model = _built(tmp_path, spec, warm_start_from=str(source), learning_starts=100, buffer_size=200)

    def _no_random_actions():
        raise AssertionError("sampled a random action during the warm-up")

    monkeypatch.setattr(model.action_space, "sample", _no_random_actions)
    model.learn(total_timesteps=20)
    assert model.replay_buffer.size() == 20
    assert model._n_updates == 0  # learning_starts still holds back the updates

    # The flag is saved with the model, so a resume without the buffer does the same.
    path = str(tmp_path / "again.zip")
    model.save(path)
    assert type(model).__mro__[1].load(path).warm_started_from


def test_resume_after_warm_start_does_not_warm_start_again(tmp_path, caplog):
    source, spec = _trained(tmp_path)
    before = _tree_bytes(source)
    new = _game_spec(tmp_path)  # experiment at tmp_path, the source one level below
    config = _run_config("sac", **dict(_SAC, total_timesteps=40), warm_start_from=str(source))
    train_rl(new, config, no_interrupt=True)
    assert _checkpoint_steps(new.weights_file) == 40  # counted from 0
    assert _tree_bytes(source) == before

    shutil.rmtree(source)  # not needed any more
    with caplog.at_level(logging.INFO):
        train_rl(
            new, _run_config("sac", **dict(_SAC, total_timesteps=56), warm_start_from=str(source)), no_interrupt=True
        )
    assert "resuming at 40/56 timesteps" in caplog.text
    assert "warm_start_from ignored" in caplog.text
    assert "warm start:" not in caplog.text
    assert _checkpoint_steps(new.weights_file) == 56


def test_warm_start_picks_best_or_final_and_can_carry_the_buffer(tmp_path):
    source, spec = _trained(tmp_path)
    for model, path in (("final", _checkpoint_zip_path), ("best", _model_zip_path)):
        policy, built = _built(tmp_path, spec, warm_start_from=str(source), warm_start_model=model)
        assert built.warm_started_from == path(spec.weights_file)
    # A model file can be named directly.
    _, built = _built(tmp_path, spec, warm_start_from=_model_zip_path(spec.weights_file))
    np.testing.assert_array_equal(
        _actions(built), _actions(POLICY_REGISTRY["sac"]._resolve_algo().load(_model_zip_path(spec.weights_file)))
    )
    _, built = _built(tmp_path, spec, warm_start_from=str(source), warm_start_replay_buffer=True)
    assert built.replay_buffer.size() == 64


@pytest.mark.parametrize("behaviours", [(), ("something_v1",)])
def test_warm_start_from_a_source_without_a_record_has_no_behaviours(tmp_path, caplog, behaviours):
    source, spec = _trained(tmp_path, "qr_dqn", seed=0, buffer_size=200, learning_starts=10, batch_size=8)
    os.remove(fingerprint_path(spec.weights_file))
    new = dataclasses.replace(spec, obs_spec=spec.obs_spec.with_behaviours(behaviours))
    if behaviours:
        with pytest.raises(ValueError, match="something_v1: added"):
            _built(tmp_path, new, "qr_dqn", warm_start_from=str(source))
    else:
        _built(tmp_path, new, "qr_dqn", warm_start_from=str(source))
        assert "no observation-scale record" in caplog.text


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ("scale", "different observations"),
        ("dim", "different observations"),
        ("dim_without_record", "observation_space differs"),
        ("action_bounds", "action_space differs"),
        ("algo", "it holds a"),
        ("hidden", "hidden_sizes"),
    ],
)
def test_warm_start_refuses_a_mismatched_source(tmp_path, change, match):
    source, spec = _trained(tmp_path)
    before = _tree_bytes(source)
    policy_type, params = "sac", {"warm_start_from": str(source)}
    obs_spec, env_fn = spec.obs_spec, _DummyEnv
    if change == "scale":
        obs_spec = ObsSpec([ObsDim(f"f{i}", 2.0, "dummy") for i in range(_OBS_DIM)])
    elif change.startswith("dim"):
        obs_spec = ObsSpec([ObsDim(f"f{i}", 1.0, "dummy") for i in range(_OBS_DIM + 1)])

        class _Wider(_DummyEnv):
            def __init__(self):
                super().__init__()
                self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(_OBS_DIM + 1,), dtype=np.float32)

        env_fn = _Wider
        if change == "dim_without_record":
            os.remove(fingerprint_path(spec.weights_file))
            before = _tree_bytes(source)
    elif change == "action_bounds":

        class _OtherBounds(_DummyEnv):
            def __init__(self):
                super().__init__()
                low = np.array([-1.0, 0.0], dtype=np.float32)
                self.action_space = gym.spaces.Box(low, 1.0, shape=(_ACT_DIM,), dtype=np.float32)

        env_fn = _OtherBounds
    elif change == "algo":
        policy_type = "td3"
    else:
        params["hidden_sizes"] = [16]
    new = dataclasses.replace(_game_spec(tmp_path), obs_spec=obs_spec, make_env_fn=env_fn)

    with pytest.raises(ValueError, match=match):
        train_rl(new, _run_config(policy_type, **params), no_interrupt=True)
    assert _tree_bytes(source) == before


@pytest.mark.parametrize(
    ("policy_type", "params", "error", "match"),
    [
        ("sac", {"warm_start_from": "nowhere"}, FileNotFoundError, "No experiment directory"),
        ("sac", {"warm_start_model": "latest"}, ValueError, "'final' or 'best'"),
        ("ppo", {"warm_start_replay_buffer": True}, ValueError, "no effect"),
    ],
)
def test_warm_start_bad_config_fails_early(tmp_path, policy_type, params, error, match):
    source, spec = _trained(tmp_path)
    with pytest.raises(error, match=match):
        _built(tmp_path, spec, policy_type, **{"warm_start_from": str(source), **params})
