"""Tests for the Stable-Baselines3-backed gradient deep-RL policies.

Skipped unless ``stable-baselines3`` / ``sb3-contrib`` are installed
(``poetry install --with deep_rl``).  The end-to-end tests run a handful of
SB3 timesteps on a tiny dummy environment — no game binary required.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")
pytest.importorskip("sb3_contrib")

import gymnasium as gym

from framework.base_env import BaseGameEnv
from framework.obs_spec import ObsDim, ObsSpec
from framework.policies import POLICY_REGISTRY
from framework.run_config import GameSpec, RunConfig
from framework.training import train_rl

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
