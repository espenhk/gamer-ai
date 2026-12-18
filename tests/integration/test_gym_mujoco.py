"""Integration tests for the gym_mujoco game.

These run the full stack — real MuJoCo environments, the ``GymMujocoAdapter``, the
SB3-backed policies and the framework training loop — with no mocking.  They need
``gymnasium[mujoco]`` (the ``mujoco`` wheel, no licence) and ``stable-baselines3`` /
``sb3-contrib`` (torch), and skip when either is missing.

Marked ``integration`` so they stay out of the fast unit-test run and execute in the
``gym-mujoco`` job of ``.github/workflows/integration-tests.yml`` or on demand via::

    pytest tests/integration/test_gym_mujoco.py -m integration
"""

from __future__ import annotations

import numpy as np
import pytest
import yaml

pytest.importorskip("mujoco")
pytest.importorskip("stable_baselines3")
pytest.importorskip("sb3_contrib")

from framework.game_adapter import GAME_ADAPTERS  # noqa: E402
from framework.run_config import RunConfig  # noqa: E402
from framework.training import train_rl  # noqa: E402

pytestmark = pytest.mark.integration


def _run(tmp_path, training_params: dict, reward_params: dict | None = None):
    """Drive train_rl through the real adapter, mirroring what main.py wires up."""
    adapter = GAME_ADAPTERS["gym_mujoco"]()
    exp_dir = tmp_path / "exp"
    exp_dir.mkdir()
    reward_file = exp_dir / "reward_config.yaml"
    reward_file.write_text(yaml.safe_dump(reward_params or {}))
    tp = {"speed": 1.0, "n_sims": 1, "in_game_episode_s": 20.0, **training_params}
    spec = adapter.build_game_spec(
        "integration", str(exp_dir), str(exp_dir / "policy_weights.yaml"), str(reward_file), tp, None
    )
    cfg = RunConfig.from_training_params(tp)
    data = train_rl(spec, cfg, probe=adapter.build_probe(tp), warmup=adapter.build_warmup(tp), no_interrupt=True)
    return data, exp_dir


def test_hopper_sac_trains_and_records_outcomes(tmp_path):
    data, exp_dir = _run(
        tmp_path,
        {
            "map_name": "Hopper-v5",
            "policy_type": "sac",
            "policy_params": {"total_timesteps": 600, "learning_starts": 100, "batch_size": 64},
        },
    )
    assert data.track == "Hopper-v5"
    assert len(data.greedy_sims) > 1  # an untrained Hopper falls within ~tens of steps
    assert all(np.isfinite(s.reward) for s in data.greedy_sims)
    # Falling is a `terminated` step, classified `crash` by the env and carried through the SB3 loop.
    assert {s.termination_reason for s in data.greedy_sims} <= {"crash", "timeout"}
    assert any(s.termination_reason == "crash" for s in data.greedy_sims)
    assert (exp_dir / "policy_weights.yaml").exists()
    assert (exp_dir / "policy_weights_sb3_model.zip").exists()


@pytest.mark.parametrize(
    "policy_type,params", [("ppo", {"n_steps": 64, "batch_size": 32}), ("td3", {"learning_starts": 50})]
)
@pytest.mark.parametrize("env_id", ["HalfCheetah-v5", "Walker2d-v5", "Ant-v5", "Humanoid-v5"])
def test_other_envs_and_policies_run_end_to_end(tmp_path, env_id, policy_type, params):
    data, _ = _run(
        tmp_path,
        {
            "map_name": env_id,
            "policy_type": policy_type,
            "max_episode_steps": 40,
            "policy_params": {"total_timesteps": 128, **params},
        },
    )
    assert data.greedy_sims
    assert all(np.isfinite(s.reward) for s in data.greedy_sims)
    assert all(s.total_steps <= 40 for s in data.greedy_sims)  # the explicit step cap is honoured


def test_half_cheetah_never_falls(tmp_path):
    data, _ = _run(
        tmp_path,
        {
            "map_name": "HalfCheetah-v5",
            "policy_type": "ppo",
            "max_episode_steps": 25,
            "policy_params": {"total_timesteps": 100, "n_steps": 50, "batch_size": 25},
        },
    )
    assert {s.termination_reason for s in data.greedy_sims} == {"timeout"}


@pytest.mark.parametrize("policy_type", ["genetic", "hill_climbing", "cmaes", "neural_net"])
def test_gated_policy_fails_fast_with_a_pointer_to_sb3(tmp_path, policy_type):
    with pytest.raises(ValueError, match=r"not compatible with game='gym_mujoco'.*Use '(sac|ppo)' instead"):
        _run(tmp_path, {"map_name": "Hopper-v5", "policy_type": policy_type})


def test_every_action_head_reaches_the_simulator(tmp_path):
    """Driving each of the 6 HalfCheetah heads alone moves the state differently (no head is dropped or thresholded)."""
    adapter = GAME_ADAPTERS["gym_mujoco"]()
    spec = adapter.build_game_spec("x", str(tmp_path), "w.yaml", "r.yaml", {"map_name": "HalfCheetah-v5"}, None)
    env = spec.make_env_fn()
    try:
        finals = []
        for head in range(6):
            env.reset(seed=3)
            action = np.zeros(6, dtype=np.float32)
            action[head] = 0.5  # an intermediate value: a binary-threshold head could not produce it
            for _ in range(5):
                obs, *_ = env.step(action)
            finals.append(obs)
        for i in range(6):
            for j in range(i + 1, 6):
                assert not np.allclose(finals[i], finals[j]), f"heads {i} and {j} had identical effect"
    finally:
        env.close()
