"""``bias_term`` / ``proportional_pedals`` of the linear policies (issue #661)."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
import yaml

import games.tmnf.policies  # noqa: F401 — registers cmaes
from framework.obs_spec import ObsDim, ObsSpec
from framework.policies import POLICY_REGISTRY, GeneticPolicy, WeightedLinearPolicy
from framework.run_config import GameSpec, ProbeSpec, RunConfig
from framework.training import train_rl

SPEC = ObsSpec([ObsDim("a", 1.0, ""), ObsDim("b", 2.0, "")])
HEADS = ["steer", "accel", "brake"]
ON = {"bias_term": True, "proportional_pedals": True}


def _make(policy_type: str, weights_file, **policy_params):
    return POLICY_REGISTRY[policy_type].make(
        obs_spec=SPEC,
        head_names=HEADS,
        discrete_actions=np.zeros((1, 3)),
        weights_file=str(weights_file),
        policy_params=policy_params,
        re_initialize=False,
    )


def _linear(flat, **flags) -> WeightedLinearPolicy:
    return WeightedLinearPolicy.from_cfg({}, SPEC, HEADS, **flags).with_flat(np.asarray(flat, dtype=np.float32))


def test_defaults_threshold_the_pedals_and_have_no_bias():
    policy = _linear([1, 0, 0.3, 0, -1, 0])
    np.testing.assert_allclose(policy(np.array([0.5, 0.0])), [0.5, 1.0, 0.0])
    assert list(policy.to_cfg()) == ["steer_weights", "accel_weights", "brake_weights"]


def test_proportional_pedals_and_bias():
    # per head: a, b, bias
    policy = _linear([0, 0, 0.25, 0, 0, 0.4, 0, 0, -2.0], **ON)
    np.testing.assert_allclose(policy(np.zeros(2)), [0.25, 0.4, 0.0], rtol=1e-6)
    over = _linear([0, 0, -3.0, 0, 0, 7.0, 0, 0, 0.5], **ON)
    np.testing.assert_allclose(over(np.zeros(2)), [-1.0, 1.0, 0.5], rtol=1e-6)


def test_weights_round_trip_and_copies_keep_the_options():
    policy = _linear(np.arange(9) / 10, **ON)
    cfg = policy.to_cfg()
    assert cfg["bias_term"] is True and cfg["proportional_pedals"] is True
    assert cfg["accel_weights"]["bias"] == pytest.approx(0.5)
    again = WeightedLinearPolicy.from_cfg(cfg, SPEC, HEADS, **ON)
    np.testing.assert_array_equal(again.to_flat(), policy.to_flat())
    child = pickle.loads(pickle.dumps(policy)).mutated(0.1)
    assert child.to_flat().shape == (9,)
    assert child.to_cfg()["proportional_pedals"] is True


@pytest.mark.parametrize("policy_type", ["hill_climbing", "genetic", "cmaes"])
def test_new_and_resumed_policy_uses_the_options(policy_type, tmp_path):
    weights = tmp_path / "policy_weights.yaml"
    policy = _make(policy_type, weights, **ON)
    if policy_type == "genetic":
        assert all(m.to_flat().shape == (9,) for m in policy.population)
        policy.evaluate_and_evolve(list(range(len(policy.population))))
        assert all(m.to_flat().shape == (9,) for m in policy.population)
        policy.save(str(weights))
    elif policy_type == "cmaes":
        policy.sample_population()
        policy.update_distribution(list(range(policy.population_size)))
        policy.save(str(weights))
    saved = yaml.safe_load(weights.read_text())
    assert saved["bias_term"] is True and "bias" in saved["brake_weights"]
    _make(policy_type, weights, **ON)
    with pytest.raises(ValueError, match="weights were saved with"):
        _make(policy_type, weights)


@pytest.mark.parametrize("policy_type", ["hill_climbing", "genetic", "cmaes"])
def test_weights_saved_without_the_options_still_load_but_not_with_them(policy_type, tmp_path):
    weights = tmp_path / "policy_weights.yaml"
    _linear(np.arange(6) / 10).save(str(weights))
    _make(policy_type, weights)
    with pytest.raises(ValueError, match="weights were saved with"):
        _make(policy_type, weights, **ON)


def test_cmaes_size_and_initial_pedal_bias(tmp_path):
    policy = _make("cmaes", tmp_path / "w.yaml", **ON, initial_accel_bias=0.5, initial_brake_bias=-0.5)
    assert policy._mean.tolist() == [0, 0, 0, 0, 0, 0.5, 0, 0, -0.5]
    assert len(_make("cmaes", tmp_path / "other.yaml")._mean) == 6
    with pytest.raises(ValueError, match="need bias_term"):
        _make("cmaes", tmp_path / "bad.yaml", initial_accel_bias=0.5)


def test_genetic_without_options_saves_the_old_format(tmp_path):
    policy = GeneticPolicy(SPEC, HEADS, population_size=3, elite_k=2)
    policy.initialize_random()
    assert list(policy.population[0].to_cfg()) == ["steer_weights", "accel_weights", "brake_weights"]


@pytest.mark.parametrize("option", ["bias_term", "proportional_pedals"])
def test_probe_cold_start_rejects_the_options(option, tmp_path):
    """The probe / cold-start phase builds its own policies, which would drop the options."""

    def no_env():
        raise AssertionError("the run must be rejected before the game is started")

    spec = GameSpec(
        experiment_name="t",
        track="t",
        make_env_fn=no_env,
        obs_spec=SPEC,
        head_names=HEADS,
        discrete_actions=np.zeros((1, 3)),
        weights_file=str(tmp_path / "policy_weights.yaml"),
        reward_config_file=str(tmp_path / "reward_config.yaml"),
        save_results_fn=lambda *_: None,
        game_name="tmnf",
    )
    config = RunConfig(n_sims=1, in_game_episode_s=1.0, policy_type="hill_climbing", policy_params={option: True})
    probe = ProbeSpec(actions=[np.zeros(3)], probe_in_game_s=1.0, cold_start_restarts=1, cold_start_sims=1)
    with pytest.raises(ValueError, match="probe/cold-start"):
        train_rl(spec, config, probe=probe, no_interrupt=True)
    assert not (tmp_path / "policy_weights.yaml").exists()
