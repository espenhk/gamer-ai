"""The diagonal (sep-CMA-ES) covariance mode of framework/cmaes.py (issue #695).

No test here builds a full-covariance distribution above 200 weights.
"""

from __future__ import annotations

import math
import os
import types

# Spawn workers of the parallel-evaluation test import this module by name.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_existing = os.environ.get("PYTHONPATH", "")
os.environ["PYTHONPATH"] = os.pathsep.join([_REPO_ROOT] + ([_existing] if _existing else []))

import numpy as np
import pytest
import yaml

from framework.cmaes import CMAESDistribution, CovarianceModeMismatch, LinearCMAESPolicy
from framework.parallel_eval import ParallelEvaluator
from framework.policies import trainer_state_path
from framework.run_config import RunConfig
from framework.training import _greedy_loop_cmaes
from games.sc2.obs_spec import SC2_MINIGAME_OBS_SPEC, get_spec
from games.sc2.sc2_policies import SC2CMAESPolicy
from games.tmnf.obs_spec import TMNF_OBS_SPEC
from grid_search import _build_policy_params, _setup_experiment_dir

_HEADS = ["steer", "accel", "brake"]


def _dist(n, lam=10, seed=0, covariance="diagonal", sigma=0.3) -> CMAESDistribution:
    return CMAESDistribution(n, population_size=lam, initial_sigma=sigma, seed=seed, covariance=covariance)


def _step(dist, target=0.5) -> list[np.ndarray]:
    xs = dist.sample()
    dist.update([-float(np.sum((x - target) ** 2)) for x in xs])
    return xs


# ---------------------------------------------------------------------------
# The algorithm
# ---------------------------------------------------------------------------


def test_learning_rates_are_those_of_ros_and_hansen():
    n, dist = 50, _dist(50, lam=12)
    mu_cov = dist._mu_eff
    default = (1 / mu_cov) * 2 / (n + math.sqrt(2)) ** 2 + (1 - 1 / mu_cov) * min(
        1, (2 * mu_cov - 1) / ((n + 2) ** 2 + mu_cov)
    )
    ccov = (n + 2) / 3 * default
    assert dist._c1 == pytest.approx(ccov / mu_cov)
    assert dist._cmu == pytest.approx(ccov * (1 - 1 / mu_cov))


def test_learning_rate_is_capped_for_a_huge_population():
    dist = _dist(2, lam=500)
    assert dist._c1 + dist._cmu == pytest.approx(1.0)


def test_variances_follow_the_diagonal_update():
    dist = _dist(6, lam=8, seed=3)
    for _ in range(4):
        _step(dist)
    before_c, before_d, before_pc = dist._C.copy(), dist._D.copy(), dist._pc.copy()
    before_ps = dist._ps.copy()
    xs = dist.sample()
    mean, sigma = dist._mean.copy(), dist._sigma
    rewards = [-float(np.sum(x**2)) for x in xs]
    dist.update(rewards)

    order = np.argsort(rewards)[::-1][: dist._mu]
    ys = np.stack([(xs[i] - mean) / sigma for i in order])
    z = ys / before_d
    # The step-size path is driven by the whitened step, the weighted mean of z.
    ps_scale = math.sqrt(dist._cs * (2 - dist._cs) * dist._mu_eff)
    np.testing.assert_allclose(dist._ps, (1 - dist._cs) * before_ps + ps_scale * (dist._weights @ z), rtol=1e-9)
    pc = dist._pc
    h_sigma_off = np.allclose(pc, (1 - dist._cc) * before_pc)
    delta_h = dist._cc * (2 - dist._cc) if h_sigma_off else 0.0
    expected = np.array(
        [
            (1 - dist._c1 - dist._cmu) * before_c[j]
            + dist._c1 * (pc[j] ** 2 + delta_h * before_c[j])
            + dist._cmu * sum(w * before_c[j] * z[i, j] ** 2 for i, w in enumerate(dist._weights))
            for j in range(6)
        ]
    )
    np.testing.assert_allclose(dist._C, expected, rtol=1e-9)
    np.testing.assert_allclose(dist._D, np.sqrt(dist._C))


def _evaluations_to_reach(dist, scales, target, budget) -> int | None:
    """Evaluations until ``sum(scales * x**2) < target``, or None within *budget*."""
    dist._mean = np.ones(len(scales))
    for used in range(dist._lam, budget + 1, dist._lam):
        values = [float(np.sum(scales * x * x)) for x in dist.sample()]
        dist.update([-v for v in values])
        if min(values) < target:
            return used
    return None


def test_beats_an_isotropic_search_on_a_200_dim_separable_ellipsoid():
    scales = 1e4 ** (np.arange(200) / 199)
    diagonal = _dist(200, lam=20, sigma=0.5)
    # The same step-size adaptation with the covariance left at identity.
    isotropic = _dist(200, lam=20, sigma=0.5)
    isotropic._c1 = isotropic._cmu = 0.0

    assert _evaluations_to_reach(diagonal, scales, 1e-2, 50_000) is not None  # about 33,000
    assert _evaluations_to_reach(isotropic, scales, 1e-2, 50_000) is None


@pytest.mark.parametrize("condition", [1.0, 1e2, 1e4], ids=["sphere", "ellipsoid-1e2", "ellipsoid-1e4"])
def test_not_much_worse_than_full_covariance_on_a_small_problem(condition):
    scales = condition ** (np.arange(10) / 9)
    used = {
        mode: _evaluations_to_reach(_dist(10, lam=10, sigma=0.5, covariance=mode), scales, 1e-8, 20_000)
        for mode in ("full", "diagonal")
    }
    assert used["diagonal"] <= 1.2 * used["full"]


def test_memory_is_linear_in_the_weight_count(monkeypatch):
    n, lam = 40_000, 20
    # No refusal either: the diagonal mode does not depend on the memory limit.
    monkeypatch.setattr("framework.cmaes._memory_limit_bytes", lambda: 2**20)
    dist = _dist(n, lam=lam)
    _step(dist)

    arrays = [v for v in vars(dist).values() if isinstance(v, np.ndarray)] + dist._pop_xs + dist._pop_ys
    assert all(a.ndim == 1 and a.size in (n, dist._mu) for a in arrays)
    assert sum(a.nbytes for a in arrays) <= (5 + 2 * lam) * 8 * n + 8 * dist._mu
    assert dist._B is None and dist._invsqrtC is None


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="covariance must be one of"):
        _dist(5, covariance="separable")


# ---------------------------------------------------------------------------
# Trainer state
# ---------------------------------------------------------------------------


def test_state_round_trip_gives_the_same_next_population(tmp_path):
    path = str(tmp_path / "state.npz")
    saved = _dist(30, seed=1)
    for _ in range(5):
        _step(saved)
    saved.save_state(path)
    resumed = _dist(30, seed=2)
    resumed.load_state(path)
    saved._rng = np.random.default_rng(7)
    resumed._rng = np.random.default_rng(7)

    for _ in range(3):
        for a, b in zip(_step(saved), _step(resumed)):
            np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(saved._C, resumed._C)
    assert saved._sigma == resumed._sigma


def test_state_holds_the_variances_only(tmp_path):
    path = str(tmp_path / "state.npz")
    _dist(30).save_state(path)
    with np.load(path) as data:
        assert sorted(data.files) == ["C_diag", "gen", "mean", "n", "pc", "ps", "sigma"]
        assert data["C_diag"].shape == (30,)


@pytest.mark.parametrize(("saved", "current"), [("full", "diagonal"), ("diagonal", "full")])
def test_the_other_modes_state_is_refused(tmp_path, saved, current):
    path = str(tmp_path / "state.npz")
    _dist(8, covariance=saved).save_state(path)
    dist = _dist(8, covariance=current)
    mean = dist._mean.copy()

    with pytest.raises(
        CovarianceModeMismatch, match=f"covariance: {saved}, but this run has covariance: {current}"
    ) as error:
        dist.load_state(path)
    message = str(error.value)
    assert message.index(f"set covariance: {saved} under policy_params") < message.index("last resort delete")
    np.testing.assert_array_equal(dist._mean, mean)  # nothing was half loaded


def test_old_full_format_is_refused_by_diagonal_mode(tmp_path):
    path = str(tmp_path / "state.npz")
    eye, vec = np.eye(4), np.zeros(4)
    np.savez(path, mean=vec, sigma=0.3, C=eye, B=eye, D=np.ones(4), invsqrtC=eye, ps=vec, pc=vec, gen=1, n=4)
    with pytest.raises(CovarianceModeMismatch):
        _dist(4).load_state(path)


# ---------------------------------------------------------------------------
# The two policy types
# ---------------------------------------------------------------------------


def _make(policy_type, weights_file, **params):
    """A policy built as a training run builds it, from ``policy_params``."""
    cls, spec = {"cmaes": (LinearCMAESPolicy, TMNF_OBS_SPEC), "sc2_cmaes": (SC2CMAESPolicy, SC2_MINIGAME_OBS_SPEC)}[
        policy_type
    ]
    return cls.make(
        obs_spec=spec,
        head_names=_HEADS,
        discrete_actions=None,
        weights_file=str(weights_file),
        policy_params={"population_size": 6, **params},
        re_initialize=False,
    )


def _generation(policy):
    policy.update_distribution([-float(np.sum(p.to_flat() ** 2)) for p in policy.sample_population()])


def _train_and_save(policy, weights_file):
    _generation(policy)
    policy.save(str(weights_file))
    policy.save_trainer_state(trainer_state_path(str(weights_file)))


@pytest.mark.parametrize("policy_type", ["cmaes", "sc2_cmaes"])
def test_policy_resumes_in_diagonal_mode(policy_type, tmp_path):
    weights = tmp_path / "policy_weights.yaml"
    first = _make(policy_type, weights, covariance="diagonal")
    _train_and_save(first, weights)

    resumed = _make(policy_type, weights, covariance="diagonal")

    np.testing.assert_array_equal(resumed._C, first._C)
    np.testing.assert_array_equal(resumed._mean, first._mean)
    assert resumed._gen == 1
    assert resumed.to_cfg()["covariance"] == "diagonal"
    resumed._dist._rng, first._dist._rng = np.random.default_rng(4), np.random.default_rng(4)
    for a, b in zip(first.sample_population(), resumed.sample_population()):
        np.testing.assert_array_equal(a.to_flat(), b.to_flat())


@pytest.mark.parametrize("policy_type", ["cmaes", "sc2_cmaes"])
@pytest.mark.parametrize(("saved", "current"), [("full", "diagonal"), ("diagonal", "full")])
def test_policy_does_not_resume_the_other_mode(policy_type, saved, current, tmp_path):
    weights = tmp_path / "policy_weights.yaml"
    _train_and_save(_make(policy_type, weights, covariance=saved), weights)
    state = (tmp_path / "trainer_state.npz").read_bytes()

    # An error, not the "could not load, continuing" warning of other failures.
    with pytest.raises(CovarianceModeMismatch):
        _make(policy_type, weights, covariance=current)
    assert (tmp_path / "trainer_state.npz").read_bytes() == state


@pytest.mark.parametrize("policy_type", ["cmaes", "sc2_cmaes"])
def test_full_is_the_default_and_to_cfg_is_unchanged(policy_type, tmp_path):
    for params in ({}, {"covariance": None}, {"covariance": "full"}):
        policy = _make(policy_type, tmp_path / "w.yaml", **params)
        assert policy._C.ndim == 2
        assert "covariance" not in policy.to_cfg()


def test_initial_fn_bias_sets_the_starting_mean():
    spec = get_spec("DefeatRoaches", preset="move_attack")
    means = []
    for mode in ("full", "diagonal"):
        policy = SC2CMAESPolicy(spec, fn_subset="minigame_move", initial_fn_bias={"Move_screen": 3.0}, covariance=mode)
        policy.initialize_random()
        means.append(policy._mean)
    np.testing.assert_array_equal(*means)
    assert means[0].max() == 3.0


def test_pedal_biases_set_the_starting_mean(tmp_path):
    params = {"bias_term": True, "initial_accel_bias": 1.5, "initial_brake_bias": -2.0}
    means = [_make("cmaes", tmp_path / "w.yaml", covariance=mode, **params)._mean for mode in ("full", "diagonal")]
    np.testing.assert_array_equal(*means)
    assert means[0].max() == 1.5 and means[0].min() == -2.0


def test_eval_loads_the_champion_and_the_mean(tmp_path):
    from framework.evaluate import load_saved_policy
    from framework.training import _mean_weights_path

    weights = str(tmp_path / "policy_weights.yaml")
    trained = _make("cmaes", weights, covariance="diagonal")
    _train_and_save(trained, weights)
    trained.save_mean(_mean_weights_path(weights))
    spec = types.SimpleNamespace(
        weights_file=weights, obs_spec=TMNF_OBS_SPEC, head_names=_HEADS, discrete_actions=None, game_name="tmnf"
    )
    obs = np.random.default_rng(0).standard_normal(TMNF_OBS_SPEC.dim).astype(np.float32)

    champion, _ = load_saved_policy(spec, "cmaes", {"covariance": "diagonal"}, None)
    mean, info = load_saved_policy(spec, "cmaes", {"covariance": "diagonal"}, "mean")

    np.testing.assert_allclose(champion(obs), trained(obs))
    assert info["model"] == "mean"
    np.testing.assert_allclose(mean._champion.to_flat(), trained._mean, rtol=1e-6)


def test_sc2_bc_writes_a_state_the_diagonal_run_loads(tmp_path):
    from games.sc2.replay_bc import fit_bc

    rng = np.random.default_rng(0)
    actions = np.zeros((20, 4), dtype=np.float32)
    actions[:, 0] = 2
    dataset = {"obs": rng.random((20, SC2_MINIGAME_OBS_SPEC.dim)).astype(np.float32), "actions": actions}
    weights = tmp_path / "policy_weights.yaml"

    policy, _ = fit_bc(dataset, SC2_MINIGAME_OBS_SPEC, target="sc2_cmaes", covariance="diagonal")
    policy._champion.save(str(weights))
    policy.save_trainer_state(trainer_state_path(str(weights)))

    assert _make("sc2_cmaes", weights, covariance="diagonal")._C.ndim == 1


# ---------------------------------------------------------------------------
# Grid search: from a top-level key to main.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["full", "diagonal"])
def test_top_level_grid_key_loads_through_the_saved_training_params(mode, tmp_path):
    from framework.evaluate import load_saved_policy
    from framework.training import _mean_weights_path

    adapter = types.SimpleNamespace(
        config_dir=os.path.join(_REPO_ROOT, "games", "car_racing", "config"),
        experiment_dir=lambda name, t, track: str(tmp_path / name),
        decorate_reward_cfg=lambda cfg, t, track: None,
    )
    training = {"n_sims": 1, "in_game_episode_s": 1.0, "policy_type": "cmaes", "covariance": mode}
    training["policy_params"] = {"population_size": 6}
    experiment_dir, weights, _ = _setup_experiment_dir(adapter, "run", training, {}, None)
    # The run itself, as _run_local and the distributed worker build it.
    trained = _make("cmaes", weights, **_build_policy_params(training))
    _train_and_save(trained, weights)
    trained.save_mean(_mean_weights_path(weights))

    with open(os.path.join(experiment_dir, "training_params.yaml")) as f:
        saved = yaml.safe_load(f)
    assert saved["policy_params"] == {"population_size": 6, "covariance": mode}
    assert saved["covariance"] == mode  # the top-level key stays too, with the same value
    assert training["policy_params"] == {"population_size": 6}  # the combo itself is untouched

    # main.py resume reads RunConfig; --eval and --eval-model mean read policy_params.
    resumed = _make("cmaes", weights, **RunConfig.from_training_params(saved).policy_params)
    # The full mode stores the upper triangle of C and mirrors it on load. The trained C
    # is symmetric only up to rounding (rank-mu term), so the mirrored triangle is what
    # must come back, bit for bit; the diagonal mode stores C as it is.
    stored = trained._C if mode == "diagonal" else np.triu(trained._C) + np.triu(trained._C, 1).T
    np.testing.assert_array_equal(resumed._C, stored)
    spec = types.SimpleNamespace(
        weights_file=weights, obs_spec=TMNF_OBS_SPEC, head_names=_HEADS, discrete_actions=None, game_name="tmnf"
    )
    for model in (None, "mean"):
        load_saved_policy(spec, "cmaes", saved["policy_params"], model)


# ---------------------------------------------------------------------------
# Training loop: workers
# ---------------------------------------------------------------------------


class _Env:
    """One step per episode; the reward depends on the action only."""

    def get_episode_time_limit(self):
        return None

    def set_episode_time_limit(self, seconds):
        pass

    def reset(self):
        return np.ones(TMNF_OBS_SPEC.dim, dtype=np.float32), {}

    def step(self, action):
        reward = -float(np.sum((np.asarray(action) - 0.2) ** 2))
        return np.ones(TMNF_OBS_SPEC.dim, dtype=np.float32), reward, True, False, {}

    def close(self):
        pass


def _make_env():
    return _Env()


def test_parallel_workers_give_the_result_of_one(tmp_path):
    def train(parallel: bool):
        policy = LinearCMAESPolicy(TMNF_OBS_SPEC, _HEADS, population_size=6, seed=0, covariance="diagonal")
        policy.initialize_random()
        evaluator = None
        if parallel:
            evaluator = ParallelEvaluator(
                n_workers=2,
                make_env_fn=_make_env,
                template_policy=policy._template,
                worker_start_stagger_s=0.0,
                worker_warmup_timeout_s=60.0,
                per_episode_timeout_s=60.0,
            )
        try:
            directory = tmp_path / str(parallel)
            directory.mkdir()
            _greedy_loop_cmaes(_Env(), policy, 3, str(directory / "w.yaml"), evaluator=evaluator)
        finally:
            if evaluator is not None:
                evaluator.close()
        return policy

    serial, parallel = train(False), train(True)

    assert serial._gen == parallel._gen == 3
    np.testing.assert_allclose(parallel._mean, serial._mean)
    np.testing.assert_allclose(parallel._C, serial._C)
    assert parallel.champion_reward == pytest.approx(serial.champion_reward)
