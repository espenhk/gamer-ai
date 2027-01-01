"""Generic (μ/μ_w, λ)-CMA-ES for reinforcement learning.

CMAESDistribution — pure-math CMA-ES distribution (Hansen 2016).
                    Operates on flat float64 parameter vectors; knows nothing
                    about observation spaces or policy representations.

CMAESPolicy       — wraps CMAESDistribution with a *policy_factory* callable
                    that converts flat vectors to evaluable policy objects.
                    Exposes the same interface as ``_greedy_loop_cmaes``
                    expects: ``sample_population()``, ``update_distribution()``,
                    ``save()``, ``save_trainer_state()``, ``load_trainer_state()``,
                    ``champion_reward``, ``sigma``, ``population_size``,
                    ``to_cfg()``.
"""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import yaml

from framework.action_head import action_head_names
from framework.fsio import atomic_path
from framework.obs_spec import ObsSpec
from framework.policies import (
    LINEAR_OUTPUT_KEYS,
    BasePolicy,
    WeightedLinearPolicy,
    _score_head_actions,
    check_continuous_action_compatible,
    check_linear_output,
    check_score_head_weights,
    register_policy,
    trainer_state_path,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")


def _physical_memory_bytes() -> int | None:
    """Installed RAM, or None where the platform does not say (Windows)."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return None


#: A cgroup v1 group without a limit reads as a number just under 2**63.
_CGROUP_NO_LIMIT = 2**60


def _cgroup_memory_limit_bytes(
    proc_cgroup: str = "/proc/self/cgroup", cgroup_root: str = "/sys/fs/cgroup"
) -> int | None:
    """The tightest cgroup memory limit on this process, or None if there is none.

    Follows the process's own path from *proc_cgroup*, for cgroup v1 and v2, and
    reads every level up to the mount point, because a parent's limit binds too
    (inside a container the own path may not exist and only the mount point
    does).  Missing and unreadable files are skipped, never raised on.
    """
    try:
        lines = Path(proc_cgroup).read_text().splitlines()
    except (OSError, ValueError):
        return None
    limits = []
    for line in lines:
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        hierarchy, controllers, path = fields
        if hierarchy == "0" and not controllers:
            mount, filename = Path(cgroup_root), "memory.max"
        elif "memory" in controllers.split(","):
            mount, filename = Path(cgroup_root) / "memory", "memory.limit_in_bytes"
        else:
            continue
        parts = [part for part in path.split("/") if part]
        if ".." in parts:
            parts = []
        for depth in range(len(parts), -1, -1):
            try:
                value = int(mount.joinpath(*parts[:depth], filename).read_text())
            except (OSError, ValueError):  # missing, unreadable, or "max"
                continue
            if 0 < value < _CGROUP_NO_LIMIT:
                limits.append(value)
    return min(limits, default=None)


def _memory_limit_bytes() -> int | None:
    """Installed RAM or the cgroup limit, whichever is lower; None if unknown."""
    known = [v for v in (_physical_memory_bytes(), _cgroup_memory_limit_bytes()) if v is not None]
    return min(known, default=None)


#: Peak memory of the full-covariance mode in float64 n×n matrices.  Between
#: updates C, B and C^-1/2 are held (3).  ``_update_eigen`` then adds, while the
#: old B and C^-1/2 are still alive, the symmetrised copy of C and ``eigh``'s
#: input copy, LAPACK work space (about 2) and output (7 in all), and builds the
#: new C^-1/2 from two temporaries.  Measured peak RSS over the interpreter's,
#: with sample, update, save and load: 8.2 matrices at n = 2,000 and 7.5 at
#: n = 3,000, falling with n as fixed overheads shrink.  9 leaves a margin.
_FULL_PEAK_MATRICES = 9


def _full_covariance_bytes(n: int) -> int:
    """Estimated peak memory of full-covariance CMA-ES over *n* weights."""
    return _FULL_PEAK_MATRICES * 8 * n * n


def _check_covariance_fits(n: int) -> None:
    """Refuse a search space whose full covariance cannot fit in memory."""
    needed = _full_covariance_bytes(n)
    limit = _memory_limit_bytes()
    if limit is not None and needed > limit:
        raise ValueError(
            f"CMA-ES over {n:,} weights needs {needed / 2**30:,.1f} GiB for its covariance matrices "
            f"and their updates, more than the {limit / 2**30:,.1f} GiB of memory this process may use. "
            "Set policy_params: {covariance: diagonal} (one variance per weight, memory linear in the "
            "weight count), or use fewer weights: a smaller observation preset, belief off, or (SC2) "
            "a fn_subset."
        )


#: Values of ``policy_params.covariance``.
COVARIANCE_MODES = ("full", "diagonal")


class CovarianceModeMismatch(ValueError):
    """A trainer state saved with one covariance mode was loaded with the other."""


# --------------------------------------------------------------------------- #
# CMAESDistribution                                                            #
# --------------------------------------------------------------------------- #


class CMAESDistribution:
    """(μ/μ_w, λ)-CMA-ES distribution over *n*-dimensional parameter vectors.

    Implements step-size adaptation via CSA and full covariance adaptation via
    the rank-1 + rank-μ update (Hansen 2016, Section 3).

    With ``covariance="diagonal"`` it is sep-CMA-ES (R. Ros and N. Hansen,
    "A Simple Modification in CMA-ES Achieving Linear Time and Space
    Complexity", PPSN X, 2008; INRIA RR-6498): C is held as its diagonal (one
    variance per weight), only the diagonal of the rank-1 + rank-μ update is
    applied (eq. 5'), and the learning rate is ``(n + 2) / 3`` times the
    paper's default ``c_cov`` (eq. 6, with ``mu_cov = mu_eff``), split into
    ``c1 = c_cov / mu_cov`` and ``cmu = c_cov * (1 - 1 / mu_cov)`` and capped at
    1.  The paper changes nothing else, so the mean, step-size and evolution
    path updates (and the ``h_sigma`` correction) are those of the full mode.
    Memory and time per update are linear in *n*; correlations between weights
    are not learned.

    Parameters
    ----------
    n :
        Dimensionality of the parameter space.
    population_size :
        λ — offspring sampled per generation.
    initial_sigma :
        Starting step size σ₀.
    seed :
        Optional RNG seed for reproducibility.
    covariance :
        ``"full"`` (default) or ``"diagonal"``.
    """

    def __init__(
        self,
        n: int,
        *,
        population_size: int = 20,
        initial_sigma: float = 0.3,
        seed: int | None = None,
        covariance: str = "full",
    ) -> None:
        if covariance not in COVARIANCE_MODES:
            raise ValueError(f"covariance must be one of {COVARIANCE_MODES}, got {covariance!r}")
        self._diagonal = covariance == "diagonal"
        self._n = int(n)
        if not self._diagonal:
            _check_covariance_fits(self._n)
        self._lam = int(population_size)

        mu = self._lam // 2
        self._mu = mu
        raw_w = np.array(
            [np.log(mu + 0.5) - np.log(i + 1) for i in range(mu)],
            dtype=np.float64,
        )
        self._weights = raw_w / raw_w.sum()
        self._mu_eff = 1.0 / float(np.sum(self._weights**2))

        # Step-size adaptation constants (Hansen 2016, S3)
        self._cs = (self._mu_eff + 2) / (n + self._mu_eff + 5)
        self._ds = 1 + 2 * max(0.0, float(np.sqrt((self._mu_eff - 1) / (n + 1))) - 1) + self._cs
        self._chin = float(np.sqrt(n) * (1 - 1.0 / (4 * n) + 1.0 / (21 * n**2)))

        # Covariance adaptation constants
        self._cc = (4 + self._mu_eff / n) / (n + 4 + 2 * self._mu_eff / n)
        self._c1 = 2.0 / ((n + 1.3) ** 2 + self._mu_eff)
        self._cmu = min(
            1.0 - self._c1,
            2.0 * (self._mu_eff - 2 + 1.0 / self._mu_eff) / ((n + 2) ** 2 + self._mu_eff),
        )
        if self._diagonal:
            mu_cov = self._mu_eff
            ccov_default = 2.0 / (mu_cov * (n + math.sqrt(2)) ** 2) + (1 - 1.0 / mu_cov) * min(
                1.0, (2 * mu_cov - 1) / ((n + 2) ** 2 + mu_cov)
            )
            ccov = min(1.0, (n + 2) / 3 * ccov_default)
            self._c1 = ccov / mu_cov
            self._cmu = ccov * (1 - 1.0 / mu_cov)

        self._rng = np.random.default_rng(seed)

        # Distribution state (float64 for numerical stability)
        self._mean = self._rng.standard_normal(n).astype(np.float64)
        self._sigma = float(initial_sigma)
        self._ps = np.zeros(n, dtype=np.float64)
        self._pc = np.zeros(n, dtype=np.float64)
        # Diagonal mode: _C is the vector of variances, _D the standard
        # deviations, and there is no rotation (_B) or _invsqrtC.
        self._C = np.ones(n, dtype=np.float64) if self._diagonal else np.eye(n, dtype=np.float64)
        self._B: Any = None if self._diagonal else np.eye(n, dtype=np.float64)
        self._D = np.ones(n, dtype=np.float64)
        self._invsqrtC: Any = None if self._diagonal else np.eye(n, dtype=np.float64)
        self._eigengen = 0
        self._gen = 0

        self._pop_xs: list[np.ndarray] = []
        self._pop_ys: list[np.ndarray] = []

    def initialize_random(self) -> None:
        """Set the search mean to zero (CMA-ES adapts scale via σ)."""
        self._mean = np.zeros(self._n, dtype=np.float64)
        logger.info("[CMAESDistribution] initialised with zero mean, sigma=%.3f", self._sigma)

    def _update_eigen(self) -> None:
        self._C = np.triu(self._C) + np.triu(self._C, 1).T
        eigvals, self._B = np.linalg.eigh(self._C)
        eigvals = np.maximum(eigvals, 1e-20)
        self._D = np.sqrt(eigvals)
        self._invsqrtC = self._B @ np.diag(1.0 / self._D) @ self._B.T
        self._eigengen = self._gen

    def sample(self) -> list[np.ndarray]:
        """Sample λ offspring from N(mean, σ² · C). Returns flat parameter vectors."""
        n = self._n
        if not self._diagonal and self._gen - self._eigengen >= max(1, self._lam // max(1, 10 * n)):
            self._update_eigen()

        self._pop_xs = []
        self._pop_ys = []
        for _ in range(self._lam):
            z = self._rng.standard_normal(n)
            y = self._D * z if self._diagonal else self._B @ (self._D * z)
            x = self._mean + self._sigma * y
            self._pop_xs.append(x)
            self._pop_ys.append(y)
        return list(self._pop_xs)

    def update(self, rewards: list[float]) -> tuple[float, int]:
        """Apply (μ/μ_w, λ)-CMA-ES update.

        Returns ``(best_r, best_idx)`` where ``best_r`` is the highest reward
        in this generation and ``best_idx`` is that offspring's index in the
        population list returned by the preceding ``sample()`` call.
        """
        if len(rewards) != self._lam:
            raise ValueError(f"Expected {self._lam} rewards, got {len(rewards)}")
        if len(self._pop_xs) != self._lam or len(self._pop_ys) != self._lam:
            raise RuntimeError(
                "update() called before a matching sample(). "
                f"Expected {self._lam} samples in _pop_xs/_pop_ys, "
                f"got {len(self._pop_xs)}/{len(self._pop_ys)}. "
                "Call sample() first."
            )
        n = self._n
        order = np.argsort(rewards)[::-1]

        best_idx = int(order[0])
        best_r = float(rewards[best_idx])

        elite_ys = np.stack([self._pop_ys[order[i]] for i in range(self._mu)])
        step = np.einsum("i,ij->j", self._weights, elite_ys)

        self._mean = self._mean + self._sigma * step

        ps_scale = float(np.sqrt(self._cs * (2 - self._cs) * self._mu_eff))
        whitened = step / self._D if self._diagonal else self._invsqrtC @ step
        self._ps = (1 - self._cs) * self._ps + ps_scale * whitened

        ps_norm = float(np.linalg.norm(self._ps))
        self._sigma = float(
            np.clip(
                self._sigma * np.exp((self._cs / self._ds) * (ps_norm / self._chin - 1)),
                1e-10,
                1e6,
            )
        )

        ps_norm_normed = ps_norm / float(np.sqrt(1 - (1 - self._cs) ** (2 * (self._gen + 1))))
        h_sigma = 1.0 if ps_norm_normed < (1.4 + 2.0 / (n + 1)) * self._chin else 0.0
        pc_scale = float(np.sqrt(self._cc * (2 - self._cc) * self._mu_eff))
        self._pc = (1 - self._cc) * self._pc + h_sigma * pc_scale * step

        delta_h = (1 - h_sigma) * self._cc * (2 - self._cc)
        if self._diagonal:
            rank1 = self._pc * self._pc
            rank_mu = self._weights @ (elite_ys * elite_ys)
        else:
            rank1 = np.outer(self._pc, self._pc)
            rank_mu = np.einsum("i,ij,ik->jk", self._weights, elite_ys, elite_ys)
        self._C = (1 - self._c1 - self._cmu) * self._C + self._c1 * (rank1 + delta_h * self._C) + self._cmu * rank_mu
        if self._diagonal:
            self._C = np.maximum(self._C, 1e-20)
            self._D = np.sqrt(self._C)

        self._gen += 1
        return best_r, best_idx

    def save_state(self, path: str) -> None:
        """Persist the distribution state to a compressed .npz file.

        ``B``, ``D`` and ``invsqrtC`` follow from ``C``, and ``C`` is symmetric,
        so only its upper triangle is stored (``C_triu``, row-major).  The
        diagonal mode stores its variances as ``C_diag``.
        """
        cov = {"C_diag": self._C} if self._diagonal else {"C_triu": self._C[np.tri(self._n, dtype=bool).T]}
        with atomic_path(path) as tmp:
            np.savez_compressed(
                tmp,
                mean=self._mean,
                sigma=np.float64(self._sigma),
                **cov,
                ps=self._ps,
                pc=self._pc,
                gen=np.int64(self._gen),
                n=np.int64(self._n),
            )

    def load_state(self, path: str) -> None:
        """Restore distribution state from an .npz file.

        The eigendecomposition is recomputed from the saved ``C`` and counts as
        current.  This changes no samples unless ``sample()`` would have kept a
        stale one, which needs ``population_size >= 20 * n``.  The RNG state is
        not saved, so a resumed run draws different samples in any case.

        Files that hold the full ``C``, ``B``, ``D`` and ``invsqrtC`` (the old
        format) still load as saved.

        Raises ValueError if the saved dimension does not match, and its subclass
        :class:`CovarianceModeMismatch` if the state was saved with the other
        covariance mode.
        """
        with np.load(path) as data:
            n_saved = int(data["n"])
            other_keys = ("C_triu", "C") if self._diagonal else ("C_diag",)
            if any(key in data.files for key in other_keys):
                saved, current = ("full", "diagonal") if self._diagonal else ("diagonal", "full")
                raise CovarianceModeMismatch(
                    f"{path} was saved with covariance: {saved}, but this run has covariance: {current}. "
                    f"Make the config match the saved state: set covariance: {saved} under policy_params in "
                    "the experiment's training_params.yaml. Only as a last resort delete that file: this "
                    "discards the trained distribution, and the next run starts a fresh one from the "
                    "champion weights."
                )
            if n_saved != self._n:
                raise ValueError(
                    f"CMAESDistribution: state dimension mismatch — "
                    f"saved n={n_saved}, current n={self._n}. "
                    f"Use --re-initialize to restart from scratch."
                )
            self._mean = data["mean"].astype(np.float64)
            self._sigma = float(data["sigma"])
            self._ps = data["ps"].astype(np.float64)
            self._pc = data["pc"].astype(np.float64)
            self._gen = int(data["gen"])
            if self._diagonal:
                self._C = data["C_diag"].astype(np.float64)
                self._D = np.sqrt(self._C)
            elif "C_triu" in data.files:
                self._C = np.zeros((self._n, self._n), dtype=np.float64)
                self._C[np.tri(self._n, dtype=bool).T] = data["C_triu"]
                self._update_eigen()  # mirrors the triangle; sets B, D, invsqrtC, _eigengen
            else:
                self._C = data["C"].astype(np.float64)
                self._B = data["B"].astype(np.float64)
                self._D = data["D"].astype(np.float64)
                self._invsqrtC = data["invsqrtC"].astype(np.float64)


# --------------------------------------------------------------------------- #
# CMAESPolicy                                                                  #
# --------------------------------------------------------------------------- #


class CMAESPolicy(BasePolicy):
    """(μ/μ_w, λ)-CMA-ES wrapped as a policy compatible with ``_greedy_loop_cmaes``.

    The parameter space is a flat float64 vector of length *n_params*.
    A *policy_factory* converts each sampled vector to an evaluable policy
    object (e.g. a ``WeightedLinearPolicy`` for TMNF or an
    ``SC2MultiHeadLinearPolicy`` for SC2).

    All CMA-ES distribution state is stored in the wrapped
    :class:`CMAESDistribution` instance; the delegating properties below
    expose it so downstream test and analytics code can access it unchanged.

    Parameters
    ----------
    obs_spec :
        Observation spec of the target environment (passed through to
        ``policy_factory``).
    policy_factory :
        Callable ``(flat: np.ndarray, obs_spec: ObsSpec) -> policy`` that
        builds an evaluable policy from a parameter vector.
    n_params :
        Dimensionality of the flat parameter vector.
    population_size :
        λ — offspring sampled per generation (default 20).
    initial_sigma :
        Starting step size σ₀ (default 0.3).
    eval_episodes :
        Episodes to average per individual (default 1).
    seed :
        Optional RNG seed.
    covariance :
        ``"full"`` (default) or ``"diagonal"`` (sep-CMA-ES), see
        :class:`CMAESDistribution`.
    """

    def __init__(
        self,
        obs_spec: ObsSpec,
        policy_factory: Callable[[np.ndarray, ObsSpec], Any],
        n_params: int,
        *,
        population_size: int = 20,
        initial_sigma: float = 0.3,
        eval_episodes: int = 1,
        seed: int | None = None,
        covariance: str = "full",
    ) -> None:
        self._obs_spec = obs_spec
        self._policy_factory = policy_factory
        self._eval_episodes = max(1, int(eval_episodes))
        self._dist = CMAESDistribution(
            n_params,
            population_size=population_size,
            initial_sigma=initial_sigma,
            seed=seed,
            covariance=covariance,
        )

        self._champion = None
        self._champion_reward = float("-inf")

    # ------------------------------------------------------------------
    # Delegating properties — expose distribution internals for tests /
    # analytics that inspect policy._mean, policy._C, etc.
    # ------------------------------------------------------------------

    @property
    def _n(self) -> int:
        return self._dist._n

    @property
    def _lam(self) -> int:
        return self._dist._lam

    @property
    def _mu(self) -> int:
        return self._dist._mu

    @property
    def _weights(self) -> np.ndarray:
        return self._dist._weights

    @property
    def _mean(self) -> np.ndarray:
        return self._dist._mean

    @property
    def _sigma(self) -> float:
        return self._dist._sigma

    @property
    def _C(self) -> np.ndarray:
        return self._dist._C

    @property
    def _B(self) -> np.ndarray | None:
        return self._dist._B

    @property
    def _D(self) -> np.ndarray:
        return self._dist._D

    @property
    def _invsqrtC(self) -> np.ndarray | None:
        return self._dist._invsqrtC

    @property
    def _ps(self) -> np.ndarray:
        return self._dist._ps

    @property
    def _pc(self) -> np.ndarray:
        return self._dist._pc

    @property
    def _gen(self) -> int:
        return self._dist._gen

    @property
    def _pop_xs(self) -> list:
        return self._dist._pop_xs

    @property
    def _pop_ys(self) -> list:
        return self._dist._pop_ys

    # ------------------------------------------------------------------
    # _greedy_loop_cmaes interface
    # ------------------------------------------------------------------

    @property
    def population_size(self) -> int:
        return self._dist._lam

    @property
    def champion_reward(self) -> float:
        return self._champion_reward

    @property
    def sigma(self) -> float:
        return self._dist._sigma

    def initialize_random(self) -> None:
        """Seed the search mean at zero."""
        self._dist.initialize_random()

    def initialize_from_champion(self, champion: Any) -> None:
        """Seed the search mean from an existing champion's flat weight vector."""
        self._champion = champion

        seeded_reward: float | None = None
        for attr_name in ("champion_reward", "reward"):
            reward_value = getattr(champion, attr_name, None)
            if reward_value is not None:
                try:
                    seeded_reward = float(reward_value)
                except (TypeError, ValueError):
                    seeded_reward = None
                else:
                    if math.isfinite(seeded_reward):
                        break
                    seeded_reward = None

        if seeded_reward is None and math.isfinite(self._champion_reward):
            seeded_reward = float(self._champion_reward)

        self._champion_reward = seeded_reward if seeded_reward is not None else float("-inf")
        self._dist._mean = champion.to_flat().astype(np.float64)
        logger.info(
            "[CMAESPolicy] seeded mean from champion%s",
            "" if seeded_reward is None else f" (baseline reward={self._champion_reward:.6f})",
        )

    def sample_population(self) -> list:
        """Sample λ offspring. Returns a list of policy objects."""
        xs = self._dist.sample()
        return [self._policy_factory(x, self._obs_spec) for x in xs]

    def update_distribution(self, rewards: list[float]) -> bool:
        """Apply (μ/μ_w, λ)-CMA-ES update. Returns True if champion improved."""
        best_r, best_idx = self._dist.update(rewards)

        improved = False
        if best_r > self._champion_reward:
            self._champion_reward = best_r
            self._champion = self._policy_factory(self._dist._pop_xs[best_idx], self._obs_spec)
            improved = True

        return improved

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if self._champion is None:
            raise RuntimeError(
                "CMAESPolicy: no champion yet — call sample_population() and "
                "update_distribution() for at least one generation first."
            )
        return self._champion(obs)

    def to_cfg(self) -> dict:
        return {
            "policy_type": "cmaes",
            "population_size": self._dist._lam,
            "sigma": float(self._dist._sigma),
            "n_params": self._dist._n,
            "eval_episodes": self._eval_episodes,
            "champion_reward": float(self._champion_reward),
            **self._covariance_cfg(),
        }

    def _covariance_cfg(self) -> dict:
        """``to_cfg`` entry for a non-default covariance mode."""
        return {"covariance": "diagonal"} if self._dist._diagonal else {}

    def save(self, path: str) -> None:
        """Save champion weights (must implement save())."""
        if self._champion is not None and hasattr(self._champion, "save"):
            self._champion.save(path)

    def save_mean(self, path: str) -> None:
        """Save the distribution mean as a policy in the champion's format.

        The mean averages out the luck of single candidates and can beat the
        champion on fresh episodes.
        """
        mean_policy = self._policy_factory(self._dist._mean.copy(), self._obs_spec)
        if hasattr(mean_policy, "save"):
            mean_policy.save(path)

    def save_trainer_state(self, path: str) -> None:
        """Persist full CMA-ES distribution state to an .npz file."""
        self._dist.save_state(path)
        logger.debug("[CMAESPolicy] trainer state saved → %s", path)

    def load_trainer_state(self, path: str) -> None:
        """Restore CMA-ES distribution state from an .npz file.

        Raises ValueError if the saved dimension or covariance mode does not match.
        """
        self._dist.load_state(path)
        logger.info(
            "[CMAESPolicy] trainer state loaded from %s (gen=%d, sigma=%.4f)", path, self._dist._gen, self._dist._sigma
        )


# ---------------------------------------------------------------------------
# Registered policy type (the generic algorithm bound to a game's GameSpec)
# ---------------------------------------------------------------------------


@register_policy
class LinearCMAESPolicy(CMAESPolicy):
    """``cmaes``: CMA-ES over the weights of a WeightedLinearPolicy.

    Inheriting from CMAESPolicy ensures the constructed instance carries
    LOOP_TYPE='cmaes' so train_rl dispatches to _greedy_loop_cmaes correctly.
    """

    POLICY_TYPE = "cmaes"
    LOOP_TYPE = "cmaes"
    VALID_POLICY_PARAMS = frozenset(
        {
            "population_size",
            "initial_sigma",
            "eval_episodes",
            "initial_accel_bias",
            "initial_brake_bias",
            "covariance",
            *LINEAR_OUTPUT_KEYS,
        }
    )

    @classmethod
    def compatible_with(cls, game_name: str) -> tuple[bool, str | None]:
        return check_continuous_action_compatible(game_name, cls.POLICY_TYPE)

    def __init__(
        self,
        obs_spec,
        head_names: list,
        population_size: int = 20,
        initial_sigma: float = 0.3,
        eval_episodes: int = 1,
        seed=None,
        bias_term: bool = False,
        proportional_pedals: bool = False,
        initial_accel_bias: float = 0.0,
        initial_brake_bias: float = 0.0,
        covariance: str = "full",
        actions: np.ndarray | None = None,
    ) -> None:
        _heads = list(head_names) if actions is None else action_head_names(actions)
        flags = {"bias_term": bool(bias_term), "proportional_pedals": bool(proportional_pedals)}
        if (initial_accel_bias or initial_brake_bias) and not (bias_term and len(_heads) == 3 and actions is None):
            raise ValueError("initial_accel_bias / initial_brake_bias need bias_term: true and steer/accel/brake heads")

        def _factory(flat: np.ndarray, spec) -> WeightedLinearPolicy:
            return WeightedLinearPolicy.from_cfg({}, spec, _heads, actions=actions, **flags).with_flat(flat)

        template = WeightedLinearPolicy.from_cfg({}, obs_spec, _heads, actions=actions, **flags)
        n_params = len(template.to_flat())
        super().__init__(
            obs_spec,
            _factory,
            n_params,
            population_size=population_size,
            initial_sigma=initial_sigma,
            eval_episodes=eval_episodes,
            seed=seed,
            covariance=covariance,
        )
        # Picklable stand-in that parallel evaluation rebuilds candidates from.
        self._template = template
        self._initial_bias = {1: float(initial_accel_bias), 2: float(initial_brake_bias)}

    def initialize_random(self) -> None:
        """Zero search mean, except the pedal biases when configured."""
        super().initialize_random()
        head_len = self._n // len(self._template._head_names)
        for head, value in self._initial_bias.items():
            if value:  # the bias is the last weight of its head
                self._dist._mean[(head + 1) * head_len - 1] = value
                logger.info("[CMAESPolicy] initial mean: head %d bias = %+.2f", head, value)

    def to_cfg(self) -> dict:
        cfg = super().to_cfg()
        cfg["policy_type"] = "cmaes"
        return cfg

    @classmethod
    def _construct_or_resume(
        cls, *, obs_spec, head_names, discrete_actions, weights_file, policy_params, re_initialize
    ):
        pp = policy_params
        actions = _score_head_actions(discrete_actions, pp)
        _heads = list(head_names) if actions is None else action_head_names(actions)
        policy = cls(
            obs_spec=obs_spec,
            head_names=_heads,
            population_size=pp.get("population_size", 20),
            initial_sigma=pp.get("initial_sigma", 0.3),
            eval_episodes=pp.get("eval_episodes", 1),
            bias_term=pp.get("bias_term", False),
            proportional_pedals=pp.get("proportional_pedals", False),
            initial_accel_bias=pp.get("initial_accel_bias", 0.0),
            initial_brake_bias=pp.get("initial_brake_bias", 0.0),
            covariance=pp.get("covariance") or "full",
            actions=actions,
        )
        if os.path.exists(weights_file) and not re_initialize:
            with open(weights_file) as _f:
                cfg = yaml.safe_load(_f) or {}
            flags = {k: bool(pp.get(k, False)) for k in LINEAR_OUTPUT_KEYS}
            check_linear_output(cfg, **flags, source=weights_file)
            if actions is not None:
                check_score_head_weights(cfg, _heads, weights_file)
            champion = WeightedLinearPolicy.from_cfg(cfg, obs_spec, _heads, actions=actions, **flags)
            policy.initialize_from_champion(champion)
            ts = trainer_state_path(weights_file)
            if os.path.exists(ts):
                try:
                    policy.load_trainer_state(ts)
                    logger.info("[CMAESPolicy] loaded trainer state from %s", ts)
                except CovarianceModeMismatch:
                    raise  # going on would overwrite the saved distribution
                except (ValueError, KeyError) as exc:
                    logger.warning(
                        "[CMAESPolicy] could not load trainer state from %s — %s; "
                        "continuing with champion weights and default distribution.",
                        ts,
                        exc,
                    )
        else:
            policy.initialize_random()
        return policy
