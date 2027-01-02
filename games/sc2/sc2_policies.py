"""SC2-specific policy classes.

SC2MultiHeadLinearPolicy
    Multi-output linear policy for SC2.  Two weight matrices are maintained:

    * **fn_idx head** — shape ``(len(fn_ids), obs_dim)`` → one score per
      function ID in the configured ``fn_subset`` (all ``N_FUNCTION_IDS`` by
      default).  ``argmax`` gives the selected function.
    * **spatial head** — shape ``(2, obs_dim)`` → two scalar scores fed
      through a sigmoid to produce continuous ``(x, y) ∈ [0, 1]²`` screen
      coordinates (issue #122).  Continuous output lets the policy target
      arbitrary screen pixels rather than collapsing onto a fixed grid.

    The resulting action is a 4-vector ``[fn_idx, x, y, 0]`` compatible with
    :data:`games.sc2.actions.DISCRETE_ACTIONS` and the ``SC2Env`` action space.

    YAML serialisation uses one ``{head}_{row}_weights`` key per matrix row so
    that the base-class ``GeneticPolicy._crossover`` works without modification
    (every key ends with ``_weights`` and maps to a ``{obs_name: float}`` dict).

SC2GeneticPolicy
    Thin subclass of ``framework.policies.GeneticPolicy`` that substitutes
    ``SC2MultiHeadLinearPolicy`` as the individual type.  All evolutionary
    mechanics (crossover, mutation, elite selection) are unchanged.

    Register as ``sc2_genetic`` in the training factory.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any

import numpy as np
import yaml

from framework.cmaes import CMAESPolicy as _FrameworkCMAES
from framework.cmaes import CovarianceModeMismatch
from framework.dqn import DQNPolicy as _FrameworkDQN
from framework.fsio import atomic_path
from framework.lstm import LSTMEvolutionPolicy as _FrameworkLSTMEvo
from framework.obs_spec import ObsSpec
from framework.policies import (
    BasePolicy,
    GeneticPolicy,
    is_clone_trainer_state,
    register_policy,
    trainer_state_path,
    warn_unmarked_clone,
)
from framework.reinforce import (
    TwoHeadREINFORCEPolicy as _FrameworkTwoHeadREINFORCE,
)
from games.sc2.actions import (
    ACTION_CATEGORIES,
    ALL_FUNCTION_NAMES,
    CATEGORY_NAMES,
    DISCRETE_ACTIONS,
    EXTRA_FUNCTION_IDS,
    FUNCTION_IDS,
    MOVE_TARGET_FUNCTION_IDS,
    N_CATEGORIES,
    SLOT_FUNCTION_IDS,
    SPATIAL_FN_IDS,
    SPREAD_LINE_FN_IDX,
    TARGET_FUNCTION_IDS,
    build_available_actions_mask,
    fn_ids_for_race,
    resolve_fn_subset,
)
from games.sc2.obs_spec import SC2_MINIGAME_OBS_SPEC
from games.sc2.per_unit import POLICY_ORDERS, SC2PerUnitPolicy, is_per_unit_spec, reference_weights

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants derived from the action definitions
# ---------------------------------------------------------------------------

#: Number of function IDs exposed by the SC2 action set.
N_FUNCTION_IDS: int = len(FUNCTION_IDS)

#: The ``fn_subset: all`` default, which leaves the slot selections out.
_BASE_FN_IDS: tuple[int, ...] = tuple(sorted(FUNCTION_IDS))

#: Number of rows in the spatial (x, y) sigmoid head.
N_SPATIAL_ROWS: int = 2

#: Backwards-compat alias — pre-#122 code referred to the old 9-cell grid as
#: ``N_GRID_CELLS``.  After issue #122 the spatial head emits continuous
#: ``(x, y)`` coordinates instead, so this is now the size of the new
#: 2-row spatial weight matrix.  Kept under the historic name so external
#: imports continue to work.
N_GRID_CELLS: int = N_SPATIAL_ROWS

#: Head-name prefixes — one row per output neuron stored as a separate YAML key.
_FN_HEAD_NAMES: list[str] = [f"fn_idx_{i}" for i in range(N_FUNCTION_IDS)]
_SPATIAL_HEAD_NAMES: list[str] = ["x", "y"]
_ALL_ROW_NAMES: list[str] = _FN_HEAD_NAMES + _SPATIAL_HEAD_NAMES
_FN_ROW_KEY = re.compile(r"fn_idx_(\d+)_weights")

# Head names for SC2HierarchicalLinearPolicy (issue #388).
_META_HEAD_NAMES: list[str] = [f"meta_{i}" for i in range(N_CATEGORIES)]
_QUEUE_HEAD_NAME: str = "queue"
_ALL_HIERARCHICAL_ROW_NAMES: list[str] = _META_HEAD_NAMES + _FN_HEAD_NAMES + _SPATIAL_HEAD_NAMES + [_QUEUE_HEAD_NAME]
#: Number of queue output rows (one sigmoid logit).
N_QUEUE_ROWS: int = 1


def _sigmoid(x: float) -> float:
    """Stable scalar sigmoid."""
    return 1.0 / (1.0 + float(np.exp(-np.clip(x, -20.0, 20.0))))


def _fn_row_mask(fn_ids: tuple[int, ...], race_fn_ids: frozenset[int], available: set[int] | None) -> np.ndarray:
    """One bool per fn-head row: allowed for the race and currently available.

    The opt-in actions belong to every race.
    """
    return np.array(
        [(i in race_fn_ids or i in EXTRA_FUNCTION_IDS) and (available is None or i in available) for i in fn_ids],
        dtype=bool,
    )


_MOVE_SCREEN_FN_IDX = next(i for i, name in FUNCTION_IDS.items() if name == "Move_screen")
#: Who wins a tie against ``no_op``, best first; then the lowest other id.
_TIE_PREFERENCE: tuple[int, ...] = (min(MOVE_TARGET_FUNCTION_IDS), _MOVE_SCREEN_FN_IDX)


def _pick_fn_idx(fn_ids: tuple[int, ...], scores: np.ndarray) -> int:
    """The fn_idx with the highest score; an exact tie never goes to ``no_op``.

    All-zero weights (CMA-ES's initial mean) tie every row, and plain argmax
    would then play ``no_op`` for ever (issue #667).  Masked rows are ``-inf``.
    """
    best = int(np.argmax(scores))
    if fn_ids[best] != 0:
        return fn_ids[best]
    tied = [fn_ids[k] for k in np.flatnonzero(scores == scores[best]) if fn_ids[k] != 0]
    if not tied:
        return 0
    return next((i for i in _TIE_PREFERENCE if i in tied), tied[0])


def _available_from_info(info: dict | None) -> set[int] | None:
    """The fn_idx values usable this step, or None when the info does not say."""
    info = info or {}
    available = info.get("available_fn_ids")
    if available is None:
        return None
    extra = set()
    for key in ("available_slot_fn_ids", "available_target_fn_ids", "available_spread_fn_ids"):
        extra |= set(info.get(key) or ())
    return set(available) | extra


def _check_slot_spec(fn_ids: tuple[int, ...], obs_spec: ObsSpec) -> None:
    """Reject opt-in actions whose observation inputs the preset lacks."""
    if set(fn_ids) & SLOT_FUNCTION_IDS.keys() and "own_0_count" not in obs_spec.names:
        raise ValueError(
            "fn_subset contains select_slot_* actions, which need own-unit slots in the observation. "
            "Set obs_spec_preset: move_attack_split."
        )
    if set(fn_ids) & TARGET_FUNCTION_IDS.keys() and "own_0_busy" not in obs_spec.names:
        raise ValueError(
            "fn_subset contains move_target_* / attack_target_* actions, which need targets ranked from the "
            "selection. Set obs_spec_preset: move_attack_targets."
        )
    if SPREAD_LINE_FN_IDX in fn_ids and "spread_unplaced" not in obs_spec.names:
        raise ValueError("fn_subset contains spread_line. Set obs_spec_preset: move_attack_spread.")


def _check_per_unit_params(is_per_unit: bool, fn_subset: Any, initial_fn_bias: Any, initial_weights: Any) -> None:
    """The per-unit policy has orders, not functions: reject keys of the other action head."""
    if not is_per_unit:
        if initial_weights is not None:
            raise ValueError("initial_weights is only used with obs_spec_preset: per_unit.")
    elif fn_subset is not None or initial_fn_bias:
        raise ValueError(
            "obs_spec_preset per_unit has per-unit orders, not functions: remove fn_subset and initial_fn_bias "
            "(initial_weights sets the start)."
        )


def _check_fn_rows(cfg: dict, fn_ids: tuple[int, ...]) -> None:
    """Raise if a weights dict was saved for a different function subset.

    With all functions configured, files without a ``fn_subset`` key load as
    before (missing rows default to zero).
    """
    saved = cfg.get("fn_subset")
    if saved is not None:
        found = resolve_fn_subset(saved)
    elif fn_ids != _BASE_FN_IDS:
        found = tuple(sorted(int(m.group(1)) for m in map(_FN_ROW_KEY.fullmatch, cfg) if m))
    else:
        return
    if found != fn_ids:
        raise ValueError(
            f"saved weights have {len(found)} function rows ({_fmt_ids(found)}) but the configured "
            f"fn_subset has {len(fn_ids)} ({_fmt_ids(fn_ids)}). Set policy_params.fn_subset to match "
            "the weights, or retrain with --re-initialize."
        )


def _fmt_ids(fn_ids: tuple[int, ...]) -> str:
    return "all" if fn_ids == _BASE_FN_IDS else f"ids {list(fn_ids[:12])}{' ...' if len(fn_ids) > 12 else ''}"


def _check_race_subset(fn_ids: tuple[int, ...], race: str) -> None:
    """Reject a subset that leaves the race nothing but ``no_op`` to do."""
    if not (set(fn_ids) & (fn_ids_for_race(race) | EXTRA_FUNCTION_IDS.keys())) - {0}:
        raise ValueError(
            f"fn_subset ({_fmt_ids(fn_ids)}) has no function besides no_op for agent_race {race!r}; "
            "the policy could only ever emit no_op."
        )


def _check_champion_subset(champion: Any, fn_ids: tuple[int, ...]) -> None:
    """Reject seeding from a champion whose action head covers other functions."""
    found = getattr(champion, "_fn_ids", None)
    if found is not None and found != fn_ids:
        raise ValueError(
            f"champion covers {_fmt_ids(found)} but the configured fn_subset is {_fmt_ids(fn_ids)}; they must match."
        )


#: Observation input that is always 1 (``no_op`` is always available), so a
#: weight on it is a bias.  Only the presets with ``available_fn_*`` have it.
_CONSTANT_INPUT = "available_fn_0"


def _prior_weights(value: Any, fn_ids: tuple[int, ...], obs_spec: ObsSpec, race: str) -> np.ndarray | None:
    """Fn-head weights holding ``initial_fn_bias`` and zeros elsewhere; None when unset."""
    if value is None or value == {}:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"initial_fn_bias must map function names to numbers, got {value!r}.")
    if _CONSTANT_INPUT not in obs_spec.names:
        raise ValueError(
            f"initial_fn_bias needs the constant input {_CONSTANT_INPUT}, which this observation preset lacks. "
            "Set obs_spec_preset to move_attack, move_attack_split, move_attack_targets, move_attack_spread or rich."
        )
    by_name = {name: fn_idx for fn_idx, name in ALL_FUNCTION_NAMES.items()}
    race_fn_ids = fn_ids_for_race(race) | EXTRA_FUNCTION_IDS.keys()
    weights = np.zeros((len(fn_ids), obs_spec.dim), dtype=np.float32)
    for name, bias in value.items():
        fn_idx = by_name.get(name, name)
        if fn_idx not in fn_ids or fn_idx not in race_fn_ids:
            raise ValueError(
                f"initial_fn_bias entry {name!r} is not a function of the configured fn_subset "
                f"({_fmt_ids(fn_ids)}) usable by agent_race {race!r}."
            )
        if isinstance(bias, bool) or not isinstance(bias, (int, float)) or not np.isfinite(bias):
            raise ValueError(f"initial_fn_bias[{name!r}] must be a finite number, got {bias!r}.")
        weights[fn_ids.index(fn_idx), obs_spec.names.index(_CONSTANT_INPUT)] = bias
    return weights


# ---------------------------------------------------------------------------
# Weights files of another format
# ---------------------------------------------------------------------------


def _refuse_weights(path: str, cfg: Any, policy_type: str) -> None:
    saved = cfg.get("policy_type") if isinstance(cfg, dict) else None
    found = f"weights of policy_type {saved!r}" if saved else "no weights in a format it knows"
    raise ValueError(
        f"{path} holds {found}, which a {policy_type!r} run cannot load. Set policy_type to match the file, "
        "use another experiment name, or pass --re-initialize (the file is moved into discarded/)."
    )


def _check_linear_file(cfg: Any, path: str) -> None:
    """Raise unless *cfg* is a linear champion; reading another format gave all-zero weights (issue #645).

    One says so in ``policy_type``, or has no ``policy_type`` and holds function rows (as ``save`` writes).
    """
    saved = cfg.get("policy_type") if isinstance(cfg, dict) else None
    rows = (
        isinstance(cfg, dict)
        and any(key.startswith("fn_idx_") for key in cfg)
        and not any(f"{name}_weights" in cfg for name in _META_HEAD_NAMES)
    )
    if not (saved in ("sc2_genetic", "sc2_cmaes") or (saved is None and rows)):
        _refuse_weights(path, cfg, "sc2_genetic / sc2_cmaes")


def _check_typed_file(cfg: Any, path: str, policy_type: str) -> None:
    """Raise unless *cfg* was saved by a *policy_type* policy."""
    if not (isinstance(cfg, dict) and cfg.get("policy_type") == policy_type):
        _refuse_weights(path, cfg, policy_type)


# ---------------------------------------------------------------------------
# SC2MultiHeadLinearPolicy
# ---------------------------------------------------------------------------


class SC2MultiHeadLinearPolicy:
    """Multi-head linear policy for StarCraft 2.

    Parameters
    ----------
    obs_spec :
        Observation spec describing feature names and normalisation scales.
    fn_weights :
        Weight matrix of shape ``(len(fn_ids), obs_dim)``.  If *None* a
        random initialisation is used.
    spatial_weights :
        Weight matrix of shape ``(N_SPATIAL_ROWS, obs_dim)`` whose rows are
        the linear-projection coefficients for ``x`` and ``y`` respectively.
        If *None* a random initialisation is used.
    race :
        Agent race (``"terran"``, ``"protoss"``, ``"zerg"``, or
        ``"random"``).  fn_ids outside the race's applicable set are
        permanently masked to ``-inf`` so the policy never selects them.
        Defaults to ``"random"`` (all fn_ids enabled).
    fn_ids :
        Function ids the fn_idx head covers: ``None`` (all), a preset name or
        a list (see :func:`games.sc2.actions.resolve_fn_subset`).  Rows of
        ``fn_weights`` follow the ids in ascending order.
    """

    def __init__(
        self,
        obs_spec: ObsSpec,
        fn_weights: np.ndarray | None = None,
        spatial_weights: np.ndarray | None = None,
        race: str = "random",
        fn_ids: Any = None,
    ) -> None:
        self._obs_spec = obs_spec
        obs_dim = obs_spec.dim
        rng = np.random.default_rng()
        self._fn_ids: tuple[int, ...] = resolve_fn_subset(fn_ids)
        _check_slot_spec(self._fn_ids, obs_spec)

        if fn_weights is not None and fn_weights.shape != (len(self._fn_ids), obs_dim):
            raise ValueError(
                f"fn_weights shape {fn_weights.shape} does not match the configured fn_subset "
                f"({len(self._fn_ids)} functions x {obs_dim} observations)."
            )
        self._fn_weights: np.ndarray = (
            fn_weights.astype(np.float32)
            if fn_weights is not None
            else rng.standard_normal((len(self._fn_ids), obs_dim)).astype(np.float32)
        )
        self._sp_weights: np.ndarray = (
            spatial_weights.astype(np.float32)
            if spatial_weights is not None
            else rng.standard_normal((N_SPATIAL_ROWS, obs_dim)).astype(np.float32)
        )

        # Permanent race mask — fn_ids outside the race's applicable set are
        # always masked, regardless of what PySC2 reports as available.
        self._race: str = race
        self._race_fn_ids: frozenset[int] = fn_ids_for_race(race)

        # Per-step cache of fn_ids from the most recent on_episode_start() /
        # update() call.  None means all functions are available.
        self._available_fn_ids: set[int] | None = None

    @property
    def uses_slot_actions(self) -> bool:
        """True when the fn head has opt-in rows (``select_slot_*``, ``*_target_*``, ``spread_line``).

        Their availability changes during a game, so ``--play`` refreshes the mask.
        """
        return bool(set(self._fn_ids) & EXTRA_FUNCTION_IDS.keys())

    # ------------------------------------------------------------------
    # Callable interface
    # ------------------------------------------------------------------

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        """Select action given observation.

        Unavailable function IDs (cached from the previous ``update()`` call
        or from ``on_episode_start()``) are masked to ``-inf`` before taking
        the ``argmax``, so the policy never emits an action that the SC2
        client would have to substitute with ``no_op`` or ``select_army``.

        Returns
        -------
        np.ndarray
            4-vector ``[fn_idx, x, y, 0]`` compatible with ``SC2Env``.  ``x``
            and ``y`` are continuous in ``[0, 1]`` (sigmoid-encoded), so the
            policy can target arbitrary screen pixels.
        """
        return self._act(obs, self._race_fn_ids, self._available_fn_ids)

    def _act(self, obs: np.ndarray, race_fn_ids: frozenset[int], available: set[int] | None) -> np.ndarray:
        """Masked argmax over the fn head plus the sigmoid spatial head."""
        norm_obs = obs / self._obs_spec.scales
        fn_scores = self._fn_weights @ norm_obs  # (len(self._fn_ids),)
        sp_scores = self._sp_weights @ norm_obs  # (2,) — raw x and y logits

        # Apply permanent race mask and per-step availability mask.
        mask = _fn_row_mask(self._fn_ids, race_fn_ids, available)
        fn_scores[~mask] = -np.inf
        # If all masked (e.g. race set is empty or nothing available), fall
        # back to no_op (idx 0) which is always a valid PySC2 action.
        fn_idx = _pick_fn_idx(self._fn_ids, fn_scores) if mask.any() else 0
        x = _sigmoid(float(sp_scores[0]))
        y = _sigmoid(float(sp_scores[1]))
        return np.array([fn_idx, x, y, 0.0], dtype=np.float32)

    # ------------------------------------------------------------------
    # Serialisation — row-per-head YAML format
    # ------------------------------------------------------------------

    def to_cfg(self) -> dict:
        """Return a YAML-serialisable dict.

        Format::

            fn_idx_0_weights: {obs_name_0: float, ...}
            ...
            fn_idx_5_weights: {obs_name_0: float, ...}
            x_weights:        {obs_name_0: float, ...}
            y_weights:        {obs_name_0: float, ...}

        Every weight key ends with ``_weights``, so
        :meth:`framework.policies.GeneticPolicy._crossover` works without
        modification.  With an ``fn_subset`` only its ``fn_idx_{id}`` rows are
        written, plus a ``fn_subset`` list naming them.
        """
        names = self._obs_spec.names
        cfg: dict = {}
        if self._fn_ids != _BASE_FN_IDS:
            cfg["fn_subset"] = list(self._fn_ids)
        for i, fn_id in enumerate(self._fn_ids):
            cfg[f"fn_idx_{fn_id}_weights"] = {n: float(self._fn_weights[i, j]) for j, n in enumerate(names)}
        for i, row_name in enumerate(_SPATIAL_HEAD_NAMES):
            cfg[f"{row_name}_weights"] = {n: float(self._sp_weights[i, j]) for j, n in enumerate(names)}
        return cfg

    def save(self, path: str) -> None:
        """Write ``to_cfg()`` to YAML at *path*."""
        with atomic_path(path) as tmp, open(tmp, "w") as f:
            yaml.dump(self.to_cfg(), f, default_flow_style=False, sort_keys=False)

    @classmethod
    def from_cfg(
        cls,
        cfg: dict,
        obs_spec: ObsSpec,
        race: str = "random",
        fn_ids: Any = None,
    ) -> SC2MultiHeadLinearPolicy:
        """Reconstruct a policy from a ``to_cfg()`` dict.

        Unknown keys and missing observation features default to 0.0 so that
        the policy can load configs created with a different obs_spec dimension
        (same migration behaviour as ``WeightedLinearPolicy``).  Pre-#122
        weight files (with ``spatial_{0..8}_weights`` keys) silently migrate
        to all-zero ``x_weights`` / ``y_weights`` because the old 9-cell
        argmax encoding has no meaningful projection onto the new continuous
        head.

        The *race* parameter gates which fn_ids are active at inference time;
        it does not affect which weights are loaded (all rows are always
        restored from the file so the champion can be evaluated under any race
        without losing weights).

        *fn_ids* is the configured function subset; a file saved with a
        different one raises ``ValueError``.
        """
        names = obs_spec.names
        obs_dim = obs_spec.dim
        ids = resolve_fn_subset(fn_ids)
        _check_fn_rows(cfg, ids)

        fn_weights = np.zeros((len(ids), obs_dim), dtype=np.float32)
        sp_weights = np.zeros((N_SPATIAL_ROWS, obs_dim), dtype=np.float32)

        for i, fn_id in enumerate(ids):
            row_cfg = cfg.get(f"fn_idx_{fn_id}_weights", {})
            for j, n in enumerate(names):
                fn_weights[i, j] = float(row_cfg.get(n, 0.0))

        for i, row_name in enumerate(_SPATIAL_HEAD_NAMES):
            row_cfg = cfg.get(f"{row_name}_weights", {})
            for j, n in enumerate(names):
                sp_weights[i, j] = float(row_cfg.get(n, 0.0))

        return cls(obs_spec, fn_weights=fn_weights, spatial_weights=sp_weights, race=race, fn_ids=ids)

    @classmethod
    def load(
        cls,
        path: str,
        obs_spec: ObsSpec,
        race: str = "random",
        fn_ids: Any = None,
    ) -> SC2MultiHeadLinearPolicy:
        """Load from a YAML file written by :meth:`save`."""
        with open(path) as f:
            cfg = yaml.safe_load(f) or {}
        _check_linear_file(cfg, path)
        try:
            return cls.from_cfg(cfg, obs_spec, race=race, fn_ids=fn_ids)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc

    # ------------------------------------------------------------------
    # Flat-weight interface (for CMA-ES interoperability)
    # ------------------------------------------------------------------

    def to_flat(self) -> np.ndarray:
        """Return all weights as a single ``float32`` vector.

        Layout: ``[fn_row_0 | … | fn_row_k | x_row | y_row]``.
        Total length: ``(len(fn_ids) + N_SPATIAL_ROWS) × obs_dim``.
        """
        return np.concatenate([self._fn_weights.ravel(), self._sp_weights.ravel()]).astype(np.float32)

    def with_flat(self, flat: np.ndarray) -> SC2MultiHeadLinearPolicy:
        """Return a new policy whose weights are set from a flat vector."""
        obs_dim = self._obs_spec.dim
        n_rows = len(self._fn_ids)
        fn_size = n_rows * obs_dim
        fn_weights = flat[:fn_size].reshape(n_rows, obs_dim).astype(np.float32)
        sp_weights = flat[fn_size:].reshape(N_SPATIAL_ROWS, obs_dim).astype(np.float32)
        return SC2MultiHeadLinearPolicy(self._obs_spec, fn_weights, sp_weights, race=self._race, fn_ids=self._fn_ids)

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def mutated(self, scale: float = 0.1, share: float = 1.0) -> SC2MultiHeadLinearPolicy:
        """Return a new policy with Gaussian perturbation on a random subset of weights.

        Parameters
        ----------
        scale :
            Standard deviation of the Gaussian noise.
        share :
            Probability ``[0, 1]`` that each individual weight is perturbed.
            ``1.0`` mutates every weight.
        """
        rng = np.random.default_rng()
        flat = self.to_flat()
        new_flat = flat.copy()
        if share >= 1.0:
            new_flat += rng.normal(0.0, scale, len(flat)).astype(np.float32)
        else:
            mask = rng.random(len(flat)) < share
            idx = np.where(mask)[0]
            if len(idx) > 0:
                noise = rng.normal(0.0, scale, len(idx)).astype(np.float32)
                new_flat[idx] += noise
        return self.with_flat(new_flat)

    # ------------------------------------------------------------------
    # Framework compatibility shims
    # ------------------------------------------------------------------

    def on_episode_start(self, **kwargs) -> None:
        """Cache available_fn_ids from the reset info for the first step.

        The ``info`` kwarg carries the dict returned by ``env.reset()``.
        If it contains ``"available_fn_ids"``, it is used to prime the
        available-actions mask so the very first action of the episode is
        chosen from the correct set.  If the key is absent the mask is
        cleared (all functions enabled).
        """
        self._available_fn_ids = _available_from_info(kwargs.get("info"))

    def update(
        self, obs: np.ndarray, action: np.ndarray, reward: float, next_obs: np.ndarray, done: bool, **kwargs
    ) -> None:
        """Cache available_fn_ids for the next __call__; no weight update.

        Evolutionary policies update weights between episodes (via the genetic
        loop), not per-step.  This method only caches the available function
        IDs so that the next ``__call__`` can mask unavailable actions.
        """
        self._available_fn_ids = _available_from_info(kwargs.get("info"))


# ---------------------------------------------------------------------------
# SC2GeneticPolicy
# ---------------------------------------------------------------------------


@register_policy
class SC2GeneticPolicy(GeneticPolicy):
    """SC2 variant of :class:`framework.policies.GeneticPolicy`.

    Uses :class:`SC2MultiHeadLinearPolicy` as the individual type.  The
    evolutionary mechanics (uniform crossover, mutation, elite selection,
    champion tracking) are inherited unchanged from the framework base class.

    The YAML format of each individual matches ``SC2MultiHeadLinearPolicy``
    (``fn_idx_{i}_weights`` + ``x_weights`` + ``y_weights`` keys), so
    ``GeneticPolicy._crossover`` works without any modification.

    Parameters
    ----------
    obs_spec :
        Observation spec.  Defaults to ``SC2_MINIGAME_OBS_SPEC`` (13 dims).
    population_size :
        Number of individuals per generation (λ).
    elite_k :
        Number of top individuals preserved unchanged each generation.
    mutation_scale :
        Standard deviation of Gaussian noise applied to mutated weights.
    mutation_share :
        Fraction of weights perturbed per mutation (sparse mutation).
    eval_episodes :
        Episodes per individual per generation; fitness is the average reward.
    fn_subset :
        Function ids the action head covers (preset name or list); ``None``
        means all.
    initial_fn_bias :
        Function name to bias on the constant input.  When set, a new run's
        population is that prior (all other weights zero) and mutations of it,
        instead of random weights.
    """

    POLICY_TYPE = "sc2_genetic"
    LOOP_TYPE = "genetic"
    VALID_POLICY_PARAMS = frozenset(
        {
            "population_size",
            "elite_k",
            "mutation_scale",
            "mutation_share",
            "eval_episodes",
            "fn_subset",
            "initial_fn_bias",
            "initial_weights",
        }
    )

    @classmethod
    def compatible_with(cls, game_name: str) -> tuple[bool, str | None]:
        # Cancel the parent GeneticPolicy's blanket SC2 rejection while still
        # rejecting non-SC2 games: this SC2-native variant emits the SC2
        # [fn_idx, x, y, queue] action encoding.
        if game_name != "sc2":
            return False, "This policy is SC2-specific; use game='sc2'."
        return True, None

    def __init__(
        self,
        obs_spec: ObsSpec = SC2_MINIGAME_OBS_SPEC,
        population_size: int = 30,
        elite_k: int = 5,
        mutation_scale: float = 0.1,
        mutation_share: float = 0.3,
        eval_episodes: int = 2,
        race: str = "random",
        fn_subset: Any = None,
        initial_fn_bias: dict | None = None,
        initial_weights: Any = None,
    ) -> None:
        # With the per_unit preset an individual is an SC2PerUnitPolicy.
        self._per_unit = is_per_unit_spec(obs_spec)
        _check_per_unit_params(self._per_unit, fn_subset, initial_fn_bias, initial_weights)
        if self._per_unit:
            self._fn_ids = _BASE_FN_IDS
            self._prior = None if initial_weights is None else reference_weights(initial_weights, obs_spec)
            head_names = [f"order_{name}" for name in POLICY_ORDERS]
        else:
            self._fn_ids = resolve_fn_subset(fn_subset)
            _check_race_subset(self._fn_ids, race)
            _check_slot_spec(self._fn_ids, obs_spec)
            self._prior = _prior_weights(initial_fn_bias, self._fn_ids, obs_spec, race)
            head_names = [f"fn_idx_{i}" for i in self._fn_ids] + _SPATIAL_HEAD_NAMES
        # Pass the flat row-names as head_names so the parent's
        # initialize_random() builds the correct {row_name}_weights keys.
        super().__init__(
            obs_spec=obs_spec,
            head_names=head_names,
            population_size=population_size,
            elite_k=elite_k,
            mutation_scale=mutation_scale,
            mutation_share=mutation_share,
            eval_episodes=eval_episodes,
        )
        self._race = race

    # ------------------------------------------------------------------
    # Individual factory — override to use SC2MultiHeadLinearPolicy
    # ------------------------------------------------------------------

    def _make_member(self, cfg: dict) -> SC2MultiHeadLinearPolicy:  # type: ignore[override]
        """Build an SC2MultiHeadLinearPolicy from a ``to_cfg()`` dict."""
        if self._per_unit:
            return SC2PerUnitPolicy.from_cfg(cfg, self._obs_spec)
        return SC2MultiHeadLinearPolicy.from_cfg(cfg, self._obs_spec, race=self._race, fn_ids=self._fn_ids)

    def initialize_from_champion(self, champion: SC2MultiHeadLinearPolicy) -> None:
        _check_champion_subset(champion, self._fn_ids)
        super().initialize_from_champion(champion)

    def initialize_random(self) -> None:
        """A random population, or the ``initial_fn_bias`` prior and mutations of it."""
        if self._prior is None:
            super().initialize_random()
            return
        if self._per_unit:
            prior = SC2PerUnitPolicy(self._obs_spec, self._prior)
        else:
            prior = SC2MultiHeadLinearPolicy(
                self._obs_spec,
                self._prior,
                np.zeros((N_SPATIAL_ROWS, self._obs_spec.dim), dtype=np.float32),
                race=self._race,
                fn_ids=self._fn_ids,
            )
        self.initialize_from_champion(prior)
        self._placeholder = prior  # never scored: the first winner takes the title

    # ------------------------------------------------------------------
    # Population seed from a saved champion file
    # ------------------------------------------------------------------

    def initialize_from_file(self, path: str) -> None:
        """Load champion from YAML and seed the population by mutation."""
        if self._per_unit:
            champion = SC2PerUnitPolicy.load(path, self._obs_spec)
        else:
            champion = SC2MultiHeadLinearPolicy.load(path, self._obs_spec, race=self._race, fn_ids=self._fn_ids)
        self.initialize_from_champion(champion)
        logger.info("[SC2GeneticPolicy] seeded population from champion at %s", path)

    # ------------------------------------------------------------------
    # to_cfg / save — propagate sc2_genetic policy_type label
    # ------------------------------------------------------------------

    def to_cfg(self) -> dict:
        cfg = super().to_cfg()
        cfg["policy_type"] = "sc2_genetic"
        if self._fn_ids != _BASE_FN_IDS:
            cfg["fn_subset"] = list(self._fn_ids)
        return cfg

    def save(self, path: str) -> None:
        """Save champion in ``SC2MultiHeadLinearPolicy`` YAML format."""
        if self._champion is not None:
            self._champion.save(path)

    # ------------------------------------------------------------------
    # from_cfg convenience constructor
    # ------------------------------------------------------------------

    @classmethod
    def from_cfg(
        cls,
        cfg: dict,
        obs_spec: ObsSpec = SC2_MINIGAME_OBS_SPEC,
    ) -> SC2GeneticPolicy:
        """Reconstruct policy from a ``to_cfg()`` dict.

        Restores hyperparameters and, when ``champion_weights`` is present,
        also restores the champion individual and ``champion_reward`` so that a
        full round-trip through ``to_cfg()`` / ``from_cfg()`` is lossless.
        """
        policy = cls(
            obs_spec=obs_spec,
            population_size=cfg.get("population_size", 30),
            elite_k=cfg.get("elite_k", 5),
            mutation_scale=float(cfg.get("mutation_scale", 0.1)),
            mutation_share=float(cfg.get("mutation_share", 0.3)),
            eval_episodes=int(cfg.get("eval_episodes", 2)),
            race=cfg.get("race", "random"),
            fn_subset=cfg.get("fn_subset"),
        )
        champion_cfg = cfg.get("champion_weights")
        if champion_cfg and isinstance(champion_cfg, dict):
            policy._champion = policy._make_member(champion_cfg)
            policy._champion_reward = float(cfg.get("champion_reward", float("-inf")))
        return policy

    @classmethod
    def _construct_or_resume(
        cls, *, obs_spec, head_names, discrete_actions, weights_file, policy_params, re_initialize
    ):
        pp = policy_params
        policy = cls(
            obs_spec=obs_spec,
            population_size=pp.get("population_size", 30),
            elite_k=pp.get("elite_k", 5),
            mutation_scale=float(pp.get("mutation_scale", 0.1)),
            mutation_share=float(pp.get("mutation_share", 0.3)),
            eval_episodes=int(pp.get("eval_episodes", 2)),
            fn_subset=pp.get("fn_subset"),
            race=pp.get("_agent_race", "random"),
            initial_fn_bias=pp.get("initial_fn_bias"),
            initial_weights=pp.get("initial_weights"),
        )
        if os.path.exists(weights_file) and not re_initialize:
            policy.initialize_from_file(weights_file)
        else:
            policy.initialize_random()
            logger.info("[SC2GeneticPolicy] random population of %d", policy._pop_size)
        return policy


# ---------------------------------------------------------------------------
# SC2HierarchicalLinearPolicy (issue #388)
# ---------------------------------------------------------------------------


class SC2HierarchicalLinearPolicy:
    """Hierarchical multi-head linear policy for StarCraft 2 (issue #388).

    Selects actions in four sequential stages:

    1. **Meta-category** — ``meta_weights @ obs`` → argmax over
       :data:`games.sc2.actions.N_CATEGORIES` scores selects one of
       ``move``, ``attack``, ``build``, ``train``, or ``upgrade``.
       Categories whose fn_ids are all unavailable are masked to ``-inf``
       so the agent never gets stuck in an empty tier.
    2. **fn_idx** — ``fn_weights @ obs`` → masked argmax within the
       selected category's fn_ids (intersected with race + availability
       masks) gives the concrete function ID.
    3. **Spatial** — ``spatial_weights @ obs`` → sigmoid →
       ``(x, y) ∈ [0, 1]²`` screen coordinates (continuous; used for
       all ``_screen`` / ``_minimap`` actions).
    4. **Queue** — ``queue_weights @ obs`` → sign → ``queue ∈ {0, 1}``.
       Positive logit queues the order; negative or zero issues it
       immediately.

    YAML serialisation uses one ``{head}_{row}_weights`` key per matrix
    row so :meth:`framework.policies.GeneticPolicy._crossover` works
    without modification.
    """

    def __init__(
        self,
        obs_spec: ObsSpec,
        meta_weights: np.ndarray | None = None,
        fn_weights: np.ndarray | None = None,
        spatial_weights: np.ndarray | None = None,
        queue_weights: np.ndarray | None = None,
        race: str = "random",
    ) -> None:
        self._obs_spec = obs_spec
        obs_dim = obs_spec.dim
        rng = np.random.default_rng()

        self._meta_weights: np.ndarray = (
            meta_weights.astype(np.float32)
            if meta_weights is not None
            else rng.standard_normal((N_CATEGORIES, obs_dim)).astype(np.float32)
        )
        self._fn_weights: np.ndarray = (
            fn_weights.astype(np.float32)
            if fn_weights is not None
            else rng.standard_normal((N_FUNCTION_IDS, obs_dim)).astype(np.float32)
        )
        self._sp_weights: np.ndarray = (
            spatial_weights.astype(np.float32)
            if spatial_weights is not None
            else rng.standard_normal((N_SPATIAL_ROWS, obs_dim)).astype(np.float32)
        )
        self._q_weights: np.ndarray = (
            queue_weights.astype(np.float32)
            if queue_weights is not None
            else rng.standard_normal((N_QUEUE_ROWS, obs_dim)).astype(np.float32)
        )

        self._race: str = race
        self._race_fn_ids: frozenset[int] = fn_ids_for_race(race)
        self._available_fn_ids: set[int] | None = None

    # ------------------------------------------------------------------
    # Callable interface
    # ------------------------------------------------------------------

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        """Select action via hierarchical two-stage fn_idx selection.

        Returns
        -------
        np.ndarray
            4-vector ``[fn_idx, x, y, queue]`` compatible with ``SC2Env``.
        """
        norm_obs = obs / self._obs_spec.scales

        # Effective fn_ids: permanent race mask ∩ per-step availability.
        effective_fn_ids: frozenset[int] | set[int] = self._race_fn_ids
        if self._available_fn_ids is not None:
            effective_fn_ids = self._race_fn_ids & self._available_fn_ids

        # Stage 1: select meta-category.
        meta_scores = self._meta_weights @ norm_obs  # (N_CATEGORIES,)
        for cat_i, cat_name in enumerate(CATEGORY_NAMES):
            if not any(f in effective_fn_ids for f in ACTION_CATEGORIES[cat_name]):
                meta_scores[cat_i] = -np.inf
        if not np.any(np.isfinite(meta_scores)):
            # move always contains no_op so this branch is unreachable in
            # a correctly configured env, but guard anyway.
            meta_scores[0] = 0.0
        meta_idx = int(np.argmax(meta_scores))
        selected_category = CATEGORY_NAMES[meta_idx]
        category_fn_ids = set(ACTION_CATEGORIES[selected_category])

        # Stage 2: select fn_idx within category.
        fn_scores = self._fn_weights @ norm_obs  # (N_FUNCTION_IDS,)
        for i in range(N_FUNCTION_IDS):
            if i not in category_fn_ids or i not in effective_fn_ids:
                fn_scores[i] = -np.inf
        if not np.any(np.isfinite(fn_scores)):
            fn_scores[0] = 0.0  # no_op fallback
        fn_idx = int(np.argmax(fn_scores))

        # Stage 3: continuous spatial target.
        sp_scores = self._sp_weights @ norm_obs  # (2,)
        x = _sigmoid(float(sp_scores[0]))
        y = _sigmoid(float(sp_scores[1]))

        # Stage 4: queue decision.
        q_score = float((self._q_weights @ norm_obs)[0])
        queue = 1.0 if q_score > 0.0 else 0.0

        return np.array([fn_idx, x, y, queue], dtype=np.float32)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_cfg(self) -> dict:
        """Return a YAML-serialisable dict.

        Format::

            meta_0_weights: {obs_name: float, ...}
            ...
            meta_4_weights: {...}
            fn_idx_0_weights: {...}
            ...
            fn_idx_115_weights: {...}
            x_weights: {...}
            y_weights: {...}
            queue_weights: {...}
        """
        names = self._obs_spec.names
        cfg: dict = {}
        for i, row_name in enumerate(_META_HEAD_NAMES):
            cfg[f"{row_name}_weights"] = {n: float(self._meta_weights[i, j]) for j, n in enumerate(names)}
        for i, row_name in enumerate(_FN_HEAD_NAMES):
            cfg[f"{row_name}_weights"] = {n: float(self._fn_weights[i, j]) for j, n in enumerate(names)}
        for i, row_name in enumerate(_SPATIAL_HEAD_NAMES):
            cfg[f"{row_name}_weights"] = {n: float(self._sp_weights[i, j]) for j, n in enumerate(names)}
        cfg[f"{_QUEUE_HEAD_NAME}_weights"] = {n: float(self._q_weights[0, j]) for j, n in enumerate(names)}
        return cfg

    def save(self, path: str) -> None:
        """Write ``to_cfg()`` to YAML at *path*."""
        with atomic_path(path) as tmp, open(tmp, "w") as f:
            yaml.dump(self.to_cfg(), f, default_flow_style=False, sort_keys=False)

    @classmethod
    def from_cfg(
        cls,
        cfg: dict,
        obs_spec: ObsSpec,
        race: str = "random",
    ) -> SC2HierarchicalLinearPolicy:
        """Reconstruct from a ``to_cfg()`` dict.

        Unknown keys and missing observation features default to 0.0,
        matching the same migration behaviour as ``SC2MultiHeadLinearPolicy``.
        """
        names = obs_spec.names
        obs_dim = obs_spec.dim

        meta_weights = np.zeros((N_CATEGORIES, obs_dim), dtype=np.float32)
        fn_weights = np.zeros((N_FUNCTION_IDS, obs_dim), dtype=np.float32)
        sp_weights = np.zeros((N_SPATIAL_ROWS, obs_dim), dtype=np.float32)
        q_weights = np.zeros((N_QUEUE_ROWS, obs_dim), dtype=np.float32)

        for i, row_name in enumerate(_META_HEAD_NAMES):
            row_cfg = cfg.get(f"{row_name}_weights", {})
            for j, n in enumerate(names):
                meta_weights[i, j] = float(row_cfg.get(n, 0.0))

        for i, row_name in enumerate(_FN_HEAD_NAMES):
            row_cfg = cfg.get(f"{row_name}_weights", {})
            for j, n in enumerate(names):
                fn_weights[i, j] = float(row_cfg.get(n, 0.0))

        for i, row_name in enumerate(_SPATIAL_HEAD_NAMES):
            row_cfg = cfg.get(f"{row_name}_weights", {})
            for j, n in enumerate(names):
                sp_weights[i, j] = float(row_cfg.get(n, 0.0))

        row_cfg = cfg.get(f"{_QUEUE_HEAD_NAME}_weights", {})
        for j, n in enumerate(names):
            q_weights[0, j] = float(row_cfg.get(n, 0.0))

        return cls(
            obs_spec,
            meta_weights=meta_weights,
            fn_weights=fn_weights,
            spatial_weights=sp_weights,
            queue_weights=q_weights,
            race=race,
        )

    @classmethod
    def load(cls, path: str, obs_spec: ObsSpec, race: str = "random") -> SC2HierarchicalLinearPolicy:
        """Load from a YAML file written by :meth:`save`."""
        with open(path) as f:
            cfg = yaml.safe_load(f) or {}
        if not (isinstance(cfg, dict) and any(f"{name}_weights" in cfg for name in _META_HEAD_NAMES)):
            _refuse_weights(path, cfg, "sc2_hierarchical")
        return cls.from_cfg(cfg, obs_spec, race=race)

    # ------------------------------------------------------------------
    # Flat-weight interface (CMA-ES / mutation)
    # ------------------------------------------------------------------

    def to_flat(self) -> np.ndarray:
        """Return all weights as a single ``float32`` vector.

        Layout: ``[meta | fn | spatial | queue]``.
        Total: ``(N_CATEGORIES + N_FUNCTION_IDS + N_SPATIAL_ROWS + N_QUEUE_ROWS) × obs_dim``.
        """
        return np.concatenate(
            [
                self._meta_weights.ravel(),
                self._fn_weights.ravel(),
                self._sp_weights.ravel(),
                self._q_weights.ravel(),
            ]
        ).astype(np.float32)

    def with_flat(self, flat: np.ndarray) -> SC2HierarchicalLinearPolicy:
        """Return a new policy from a flat weight vector."""
        obs_dim = self._obs_spec.dim
        meta_size = N_CATEGORIES * obs_dim
        fn_size = N_FUNCTION_IDS * obs_dim
        sp_size = N_SPATIAL_ROWS * obs_dim
        q_size = N_QUEUE_ROWS * obs_dim
        i0, i1 = 0, meta_size
        meta_w = flat[i0:i1].reshape(N_CATEGORIES, obs_dim).astype(np.float32)
        i0, i1 = i1, i1 + fn_size
        fn_w = flat[i0:i1].reshape(N_FUNCTION_IDS, obs_dim).astype(np.float32)
        i0, i1 = i1, i1 + sp_size
        sp_w = flat[i0:i1].reshape(N_SPATIAL_ROWS, obs_dim).astype(np.float32)
        i0, i1 = i1, i1 + q_size
        q_w = flat[i0:i1].reshape(N_QUEUE_ROWS, obs_dim).astype(np.float32)
        return SC2HierarchicalLinearPolicy(self._obs_spec, meta_w, fn_w, sp_w, q_w, race=self._race)

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def mutated(self, scale: float = 0.1, share: float = 1.0) -> SC2HierarchicalLinearPolicy:
        """Return a new policy with Gaussian perturbation on a random weight subset."""
        rng = np.random.default_rng()
        flat = self.to_flat()
        new_flat = flat.copy()
        if share >= 1.0:
            new_flat += rng.normal(0.0, scale, len(flat)).astype(np.float32)
        else:
            mask = rng.random(len(flat)) < share
            idx = np.where(mask)[0]
            if len(idx) > 0:
                new_flat[idx] += rng.normal(0.0, scale, len(idx)).astype(np.float32)
        return self.with_flat(new_flat)

    # ------------------------------------------------------------------
    # Framework compatibility shims
    # ------------------------------------------------------------------

    def on_episode_start(self, **kwargs) -> None:
        info = kwargs.get("info") or {}
        available = info.get("available_fn_ids")
        self._available_fn_ids = set(available) if available is not None else None

    def update(
        self, obs: np.ndarray, action: np.ndarray, reward: float, next_obs: np.ndarray, done: bool, **kwargs
    ) -> None:
        info = kwargs.get("info") or {}
        available = info.get("available_fn_ids")
        self._available_fn_ids = set(available) if available is not None else None


# ---------------------------------------------------------------------------
# SC2HierarchicalGeneticPolicy
# ---------------------------------------------------------------------------


@register_policy
class SC2HierarchicalGeneticPolicy(GeneticPolicy):
    """SC2 genetic policy using the hierarchical two-stage action selection (issue #388).

    Each individual is an :class:`SC2HierarchicalLinearPolicy` — the agent
    first selects a meta-category (``move`` / ``attack`` / ``build`` /
    ``train`` / ``upgrade``), then selects a specific action within that
    category, then picks spatial coordinates and a queue flag.

    Evolutionary mechanics (uniform crossover, Gaussian mutation, elite
    selection, champion tracking) are unchanged from
    :class:`SC2GeneticPolicy`.

    Register as ``sc2_hierarchical``.
    """

    POLICY_TYPE = "sc2_hierarchical"
    LOOP_TYPE = "genetic"
    VALID_POLICY_PARAMS = frozenset(
        {
            "population_size",
            "elite_k",
            "mutation_scale",
            "mutation_share",
            "eval_episodes",
        }
    )

    @classmethod
    def compatible_with(cls, game_name: str) -> tuple[bool, str | None]:
        if game_name != "sc2":
            return False, "This policy is SC2-specific; use game='sc2'."
        return True, None

    def __init__(
        self,
        obs_spec: ObsSpec = SC2_MINIGAME_OBS_SPEC,
        population_size: int = 30,
        elite_k: int = 5,
        mutation_scale: float = 0.1,
        mutation_share: float = 0.3,
        eval_episodes: int = 2,
        race: str = "random",
    ) -> None:
        super().__init__(
            obs_spec=obs_spec,
            head_names=_ALL_HIERARCHICAL_ROW_NAMES,
            population_size=population_size,
            elite_k=elite_k,
            mutation_scale=mutation_scale,
            mutation_share=mutation_share,
            eval_episodes=eval_episodes,
        )
        self._race = race

    def _make_member(self, cfg: dict) -> SC2HierarchicalLinearPolicy:  # type: ignore[override]
        return SC2HierarchicalLinearPolicy.from_cfg(cfg, self._obs_spec, race=self._race)

    def initialize_from_file(self, path: str) -> None:
        champion = SC2HierarchicalLinearPolicy.load(path, self._obs_spec, race=self._race)
        self.initialize_from_champion(champion)
        logger.info("[SC2HierarchicalGeneticPolicy] seeded population from champion at %s", path)

    def to_cfg(self) -> dict:
        cfg = super().to_cfg()
        cfg["policy_type"] = "sc2_hierarchical"
        return cfg

    def save(self, path: str) -> None:
        if self._champion is not None:
            self._champion.save(path)

    @classmethod
    def from_cfg(cls, cfg: dict, obs_spec: ObsSpec = SC2_MINIGAME_OBS_SPEC) -> SC2HierarchicalGeneticPolicy:
        policy = cls(
            obs_spec=obs_spec,
            population_size=cfg.get("population_size", 30),
            elite_k=cfg.get("elite_k", 5),
            mutation_scale=float(cfg.get("mutation_scale", 0.1)),
            mutation_share=float(cfg.get("mutation_share", 0.3)),
            eval_episodes=int(cfg.get("eval_episodes", 2)),
            race=cfg.get("race", "random"),
        )
        champion_cfg = cfg.get("champion_weights")
        if champion_cfg and isinstance(champion_cfg, dict):
            policy._champion = SC2HierarchicalLinearPolicy.from_cfg(champion_cfg, obs_spec, race=policy._race)
            policy._champion_reward = float(cfg.get("champion_reward", float("-inf")))
        return policy

    @classmethod
    def _construct_or_resume(
        cls, *, obs_spec, head_names, discrete_actions, weights_file, policy_params, re_initialize
    ):
        pp = policy_params
        policy = cls(
            obs_spec=obs_spec,
            population_size=pp.get("population_size", 30),
            elite_k=pp.get("elite_k", 5),
            mutation_scale=float(pp.get("mutation_scale", 0.1)),
            mutation_share=float(pp.get("mutation_share", 0.3)),
            eval_episodes=int(pp.get("eval_episodes", 2)),
            race=pp.get("_agent_race", "random"),
        )
        if os.path.exists(weights_file) and not re_initialize:
            policy.initialize_from_file(weights_file)
        else:
            policy.initialize_random()
            logger.info("[SC2HierarchicalGeneticPolicy] random population of %d", policy._pop_size)
        return policy


# ---------------------------------------------------------------------------
# SC2NeuralNetPolicy — TMNF-style MLP with SC2 action encoding
# ---------------------------------------------------------------------------


@register_policy
class SC2NeuralNetPolicy(BasePolicy):
    """Small MLP policy trained via hill-climbing (same loop as TMNF neural_net).

    Architecture: obs → Linear → ReLU → ... → Linear(4)

    Output encoding for SC2 action vector ``[fn_idx, x, y, queue]``:
        fn_idx: sigmoid(out[0]) scaled to [0, N_FUNCTION_IDS-1], then snapped
                to an available integer function ID.
        x, y  : sigmoid(out[1]), sigmoid(out[2]) ∈ [0, 1]
        queue : step(out[3]) ∈ {0, 1}
    """

    POLICY_TYPE = "sc2_neural_net"
    LOOP_TYPE = "hill_climbing"
    bc_clone = False  # set by behaviour cloning, not by a run
    VALID_POLICY_PARAMS = frozenset({"hidden_sizes"})

    @classmethod
    def compatible_with(cls, game_name: str) -> tuple[bool, str | None]:
        if game_name != "sc2":
            return False, "This policy is SC2-specific; use game='sc2'."
        return True, None

    # All weights and biases live in a single contiguous float32 flat buffer.
    # _weights and _biases are views (slices/reshapes) into that buffer.
    #
    # Why: mutation calls _flat.copy() — one allocation of known size — then adds
    # noise in-place.  A single large numpy allocation goes through VirtualAlloc on
    # Windows (page-aligned, outside the CRT heap), so it is always findable
    # regardless of heap fragmentation.  With separate per-layer arrays the heap
    # sees N repeated mid-to-large alloc/free cycles per rejected candidate, which
    # fragments the address space until even an 8 MiB contiguous request fails after
    # hundreds of episodes (issue #456).
    #
    # _noise is an instance variable (not class-level) allocated alongside _flat.
    # mutated() writes into it in-place and the new policy object shares the same
    # buffer via reference — safe because hill-climbing mutations are serial.
    # When the experiment ends and all policies in the lineage are GC'd the noise
    # buffer is freed with them; no cross-run residue accumulates in the process.

    @staticmethod
    def _flat_size(layer_dims: list[int]) -> int:
        return sum(layer_dims[i + 1] * layer_dims[i] + layer_dims[i + 1] for i in range(len(layer_dims) - 1))

    def _make_views(self, flat: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Return (weights, biases) as views into *flat*."""
        layer_dims = [self._obs_spec.dim] + self._hidden + [self._action_dim]
        weights: list[np.ndarray] = []
        biases: list[np.ndarray] = []
        offset = 0
        for i in range(len(layer_dims) - 1):
            rows, cols = layer_dims[i + 1], layer_dims[i]
            weights.append(flat[offset : offset + rows * cols].reshape(rows, cols))
            offset += rows * cols
        for i in range(len(layer_dims) - 1):
            rows = layer_dims[i + 1]
            biases.append(flat[offset : offset + rows])
            offset += rows
        return weights, biases

    def __init__(
        self,
        obs_spec: ObsSpec,
        hidden_sizes: list[int] | None = None,
        race: str = "random",
    ) -> None:
        self._obs_spec = obs_spec
        self._action_dim = 4
        self._hidden = list(hidden_sizes or [16, 16])
        self._race: str = race
        self._race_fn_ids: frozenset[int] = fn_ids_for_race(race)
        self._available_fn_ids: set[int] | None = None

        layer_dims = [obs_spec.dim] + self._hidden + [self._action_dim]
        self._flat = np.empty(self._flat_size(layer_dims), dtype=np.float32)
        self._noise = np.empty(self._flat.size, dtype=np.float32)
        self._weights, self._biases = self._make_views(self._flat)

        rng = np.random.default_rng()
        for i, w in enumerate(self._weights):
            fan_in = layer_dims[i]
            rng.standard_normal(size=w.shape, dtype=np.float32, out=w)
            w *= np.float32(np.sqrt(2.0 / fan_in))  # He init, in-place
        for b in self._biases:
            b[:] = 0.0

        _MIB = 1024 * 1024
        max_bytes = max(w.nbytes for w in self._weights)
        if max_bytes > _MIB:
            logger.warning(
                "SC2NeuralNetPolicy: largest weight matrix is %.1f MiB "
                "(hidden_sizes=%s, obs_dim=%d). "
                "Mutate-and-keep hill-climbing cannot make meaningful progress at "
                "this parameter scale — random Gaussian perturbations on millions "
                "of weights rarely improve the policy. Reduce hidden_sizes to "
                "[64, 64] or [128, 128] for effective hill-climbing.",
                max_bytes / _MIB,
                self._hidden,
                obs_spec.dim,
            )

    @classmethod
    def from_cfg(cls, cfg: dict, obs_spec: ObsSpec) -> SC2NeuralNetPolicy:
        obj = object.__new__(cls)
        obj._obs_spec = obs_spec
        obj._action_dim = 4
        obj._hidden = cfg.get("hidden_sizes", [16, 16])
        race = cfg.get("race", "random")
        obj._race = race
        obj._race_fn_ids = fn_ids_for_race(race)
        obj._available_fn_ids = None

        layer_dims = [obs_spec.dim] + obj._hidden + [obj._action_dim]
        obj._flat = np.empty(cls._flat_size(layer_dims), dtype=np.float32)
        obj._noise = np.empty(obj._flat.size, dtype=np.float32)
        obj._weights, obj._biases = obj._make_views(obj._flat)

        for dst, src in zip(obj._weights, cfg["weights"]):
            dst[:] = np.asarray(src, dtype=np.float32)
        for dst, src in zip(obj._biases, cfg["biases"]):
            dst[:] = np.asarray(src, dtype=np.float32)
        return obj

    def _project_fn_idx(self, fn_scalar: float) -> int:
        fn_raw = _sigmoid(fn_scalar) * (N_FUNCTION_IDS - 1)
        fn_idx = int(np.clip(fn_raw, 0.0, float(N_FUNCTION_IDS - 1)))
        # Intersect permanent race mask with per-step availability.
        effective: frozenset[int] | set[int] = self._race_fn_ids
        if self._available_fn_ids is not None:
            effective = self._race_fn_ids & self._available_fn_ids
        if not effective:
            return 0
        if fn_idx in effective:
            return fn_idx
        return min(effective, key=lambda i: (abs(i - fn_raw), i))

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = (obs / self._obs_spec.scales).astype(np.float32)
        for i, (w, b) in enumerate(zip(self._weights, self._biases)):
            x = w @ x + b
            if i < len(self._weights) - 1:
                x = np.maximum(0.0, x)

        fn_idx = self._project_fn_idx(float(x[0]))
        act_x = _sigmoid(float(x[1]))
        act_y = _sigmoid(float(x[2]))
        queue = float(int(float(x[3]) > 0.0))
        return np.array([fn_idx, act_x, act_y, queue], dtype=np.float32)

    def mutated(self, scale: float = 0.1, **_) -> SC2NeuralNetPolicy:
        rng = np.random.default_rng()
        new_flat = self._flat.copy()
        rng.standard_normal(size=len(new_flat), dtype=np.float32, out=self._noise)
        self._noise *= np.float32(scale)
        new_flat += self._noise

        obj = object.__new__(type(self))
        obj._obs_spec = self._obs_spec
        obj._action_dim = self._action_dim
        obj._hidden = list(self._hidden)
        obj._race = self._race
        obj._race_fn_ids = self._race_fn_ids
        obj._flat = new_flat
        obj._noise = self._noise  # share; mutations are serial so one buffer suffices
        obj._weights, obj._biases = obj._make_views(new_flat)
        obj._available_fn_ids = set(self._available_fn_ids) if self._available_fn_ids is not None else None
        return obj

    def to_cfg(self) -> dict:
        return {
            "policy_type": "sc2_neural_net",
            "hidden_sizes": self._hidden,
            "action_dim": self._action_dim,
            "race": self._race,
            "weights": [w.tolist() for w in self._weights],
            "biases": [b.tolist() for b in self._biases],
            **({"bc_clone": True} if self.bc_clone else {}),
        }

    def on_episode_start(self, **kwargs) -> None:
        info = kwargs.get("info") or {}
        available = info.get("available_fn_ids")
        self._available_fn_ids = set(available) if available is not None else None

    def update(
        self,
        obs: np.ndarray,
        action: np.ndarray | int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        **kwargs,
    ) -> None:
        info = kwargs.get("info") or {}
        available = info.get("available_fn_ids")
        self._available_fn_ids = set(available) if available is not None else None

    @classmethod
    def _construct_or_resume(
        cls, *, obs_spec, head_names, discrete_actions, weights_file, policy_params, re_initialize
    ):
        if os.path.exists(weights_file) and not re_initialize:
            with open(weights_file) as _f:
                cfg = yaml.safe_load(_f) or {}
            _check_typed_file(cfg, weights_file, "sc2_neural_net")
            if cfg.get("bc_clone"):
                # A BC warm start: the network is the clone's, the race is this run's.
                cfg["race"] = policy_params.get("_agent_race", "random")
            return cls.from_cfg(cfg, obs_spec)
        return cls(
            obs_spec=obs_spec,
            hidden_sizes=policy_params.get("hidden_sizes", [16, 16]),
            race=policy_params.get("_agent_race", "random"),
        )


# ---------------------------------------------------------------------------
# SC2NeuralDQNPolicy — masked DQN over SC2 discrete action rows
# ---------------------------------------------------------------------------


def _sc2_available_actions_mask(info: dict) -> np.ndarray:
    available = info.get("available_fn_ids")
    if available is None:
        return np.ones(len(DISCRETE_ACTIONS), dtype=bool)
    return build_available_actions_mask(set(available), len(DISCRETE_ACTIONS))


def _sc2_available_actions_mask_for_n_actions(n_actions: int):
    def _mask_fn(info: dict) -> np.ndarray:
        available = info.get("available_fn_ids")
        if available is None:
            return np.ones(n_actions, dtype=bool)
        return build_available_actions_mask(set(available), n_actions)

    return _mask_fn


def _sc2_race_available_actions_mask_fn(race_fn_ids: frozenset, n_actions: int):
    """Available-actions mask that combines permanent race filter with per-step info."""

    def _mask_fn(info: dict) -> np.ndarray:
        available = info.get("available_fn_ids")
        if available is None:
            effective: frozenset | set = race_fn_ids
        else:
            effective = race_fn_ids & set(available)
        return build_available_actions_mask(effective, n_actions)

    return _mask_fn


@register_policy
class SC2NeuralDQNPolicy(_FrameworkDQN):
    """SC2 DQN wrapper with available-actions masking and registry metadata."""

    POLICY_TYPE = "sc2_neural_dqn"
    LOOP_TYPE = "q_learning"
    VALID_POLICY_PARAMS = frozenset(
        {
            "hidden_sizes",
            "replay_buffer_size",
            "batch_size",
            "min_replay_size",
            "target_update_freq",
            "learning_rate",
            "epsilon_start",
            "epsilon_end",
            "epsilon_decay_steps",
            "gamma",
            "double_dqn",
            "dueling",
            "huber_loss",
            "huber_kappa",
            "max_grad_norm",
        }
    )

    @classmethod
    def compatible_with(cls, game_name: str) -> tuple[bool, str | None]:
        if game_name != "sc2":
            return False, "This policy is SC2-specific; use game='sc2'."
        return True, None

    #: Set by behaviour cloning: a run that loads the file takes only the network from it.
    bc_clone = False

    def __init__(
        self,
        obs_spec: ObsSpec,
        discrete_actions: np.ndarray | None = None,
        hidden_sizes: list[int] | None = None,
        replay_buffer_size: int = 50_000,
        batch_size: int = 64,
        min_replay_size: int = 2_000,
        target_update_freq: int = 200,
        learning_rate: float = 0.001,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_steps: int = 20_000,
        gamma: float = 0.995,
        double_dqn: bool = True,
        dueling: bool = False,
        huber_loss: bool = True,
        huber_kappa: float = 1.0,
        max_grad_norm: float | None = 10.0,
        available_actions_fn=None,
        race: str = "random",
        seed: int | None = None,
    ) -> None:
        _da = DISCRETE_ACTIONS if discrete_actions is None else discrete_actions
        _n_actions = len(_da)
        super().__init__(
            obs_spec=obs_spec,
            discrete_actions=_da,
            hidden_sizes=hidden_sizes,
            replay_buffer_size=replay_buffer_size,
            batch_size=batch_size,
            min_replay_size=min_replay_size,
            target_update_freq=target_update_freq,
            learning_rate=learning_rate,
            epsilon_start=epsilon_start,
            epsilon_end=epsilon_end,
            epsilon_decay_steps=epsilon_decay_steps,
            gamma=gamma,
            double_dqn=double_dqn,
            dueling=dueling,
            huber_loss=huber_loss,
            huber_kappa=huber_kappa,
            max_grad_norm=max_grad_norm,
            available_actions_fn=(
                _sc2_race_available_actions_mask_fn(fn_ids_for_race(race), _n_actions)
                if available_actions_fn is None
                else available_actions_fn
            ),
            seed=seed,
        )
        self._race = race

    def to_cfg(self) -> dict:
        cfg = super().to_cfg()
        cfg["policy_type"] = "sc2_neural_dqn"
        cfg["race"] = self._race
        if self.bc_clone:
            cfg["bc_clone"] = True
        return cfg

    @classmethod
    def from_cfg(cls, cfg: dict, obs_spec: ObsSpec) -> SC2NeuralDQNPolicy:
        race = cfg.get("race", "random")
        policy = super().from_cfg(
            cfg,
            obs_spec=obs_spec,
            discrete_actions=DISCRETE_ACTIONS,
            available_actions_fn=_sc2_race_available_actions_mask_fn(
                fn_ids_for_race(race),
                len(DISCRETE_ACTIONS),
            ),
        )
        policy._race = race
        return policy

    def on_episode_start(self, **kwargs) -> None:
        info = kwargs.get("info") or {}
        if self._masked:
            self._cached_mask = np.asarray(
                self._avail_fn(info),
                dtype=bool,
            )

    @classmethod
    def _construct_or_resume(
        cls, *, obs_spec, head_names, discrete_actions, weights_file, policy_params, re_initialize
    ):
        pp = policy_params
        race = pp.get("_agent_race", "random")
        run = dict(
            hidden_sizes=pp.get("hidden_sizes", [64, 64]),
            replay_buffer_size=pp.get("replay_buffer_size", 50_000),
            batch_size=pp.get("batch_size", 64),
            min_replay_size=pp.get("min_replay_size", 2_000),
            target_update_freq=pp.get("target_update_freq", 200),
            learning_rate=pp.get("learning_rate", 0.001),
            epsilon_start=pp.get("epsilon_start", 1.0),
            epsilon_end=pp.get("epsilon_end", 0.05),
            epsilon_decay_steps=pp.get("epsilon_decay_steps", 20_000),
            gamma=pp.get("gamma", 0.995),
            double_dqn=pp.get("double_dqn", True),
            dueling=pp.get("dueling", False),
            huber_loss=pp.get("huber_loss", True),
            huber_kappa=pp.get("huber_kappa", 1.0),
            max_grad_norm=pp.get("max_grad_norm", 10.0),
        )
        if os.path.exists(weights_file) and not re_initialize:
            with open(weights_file) as _f:
                cfg = yaml.safe_load(_f) or {}
            _check_typed_file(cfg, weights_file, "sc2_neural_dqn")
            clone = bool(cfg.get("bc_clone"))
            if clone:
                # A BC warm start: the network and its shape are the clone's, the rest is this run's.
                shape = {key: cfg[key] for key in ("hidden_sizes", "dueling") if key in cfg}
                start = {"epsilon": run["epsilon_start"], "total_steps": 0, "grad_steps": 0, "race": race}
                cfg = {**cfg, **run, **shape, **start}
            policy = cls.from_cfg(cfg, obs_spec)
            ts = trainer_state_path(weights_file)
            if os.path.exists(ts):
                try:
                    policy.load_trainer_state(ts)
                    logger.info("[SC2NeuralDQNPolicy] loaded trainer state from %s", ts)
                except (ValueError, KeyError) as exc:
                    logger.warning(
                        "[SC2NeuralDQNPolicy] could not load trainer state — %s; continuing with default state.",
                        exc,
                    )
            if clone:
                policy._eps = policy._eps_start  # the trainer state holds the clone's
            return policy
        return cls(obs_spec=obs_spec, race=race, **run)


# ---------------------------------------------------------------------------
# SC2REINFORCEPolicy — thin subclass of framework TwoHeadREINFORCEPolicy
# ---------------------------------------------------------------------------


def _sc2_action_fn(fn_idx: int, coords: np.ndarray) -> np.ndarray:
    """Convert sampled fn_idx and screen coordinates to SC2 action vector."""
    return np.array([fn_idx, float(coords[0]), float(coords[1]), 0.0], dtype=np.float32)


def _sc2_available_fn_ids_fn(info: dict) -> set[int] | None:
    """Extract available fn_ids set from environment step info dict."""
    return info.get("available_fn_ids") if info else None


@register_policy
class SC2REINFORCEPolicy(_FrameworkTwoHeadREINFORCE):
    """REINFORCE (Monte Carlo Policy Gradient) with a two-head MLP for SC2.

    Thin subclass of :class:`framework.reinforce.TwoHeadREINFORCEPolicy` that
    pins the SC2 action encoding (``fn_idx`` softmax + Gaussian ``(x, y)``
    spatial head, updated only for :data:`SPATIAL_FN_IDS`) and the
    SC2-specific available-actions hook.

    All gradient math is inherited unchanged from the framework base class.
    Use ``POLICY_TYPE="sc2_reinforce"`` in ``training_params.yaml``.

    Parameters
    ----------
    obs_spec :
        Observation spec describing feature names and normalisation scales.
    hidden_sizes :
        Shared trunk hidden-layer widths (default ``[128, 64]``).
    learning_rate :
        Gradient-ascent step size (default ``0.0003``).
    gamma :
        Discount factor (default ``0.995``).
    entropy_coeff :
        Entropy regularisation weight for the fn head (default ``0.05``).
    baseline :
        ``"value"`` (default; linear value head with GAE), ``"running_mean"``
        (EMA of episode returns) or ``"none"``.
    gae_lambda :
        GAE lambda for ``baseline="value"`` (default ``0.95``).
    spatial_std :
        Standard deviation of the click position, as a fraction of the screen
        (default ``0.1``).
    seed :
        Optional RNG seed for reproducibility.
    """

    POLICY_TYPE = "sc2_reinforce"
    LOOP_TYPE = "q_learning"
    VALID_POLICY_PARAMS = frozenset(
        {
            "hidden_sizes",
            "learning_rate",
            "gamma",
            "entropy_coeff",
            "baseline",
            "gae_lambda",
            "spatial_std",
        }
    )

    @classmethod
    def compatible_with(cls, game_name: str) -> tuple[bool, str | None]:
        if game_name != "sc2":
            return False, "This policy is SC2-specific; use game='sc2'."
        return True, None

    #: Set by behaviour cloning: a run that loads the file takes only the network from it.
    bc_clone = False

    def __init__(
        self,
        obs_spec: ObsSpec,
        hidden_sizes: list[int] | None = None,
        learning_rate: float = 0.0003,
        gamma: float = 0.995,
        entropy_coeff: float = 0.05,
        baseline: str = "value",
        gae_lambda: float = 0.95,
        spatial_std: float = 0.1,
        seed: int | None = None,
        race: str = "random",
    ) -> None:
        super().__init__(
            obs_spec=obs_spec,
            n_fn_ids=N_FUNCTION_IDS,
            n_spatial=N_SPATIAL_ROWS,
            action_fn=_sc2_action_fn,
            hidden_sizes=hidden_sizes,
            learning_rate=learning_rate,
            gamma=gamma,
            entropy_coeff=entropy_coeff,
            baseline=baseline,
            gae_lambda=gae_lambda,
            spatial_std=spatial_std,
            spatial_fn_ids=SPATIAL_FN_IDS,
            available_fn_ids_fn=_sc2_available_fn_ids_fn,
            seed=seed,
        )
        self._race = race
        # Permanent race mask — applied on top of the per-step available_fn_ids.
        self._race_fn_ids: frozenset[int] = fn_ids_for_race(race)

    def _build_fn_mask(self, available_fn_ids: set[int] | None) -> np.ndarray:
        """Mask combining the permanent race filter and per-step availability."""
        mask = np.ones(N_FUNCTION_IDS, dtype=bool)
        for i in range(N_FUNCTION_IDS):
            if i not in self._race_fn_ids or (available_fn_ids is not None and i not in available_fn_ids):
                mask[i] = False
        if not mask.any():
            mask[0] = True
        return mask

    def _ends_for_good(self, info: dict) -> bool:
        """A decided ladder game, or an episode that ends with no own units left.

        Minigames report no outcome, and ``terminated`` is also set at a map's
        own time limit, so unit death is read from the last observation: no
        army unit and no own pixel on screen.  The army count alone would also
        match economy maps, which have no army and end on time.
        """
        wiped_out = info.get("army_count") == 0 and info.get("screen_self_count") == 0
        return wiped_out or super()._ends_for_good(info)

    def to_cfg(self) -> dict:
        cfg = super().to_cfg()
        cfg["policy_type"] = "sc2_reinforce"
        cfg["race"] = self._race
        if self.bc_clone:
            cfg["bc_clone"] = True
        return cfg

    @classmethod
    def from_cfg(cls, cfg: dict, obs_spec: ObsSpec) -> SC2REINFORCEPolicy:  # type: ignore[override]
        """Reconstruct from a ``to_cfg()`` dict without requiring caller-supplied hooks."""
        obj = cls(
            obs_spec=obs_spec,
            hidden_sizes=cfg.get("hidden_sizes", [128, 64]),
            learning_rate=cfg.get("learning_rate", 0.0003),
            gamma=cfg.get("gamma", 0.995),
            entropy_coeff=cfg.get("entropy_coeff", 0.05),
            # Files without the key predate "value".
            baseline=cfg.get("baseline", "running_mean"),
            gae_lambda=cfg.get("gae_lambda", 0.95),
            spatial_std=cfg.get("spatial_std", 0.1),
            race=cfg.get("race", "random"),
        )
        if "trunk_weights" in cfg:
            obj._trunk_w = [np.array(w, dtype=np.float32) for w in cfg["trunk_weights"]]
            obj._trunk_b = [np.array(b, dtype=np.float32) for b in cfg["trunk_biases"]]
        if "fn_weights" in cfg:
            obj._fn_w = np.array(cfg["fn_weights"], dtype=np.float32)
            obj._fn_b = np.array(cfg["fn_biases"], dtype=np.float32)
        if "sp_weights" in cfg:
            obj._sp_w = np.array(cfg["sp_weights"], dtype=np.float32)
            obj._sp_b = np.array(cfg["sp_biases"], dtype=np.float32)
        if "baseline_value" in cfg:
            obj._baseline_val = float(cfg["baseline_value"])
        obj._load_value_weights(cfg)
        return obj

    @classmethod
    def _construct_or_resume(
        cls, *, obs_spec, head_names, discrete_actions, weights_file, policy_params, re_initialize
    ):
        pp = policy_params
        race = pp.get("_agent_race", "random")
        run = dict(
            learning_rate=pp.get("learning_rate", 0.0003),
            gamma=pp.get("gamma", 0.995),
            entropy_coeff=pp.get("entropy_coeff", 0.05),
            baseline=pp.get("baseline", "value"),
            gae_lambda=pp.get("gae_lambda", 0.95),
            spatial_std=pp.get("spatial_std", 0.1),
        )
        if os.path.exists(weights_file) and not re_initialize:
            with open(weights_file) as _f:
                cfg = yaml.safe_load(_f) or {}
            _check_typed_file(cfg, weights_file, "sc2_reinforce")
            if cfg.get("bc_clone"):
                # A BC warm start: the network is the clone's, the rest is this run's.
                cfg.update(run, race=race)
            # Weights saved before spatial_std existed take it from the config.
            cfg.setdefault("spatial_std", pp.get("spatial_std", 0.1))
            cfg.setdefault("gae_lambda", pp.get("gae_lambda", 0.95))
            policy = cls.from_cfg(cfg, obs_spec)
            if policy._baseline_type != "value" and pp.get("baseline", "value") == "value":
                logger.warning(
                    "[SC2REINFORCEPolicy] resuming with baseline %r, saved in %s, not 'value'. "
                    "To switch, set 'baseline: value' in that file.",
                    policy._baseline_type,
                    weights_file,
                )
            ts = trainer_state_path(weights_file)
            if os.path.exists(ts):
                try:
                    policy.load_trainer_state(ts)
                    logger.info("[SC2REINFORCEPolicy] loaded trainer state from %s", ts)
                except (ValueError, KeyError) as exc:
                    logger.warning("[SC2REINFORCEPolicy] could not load trainer state — %s", exc)
            return policy
        return cls(obs_spec=obs_spec, hidden_sizes=pp.get("hidden_sizes", [128, 64]), race=race, **run)


# ---------------------------------------------------------------------------
# SC2CMAESPolicy — CMA-ES over SC2MultiHeadLinearPolicy weight vectors
# ---------------------------------------------------------------------------

#: Number of spatial logits for SC2LSTMPolicy (3×3 grid).
N_LSTM_SPATIAL_CELLS: int = 9

#: 3×3 spatial grid: cell_idx → (x, y) ∈ [0, 1]².
_SPATIAL_GRID: np.ndarray = np.array(
    [(col / 2.0, row / 2.0) for row in range(3) for col in range(3)],
    dtype=np.float32,
)  # shape (9, 2)


@register_policy
class SC2CMAESPolicy(_FrameworkCMAES):
    """(μ/μ_w, λ)-CMA-ES over SC2MultiHeadLinearPolicy — thin framework subclass.

    Delegates all CMA-ES mechanics to :class:`framework.cmaes.CMAESPolicy`.
    Adds available-actions masking during inference.
    """

    POLICY_TYPE = "sc2_cmaes"
    LOOP_TYPE = "cmaes"
    VALID_POLICY_PARAMS = frozenset(
        {
            "population_size",
            "initial_sigma",
            "eval_episodes",
            "fn_subset",
            "initial_fn_bias",
            "initial_weights",
            "covariance",
        }
    )

    @classmethod
    def compatible_with(cls, game_name: str) -> tuple[bool, str | None]:
        if game_name != "sc2":
            return False, "This policy is SC2-specific; use game='sc2'."
        return True, None

    bc_clone = False  # set by behaviour cloning, not by a run

    def __init__(
        self,
        obs_spec: ObsSpec = SC2_MINIGAME_OBS_SPEC,
        population_size: int = 30,
        initial_sigma: float = 0.5,
        eval_episodes: int = 2,
        seed: int | None = None,
        race: str = "random",
        fn_subset: Any = None,
        initial_fn_bias: dict | None = None,
        covariance: str = "full",
        initial_weights: Any = None,
    ) -> None:
        # With the per_unit preset the search is over the shared per-unit weights.
        per_unit = is_per_unit_spec(obs_spec)
        _check_per_unit_params(per_unit, fn_subset, initial_fn_bias, initial_weights)
        if per_unit:
            fn_ids = _BASE_FN_IDS

            def _individual(spec: ObsSpec) -> Any:
                return SC2PerUnitPolicy(spec)

        else:
            fn_ids = resolve_fn_subset(fn_subset)
            _check_race_subset(fn_ids, race)

            def _individual(spec: ObsSpec) -> Any:
                return SC2MultiHeadLinearPolicy(spec, fn_ids=fn_ids)

        n_params = len(_individual(obs_spec).to_flat())

        def _factory(flat: np.ndarray, spec: ObsSpec) -> Any:
            return _individual(spec).with_flat(flat.astype(np.float32))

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
        # Parallel evaluation (n_workers > 1) rebuilds candidates in the
        # workers via ``_template.with_flat``.
        self._per_unit = per_unit
        self._template = _individual(obs_spec)
        if per_unit:
            self._prior = None if initial_weights is None else reference_weights(initial_weights, obs_spec)
        else:
            self._prior = _prior_weights(initial_fn_bias, fn_ids, obs_spec, race)
        self._fn_ids = fn_ids
        self._race: str = race
        self._race_fn_ids: frozenset[int] = fn_ids_for_race(race)
        self._available_fn_ids: set[int] | None = None

    def initialize_from_champion(self, champion: SC2MultiHeadLinearPolicy) -> None:
        _check_champion_subset(champion, self._fn_ids)
        super().initialize_from_champion(champion)

    def initialize_random(self) -> None:
        """Zero search mean, except the ``initial_fn_bias`` or ``initial_weights`` prior when configured."""
        super().initialize_random()
        if self._prior is not None and self._per_unit:
            self._dist._mean = self._prior.ravel().astype(np.float64)
        elif self._prior is not None:
            spatial = np.zeros((N_SPATIAL_ROWS, self._obs_spec.dim), dtype=np.float32)
            prior = SC2MultiHeadLinearPolicy(self._obs_spec, self._prior, spatial, fn_ids=self._fn_ids)
            self._dist._mean = prior.to_flat().astype(np.float64)

    def _build_fn_mask(self, available_fn_ids: set[int] | None) -> np.ndarray:
        """Mask over the fn-head rows (the ``fn_subset`` ids), as applied at inference."""
        return _fn_row_mask(self._fn_ids, self._race_fn_ids, available_fn_ids)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if self._champion is None:
            raise RuntimeError("SC2CMAESPolicy: no champion yet — run at least one generation first.")
        return self._champion._act(obs, self._race_fn_ids, self._available_fn_ids)

    def on_episode_start(self, **kwargs) -> None:
        self._available_fn_ids = _available_from_info(kwargs.get("info"))

    def update(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        **kwargs,
    ) -> None:
        self._available_fn_ids = _available_from_info(kwargs.get("info"))

    def on_episode_end(self) -> None:
        pass

    def to_cfg(self) -> dict:
        return {
            "policy_type": "sc2_cmaes",
            "population_size": self._lam,
            "sigma": float(self.sigma),
            "obs_dim": self._obs_spec.dim,
            "eval_episodes": self._eval_episodes,
            "champion_reward": float(self._champion_reward),
            **({"fn_subset": list(self._fn_ids)} if self._fn_ids != _BASE_FN_IDS else {}),
            **self._covariance_cfg(),
        }

    @classmethod
    def _construct_or_resume(
        cls, *, obs_spec, head_names, discrete_actions, weights_file, policy_params, re_initialize
    ):
        pp = policy_params
        policy = cls(
            obs_spec=obs_spec,
            fn_subset=pp.get("fn_subset"),
            population_size=pp.get("population_size", 30),
            initial_sigma=pp.get("initial_sigma", 0.5),
            eval_episodes=pp.get("eval_episodes", 2),
            race=pp.get("_agent_race", "random"),
            initial_fn_bias=pp.get("initial_fn_bias"),
            covariance=pp.get("covariance") or "full",
            initial_weights=pp.get("initial_weights"),
        )
        if os.path.exists(weights_file) and not re_initialize:
            with open(weights_file) as _f:
                cfg = yaml.safe_load(_f) or {}
            if not policy._per_unit:
                _check_linear_file(cfg, weights_file)
            if isinstance(cfg, dict):
                try:
                    if policy._per_unit:
                        champion = SC2PerUnitPolicy.from_cfg(cfg, obs_spec)
                    else:
                        champion = SC2MultiHeadLinearPolicy.from_cfg(cfg, obs_spec, fn_ids=policy._fn_ids)
                except ValueError as exc:
                    raise ValueError(f"{weights_file}: {exc}") from exc
                policy.initialize_from_champion(champion)
            ts = trainer_state_path(weights_file)
            if os.path.exists(ts):
                try:
                    policy.load_trainer_state(ts)
                    logger.info("[SC2CMAESPolicy] loaded trainer state from %s", ts)
                    configured = float(pp.get("initial_sigma", 0.5))
                    if is_clone_trainer_state(ts):  # no run has adapted its step size
                        policy._dist._sigma = configured
                    else:
                        warn_unmarked_clone(weights_file, "sigma", policy.sigma, 0.5, configured)
                except CovarianceModeMismatch:
                    raise  # going on would overwrite the saved distribution
                except (ValueError, KeyError) as exc:
                    if isinstance(exc, ValueError) and policy._per_unit:
                        raise ValueError(f"{ts} does not fit the per-unit weights: {exc}") from exc
                    if isinstance(exc, ValueError) and policy._fn_ids != _BASE_FN_IDS:
                        raise ValueError(
                            f"{ts} does not fit the configured fn_subset ({_fmt_ids(policy._fn_ids)}): {exc}"
                        ) from exc
                    logger.warning(
                        "[SC2CMAESPolicy] could not load trainer state — %s; continuing.",
                        exc,
                    )
        else:
            policy.initialize_random()
        return policy


# ---------------------------------------------------------------------------
# SC2LSTMPolicy — LSTM with two-head output for SC2
# ---------------------------------------------------------------------------


class SC2LSTMPolicy:
    """Single-layer LSTM policy with two-head output for StarCraft 2.

    The output layer maps hidden state → 15 values:
    - First 6 = fn logits  → softmax + available-actions masking → fn_idx
    - Last  9 = spatial logits → softmax → 3×3 grid cell_idx → (x, y)

    Parameters
    ----------
    obs_spec :
        Observation spec describing feature names and normalisation scales.
    hidden_size :
        LSTM hidden state dimensionality (default 64).
    reset_on_episode :
        If True (default), reset ``(h, c)`` to zeros at each episode start.
        Set to False to carry hidden state across truncated resets within the
        same match (useful for long ladder episodes).
    seed :
        Optional RNG seed.
    """

    #: Total output dimension: fn_head (6) + spatial_head (9).
    N_OUTPUT: int = N_FUNCTION_IDS + N_LSTM_SPATIAL_CELLS

    def __init__(
        self,
        obs_spec: ObsSpec,
        hidden_size: int = 64,
        reset_on_episode: bool = True,
        seed: int | None = None,
        race: str = "random",
    ) -> None:
        self._obs_spec = obs_spec
        self._hidden_size = hidden_size
        self._obs_dim = obs_spec.dim
        self._scales = obs_spec.scales
        self._reset_on_episode = reset_on_episode
        self._race: str = race
        self._race_fn_ids: frozenset[int] = fn_ids_for_race(race)

        h = hidden_size
        c_in = h + self._obs_dim
        rng = np.random.default_rng(seed)
        gain = np.sqrt(2.0 / c_in)

        # LSTM gates: forget, input, cell, output
        self._W_f = rng.standard_normal((h, c_in)).astype(np.float32) * gain
        self._b_f = np.zeros(h, dtype=np.float32)
        self._W_i = rng.standard_normal((h, c_in)).astype(np.float32) * gain
        self._b_i = np.zeros(h, dtype=np.float32)
        self._W_g = rng.standard_normal((h, c_in)).astype(np.float32) * gain
        self._b_g = np.zeros(h, dtype=np.float32)
        self._W_o = rng.standard_normal((h, c_in)).astype(np.float32) * gain
        self._b_o = np.zeros(h, dtype=np.float32)

        # Output head: hidden_size → 15 (6 fn logits + 9 spatial logits)
        self._W_out = rng.standard_normal((self.N_OUTPUT, h)).astype(np.float32) * np.sqrt(2.0 / h)
        self._b_out = np.zeros(self.N_OUTPUT, dtype=np.float32)

        self._h = np.zeros(h, dtype=np.float32)
        self._c = np.zeros(h, dtype=np.float32)

        self._rng = np.random.default_rng(seed)

        # Available fn_ids cache (set by on_episode_start / update callers).
        self._available_fn_ids: set[int] | None = None

    # ------------------------------------------------------------------
    # Flat weight interface (for CMA-ES)
    # ------------------------------------------------------------------

    @property
    def obs_dim(self) -> int:
        return self._obs_dim

    @property
    def flat_dim(self) -> int:
        h = self._hidden_size
        c_in = h + self._obs_dim
        # 4 LSTM gates × (h×c_in weights + h biases) + output (N_OUTPUT×h + N_OUTPUT)
        return 4 * (h * c_in + h) + self.N_OUTPUT * h + self.N_OUTPUT

    def to_flat(self) -> np.ndarray:
        return np.concatenate(
            [
                self._W_f.ravel(),
                self._b_f,
                self._W_i.ravel(),
                self._b_i,
                self._W_g.ravel(),
                self._b_g,
                self._W_o.ravel(),
                self._b_o,
                self._W_out.ravel(),
                self._b_out,
            ]
        ).astype(np.float32)

    def with_flat(self, flat: np.ndarray) -> SC2LSTMPolicy:
        flat = np.asarray(flat, dtype=np.float32)
        if flat.shape[0] != self.flat_dim:
            raise ValueError(f"SC2LSTMPolicy.with_flat: expected {self.flat_dim}, got {flat.shape[0]}")
        obj = object.__new__(SC2LSTMPolicy)
        obj._obs_spec = self._obs_spec
        obj._hidden_size = self._hidden_size
        obj._obs_dim = self._obs_dim
        obj._scales = self._scales
        obj._reset_on_episode = self._reset_on_episode
        obj._race = self._race
        obj._race_fn_ids = self._race_fn_ids
        obj._rng = np.random.default_rng()
        obj._available_fn_ids = None

        h = self._hidden_size
        c_in = h + self._obs_dim
        off = 0

        def _take(shape: tuple) -> np.ndarray:
            nonlocal off
            n = int(np.prod(shape))
            out = flat[off : off + n].reshape(shape).copy()
            off += n
            return out

        obj._W_f = _take((h, c_in))
        obj._b_f = _take((h,))
        obj._W_i = _take((h, c_in))
        obj._b_i = _take((h,))
        obj._W_g = _take((h, c_in))
        obj._b_g = _take((h,))
        obj._W_o = _take((h, c_in))
        obj._b_o = _take((h,))
        obj._W_out = _take((SC2LSTMPolicy.N_OUTPUT, h))
        obj._b_out = _take((SC2LSTMPolicy.N_OUTPUT,))
        obj._h = np.zeros(h, dtype=np.float32)
        obj._c = np.zeros(h, dtype=np.float32)
        return obj

    # ------------------------------------------------------------------
    # LSTM step
    # ------------------------------------------------------------------

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        z_s = z - z.max()
        e = np.exp(z_s)
        return e / e.sum()

    def _reset_hidden_state(self) -> None:
        self._h = np.zeros(self._hidden_size, dtype=np.float32)
        self._c = np.zeros(self._hidden_size, dtype=np.float32)

    def set_evaluation(self) -> str:
        """Nothing to switch off: the policy is stochastic by design."""
        return "function and click cell sampled from the policy (not greedy)"

    def on_episode_start(self, **kwargs) -> None:
        if self._reset_on_episode:
            self._reset_hidden_state()
        info = kwargs.get("info") or {}
        available = info.get("available_fn_ids")
        self._available_fn_ids = set(available) if available is not None else None

    def on_episode_end(self) -> None:
        if self._reset_on_episode:
            self._reset_hidden_state()

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        def _vsigmoid(z: np.ndarray) -> np.ndarray:
            return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))

        x = (obs / self._scales).astype(np.float32)
        hx = np.concatenate([self._h, x])
        f = _vsigmoid(self._W_f @ hx + self._b_f)
        i = _vsigmoid(self._W_i @ hx + self._b_i)
        g = np.tanh(self._W_g @ hx + self._b_g)
        o = _vsigmoid(self._W_o @ hx + self._b_o)

        self._c = f * self._c + i * g
        self._h = o * np.tanh(self._c)

        out = self._W_out @ self._h + self._b_out
        fn_logits = out[:N_FUNCTION_IDS].copy().astype(np.float64)
        sp_logits = out[N_FUNCTION_IDS:].astype(np.float64)

        # Permanent race mask + per-step available-actions mask.
        for k in range(N_FUNCTION_IDS):
            if k not in self._race_fn_ids or (self._available_fn_ids is not None and k not in self._available_fn_ids):
                fn_logits[k] = -np.inf
        if not np.isfinite(fn_logits).any():
            fn_logits[0] = 0.0  # fallback to no_op

        fn_probs = self._softmax(fn_logits)
        fn_idx = int(self._rng.choice(N_FUNCTION_IDS, p=fn_probs))
        cell_idx = int(self._rng.choice(N_LSTM_SPATIAL_CELLS, p=self._softmax(sp_logits)))
        x_out, y_out = float(_SPATIAL_GRID[cell_idx, 0]), float(_SPATIAL_GRID[cell_idx, 1])
        return np.array([fn_idx, x_out, y_out, 0.0], dtype=np.float32)

    def update(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        **kwargs,
    ) -> None:
        info = kwargs.get("info") or {}
        available = info.get("available_fn_ids")
        self._available_fn_ids = set(available) if available is not None else None

    # ------------------------------------------------------------------
    # Serialisation — YAML (to_cfg / from_cfg / save / load)
    # ------------------------------------------------------------------

    def to_cfg(self) -> dict:
        return {
            "policy_type": "sc2_lstm",
            "hidden_size": self._hidden_size,
            "reset_on_episode": self._reset_on_episode,
            "obs_dim": self._obs_dim,
            "W_f": self._W_f.tolist(),
            "b_f": self._b_f.tolist(),
            "W_i": self._W_i.tolist(),
            "b_i": self._b_i.tolist(),
            "W_g": self._W_g.tolist(),
            "b_g": self._b_g.tolist(),
            "W_o": self._W_o.tolist(),
            "b_o": self._b_o.tolist(),
            "W_out": self._W_out.tolist(),
            "b_out": self._b_out.tolist(),
        }

    def save(self, path: str) -> None:
        with atomic_path(path) as tmp, open(tmp, "w") as f:
            yaml.dump(self.to_cfg(), f, default_flow_style=False, sort_keys=False)

    @classmethod
    def from_cfg(cls, cfg: dict, obs_spec: ObsSpec, race: str = "random") -> SC2LSTMPolicy:
        obj = object.__new__(cls)
        obj._obs_spec = obs_spec
        obj._hidden_size = int(cfg["hidden_size"])
        obj._obs_dim = obs_spec.dim
        obj._scales = obs_spec.scales
        obj._reset_on_episode = bool(cfg.get("reset_on_episode", True))
        obj._race = race
        obj._race_fn_ids = fn_ids_for_race(obj._race)
        obj._available_fn_ids = None
        obj._W_f = np.array(cfg["W_f"], dtype=np.float32)
        obj._b_f = np.array(cfg["b_f"], dtype=np.float32)
        obj._W_i = np.array(cfg["W_i"], dtype=np.float32)
        obj._b_i = np.array(cfg["b_i"], dtype=np.float32)
        obj._W_g = np.array(cfg["W_g"], dtype=np.float32)
        obj._b_g = np.array(cfg["b_g"], dtype=np.float32)
        obj._W_o = np.array(cfg["W_o"], dtype=np.float32)
        obj._b_o = np.array(cfg["b_o"], dtype=np.float32)
        obj._W_out = np.array(cfg["W_out"], dtype=np.float32)
        obj._b_out = np.array(cfg["b_out"], dtype=np.float32)
        h = obj._hidden_size
        obj._h = np.zeros(h, dtype=np.float32)
        obj._c = np.zeros(h, dtype=np.float32)
        obj._rng = np.random.default_rng()
        return obj


# ---------------------------------------------------------------------------
# SC2LSTMEvolutionPolicy — thin subclass of framework LSTMEvolutionPolicy
# ---------------------------------------------------------------------------


@register_policy
class SC2LSTMEvolutionPolicy(_FrameworkLSTMEvo):
    """(μ/μ_w, λ)-isotropic ES wrapping :class:`SC2LSTMPolicy`.

    Thin subclass of :class:`framework.lstm.LSTMEvolutionPolicy` that uses
    :class:`SC2LSTMPolicy` as the inner individual instead of
    :class:`framework.lstm.LSTMCore`.  All evolutionary mechanics
    (``sample_population``, ``update_distribution``, step-size adaptation,
    trainer-state serialisation) are inherited from the framework class.

    Parameters
    ----------
    obs_spec :
        Observation spec for the target environment.
    hidden_size :
        LSTM hidden state dimensionality (default 64).
    population_size :
        λ — offspring evaluated per generation (default 20).
    initial_sigma :
        Starting perturbation scale (default 0.03).
    reset_on_episode :
        Forwarded to each :class:`SC2LSTMPolicy` individual.
    seed :
        Optional RNG seed.
    """

    POLICY_TYPE = "sc2_lstm"
    LOOP_TYPE = "cmaes"
    VALID_POLICY_PARAMS = frozenset(
        {
            "hidden_size",
            "population_size",
            "initial_sigma",
            "reset_on_episode",
        }
    )

    @classmethod
    def compatible_with(cls, game_name: str) -> tuple[bool, str | None]:
        if game_name != "sc2":
            return False, "This policy is SC2-specific; use game='sc2'."
        return True, None

    bc_clone = False  # set by behaviour cloning, not by a run

    def __init__(
        self,
        obs_spec: ObsSpec,
        hidden_size: int = 64,
        population_size: int = 20,
        initial_sigma: float = 0.03,
        reset_on_episode: bool = True,
        seed: int | None = None,
        race: str = "random",
    ) -> None:
        template = SC2LSTMPolicy(
            obs_spec=obs_spec,
            hidden_size=hidden_size,
            reset_on_episode=reset_on_episode,
            race=race,
        )
        super().__init__(
            obs_spec=obs_spec,
            hidden_size=hidden_size,
            population_size=population_size,
            initial_sigma=initial_sigma,
            seed=seed,
            _template=template,
        )
        self._reset_on_episode = reset_on_episode

    def to_cfg(self) -> dict:
        cfg = super().to_cfg()
        cfg["policy_type"] = "sc2_lstm"
        cfg["reset_on_episode"] = self._reset_on_episode
        return cfg

    def save(self, path: str) -> None:
        """Save champion in SC2LSTMPolicy YAML format."""
        if self._champion is not None:
            self._champion.save(path)

    @classmethod
    def _construct_or_resume(
        cls, *, obs_spec, head_names, discrete_actions, weights_file, policy_params, re_initialize
    ):
        pp = policy_params
        policy = cls(
            obs_spec=obs_spec,
            hidden_size=pp.get("hidden_size", 64),
            population_size=pp.get("population_size", 20),
            initial_sigma=pp.get("initial_sigma", 0.03),
            reset_on_episode=pp.get("reset_on_episode", True),
            race=pp.get("_agent_race", "random"),
        )
        if os.path.exists(weights_file) and not re_initialize:
            ts = trainer_state_path(weights_file)
            clone = is_clone_trainer_state(ts)
            with open(weights_file) as _f:
                cfg = yaml.safe_load(_f) or {}
            _check_typed_file(cfg, weights_file, "sc2_lstm")
            if clone:
                cfg["reset_on_episode"] = pp.get("reset_on_episode", True)
            champion = SC2LSTMPolicy.from_cfg(cfg, obs_spec, race=pp.get("_agent_race", "random"))
            policy.initialize_from_champion(champion)
            if os.path.exists(ts):
                try:
                    policy.load_trainer_state(ts)
                    logger.info("[SC2LSTMEvolutionPolicy] loaded trainer state from %s", ts)
                    configured = float(pp.get("initial_sigma", 0.03))
                    if clone:  # no run has adapted its step size
                        policy._sigma = configured
                    else:
                        warn_unmarked_clone(weights_file, "sigma", policy.sigma, 0.03, configured)
                except (ValueError, KeyError) as exc:
                    logger.warning(
                        "[SC2LSTMEvolutionPolicy] could not load trainer state — %s; continuing.",
                        exc,
                    )
        return policy
