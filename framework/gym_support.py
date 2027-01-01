"""Shared plumbing for games built on stock Gymnasium environments.

Several games in this repo are thin wrappers over ``gymnasium.make(<id>)``
(``gym_classic`` today, ``gym_mujoco`` next).  Everything those wrappers have
in common lives here so a new Gymnasium family only has to supply a table of
per-env facts (feature names/scales, how a terminal step is classified, the
sim rate):

* :func:`obs_spec_from_box_space` — build an :class:`ObsSpec` from a ``Box``
  observation space (with optional hand-written names/scales).
* :class:`GymActionCodec` — maps the framework's action encoding onto a
  Gymnasium ``Discrete`` or ``Box`` action space and builds the matching
  ``discrete_actions`` table for tabular / DQN-style policies.
* :class:`GymRewardConfig` / :class:`GymRewardCalculator` — the native reward
  plus the four tuning knobs shared by every Gymnasium family.
* :class:`GymnasiumEnv` — the :class:`BaseGameEnv` wrapper that ties the above
  together.

Action encoding
---------------
Every env built on this module exposes ``action_space = Box(-1, 1, (n_heads,))``
and the framework policies output values in ``[-1, 1]`` on their first head
(``hill_climbing`` / ``genetic`` / ``cmaes`` clip to it, ``neural_net`` uses
``tanh``).  :class:`GymActionCodec` decodes that value:

* ``Discrete(n)`` — a single head; ``[-1, 1]`` is split into ``n`` equal-width
  bins and the index of the bin containing the value is sent to the env.  The
  ``discrete_actions`` table holds the bin centres, so every row decodes to its
  own index and no action is favoured by a wider bin.
* ``Box`` — one head per action dimension; each value is rescaled from
  ``[-1, 1]`` onto that dimension's ``[low, high]``.

``discrete_actions`` rows (what ``epsilon_greedy`` / ``ucb_q`` / ``neural_dqn``
/ ``reinforce`` emit) are rows of *already-encoded* values, so they pass through
the same decode path.  There is deliberately no "integer means index" shortcut:
that heuristic is ambiguous for values such as ``0.0`` / ``1.0`` which are
legitimate continuous outputs too.

Only heads beyond the first are thresholded to ``{0, 1}`` by
``WeightedLinearPolicy`` / ``NeuralNetPolicy`` (the steer/accel/brake
convention).  Multi-dimensional ``Box`` envs therefore get a degraded signal on
heads 1.. from those two policies; see ``games/gym_classic/README.md``.

Memory: the only state that grows within an episode is the per-action counter,
which has at most ``n`` keys and is cleared in ``reset()``.
"""

from __future__ import annotations

import dataclasses
import itertools
import logging
from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np
import yaml
from gymnasium import spaces

from framework.base_env import BaseGameEnv
from framework.base_reward import RewardCalculatorBase
from framework.obs_spec import ObsDim, ObsSpec

logger = logging.getLogger(__name__)

#: Largest ``discrete_actions`` table :class:`GymActionCodec` will build from a
#: multi-dimensional ``Box`` before falling back to axis-aligned rows.
MAX_DISCRETE_TABLE_ROWS = 4096

#: Default number of evenly spaced levels for a 1-D ``Box`` action.
DEFAULT_BOX_LEVELS = 5

#: Default per-dimension levels for a multi-dimensional ``Box`` (-1, 0, +1).
DEFAULT_MULTI_BOX_LEVELS = 3


# ---------------------------------------------------------------------------
# Observation spec
# ---------------------------------------------------------------------------


def obs_spec_from_box_space(
    space: spaces.Box,
    names: list[str] | None = None,
    scales: list[float] | None = None,
    descriptions: list[str] | None = None,
    *,
    prefix: str = "obs",
) -> ObsSpec:
    """Build an :class:`ObsSpec` from a flat ``Box`` observation space.

    ``names`` / ``scales`` / ``descriptions`` are optional hand-written
    overrides and must have one entry per observation dimension.  When
    ``names`` is omitted features are called ``<prefix>_000``, ``<prefix>_001``…
    When ``scales`` is omitted each scale is ``max(|low|, |high|)`` for finite
    bounds and ``1.0`` for unbounded or degenerate (zero-range) dimensions.
    """
    if not isinstance(space, spaces.Box) or len(space.shape) != 1:
        raise TypeError(f"obs_spec_from_box_space needs a flat 1-D Box space, got {space!r}")
    dim = int(space.shape[0])
    for label, seq in (("names", names), ("scales", scales), ("descriptions", descriptions)):
        if seq is not None and len(seq) != dim:
            raise ValueError(f"{label} has {len(seq)} entries but the observation space has {dim} dimensions")

    low = np.asarray(space.low, dtype=np.float64)
    high = np.asarray(space.high, dtype=np.float64)
    dims: list[ObsDim] = []
    for i in range(dim):
        if scales is not None:
            scale = float(scales[i])
        else:
            bound = max(abs(low[i]), abs(high[i]))
            scale = float(bound) if np.isfinite(bound) and bound > 0 else 1.0
        if scale <= 0 or not np.isfinite(scale):
            raise ValueError(f"scale for dimension {i} must be a positive finite number, got {scale}")
        name = names[i] if names is not None else f"{prefix}_{i:03d}"
        desc = descriptions[i] if descriptions is not None else f"Observation dimension {i}"
        dims.append(ObsDim(name, scale, desc))
    return ObsSpec(dims)


# ---------------------------------------------------------------------------
# Action codec
# ---------------------------------------------------------------------------


class GymActionCodec:
    """Translate between framework actions in ``[-1, 1]`` and a Gymnasium space.

    Parameters
    ----------
    action_space:
        A ``Discrete`` or ``Box`` action space.  Anything else (``MultiDiscrete``,
        ``Dict``, …) raises ``TypeError``.
    head_names:
        Optional names for the policy heads (one per action dimension).  Defaults
        to ``["action"]`` for ``Discrete`` and ``["action_0", …]`` for ``Box``.
    n_levels:
        Number of evenly spaced values per dimension in the ``discrete_actions``
        table built for ``Box`` spaces (default 5 for 1-D, 3 for N-D).  Ignored
        for ``Discrete`` spaces, whose table always has one row per action.
    max_table_rows:
        If the full cartesian table of an N-D ``Box`` would exceed this many
        rows, fall back to ``2·N + 1`` axis-aligned rows (zero action plus ±1 on
        each axis) so tabular / DQN policies stay tractable.
    """

    def __init__(
        self,
        action_space: spaces.Space,
        head_names: list[str] | None = None,
        n_levels: int | None = None,
        max_table_rows: int = MAX_DISCRETE_TABLE_ROWS,
    ) -> None:
        if isinstance(action_space, spaces.Discrete):
            self._kind = "discrete"
            self._n = int(action_space.n)
            self._start = int(action_space.start)
            self._n_heads = 1
            if self._n < 1:
                raise ValueError("Discrete action space must have at least one action")
        elif isinstance(action_space, spaces.Box):
            if len(action_space.shape) != 1:
                raise TypeError(f"Box action space must be 1-D, got shape {action_space.shape}")
            self._kind = "box"
            self._n = 0
            self._start = 0
            self._n_heads = int(action_space.shape[0])
            self._low = np.asarray(action_space.low, dtype=np.float64)
            self._high = np.asarray(action_space.high, dtype=np.float64)
            if not (np.all(np.isfinite(self._low)) and np.all(np.isfinite(self._high))):
                raise ValueError("Box action space must have finite bounds so [-1, 1] can be rescaled onto it")
        else:
            raise TypeError(
                f"Unsupported action space {type(action_space).__name__}; only Discrete and Box are supported"
            )

        default_names = ["action"] if self._kind == "discrete" else [f"action_{i}" for i in range(self._n_heads)]
        self._head_names = list(head_names) if head_names is not None else default_names
        if len(self._head_names) != self._n_heads:
            raise ValueError(f"head_names has {len(self._head_names)} entries but the action space has {self._n_heads}")
        self._n_levels = n_levels
        self._max_table_rows = int(max_table_rows)
        self._table = self._build_table()

    # -- properties ---------------------------------------------------------

    @property
    def is_discrete(self) -> bool:
        return self._kind == "discrete"

    @property
    def n_heads(self) -> int:
        return self._n_heads

    @property
    def head_names(self) -> list[str]:
        return list(self._head_names)

    @property
    def n_actions(self) -> int:
        """Number of actions for ``Discrete`` spaces (0 for ``Box``)."""
        return self._n

    @property
    def discrete_actions(self) -> np.ndarray:
        """``(rows, n_heads)`` float32 table of encoded actions for tabular/DQN policies."""
        return self._table.copy()

    @property
    def normalised_space(self) -> spaces.Box:
        """The ``Box(-1, 1, (n_heads,))`` the framework-facing env should expose."""
        return spaces.Box(low=-1.0, high=1.0, shape=(self._n_heads,), dtype=np.float32)

    # -- table --------------------------------------------------------------

    def _build_table(self) -> np.ndarray:
        if self._kind == "discrete":
            # Centres of n equal-width bins on [-1, 1]; n == 1 gives [0.0].
            return (-1.0 + (2.0 * np.arange(self._n) + 1.0) / self._n).astype(np.float32).reshape(-1, 1)

        if self._n_heads == 1:
            levels = self._n_levels if self._n_levels is not None else DEFAULT_BOX_LEVELS
            if levels < 2:
                raise ValueError("n_levels must be at least 2")
            return np.linspace(-1.0, 1.0, levels, dtype=np.float32).reshape(-1, 1)

        levels = self._n_levels if self._n_levels is not None else DEFAULT_MULTI_BOX_LEVELS
        if levels < 2:
            raise ValueError("n_levels must be at least 2")
        if levels**self._n_heads <= self._max_table_rows:
            grid = np.linspace(-1.0, 1.0, levels, dtype=np.float32)
            return np.array(list(itertools.product(grid, repeat=self._n_heads)), dtype=np.float32)
        rows = [np.zeros(self._n_heads, dtype=np.float32)]
        for i in range(self._n_heads):
            for sign in (-1.0, 1.0):
                row = np.zeros(self._n_heads, dtype=np.float32)
                row[i] = sign
                rows.append(row)
        logger.info(
            "Full %d-level table over %d action dims would exceed %d rows; using %d axis-aligned rows",
            levels,
            self._n_heads,
            self._max_table_rows,
            len(rows),
        )
        return np.stack(rows).astype(np.float32)

    # -- decode -------------------------------------------------------------

    def decode(self, action: Any) -> int | np.ndarray:
        """Map a framework action vector in ``[-1, 1]`` to the env's native action."""
        arr = np.asarray(action, dtype=np.float64).reshape(-1)
        if self._kind == "discrete":
            return self._decode_discrete(float(arr[0]) if arr.size else 0.0)
        if arr.size < self._n_heads:
            arr = np.pad(arr, (0, self._n_heads - arr.size))
        arr = np.nan_to_num(arr[: self._n_heads], nan=0.0, posinf=1.0, neginf=-1.0)
        unit = (np.clip(arr, -1.0, 1.0) + 1.0) * 0.5
        return (self._low + unit * (self._high - self._low)).astype(np.float32)

    def decode_index(self, action: Any) -> int:
        """Discrete spaces only: the env-space integer action for *action* (including ``start``)."""
        if self._kind != "discrete":
            raise TypeError("decode_index is only defined for Discrete action spaces")
        return int(self.decode(action))

    def _decode_discrete(self, value: float) -> int:
        if not np.isfinite(value):
            value = 0.0
        idx = int((np.clip(value, -1.0, 1.0) + 1.0) * 0.5 * self._n)  # equal-width bins
        return self._start + min(max(idx, 0), self._n - 1)


# ---------------------------------------------------------------------------
# Reward
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class GymRewardConfig:
    """Reward knobs shared by Gymnasium-backed games.

    The env's own reward is the primary signal; the other knobs are optional
    shaping on top.  ``finish_bonus`` / ``crash_penalty`` fire on the step whose
    ``info["termination_reason"]`` is ``"finish"`` / ``"crash"``.
    """

    native_reward_scale: float = 1.0
    step_penalty: float = 0.0
    finish_bonus: float = 0.0
    crash_penalty: float = 0.0

    @classmethod
    def from_yaml(cls, path: str):
        with open(path) as f:
            d = yaml.safe_load(f) or {}
        if not isinstance(d, dict):
            raise ValueError(f"{path}: expected a mapping of reward keys, got {type(d).__name__}")
        unknown = sorted(set(d) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"{path}: unknown reward keys {unknown}; valid keys: {sorted(cls.__dataclass_fields__)}")
        return cls(**d)


class GymRewardCalculator(RewardCalculatorBase):
    """``native * scale + step_penalty`` plus the terminal bonus / penalty."""

    def __init__(self, config: GymRewardConfig) -> None:
        self._cfg = config

    def reset(self) -> None:
        pass

    def compute(
        self,
        prev_state: Any,
        curr_state: Any,
        finished: bool,
        elapsed_s: float,
        info: dict,
        n_ticks: int = 1,
    ) -> float:
        return self.compute_with_components(prev_state, curr_state, finished, elapsed_s, info, n_ticks)[0]

    def compute_with_components(
        self,
        prev_state: Any,
        curr_state: Any,
        finished: bool,
        elapsed_s: float,
        info: dict,
        n_ticks: int = 1,
    ) -> tuple[float, dict]:
        cfg = self._cfg
        components = {
            "native": cfg.native_reward_scale * float(info.get("native_reward", 0.0)),
            "step_penalty": cfg.step_penalty * n_ticks,
            "finish_bonus": cfg.finish_bonus if finished else 0.0,
            "crash_penalty": cfg.crash_penalty if info.get("termination_reason") == "crash" else 0.0,
        }
        return float(sum(components.values())), components


# ---------------------------------------------------------------------------
# Env wrapper
# ---------------------------------------------------------------------------

#: ``(terminated, truncated, native_reward, info) -> termination_reason | None``
TerminationClassifier = Callable[[bool, bool, float, dict], "str | None"]


def default_termination_classifier(terminated: bool, truncated: bool, native_reward: float, info: dict) -> str | None:
    """``terminated`` → ``"finish"``, ``truncated`` → ``"timeout"``, else ``None``."""
    if terminated:
        return "finish"
    if truncated:
        return "timeout"
    return None


class GymnasiumEnv(BaseGameEnv):
    """:class:`BaseGameEnv` over ``gymnasium.make(env_id)``.

    Parameters
    ----------
    env_id:
        Gymnasium id, e.g. ``"CartPole-v1"``.
    obs_dim:
        Expected flat observation length (``ObsSpec.dim``).  A mismatch raises
        instead of silently padding, so a Gymnasium version that changes an env's
        observation is noticed immediately.
    codec:
        The :class:`GymActionCodec` for this env's action space.
    reward_calc:
        Reward calculator; receives ``info["native_reward"]`` and
        ``info["termination_reason"]``.
    max_episode_steps:
        Step cap installed on the Gymnasium ``TimeLimit`` wrapper.
    steps_per_second:
        Nominal rate converting ``in_game_episode_s`` ↔ steps for
        :meth:`get_episode_time_limit` / :meth:`set_episode_time_limit`.
    classify_termination:
        Maps a terminal step to ``info["termination_reason"]`` — see
        :data:`TerminationClassifier`.
    make_kwargs:
        Extra keyword arguments for ``gymnasium.make``.
    scale_episode_length:
        Opt in to the training loop's progressive 25% → 100% episode-length
        schedule (see :meth:`get_episode_time_limit`).  Off by default.
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        env_id: str,
        *,
        obs_dim: int,
        codec: GymActionCodec,
        reward_calc: GymRewardCalculator,
        max_episode_steps: int,
        steps_per_second: float = 50.0,
        classify_termination: TerminationClassifier = default_termination_classifier,
        make_kwargs: dict[str, Any] | None = None,
        render_mode: str | None = None,
        scale_episode_length: bool = False,
    ) -> None:
        super().__init__()
        self._env_id = env_id
        self._scale_episode_length = bool(scale_episode_length)
        self._obs_dim = int(obs_dim)
        self._codec = codec
        self._reward_calc = reward_calc
        self._max_episode_steps = max(1, int(max_episode_steps))
        self._steps_per_second = float(steps_per_second)
        self._classify = classify_termination

        kwargs = dict(make_kwargs or {})
        if render_mode is not None:
            kwargs["render_mode"] = render_mode
        self._env = gym.make(env_id, max_episode_steps=self._max_episode_steps, **kwargs)

        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self._obs_dim,), dtype=np.float32)
        self.action_space = codec.normalised_space

        self._step_count = 0
        self._episode_action_counts: dict[int, int] = {}

    # -- properties ---------------------------------------------------------

    @property
    def env_id(self) -> str:
        return self._env_id

    @property
    def codec(self) -> GymActionCodec:
        return self._codec

    # -- gymnasium interface ------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        raw_obs, info = self._env.reset(seed=seed, options=options)
        self._step_count = 0
        self._episode_action_counts = {}
        self._reward_calc.reset()
        return self._build_obs(raw_obs), info

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict]:
        env_action = self._codec.decode(action)
        raw_obs, native_reward, terminated, truncated, info = self._env.step(env_action)
        self._step_count += 1

        info["native_reward"] = float(native_reward)
        info["termination_reason"] = self._classify(bool(terminated), bool(truncated), float(native_reward), info)
        if self._codec.is_discrete:
            idx = int(env_action)
            info["action_index"] = idx
            self._episode_action_counts[idx] = self._episode_action_counts.get(idx, 0) + 1
            if terminated or truncated:
                info["episode_action_counts"] = dict(self._episode_action_counts)
                info["episode_action_name_map"] = {i: f"action_{i}" for i in range(self._codec.n_actions)}

        reward = self._reward_calc.compute(
            prev_state=None,
            curr_state=None,
            finished=info["termination_reason"] == "finish",
            elapsed_s=self._step_count / self._steps_per_second,
            info=info,
        )
        return self._build_obs(raw_obs), float(reward), bool(terminated), bool(truncated), info

    def close(self) -> None:
        self._env.close()

    # -- BaseGameEnv hooks --------------------------------------------------

    def _build_obs(self, step: Any) -> np.ndarray:
        arr = np.asarray(step, dtype=np.float32).reshape(-1)
        if arr.shape[0] != self._obs_dim:
            raise ValueError(
                f"{self._env_id} returned a {arr.shape[0]}-dim observation but the ObsSpec declares {self._obs_dim}"
            )
        return arr

    @property
    def max_episode_steps(self) -> int:
        """The step cap of an episode, recorded by ``--eval``."""
        return self._max_episode_steps

    def get_episode_time_limit(self) -> float | None:
        """Report the step cap as a time limit only when progressive scaling is opted in.

        The training loop scales episode length 25% → 100% over a run whenever
        this returns a number.  For benchmark envs that is actively harmful: with
        a negative per-step reward (MountainCar, Acrobot, Pendulum) a short early
        episode always scores "better" than a full-length one, so the first
        quarter's random policy would stay champion forever.  Returning ``None``
        keeps every episode at the configured length.
        """
        if not self._scale_episode_length:
            return None
        return self._max_episode_steps / self._steps_per_second

    def set_episode_time_limit(self, seconds: float) -> None:
        self._max_episode_steps = max(1, int(seconds * self._steps_per_second))
        # gym.make installs a TimeLimit wrapper with its own counter; update it too.
        inner = self._env
        while inner is not None:
            if hasattr(inner, "_max_episode_steps"):
                inner._max_episode_steps = self._max_episode_steps
                break
            inner = getattr(inner, "env", None)
