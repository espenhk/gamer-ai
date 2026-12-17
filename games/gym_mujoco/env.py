"""Gymnasium MuJoCo environment factory.

The wrapper itself is the shared :class:`framework.gym_support.GymnasiumEnv`;
this module only resolves the per-env facts and builds the reward calculator.
"""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path

from framework.gym_support import GymActionCodec, GymnasiumEnv
from games.gym_mujoco.env_specs import DEFAULT_MAP_NAME, STEPS_PER_SECOND, MujocoEnvSpec, resolve_env_spec
from games.gym_mujoco.obs_spec import build_obs_spec_for
from games.gym_mujoco.reward import GymMujocoRewardCalculator, GymMujocoRewardConfig

logger = logging.getLogger(__name__)

_MAX_LOGGED_WARNINGS = 32
_logged_warnings: set[str] = set()


def _route_mujoco_warnings() -> None:
    """Send MuJoCo's C-level warnings to ``logging`` instead of ``MUJOCO_LOG.TXT`` in the cwd.

    MuJoCo otherwise appends e.g. the ``settotalmass`` deprecation warning of HalfCheetah to a file in
    the working directory on every run.  Each distinct message is logged once (bounded set).
    """
    import mujoco  # noqa: PLC0415 — only reached after check_dependencies

    def _on_warning(msg: str) -> None:
        if msg not in _logged_warnings and len(_logged_warnings) < _MAX_LOGGED_WARNINGS:
            _logged_warnings.add(msg)
            logger.warning("MuJoCo: %s", msg)

    mujoco.set_mju_user_warning(_on_warning)


MUJOCO_HINT = (
    "{env} needs the MuJoCo physics bindings, which are not installed.  Install them with:\n"
    '    pip install "gymnasium[mujoco]"        # or: poetry install --with gym_mujoco\n'
    "(the `mujoco` wheel is on PyPI and needs no licence)."
)


def check_dependencies(spec: MujocoEnvSpec, map_name: str) -> None:
    """Raise ``ImportError`` with an install hint if the ``mujoco`` package is missing."""
    if importlib.util.find_spec("mujoco") is None:
        raise ImportError(MUJOCO_HINT.format(env=map_name))


def make_env(
    experiment_dir: str | Path,
    map_name: str = DEFAULT_MAP_NAME,
    max_episode_time_s: float | None = None,
    max_episode_steps: int | None = None,
    discrete_levels: int | None = None,
    render_mode: str | None = None,
) -> GymnasiumEnv:
    """Build the env for *map_name* from an experiment directory.

    ``max_episode_steps`` (if given) wins over ``max_episode_time_s``; with
    neither, Gymnasium's own 1000-step limit is used.
    """
    spec = resolve_env_spec(map_name)
    check_dependencies(spec, map_name)
    _route_mujoco_warnings()

    experiment_dir = Path(experiment_dir)
    reward_cfg_path = experiment_dir / "reward_config.yaml"
    reward_config = (
        GymMujocoRewardConfig.from_yaml(str(reward_cfg_path)) if reward_cfg_path.exists() else GymMujocoRewardConfig()
    )

    if max_episode_steps is None:
        seconds = max_episode_time_s if max_episode_time_s is not None else spec.default_episode_s
        max_episode_steps = int(seconds * STEPS_PER_SECOND)

    codec = GymActionCodec(spec.action_space, head_names=list(spec.action_names), n_levels=discrete_levels)
    return GymnasiumEnv(
        map_name,
        obs_dim=build_obs_spec_for(spec).dim,
        codec=codec,
        reward_calc=GymMujocoRewardCalculator(reward_config),
        max_episode_steps=max_episode_steps,
        steps_per_second=STEPS_PER_SECOND,
        classify_termination=spec.classify_termination,
        render_mode=render_mode,
    )
