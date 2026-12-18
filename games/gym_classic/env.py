"""Gymnasium classic-control / Box2D environment factory.

The wrapper itself is the shared :class:`framework.gym_support.GymnasiumEnv`;
this module only resolves the per-env facts and builds the reward calculator.
LunarLander needs the Box2D extra and is reported with an actionable error when
it is missing.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from framework.gym_support import GymActionCodec, GymnasiumEnv
from games.gym_classic.env_specs import DEFAULT_MAP_NAME, ClassicEnvSpec, resolve_env_spec
from games.gym_classic.obs_spec import build_obs_spec_for
from games.gym_classic.reward import GymClassicRewardCalculator, GymClassicRewardConfig

#: Nominal env steps per ``in_game_episode_s`` second (see README: Configuration).
STEPS_PER_SECOND = 50.0

BOX2D_HINT = (
    "{env} needs the Box2D physics extra, which is not installed.  Install it with:\n"
    '    pip install "gymnasium[box2d]"        # or: poetry install --with car_racing\n'
    "(the other gym_classic environments need no extras)."
)


def check_dependencies(spec: ClassicEnvSpec, map_name: str) -> None:
    """Raise ``ImportError`` with an install hint if *spec* needs Box2D and it is missing."""
    if spec.requires_box2d and importlib.util.find_spec("Box2D") is None:
        raise ImportError(BOX2D_HINT.format(env=map_name))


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
    neither, the env's default episode length is used.
    """
    spec = resolve_env_spec(map_name)
    check_dependencies(spec, map_name)

    experiment_dir = Path(experiment_dir)
    reward_cfg_path = experiment_dir / "reward_config.yaml"
    reward_config = (
        GymClassicRewardConfig.from_yaml(str(reward_cfg_path)) if reward_cfg_path.exists() else GymClassicRewardConfig()
    )

    if max_episode_steps is None:
        seconds = max_episode_time_s if max_episode_time_s is not None else spec.default_episode_s
        max_episode_steps = int(seconds * STEPS_PER_SECOND)

    codec = GymActionCodec(spec.action_space, n_levels=discrete_levels)
    return GymnasiumEnv(
        map_name,
        obs_dim=build_obs_spec_for(spec).dim,
        codec=codec,
        reward_calc=GymClassicRewardCalculator(reward_config),
        max_episode_steps=max_episode_steps,
        steps_per_second=STEPS_PER_SECOND,
        classify_termination=spec.classify_termination,
        render_mode=render_mode,
    )
