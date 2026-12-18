"""Per-environment facts for the Gymnasium classic-control / Box2D suite.

Each :class:`ClassicEnvSpec` records everything the adapter needs *before* an
env exists (observation names/scales, action-space shape, how a terminal step
is classified), so the GameSpec can be built without importing Box2D or
instantiating a simulator.  Feature scales follow the ranges documented on
each env's Gymnasium page; they only affect policy input normalisation.

Env ids are matched on their base name, so ``CartPole-v0`` / ``CartPole-v1``
and ``LunarLander-v2`` / ``LunarLander-v3`` all resolve (the version suffix is
passed to ``gymnasium.make`` unchanged).
"""

from __future__ import annotations

import dataclasses
import math
import re

from gymnasium import spaces

from framework.gym_support import TerminationClassifier

_ID_RE = re.compile(r"^(?P<base>[A-Za-z0-9]+)-v\d+$")

DEFAULT_MAP_NAME = "CartPole-v1"


# ---------------------------------------------------------------------------
# Terminal-step classification
# ---------------------------------------------------------------------------


def _classify(on_terminated: str | None) -> TerminationClassifier:
    def classify(terminated: bool, truncated: bool, native_reward: float, info: dict) -> str | None:
        if terminated:
            return on_terminated
        if truncated:
            return "timeout"
        return None

    return classify


def _classify_lunar_lander(terminated: bool, truncated: bool, native_reward: float, info: dict) -> str | None:
    """LunarLander ends with +100 when the lander comes to rest, -100 on a crash / flying off-screen."""
    if terminated:
        return "finish" if native_reward >= 100.0 else "crash"
    if truncated:
        return "timeout"
    return None


# ---------------------------------------------------------------------------
# Spec table
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ClassicEnvSpec:
    """Static description of one supported environment."""

    base_name: str
    obs_names: tuple[str, ...]
    obs_scales: tuple[float, ...]
    obs_descriptions: tuple[str, ...]
    action_space: spaces.Space
    classify_termination: TerminationClassifier
    #: ``in_game_episode_s`` that reproduces Gymnasium's own step limit at the nominal 50 steps/s.
    default_episode_s: float
    requires_box2d: bool = False
    #: Gymnasium's published ``reward_threshold`` ("solved" = mean return over 100 episodes), if any.
    reward_threshold: float | None = None
    #: One-line description of what ``terminated`` / the native reward mean (used in the README).
    summary: str = ""


_ENV_SPECS: tuple[ClassicEnvSpec, ...] = (
    ClassicEnvSpec(
        base_name="CartPole",
        obs_names=("cart_position", "cart_velocity", "pole_angle", "pole_angular_velocity"),
        obs_scales=(2.4, 3.0, 0.2095, 3.5),
        obs_descriptions=(
            "Cart position (m); episode ends beyond +-2.4",
            "Cart velocity (m/s)",
            "Pole angle from vertical (rad); episode ends beyond +-12 degrees",
            "Pole angular velocity (rad/s)",
        ),
        action_space=spaces.Discrete(2),
        classify_termination=_classify("crash"),
        default_episode_s=10.0,
        reward_threshold=475.0,
        summary="+1 per step survived; `terminated` = pole fell / cart left the track.",
    ),
    ClassicEnvSpec(
        base_name="MountainCar",
        obs_names=("position", "velocity"),
        obs_scales=(1.2, 0.07),
        obs_descriptions=("Car position along the track", "Car velocity"),
        action_space=spaces.Discrete(3),
        classify_termination=_classify("finish"),
        default_episode_s=4.0,
        reward_threshold=-110.0,
        summary="-1 per step; `terminated` = reached the flag (position >= 0.5).",
    ),
    ClassicEnvSpec(
        base_name="Acrobot",
        obs_names=("cos_theta1", "sin_theta1", "cos_theta2", "sin_theta2", "theta1_dot", "theta2_dot"),
        obs_scales=(1.0, 1.0, 1.0, 1.0, 4 * math.pi, 9 * math.pi),
        obs_descriptions=(
            "cos of the first link angle",
            "sin of the first link angle",
            "cos of the second link angle (relative to the first)",
            "sin of the second link angle (relative to the first)",
            "Angular velocity of the first link (rad/s)",
            "Angular velocity of the second link (rad/s)",
        ),
        action_space=spaces.Discrete(3),
        classify_termination=_classify("finish"),
        default_episode_s=10.0,
        reward_threshold=-100.0,
        summary="-1 per step; `terminated` = free end swung above the target height.",
    ),
    ClassicEnvSpec(
        base_name="Pendulum",
        obs_names=("cos_theta", "sin_theta", "theta_dot"),
        obs_scales=(1.0, 1.0, 8.0),
        obs_descriptions=("cos of the pendulum angle", "sin of the pendulum angle", "Angular velocity (rad/s)"),
        action_space=spaces.Box(low=-2.0, high=2.0, shape=(1,)),
        classify_termination=_classify(None),
        default_episode_s=4.0,
        summary="Negative cost per step (angle, velocity and torque penalties); never terminates, only times out.",
    ),
    ClassicEnvSpec(
        base_name="LunarLander",
        obs_names=(
            "x",
            "y",
            "x_velocity",
            "y_velocity",
            "angle",
            "angular_velocity",
            "left_leg_contact",
            "right_leg_contact",
        ),
        obs_scales=(1.5, 1.5, 5.0, 5.0, math.pi, 5.0, 1.0, 1.0),
        obs_descriptions=(
            "Horizontal position relative to the landing pad",
            "Vertical position relative to the landing pad",
            "Horizontal velocity",
            "Vertical velocity",
            "Lander angle (rad)",
            "Angular velocity",
            "Left leg touching the ground (0/1)",
            "Right leg touching the ground (0/1)",
        ),
        action_space=spaces.Discrete(4),
        classify_termination=_classify_lunar_lander,
        default_episode_s=20.0,
        reward_threshold=200.0,
        requires_box2d=True,
        summary="Shaped reward; `terminated` with +100 = came to rest on the pad, -100 = crashed / left the screen.",
    ),
)

CLASSIC_ENV_SPECS: dict[str, ClassicEnvSpec] = {s.base_name: s for s in _ENV_SPECS}

#: Supported ids as shown in docs and error messages.
SUPPORTED_ENV_IDS: tuple[str, ...] = (
    "CartPole-v1",
    "MountainCar-v0",
    "Acrobot-v1",
    "Pendulum-v1",
    "LunarLander-v3",
)


def resolve_env_spec(map_name: str) -> ClassicEnvSpec:
    """Return the :class:`ClassicEnvSpec` for a Gymnasium id such as ``"CartPole-v1"``."""
    m = _ID_RE.match(map_name or "")
    spec = CLASSIC_ENV_SPECS.get(m.group("base")) if m else None
    if spec is None:
        raise ValueError(
            f"Unsupported gym_classic map_name {map_name!r}. Supported environments: {', '.join(SUPPORTED_ENV_IDS)} "
            "(any version suffix of these base names is accepted)."
        )
    return spec


__all__ = [
    "CLASSIC_ENV_SPECS",
    "DEFAULT_MAP_NAME",
    "SUPPORTED_ENV_IDS",
    "ClassicEnvSpec",
    "resolve_env_spec",
]
