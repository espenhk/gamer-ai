"""Per-environment facts for the Gymnasium MuJoCo suite.

Each :class:`MujocoEnvSpec` records everything the adapter needs *before* an
env exists (observation names/scales, action-space shape, how a terminal step
is classified), so the GameSpec can be built without importing ``mujoco`` or
instantiating a simulator.

Observation layouts follow the Gymnasium ``-v5`` environment pages.  MuJoCo
observations are unbounded, so the per-dimension scales below are *chosen*, not
read off the space: each is a rough "typical large value" of that feature (a
joint range, a healthy-state bound, or the 99th-percentile magnitude seen under
random actions), so a normalised feature is mostly within a few units of zero.
They only affect policy input normalisation.

Env ids are matched on their base name, so ``Hopper-v4`` / ``Hopper-v5`` both
resolve, but the observation layouts here are the **v5** ones: the length check
in :class:`~framework.gym_support.GymnasiumEnv` rejects an older version whose
observation differs (e.g. ``Ant-v4`` has 27 dims by default).
"""

from __future__ import annotations

import dataclasses
import re

from gymnasium import spaces

from framework.gym_support import TerminationClassifier

_ID_RE = re.compile(r"^(?P<base>[A-Za-z0-9]+)-v\d+$")

DEFAULT_MAP_NAME = "Hopper-v5"

#: Nominal env steps per ``in_game_episode_s`` second.  20 s = 1000 steps, the
#: Gymnasium step limit of every supported env.
STEPS_PER_SECOND = 50.0


def _classify(terminated: bool, truncated: bool, native_reward: float, info: dict) -> str | None:
    """MuJoCo locomotion envs terminate when the robot becomes unhealthy (falls); there is no goal."""
    if terminated:
        return "crash"
    if truncated:
        return "timeout"
    return None


@dataclasses.dataclass(frozen=True)
class MujocoEnvSpec:
    """Static description of one supported environment."""

    base_name: str
    obs_names: tuple[str, ...]
    obs_scales: tuple[float, ...]
    obs_descriptions: tuple[str, ...]
    action_names: tuple[str, ...]
    #: Per-actuator ``(low, high)`` bound of the native action space (Humanoid is +-0.4, the rest +-1).
    action_bound: float
    classify_termination: TerminationClassifier
    #: ``in_game_episode_s`` that reproduces Gymnasium's own 1000-step limit at the nominal 50 steps/s.
    default_episode_s: float
    #: Gymnasium's published ``reward_threshold`` ("solved"), if any.
    reward_threshold: float | None
    summary: str

    @property
    def action_space(self) -> spaces.Box:
        n = len(self.action_names)
        return spaces.Box(low=-self.action_bound, high=self.action_bound, shape=(n,))


def _spec(
    base_name: str,
    dims: list[tuple[str, float, str]],
    action_names: tuple[str, ...],
    *,
    action_bound: float = 1.0,
    reward_threshold: float | None,
    summary: str,
) -> MujocoEnvSpec:
    return MujocoEnvSpec(
        base_name=base_name,
        obs_names=tuple(d[0] for d in dims),
        obs_scales=tuple(d[1] for d in dims),
        obs_descriptions=tuple(d[2] for d in dims),
        action_names=action_names,
        action_bound=action_bound,
        classify_termination=_classify,
        default_episode_s=20.0,
        reward_threshold=reward_threshold,
        summary=summary,
    )


# ---------------------------------------------------------------------------
# Hopper-v5 (11 dims) -- qpos[1:] (5) then qvel (6)
# ---------------------------------------------------------------------------

_HOPPER = _spec(
    "Hopper",
    [
        ("torso_z", 1.5, "Height of the torso (m); episode ends when it drops below 0.7"),
        ("torso_angle", 0.3, "Torso pitch (rad); episode ends beyond +-0.2"),
        ("thigh_angle", 1.0, "Thigh joint angle (rad)"),
        ("leg_angle", 1.0, "Leg (knee) joint angle (rad)"),
        ("foot_angle", 0.8, "Foot joint angle (rad)"),
        ("torso_vx", 3.0, "Forward velocity of the torso (m/s)"),
        ("torso_vz", 3.0, "Vertical velocity of the torso (m/s)"),
        ("torso_angular_vel", 5.0, "Torso pitch angular velocity (rad/s)"),
        ("thigh_angular_vel", 10.0, "Thigh joint angular velocity (rad/s)"),
        ("leg_angular_vel", 10.0, "Leg joint angular velocity (rad/s)"),
        ("foot_angular_vel", 10.0, "Foot joint angular velocity (rad/s)"),
    ],
    ("thigh_torque", "leg_torque", "foot_torque"),
    reward_threshold=3800.0,
    summary="Forward velocity + 1 healthy bonus per step - control cost; `terminated` = fell (height/angle out of range).",
)

# ---------------------------------------------------------------------------
# HalfCheetah-v5 (17 dims) -- qpos[1:] (8) then qvel (9)
# ---------------------------------------------------------------------------

_CHEETAH_JOINTS = ("bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot")

_HALF_CHEETAH = _spec(
    "HalfCheetah",
    [
        ("torso_z", 1.0, "Height of the torso relative to its start (m)"),
        ("torso_angle", 1.0, "Torso pitch (rad)"),
        *[(f"{j}_angle", 1.0, f"Angle of the {j} joint (rad)") for j in _CHEETAH_JOINTS],
        ("torso_vx", 10.0, "Forward velocity of the torso (m/s)"),
        ("torso_vz", 5.0, "Vertical velocity of the torso (m/s)"),
        ("torso_angular_vel", 10.0, "Torso pitch angular velocity (rad/s)"),
        *[(f"{j}_angular_vel", 20.0, f"Angular velocity of the {j} joint (rad/s)") for j in _CHEETAH_JOINTS],
    ],
    tuple(f"{j}_torque" for j in _CHEETAH_JOINTS),
    reward_threshold=4800.0,
    summary="Forward velocity - control cost; **never terminates**, only times out at 1000 steps.",
)

# ---------------------------------------------------------------------------
# Walker2d-v5 (17 dims) -- qpos[1:] (8) then qvel (9, clipped to +-10)
# ---------------------------------------------------------------------------

_WALKER_JOINTS = (
    "right_thigh",
    "right_leg",
    "right_foot",
    "left_thigh",
    "left_leg",
    "left_foot",
)
_WALKER_ANGLE_SCALES = (2.0, 2.0, 1.0, 2.0, 2.0, 1.0)

_WALKER2D = _spec(
    "Walker2d",
    [
        ("torso_z", 1.5, "Height of the torso (m); episode ends outside [0.8, 2.0]"),
        ("torso_angle", 1.0, "Torso pitch (rad); episode ends beyond +-1.0"),
        *[(f"{j}_angle", s, f"Angle of the {j} joint (rad)") for j, s in zip(_WALKER_JOINTS, _WALKER_ANGLE_SCALES)],
        ("torso_vx", 5.0, "Forward velocity of the torso (m/s)"),
        ("torso_vz", 5.0, "Vertical velocity of the torso (m/s)"),
        ("torso_angular_vel", 5.0, "Torso pitch angular velocity (rad/s)"),
        *[
            (f"{j}_angular_vel", 10.0, f"Angular velocity of the {j} joint (rad/s); Gymnasium clips to +-10")
            for j in _WALKER_JOINTS
        ],
    ],
    tuple(f"{j}_torque" for j in _WALKER_JOINTS),
    reward_threshold=None,
    summary="Forward velocity + 1 healthy bonus per step - control cost; `terminated` = fell (height/angle out of range).",
)

# ---------------------------------------------------------------------------
# Ant-v5 (105 dims) -- qpos[2:] (13) | qvel (14) | cfrc_ext[1:] (13 bodies x 6)
# ---------------------------------------------------------------------------

_ANT_JOINTS = tuple(f"{kind}_{i}" for i in range(1, 5) for kind in ("hip", "ankle"))  # model order
_ANT_ACTUATORS = ("hip_4", "ankle_4", "hip_1", "ankle_1", "hip_2", "ankle_2", "hip_3", "ankle_3")  # actuator order
_ANT_BODIES = (
    "torso",
    "front_left_leg",
    "aux_1",
    "ankle_link_1",
    "front_right_leg",
    "aux_2",
    "ankle_link_2",
    "back_leg",
    "aux_3",
    "ankle_link_3",
    "right_back_leg",
    "aux_4",
    "ankle_link_4",
)
_CFRC_COMPONENTS = ("fx", "fy", "fz", "tx", "ty", "tz")  # contact force (xyz) then torque (xyz)


def _ant_dims() -> list[tuple[str, float, str]]:
    dims: list[tuple[str, float, str]] = [
        ("torso_z", 1.0, "Height of the torso (m); episode ends outside [0.2, 1.0]"),
        *[(f"torso_quat_{c}", 1.0, f"Torso orientation quaternion component {c}") for c in "wxyz"],
    ]
    for j in _ANT_JOINTS:
        # hips swing about +-30 degrees, ankles between 30 and 70 degrees
        dims.append((f"{j}_angle", 0.6 if j.startswith("hip") else 1.2, f"Angle of {j} (rad)"))
    dims += [
        ("torso_vx", 3.0, "Torso x velocity (m/s)"),
        ("torso_vy", 3.0, "Torso y velocity (m/s)"),
        ("torso_vz", 3.0, "Torso z velocity (m/s)"),
        ("torso_wx", 5.0, "Torso x angular velocity (rad/s)"),
        ("torso_wy", 5.0, "Torso y angular velocity (rad/s)"),
        ("torso_wz", 5.0, "Torso z angular velocity (rad/s)"),
    ]
    dims += [(f"{j}_angular_vel", 15.0, f"Angular velocity of {j} (rad/s)") for j in _ANT_JOINTS]
    for b in _ANT_BODIES:
        for c in _CFRC_COMPONENTS:
            dims.append((f"{b}_cfrc_{c}", 1.0, f"External contact {'force' if c[0] == 'f' else 'torque'} {c} on {b}"))
    return dims


_ANT = _spec(
    "Ant",
    _ant_dims(),
    tuple(f"{j}_torque" for j in _ANT_ACTUATORS),
    reward_threshold=6000.0,
    summary="Forward velocity + 1 healthy bonus per step - control and contact cost; `terminated` = torso height out of range.",
)

# ---------------------------------------------------------------------------
# Humanoid-v5 (348 dims) -- qpos[2:] (22) | qvel (23) | cinert (13x10) | cvel (13x6) | qfrc_actuator (17) | cfrc_ext (13x6)
# ---------------------------------------------------------------------------

_HUMANOID_JOINTS = (  # joint / dof order of the model
    "abdomen_z",
    "abdomen_y",
    "abdomen_x",
    "right_hip_x",
    "right_hip_z",
    "right_hip_y",
    "right_knee",
    "left_hip_x",
    "left_hip_z",
    "left_hip_y",
    "left_knee",
    "right_shoulder1",
    "right_shoulder2",
    "right_elbow",
    "left_shoulder1",
    "left_shoulder2",
    "left_elbow",
)
_HUMANOID_ACTUATORS = (  # actuator order of the model (abdomen_y comes before abdomen_z)
    "abdomen_y",
    "abdomen_z",
    "abdomen_x",
    *_HUMANOID_JOINTS[3:],
)
_HUMANOID_BODIES = (
    "torso",
    "lwaist",
    "pelvis",
    "right_thigh",
    "right_shin",
    "right_foot",
    "left_thigh",
    "left_shin",
    "left_foot",
    "right_upper_arm",
    "right_lower_arm",
    "left_upper_arm",
    "left_lower_arm",
)
_CINERT_COMPONENTS = ("ixx", "iyy", "izz", "ixy", "ixz", "iyz", "cx", "cy", "cz", "mass")
_CVEL_COMPONENTS = ("wx", "wy", "wz", "vx", "vy", "vz")  # angular then linear velocity


def _humanoid_dims() -> list[tuple[str, float, str]]:
    dims: list[tuple[str, float, str]] = [
        ("torso_z", 1.5, "Height of the torso (m); episode ends outside [1.0, 2.0]"),
        *[(f"torso_quat_{c}", 1.0, f"Torso orientation quaternion component {c}") for c in "wxyz"],
    ]
    dims += [(f"{j}_angle", 1.5, f"Angle of joint {j} (rad)") for j in _HUMANOID_JOINTS]
    dims += [
        ("torso_vx", 3.0, "Torso x velocity (m/s)"),
        ("torso_vy", 3.0, "Torso y velocity (m/s)"),
        ("torso_vz", 3.0, "Torso z velocity (m/s)"),
        ("torso_wx", 7.0, "Torso x angular velocity (rad/s)"),
        ("torso_wy", 7.0, "Torso y angular velocity (rad/s)"),
        ("torso_wz", 7.0, "Torso z angular velocity (rad/s)"),
    ]
    dims += [(f"{j}_angular_vel", 15.0, f"Angular velocity of joint {j} (rad/s)") for j in _HUMANOID_JOINTS]
    for b in _HUMANOID_BODIES:
        for c in _CINERT_COMPONENTS:
            dims.append(
                (f"{b}_cinert_{c}", 5.0, f"Centre-of-mass based inertia / mass term {c} of {b} (near constant)")
            )
    for b in _HUMANOID_BODIES:
        for c in _CVEL_COMPONENTS:
            dims.append((f"{b}_cvel_{c}", 10.0, f"Centre-of-mass based velocity {c} of {b}"))
    dims += [(f"{j}_actuator_force", 100.0, f"Actuator force at joint {j}") for j in _HUMANOID_JOINTS]
    for b in _HUMANOID_BODIES:
        for c in _CFRC_COMPONENTS:
            dims.append(
                (
                    f"{b}_cfrc_{c}",
                    100.0,
                    f"External contact {'force' if c[0] == 'f' else 'torque'} {c} on {b} (heavy-tailed)",
                )
            )
    return dims


_HUMANOID = _spec(
    "Humanoid",
    _humanoid_dims(),
    tuple(f"{j}_torque" for j in _HUMANOID_ACTUATORS),
    action_bound=0.4,
    reward_threshold=None,
    summary="Forward velocity + 5 healthy bonus per step - control and contact cost; `terminated` = torso height out of range.",
)

MUJOCO_ENV_SPECS: dict[str, MujocoEnvSpec] = {
    s.base_name: s for s in (_HOPPER, _HALF_CHEETAH, _WALKER2D, _ANT, _HUMANOID)
}

#: Supported ids as shown in docs and error messages.
SUPPORTED_ENV_IDS: tuple[str, ...] = (
    "Hopper-v5",
    "HalfCheetah-v5",
    "Walker2d-v5",
    "Ant-v5",
    "Humanoid-v5",
)


def resolve_env_spec(map_name: str) -> MujocoEnvSpec:
    """Return the :class:`MujocoEnvSpec` for a Gymnasium id such as ``"Hopper-v5"``."""
    m = _ID_RE.match(map_name or "")
    spec = MUJOCO_ENV_SPECS.get(m.group("base")) if m else None
    if spec is None:
        raise ValueError(
            f"Unsupported gym_mujoco map_name {map_name!r}. Supported environments: {', '.join(SUPPORTED_ENV_IDS)} "
            "(the observation layouts are the v5 ones)."
        )
    return spec


__all__ = [
    "DEFAULT_MAP_NAME",
    "MUJOCO_ENV_SPECS",
    "STEPS_PER_SECOND",
    "SUPPORTED_ENV_IDS",
    "MujocoEnvSpec",
    "resolve_env_spec",
]
