"""Observation specs for the Gymnasium MuJoCo suite.

One :class:`~framework.obs_spec.ObsSpec` per environment, built from the tables
in :mod:`games.gym_mujoco.env_specs`.  The spec depends on ``map_name``:
Hopper has 11 features, Humanoid 348.
"""

from __future__ import annotations

import numpy as np
from gymnasium import spaces

from framework.gym_support import obs_spec_from_box_space
from framework.obs_spec import ObsSpec
from games.gym_mujoco.env_specs import MUJOCO_ENV_SPECS, MujocoEnvSpec, resolve_env_spec


def build_obs_spec_for(spec: MujocoEnvSpec) -> ObsSpec:
    dim = len(spec.obs_names)
    space = spaces.Box(low=-np.inf, high=np.inf, shape=(dim,), dtype=np.float64)
    return obs_spec_from_box_space(
        space,
        names=list(spec.obs_names),
        scales=list(spec.obs_scales),
        descriptions=list(spec.obs_descriptions),
    )


def build_obs_spec(map_name: str) -> ObsSpec:
    """Return the ObsSpec for a Gymnasium id such as ``"Hopper-v5"``."""
    return build_obs_spec_for(resolve_env_spec(map_name))


#: Canonical per-base-name specs, e.g. ``OBS_SPECS["Hopper"]``.
OBS_SPECS: dict[str, ObsSpec] = {name: build_obs_spec_for(s) for name, s in MUJOCO_ENV_SPECS.items()}
