"""Observation specs for the Gymnasium classic-control suite.

One :class:`~framework.obs_spec.ObsSpec` per environment, built from the
tables in :mod:`games.gym_classic.env_specs`.  Unlike most games the spec
depends on ``map_name``: CartPole has 4 features, LunarLander 8.
"""

from __future__ import annotations

from framework.obs_spec import ObsDim, ObsSpec
from games.gym_classic.env_specs import CLASSIC_ENV_SPECS, ClassicEnvSpec, resolve_env_spec


def build_obs_spec_for(spec: ClassicEnvSpec) -> ObsSpec:
    return ObsSpec([ObsDim(n, s, d) for n, s, d in zip(spec.obs_names, spec.obs_scales, spec.obs_descriptions)])


def build_obs_spec(map_name: str) -> ObsSpec:
    """Return the ObsSpec for a Gymnasium id such as ``"CartPole-v1"``."""
    return build_obs_spec_for(resolve_env_spec(map_name))


#: Canonical per-base-name specs, e.g. ``OBS_SPECS["CartPole"]``.
OBS_SPECS: dict[str, ObsSpec] = {name: build_obs_spec_for(s) for name, s in CLASSIC_ENV_SPECS.items()}
