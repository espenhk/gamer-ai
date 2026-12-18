"""ViZDoom observation-spec helpers.

The observation is a dict::

    {"flat": float32 (flat_dim,), "spatial": float32 (frame_stack, H, W)}

``spatial`` holds the most recent ``frame_stack`` grayscale frames scaled to
[0, 1] (oldest first).  ``flat`` is the scalar part described by the
:class:`~framework.obs_spec.ObsSpec` built here: an episode-progress fraction
followed by the scenario's configured game variables (ammo, health, …),
each normalised by a fixed scale of 100.

The flat dimensions depend on the scenario's ``available_game_variables``, so
the spec is built from a list of variable names rather than being a constant.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from framework.obs_spec import ObsDim, ObsSpec

#: Normalisation scale applied to every raw game variable (health / ammo / armor ≈ 0–100+).
GAME_VARIABLE_SCALE: float = 100.0

#: Game variables of the bundled ``basic`` scenario.
DEFAULT_GAME_VARIABLES: tuple[str, ...] = ("ammo2",)


def build_obs_spec(game_variable_names: Sequence[str] = DEFAULT_GAME_VARIABLES) -> ObsSpec:
    """Build the flat ObsSpec: ``time_frac`` + one dim per game variable."""
    dims = [ObsDim("time_frac", 1.0, "Fraction of the episode step budget elapsed, [0, 1]")]
    dims += [
        ObsDim(name.lower(), GAME_VARIABLE_SCALE, f"Game variable {name.upper()} (raw value / {GAME_VARIABLE_SCALE:g})")
        for name in game_variable_names
    ]
    return ObsSpec(dims)


#: Spec for the default scenario (``basic``).
VIZDOOM_OBS_SPEC: ObsSpec = build_obs_spec()

#: Number of flat dims for the default scenario.
BASE_OBS_DIM: int = VIZDOOM_OBS_SPEC.dim

#: Ordered list of flat feature names for the default scenario.
OBS_NAMES: list[str] = VIZDOOM_OBS_SPEC.names

#: Float32 scale array for the default scenario, shape (BASE_OBS_DIM,).
OBS_SCALES: np.ndarray = VIZDOOM_OBS_SPEC.scales
