"""Generic observation space definition for RL environments.

ObsDim  — a single named, scaled feature dimension.
ObsSpec — an ordered, validated collection of ObsDim entries.

Game integrations create their own ObsSpec instance in games/<name>/obs_spec.py.
The framework uses ObsSpec for policy weight serialisation and obs normalisation
without knowing anything about the specific game.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ObsDim:
    """A single observation feature dimension."""

    name: str
    scale: float
    description: str


class ObsSpec:
    """An ordered, indexed collection of ObsDim entries.

    All framework code that needs feature names, scales, or dimensionality
    should operate on an ObsSpec rather than bare lists.

    Example usage:
        spec = ObsSpec([ObsDim("x", 1.0, "x position"), ...])
        obs_normalised = raw_obs / spec.scales
    """

    def __init__(self, dims: list[ObsDim], behaviours: tuple[str, ...] = ()) -> None:
        self._dims = list(dims)
        self._behaviours = tuple(behaviours)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def dim(self) -> int:
        """Total number of features."""
        return len(self._dims)

    @property
    def names(self) -> list[str]:
        """Ordered list of feature names."""
        return [d.name for d in self._dims]

    @property
    def scales(self) -> np.ndarray:
        """Float32 array of divisor scales, shape (dim,)."""
        return np.array([d.scale for d in self._dims], dtype=np.float32)

    @property
    def dims(self) -> list[ObsDim]:
        """Ordered list of all ObsDim entries."""
        return list(self._dims)

    @property
    def behaviours(self) -> tuple[str, ...]:
        """Versioned names of how the game computes features, where that has changed.

        Neither names nor scales show such a change, so it is recorded beside
        saved weights and a saved policy keeps the behaviours it was trained
        with (:mod:`framework.obs_fingerprint`).
        """
        return self._behaviours

    def with_behaviours(self, behaviours: tuple[str, ...]) -> ObsSpec:
        """The same dimensions with *behaviours*."""
        return ObsSpec(self._dims, behaviours)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def with_extra_dims(self, dims: list[ObsDim]) -> ObsSpec:
        """Return a new ObsSpec extended with *dims* appended.

        Returns self unchanged when *dims* is empty.
        """
        if not dims:
            return self
        return ObsSpec(self._dims + list(dims), self._behaviours)

    def with_lidar(self, n_rays: int) -> ObsSpec:
        """Return a new ObsSpec extended with *n_rays* LIDAR ray dimensions.

        Convenience wrapper around :meth:`with_extra_dims` for games that use a
        LIDAR sensor.  LIDAR values are already normalised to ~[0, 1].
        Returns self unchanged when ``n_rays == 0``.
        """
        if n_rays == 0:
            return self
        lidar_dims = [ObsDim(f"lidar_{i}", 1.0, "LIDAR ray wall-distance [0, 1]") for i in range(n_rays)]
        return self.with_extra_dims(lidar_dims)

    def __repr__(self) -> str:
        return f"ObsSpec(dim={self.dim}, names={self.names[:3]}...)"

    def __len__(self) -> int:
        return self.dim
