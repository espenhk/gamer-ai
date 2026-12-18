"""Policy registration for gym_classic.

``cmaes``, ``neural_dqn``, ``reinforce`` and ``lstm`` are registered by thin,
game-agnostic shells in ``games/tmnf/policies.py`` (each one takes the
``obs_spec`` / ``head_names`` / ``discrete_actions`` the adapter hands it and
hard-codes nothing TMNF-specific).  Importing that module on a non-TMNF run is
therefore the cheapest way to make them available without duplicating ~200
lines of constructor code; it is import-safe on Linux (numpy + yaml only).
"""

from __future__ import annotations


def ensure_policies_registered() -> None:
    """Import the shell modules whose side effect registers the policy types."""
    import games.tmnf.policies  # noqa: F401, PLC0415 — side-effect: registers cmaes / neural_dqn / reinforce / lstm
