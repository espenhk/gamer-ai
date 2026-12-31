"""Policy registration for CarRacing.

``cmaes``, ``neural_dqn``, ``reinforce`` and ``lstm`` are registered by thin,
game-agnostic shells in ``games/tmnf/policies.py``: each takes the
``obs_spec`` / ``head_names`` / ``discrete_actions`` the adapter hands it.
Importing that module (numpy + yaml only) makes them available here, as
``gym_classic`` does.
"""

from __future__ import annotations


def ensure_policies_registered() -> None:
    """Import the shell module whose side effect registers the policy types."""
    import games.tmnf.policies  # noqa: F401 — side-effect: registers cmaes / neural_dqn / reinforce / lstm
