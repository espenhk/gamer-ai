"""Policy registration and compatibility gate for gym_mujoco.

MuJoCo envs have 3-17 continuous action dimensions, every one of which must be
able to take any value in ``[-1, 1]``.  The framework's own continuous policies
(``hill_climbing``, ``neural_net``, ``genetic``, ``cmaes``, plus the
``neural_dqn`` / ``reinforce`` / ``lstm`` shells built on the same convention)
follow the TMNF steer/accel/brake encoding -- head 0 continuous, heads 1..
thresholded to ``{0, 1}`` -- so they can express only a 2-level "bang-bang"
signal on all but one joint.  They are therefore gated off for this game with a
pointer to the SB3 continuous-control policies, which drive the full Box action.
"""

from __future__ import annotations

from framework.policies import register_continuous_action_incompatible

#: SB3 policies that drive a continuous ``Box`` action space natively.
SUPPORTED_POLICY_TYPES: tuple[str, ...] = ("sac", "td3", "ppo", "a2c", "recurrent_ppo")

# Registered at import time (the adapter imports this module) so that
# ``compatible_with`` rejects the TMNF-convention policies before any env is built.
register_continuous_action_incompatible(
    "gym_mujoco",
    {
        "hill_climbing": "sac",
        "neural_net": "sac",
        "genetic": "sac",
        "cmaes": "sac",
        "neural_dqn": "sac",
        "reinforce": "ppo",
        "lstm": "recurrent_ppo",
    },
)


def ensure_policies_registered() -> None:
    """Import the shell modules whose side effect registers the policy types.

    The SB3 policies are registered when ``framework.policies`` loads.
    """
    import games.tmnf.policies  # noqa: F401, PLC0415 — registers cmaes / neural_dqn / reinforce / lstm (so they are gated, not "unknown")
