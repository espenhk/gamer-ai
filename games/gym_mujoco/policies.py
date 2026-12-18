"""Policy registration and compatibility gate for gym_mujoco.

MuJoCo envs have 3-17 continuous action dimensions, every one of which must be
able to take any value in ``[-1, 1]``.  Five of the framework's policies emit
the TMNF steer/accel/brake encoding -- head 0 continuous, heads 1.. thresholded
to ``{0, 1}`` (``hill_climbing``, ``neural_net``, ``genetic``, ``cmaes`` via
``WeightedLinearPolicy`` / ``NeuralNetPolicy``) or a hard-coded tanh steer plus
two thresholded heads (``lstm``) -- so they can express only a 2-level signal on
all but one joint.  Those are gated off for this game with a pointer to the SB3
continuous-control policies, which drive the full Box action.

``neural_dqn`` and ``reinforce`` are *not* gated: they choose a row of the game's
``discrete_actions`` table (like ``qr_dqn``, ``epsilon_greedy`` and ``ucb_q``), so
they run, but only on that coarse table.  See the README.
"""

from __future__ import annotations

from framework.policies import register_continuous_action_incompatible

#: SB3 policies that drive a continuous ``Box`` action space natively.
SUPPORTED_POLICY_TYPES: tuple[str, ...] = ("sac", "td3", "ppo", "a2c", "recurrent_ppo")

#: Policies whose output encoding thresholds heads 1.. (see module docstring).
GATED_POLICY_TYPES: frozenset[str] = frozenset({"hill_climbing", "neural_net", "genetic", "cmaes", "lstm"})
#: Policies that pick rows of the coarse ``discrete_actions`` table; run, but not recommended.
TABLE_POLICY_TYPES: tuple[str, ...] = ("neural_dqn", "reinforce", "qr_dqn", "epsilon_greedy", "ucb_q")

# Registered at import time (the adapter imports this module) so that
# ``compatible_with`` rejects the TMNF-convention policies before any env is built.
register_continuous_action_incompatible(
    "gym_mujoco",
    {
        "hill_climbing": "sac",
        "neural_net": "sac",
        "genetic": "sac",
        "cmaes": "sac",
        "lstm": "recurrent_ppo",
    },
    only=GATED_POLICY_TYPES,
)


def ensure_policies_registered() -> None:
    """Import the shell modules whose side effect registers the policy types.

    The SB3 policies are registered when ``framework.policies`` loads.
    """
    import games.tmnf.policies  # noqa: F401, PLC0415 — registers cmaes / neural_dqn / reinforce / lstm (the gate needs them registered)
