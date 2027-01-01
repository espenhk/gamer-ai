"""Atari action definitions.

Atari games expose a discrete action set of variable size (typically 4–18
depending on the title).  The largest valid set is the 18-action full
Atari space; per-game minimal sets are a subset of these indices.

The framework needs a fixed ``discrete_actions`` ndarray at adapter
build-time, before the env is created.  We use the full 18-action grid:
games with smaller legal sets clamp out-of-range indices to a NOOP in
``AtariEnv.step``.

Two kinds of policy drive the env, and the value alone cannot tell them apart
(``1.0`` is both row 1 and the top of [-1, 1]), so the env is told which kind
it has (issue #688):

* the policies in ``ROW_POLICY_TYPES`` emit a row of ``DISCRETE_ACTIONS``, which
  holds the action index itself;
* the policies in ``CONTINUOUS_POLICY_TYPES`` emit one value in [-1, 1], split
  into one equal-width bin per legal action of the game
  (:class:`framework.gym_support.GymActionCodec`).

A new policy type has to be added to one of the two; there is no default.
"""

from __future__ import annotations

import numpy as np

#: Full Atari action space size (ALE base set).
N_ACTIONS_FULL: int = 18

#: One-dimensional discrete action grid, shape ``(N_ACTIONS_FULL, 1)``.
#: Each row holds the integer action index as a float so the array is
#: compatible with the framework's ``np.ndarray`` action contract.
DISCRETE_ACTIONS: np.ndarray = np.arange(N_ACTIONS_FULL, dtype=np.float32).reshape(-1, 1)

#: Policies whose action is a row of ``DISCRETE_ACTIONS``.
ROW_POLICY_TYPES: frozenset[str] = frozenset({"epsilon_greedy", "ucb_q", "neural_dqn", "reinforce", "qr_dqn"})

#: Policies whose action is a value in [-1, 1].
CONTINUOUS_POLICY_TYPES: frozenset[str] = frozenset(
    {"hill_climbing", "neural_net", "genetic", "cmaes", "lstm", "ppo", "a2c", "sac", "td3", "recurrent_ppo"}
)

#: Tag for saved weights of ``CONTINUOUS_POLICY_TYPES``: [-1, 1] action bins (issue #688).
#: Runs of ``ROW_POLICY_TYPES`` behave as before and stay untagged.
IO_ENCODING = "atari-action-bins"


def io_encoding_for(policy_type: str) -> str | None:
    """The tag saved weights of *policy_type* must carry (None: no tag needed).

    Raises ValueError for a policy type in neither list.
    """
    if policy_type in ROW_POLICY_TYPES:
        return None
    if policy_type in CONTINUOUS_POLICY_TYPES:
        return IO_ENCODING
    from framework.policies import POLICY_REGISTRY

    cls = POLICY_REGISTRY.get(policy_type)
    if cls is not None:
        ok, hint = cls.compatible_with("atari")
        if not ok:
            raise ValueError(f"policy_type={policy_type!r} is not compatible with game='atari'. {hint or ''}".rstrip())
    raise ValueError(
        f"policy_type={policy_type!r} has no Atari action mapping. Add it to ROW_POLICY_TYPES (it emits rows of "
        "DISCRETE_ACTIONS) or CONTINUOUS_POLICY_TYPES (it emits a value in [-1, 1]) in games/atari/actions.py."
    )
