"""ViZDoom action table.

The scenario's configured buttons (e.g. ``MOVE_LEFT, MOVE_RIGHT, ATTACK`` for
``basic``) are turned into a ``Discrete(N)`` table of button combinations.
Like Atari, the framework-facing action is a one-element row holding the
integer table index; :class:`~games.vizdoom.env.VizDoomEnv` maps it back to a
0/1 button vector via :func:`build_button_table`.

Modes
-----
``combinations`` — every subset of buttons (2**n rows, row 0 = no-op).
``single`` — no-op plus each button pressed alone (n + 1 rows).
"""

from __future__ import annotations

import numpy as np

#: Hard cap on n_buttons for ``combinations`` (2**8 = 256 table rows).
MAX_COMBINATION_BUTTONS: int = 8

ACTION_MODES: tuple[str, ...] = ("combinations", "single")


def build_button_table(n_buttons: int, mode: str = "combinations") -> np.ndarray:
    """Return an ``(N, n_buttons)`` int8 table of 0/1 button vectors; row 0 is the no-op."""
    if n_buttons < 1:
        raise ValueError("Scenario defines no buttons; cannot build an action table.")
    if mode == "single":
        return np.vstack([np.zeros((1, n_buttons), dtype=np.int8), np.eye(n_buttons, dtype=np.int8)])
    if mode == "combinations":
        if n_buttons > MAX_COMBINATION_BUTTONS:
            raise ValueError(
                f"action_mode='combinations' supports at most {MAX_COMBINATION_BUTTONS} buttons "
                f"(scenario has {n_buttons}); use action_mode='single'."
            )
        idx = np.arange(2**n_buttons)
        return ((idx[:, None] >> np.arange(n_buttons)) & 1).astype(np.int8)
    raise ValueError(f"Unknown action_mode {mode!r}; expected one of {ACTION_MODES}.")


def build_discrete_actions(n_buttons: int, mode: str = "combinations") -> np.ndarray:
    """Framework ``discrete_actions`` array: shape ``(N, 1)`` of table indices as float32."""
    n = build_button_table(n_buttons, mode).shape[0]
    return np.arange(n, dtype=np.float32).reshape(-1, 1)


def button_name(button, index: int) -> str:
    """Readable name for a ``vizdoom.Button`` (falls back to ``button_<i>``)."""
    name = getattr(button, "name", None)
    return str(name).lower() if name else f"button_{index}"
