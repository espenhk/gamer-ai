"""Make PySC2 4.0 importable on Python 3.11+.

``pysc2.lib.colors.shuffled_hue`` calls ``random.shuffle(palette, lambda: 0.5)``.
Python 3.11 removed that second argument, so ``pysc2.lib.features`` (and with it
``pysc2.env.sc2_env``) raises ``TypeError`` at import.
"""

from __future__ import annotations


def _fixed_shuffle(items: list) -> None:
    """``random.shuffle(items, lambda: 0.5)`` as Python < 3.11 ran it."""
    for i in reversed(range(1, len(items))):
        j = int(0.5 * (i + 1))
        items[i], items[j] = items[j], items[i]


def patch_pysc2() -> None:
    """Replace ``shuffled_hue``; no-op if PySC2 is absent.

    Applied on every Python version: the replacement gives the same palette.
    """
    try:
        import numpy
        from pysc2.lib import colors  # type: ignore[import-untyped]
    except ImportError:
        return

    def shuffled_hue(scale):
        palette = list(colors.smooth_hue_palette(scale))
        _fixed_shuffle(palette)
        return numpy.array(palette)

    colors.shuffled_hue = shuffled_hue
