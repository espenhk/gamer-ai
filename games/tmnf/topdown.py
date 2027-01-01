"""The one projection of TMNF world x/z onto a top-down plot (issue #739).

The world is y-up, so seen from above with z up the page, x increases to the
*left*.  Plotting x to the right shows the mirror image of the track, with left
turns drawn as right turns.  Every top-down TMNF plot calls
:func:`view_from_above` on its axes and then plots ``(x, z)`` unchanged.
"""

from __future__ import annotations

from typing import Any


def view_from_above(ax: Any) -> None:
    """Make the matplotlib axes *ax* show world x (horizontal) and z (vertical) as seen from above.

    Equal scale on both axes, x increasing to the left.  Safe to call more than
    once, before or after plotting.
    """
    ax.set_aspect("equal", adjustable="datalim")
    if not ax.xaxis_inverted():
        ax.invert_xaxis()
