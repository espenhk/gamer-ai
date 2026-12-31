"""Step CarRacing-v3 without drawing the 96x96 observation image.

``CarRacing.step`` ends with ``self.state = self._render("state_pixels")``.
The image is only returned to the caller: physics, reward and termination never
read it, and ``_render`` writes nothing but its own drawing surface and clock.
The vector observation of :class:`games.car_racing.env.CarRacingEnv` discards
it, yet drawing it is almost the whole cost of a step.

That reasoning holds for the Gymnasium source it was checked against, so the
skip is guarded by a fingerprint of that source.  Any other source (a new
Gymnasium release that changed one of these methods, or a subclass) keeps
normal rendering and logs a warning.  Checked against Gymnasium 1.0.0, 1.1.1,
1.2.3, 1.3.0 and 1.4.0.

To support a new release: read the diff of the methods listed in
:func:`render_source_fingerprint`, confirm the paragraph above still holds, run
``tests/test_car_racing_render_skip.py`` with the fingerprint added, and add it
to :data:`CHECKED_FINGERPRINTS`.
"""

from __future__ import annotations

import hashlib
import inspect
import logging
from typing import Any

import gymnasium
import numpy as np
from gymnasium.envs.box2d.car_dynamics import Car

logger = logging.getLogger(__name__)

#: Fingerprint -> Gymnasium releases it was checked against.
CHECKED_FINGERPRINTS: dict[str, str] = {
    "16a668e8cad0df8d": "1.0.0",
    "3c599cff98930d48": "1.1.1",
    "2847533487de53e6": "1.2.3",
    "dbb9790b11f30b25": "1.3.0",
    "df7f7551a629075b": "1.4.0",
}

#: ``step`` (the only caller that uses the image) and everything it draws with.
_ENV_METHODS = (
    "step",
    "_render",
    "_render_road",
    "_render_indicators",
    "_draw_colored_polygon",
    "_create_image_array",
)


def render_source_fingerprint(env_class: type) -> str | None:
    """Hash of the source the skip relies on, ignoring whitespace and comment lines.

    Returns None when a method is missing or its source cannot be read.
    """
    digest = hashlib.sha256()
    try:
        functions = [getattr(env_class, name) for name in _ENV_METHODS] + [Car.draw]
        for function in functions:
            lines = inspect.getsource(function).splitlines()
            code = "".join("".join(line.split()) for line in lines if not line.lstrip().startswith("#"))
            digest.update(code.encode() + b"\0")
    except (AttributeError, OSError, TypeError):
        return None
    return digest.hexdigest()[:16]


def skip_state_pixel_render(car_racing: Any) -> bool:
    """Make one unwrapped ``CarRacing`` instance return a blank observation image.

    Only the ``state_pixels`` draw of an env without a ``render_mode`` is
    skipped; ``human`` and ``rgb_array`` drawing is untouched.  Only this
    instance changes, not the Gymnasium class.  Returns False, leaving the
    instance as it was, when the source is not one that was checked.
    """
    fingerprint = render_source_fingerprint(type(car_racing))
    if fingerprint not in CHECKED_FINGERPRINTS:
        logger.warning(
            "CarRacing: rendering as usual (slow); the source of gymnasium %s does not match any version "
            "the render skip was checked against (fingerprint %s). See games/car_racing/render_skip.py.",
            gymnasium.__version__,
            fingerprint,
        )
        return False

    draw = car_racing._render
    shape = car_racing.observation_space.shape

    def _render(mode: str) -> Any:
        if mode == "state_pixels" and car_racing.render_mode is None:
            # A new array each time, as Gymnasium's env checker expects.
            return np.zeros(shape, dtype=np.uint8)
        return draw(mode)

    car_racing._render = _render
    return True
