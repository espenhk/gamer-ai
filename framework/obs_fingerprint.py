"""Record the observation scales saved weights were trained under.

Weights and SB3 models only make sense for the ``ObsSpec`` names and scales
they were trained with: change a scale and old weights load fine but compute
something else.  A small JSON sidecar next to the weights file records both.

The sidecar describes where the training *started*.  It is written only when a
run begins without saved weights, never refreshed on resume, so weights that
were trained under other scales keep warning, and weights that predate the
sidecar are never stamped with scales they may not have been trained under.
"""

from __future__ import annotations

import json
import logging
import os

import numpy as np

from framework.fsio import atomic_path
from framework.obs_spec import ObsSpec

logger = logging.getLogger(__name__)

_MAX_LISTED = 8


def fingerprint_path(weights_file: str) -> str:
    """Sidecar path for *weights_file* (``policy_weights_obs_scales.json``)."""
    return os.path.splitext(weights_file)[0] + "_obs_scales.json"


def _saved_model_paths(weights_file: str) -> list[str]:
    """Every file that can carry trained weights for *weights_file*."""
    base = os.path.splitext(weights_file)[0]
    resume = os.path.join(os.path.dirname(weights_file), "resume", os.path.basename(weights_file))
    return [
        weights_file,
        resume,
        base + ".npz",
        base + "_qtable.npz",
        base + "_sb3_model.zip",
        base + "_sb3_checkpoint.zip",
    ]


def write_obs_fingerprint(weights_file: str, obs_spec: ObsSpec) -> None:
    """Record *obs_spec*'s names and scales next to *weights_file*."""
    data = {"names": obs_spec.names, "scales": [float(s) for s in obs_spec.scales]}
    path = fingerprint_path(weights_file)
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with atomic_path(path) as tmp, open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh)
    except OSError as exc:
        logger.warning("Could not write observation-scale record %s: %s", path, exc)


def check_obs_fingerprint(weights_file: str, obs_spec: ObsSpec) -> None:
    """Log one message if saved weights may not match *obs_spec*.

    Silent when there are no saved weights or the record matches.
    """
    if not any(os.path.exists(p) for p in _saved_model_paths(weights_file)):
        return
    path = fingerprint_path(weights_file)
    if not os.path.exists(path):
        logger.info(
            "No observation-scale record for %s (saved by an older version): "
            "cannot check that it was trained with the current scales.",
            weights_file,
        )
        return
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        saved = dict(zip(data["names"], map(float, data["scales"]), strict=True))
        saved_names = list(data["names"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("Unreadable observation-scale record %s: %s", path, exc)
        return

    names = obs_spec.names
    current = dict(zip(names, map(float, obs_spec.scales), strict=True))
    diffs = [
        f"{n}: {saved[n]:g} -> {current[n]:g}" for n in names if n in saved and not np.isclose(saved[n], current[n])
    ]
    diffs += [f"{n}: added" for n in names if n not in saved]
    diffs += [f"{n}: removed" for n in saved_names if n not in current]
    if not diffs and names != saved_names:
        diffs = ["feature order changed"]
    if not diffs:
        return
    listed = ", ".join(diffs[:_MAX_LISTED])
    if len(diffs) > _MAX_LISTED:
        listed += f", and {len(diffs) - _MAX_LISTED} more"
    logger.warning(
        "Weights %s were trained with different observation scales (%s). "
        "The policy will not behave as trained; retrain with --re-initialize or use a matching code version.",
        weights_file,
        listed,
    )


def check_or_record_obs_fingerprint(weights_file: str, obs_spec: ObsSpec, *, re_initialize: bool = False) -> None:
    """Call before training: record the scales for a fresh run, else check them.

    An SB3 crash checkpoint is resumed even with ``re_initialize``, so it keeps
    its record and is checked.
    """
    if not weights_file:
        return
    checkpoint = os.path.splitext(weights_file)[0] + "_sb3_checkpoint.zip"
    has_saved = any(os.path.exists(p) for p in _saved_model_paths(weights_file))
    if has_saved and (not re_initialize or os.path.exists(checkpoint)):
        check_obs_fingerprint(weights_file, obs_spec)
    else:
        write_obs_fingerprint(weights_file, obs_spec)
