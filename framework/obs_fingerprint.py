"""Record the observation scales saved weights were trained under.

Weights and SB3 models only make sense for the ``ObsSpec`` names and scales
they were trained with: change a scale and old weights load fine but compute
something else.  A small JSON sidecar next to the weights file records both.

The sidecar describes where the training *started*.  It is written only when a
run begins without saved weights, never refreshed on resume, so weights that
were trained under other scales keep warning, and weights that predate the
sidecar are never stamped with scales they may not have been trained under.
For the same reason a re-initialized run moves the weights it ignores into
``discarded/`` before it writes a new sidecar: a run that stops before saving
must not leave old weights next to a current record.

A game can also tag the record with an ``io_encoding``.  Saved weights without
that tag are refused, not just warned about: they would load and then act
differently, with a champion reward they can no longer earn.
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


def _discard_saved_weights(weights_file: str) -> bool:
    """Move saved weights and trainer state into ``discarded/`` beside them.

    One generation is kept (the next re-initialize overwrites it).  Returns
    False if a file could not be moved.
    """
    root = os.path.dirname(weights_file) or "."
    state = [
        os.path.join(root, "trainer_state.npz"),
        os.path.join(root, "resume", "trainer_state.npz"),
        os.path.join(root, "es_theta.npy"),
    ]
    for path in _saved_model_paths(weights_file) + state:
        if not os.path.exists(path):
            continue
        target = os.path.join(root, "discarded", os.path.relpath(path, root))
        try:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            os.replace(path, target)
        except OSError as exc:
            logger.warning("Could not move %s aside for re-initialization: %s", path, exc)
            return False
        logger.info("Re-initializing: moved %s to %s", path, target)
    return True


def write_obs_fingerprint(weights_file: str, obs_spec: ObsSpec, *, io_encoding: str | None = None) -> None:
    """Record *obs_spec*'s names and scales (and *io_encoding*) next to *weights_file*."""
    data = {"names": obs_spec.names, "scales": [float(s) for s in obs_spec.scales]}
    if io_encoding is not None:
        data["io_encoding"] = io_encoding
    path = fingerprint_path(weights_file)
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with atomic_path(path) as tmp, open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh)
    except OSError as exc:
        logger.warning("Could not write observation-scale record %s: %s", path, exc)


def obs_fingerprint_diffs(weights_file: str, obs_spec: ObsSpec) -> list[str] | None:
    """How the record of *weights_file* differs from *obs_spec* (empty: it matches).

    None when there is no readable record to compare with.
    """
    path = fingerprint_path(weights_file)
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        saved = dict(zip(data["names"], map(float, data["scales"]), strict=True))
        saved_names = list(data["names"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("Unreadable observation-scale record %s: %s", path, exc)
        return None

    names = obs_spec.names
    current = dict(zip(names, map(float, obs_spec.scales), strict=True))
    diffs = [
        f"{n}: {saved[n]:g} -> {current[n]:g}" for n in names if n in saved and not np.isclose(saved[n], current[n])
    ]
    diffs += [f"{n}: added" for n in names if n not in saved]
    diffs += [f"{n}: removed" for n in saved_names if n not in current]
    if not diffs and names != saved_names:
        diffs = ["feature order changed"]
    return diffs


def check_obs_fingerprint(weights_file: str, obs_spec: ObsSpec) -> None:
    """Log one message if saved weights may not match *obs_spec*.

    Silent when there are no saved weights or the record matches.
    """
    if not any(os.path.exists(p) for p in _saved_model_paths(weights_file)):
        return
    if not os.path.exists(fingerprint_path(weights_file)):
        logger.info(
            "No observation-scale record for %s (saved by an older version): "
            "cannot check that it was trained with the current scales.",
            weights_file,
        )
        return
    diffs = obs_fingerprint_diffs(weights_file, obs_spec)
    if not diffs:
        return
    listed = ", ".join(diffs[:_MAX_LISTED])
    if len(diffs) > _MAX_LISTED:
        listed += f", and {len(diffs) - _MAX_LISTED} more"
    if all(d.endswith(": added") for d in diffs):
        logger.warning(
            "Weights %s were saved without some current observation features (%s). "
            "Linear policies give them zero weight and behave as before; other policies may not.",
            weights_file,
            listed,
        )
        return
    logger.warning(
        "Weights %s were trained with different observation scales (%s). "
        "The policy will not behave as trained; train under a new experiment name or use a matching code version.",
        weights_file,
        listed,
    )


def read_io_encoding(weights_file: str) -> str | None:
    """The ``io_encoding`` tag recorded for *weights_file* (None: no tag or no record)."""
    try:
        with open(fingerprint_path(weights_file), encoding="utf-8") as fh:
            return json.load(fh).get("io_encoding")
    except (OSError, ValueError, AttributeError) as exc:
        logger.debug("No readable record for %s: %s", weights_file, exc)
        return None


def check_io_encoding(weights_file: str, io_encoding: str) -> None:
    """Raise unless the record of *weights_file* carries *io_encoding*."""
    saved = read_io_encoding(weights_file)
    if saved == io_encoding:
        return
    raise ValueError(
        f"Cannot load the saved model for {weights_file}: this game now encodes observations and actions "
        f"differently ({io_encoding!r}, the saved run has {saved!r}), so it would not behave as trained. "
        "Train under a new experiment name, or pass --re-initialize (old weights are moved to discarded/; "
        "an SB3 crash checkpoint has to be deleted by hand). See CHANGELOG.md."
    )


def check_or_record_obs_fingerprint(
    weights_file: str, obs_spec: ObsSpec, *, re_initialize: bool = False, io_encoding: str | None = None
) -> None:
    """Call before training: record the scales for a fresh run, else check them.

    With ``re_initialize`` the ignored weights are moved aside first.  An SB3
    crash checkpoint is resumed even then, so it stays, keeps its record and is
    checked.

    Raises ValueError if saved weights lack the game's *io_encoding*.
    """
    if not weights_file:
        return
    checkpoint = os.path.splitext(weights_file)[0] + "_sb3_checkpoint.zip"
    has_saved = any(os.path.exists(p) for p in _saved_model_paths(weights_file))
    if has_saved and (not re_initialize or os.path.exists(checkpoint)):
        if io_encoding is not None:
            check_io_encoding(weights_file, io_encoding)
        check_obs_fingerprint(weights_file, obs_spec)
    elif not re_initialize or _discard_saved_weights(weights_file):
        write_obs_fingerprint(weights_file, obs_spec, io_encoding=io_encoding)
