"""Record the observation scales saved weights were trained under.

Weights and SB3 models only make sense for the ``ObsSpec`` names and scales
they were trained with: change a scale and old weights load fine but compute
something else.  A small JSON sidecar next to the weights file records both.

The sidecar describes where the training *started*.  It is written only when a
run begins without saved weights, never refreshed on resume, so weights that
were trained under other scales keep warning, and weights that predate the
sidecar are never stamped with scales they may not have been trained under.
For the same reason a re-initialized run moves the saved policy into
``discarded/`` (:mod:`framework.discard`) before it writes a new sidecar: a run
that stops before saving must not leave old weights next to a current record.

A game that changes only the scale of a feature names the former scales
(``GameSpec.former_obs_scales``): a saved policy is then loaded with the scales
it was trained with (:func:`obs_spec_as_trained`).

A game can also tag the record with an ``io_encoding``.  Saved weights without
that tag are refused, not just warned about: they would load and then act
differently, with a champion reward they can no longer earn.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from framework.discard import discard_saved_policy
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


def read_record_scales(path: str) -> dict[str, float]:
    """Name -> scale from the record at *path*.

    Raises OSError, ValueError, KeyError or TypeError if it cannot be read, or
    holds a scale that observations cannot be divided by.
    """
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    scales = dict(zip(data["names"], map(float, data["scales"]), strict=True))
    bad = [name for name, scale in scales.items() if not (np.isfinite(scale) and scale > 0)]
    if bad:
        raise ValueError(f"scale of {bad[0]} is {scales[bad[0]]}, not a positive number")
    return scales


def obs_spec_as_trained(weights_file: str, obs_spec: ObsSpec, former_scales: Mapping[str, float] | None) -> ObsSpec:
    """*obs_spec* with the scales the saved policy of *weights_file* was trained with.

    *former_scales* (name -> scale) is what the game used before it changed them;
    it stands in for the record of a policy saved without one.  Returns *obs_spec*
    itself if the game gives none, nothing is saved, or the scales are the same.
    Features the record does not name keep their current scale.

    Raises ValueError if there is a record but it cannot be read: the scales are
    then unknown.
    """
    if not former_scales or not any(os.path.exists(p) for p in _saved_model_paths(weights_file)):
        return obs_spec
    path = fingerprint_path(weights_file)
    saved: Mapping[str, float] = former_scales
    if os.path.exists(path):
        try:
            saved = read_record_scales(path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ValueError(
                f"Cannot tell which observation scales the saved policy of {weights_file} was trained with: "
                f"its record {path} is unreadable ({exc}). Restore that file, or train under a new experiment name."
            ) from exc
    changed = [d.name for d in obs_spec.dims if d.name in saved and not np.isclose(saved[d.name], d.scale)]
    if not changed:
        return obs_spec
    logger.info(
        "The saved policy of %s was trained with other scales for %s, and is loaded with its own.",
        weights_file,
        ", ".join(changed[:_MAX_LISTED]),
    )
    return ObsSpec([replace(d, scale=saved.get(d.name, d.scale)) for d in obs_spec.dims])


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
        "Train under a new experiment name, or pass --re-initialize (the saved policy is moved to "
        "discarded/<timestamp>/ in the experiment directory, SB3 checkpoint included). See CHANGELOG.md."
    )


def has_saved_model(weights_file: str) -> bool:
    """Whether there are saved weights or a model for *weights_file*."""
    return any(os.path.exists(p) for p in _saved_model_paths(weights_file))


def starts_over(weights_file: str, *, io_encoding: str | None, resumes_checkpoint: bool) -> bool:
    """Whether ``--re-initialize`` moves the saved policy aside.

    Not when an SB3 policy (*resumes_checkpoint*) has a crash checkpoint it can
    resume.  A checkpoint refused for its *io_encoding* can never be resumed.
    """
    if not (resumes_checkpoint and os.path.exists(os.path.splitext(weights_file)[0] + "_sb3_checkpoint.zip")):
        return True
    return io_encoding is not None and read_io_encoding(weights_file) != io_encoding


def check_or_record_obs_fingerprint(
    weights_file: str,
    obs_spec: ObsSpec,
    *,
    re_initialize: bool = False,
    io_encoding: str | None = None,
    resumes_checkpoint: bool = True,
) -> None:
    """Call before training: record the scales for a fresh run, else check them.

    With ``re_initialize`` the saved policy is first moved into ``discarded/``,
    unless :func:`starts_over` says its SB3 checkpoint is resumed: then it keeps
    its record and is checked.

    Raises ValueError if saved weights lack the game's *io_encoding*, and
    :class:`framework.discard.DiscardError` if the saved policy cannot be moved.
    """
    if not weights_file:
        return
    if re_initialize and starts_over(weights_file, io_encoding=io_encoding, resumes_checkpoint=resumes_checkpoint):
        discard_saved_policy(weights_file)
    elif any(os.path.exists(p) for p in _saved_model_paths(weights_file)):
        if io_encoding is not None:
            check_io_encoding(weights_file, io_encoding)
        check_obs_fingerprint(weights_file, obs_spec)
        return
    write_obs_fingerprint(weights_file, obs_spec, io_encoding=io_encoding)
