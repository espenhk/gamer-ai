"""Move a saved policy aside, never delete it, before starting over (``--re-initialize``).

Every file a loader could pick up again is moved into
``<experiment>/discarded/<UTC timestamp>/``, keeping its path relative to the
experiment directory, so moving the files back restores the run.  Only the
newest :data:`DEFAULT_KEEP` such sets are kept.
"""

from __future__ import annotations

import contextlib
import datetime
import logging
import os
import re
import shutil

from framework.fsio import replace

logger = logging.getLogger(__name__)

DISCARD_DIR = "discarded"
#: Sets kept under ``discarded/``.  An off-policy set holds the replay buffer, which can be hundreds of MB.
DEFAULT_KEEP = 5
# Only directories named like this are pruned: a renamed set is kept for good.
_SET_NAME = re.compile(r"\d{8}T\d{6}\.\d{6}Z(-\d+)?")


class DiscardError(RuntimeError):
    """The saved policy could not be moved aside; it is still where it was."""


def _sidecar(weights_file: str) -> str:
    return os.path.splitext(weights_file)[0] + "_obs_scales.json"


def saved_policy_paths(weights_file: str) -> list[str]:
    """Every file that makes up the saved policy of *weights_file*, present or not."""
    root = os.path.dirname(weights_file) or "."
    stem = os.path.splitext(os.path.basename(weights_file))[0]
    weights = [
        os.path.basename(weights_file),
        stem + ".npz",
        stem + "_qtable.npz",
        stem + "_qtable.pkl",  # legacy table: never loaded, but named in a warning
    ]
    names = weights + [
        stem + "_mean.yaml",
        stem + "_sb3_model.zip",
        stem + "_sb3_checkpoint.zip",
        stem + "_sb3_replay_buffer.pkl",
        "trainer_state.npz",
        "es_theta.npy",
        "run_progress.json",
    ]
    # resume/ holds the latest learner state of a q_learning run under a run budget.
    resume = [os.path.join("resume", name) for name in [*weights, "trainer_state.npz"]]
    return [os.path.join(root, name) for name in names + resume] + [_sidecar(weights_file)]


def discard_saved_policy(weights_file: str, *, keep: int = DEFAULT_KEEP) -> str | None:
    """Move the saved policy of *weights_file* into a new ``discarded/`` set.

    Each file is renamed, never copied.  Returns the set's directory, or None
    when there is nothing to keep (the observation-scale record alone describes
    no policy, and making a set for it would push a real one out).

    Raises :class:`DiscardError` if a file cannot be moved, after moving the
    others back.
    """
    root = os.path.dirname(weights_file) or "."
    present = [p for p in saved_policy_paths(weights_file) if os.path.lexists(p)]
    if all(p == _sidecar(weights_file) for p in present):
        return None

    parent = os.path.join(root, DISCARD_DIR)
    set_dir = None
    moved: list[tuple[str, str]] = []
    try:
        set_dir = _new_set_dir(parent)
        for path in present:
            target = os.path.join(set_dir, os.path.relpath(path, root))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            replace(path, target)
            moved.append((path, target))
    except BaseException as exc:
        stuck = _move_back(moved)
        if set_dir is not None:
            for directory in (os.path.join(set_dir, "resume"), set_dir, parent):
                with contextlib.suppress(OSError):
                    os.rmdir(directory)  # only ever removes an empty directory
        if not isinstance(exc, OSError):
            raise
        where = f"Could not move these back, they are in {set_dir}: {', '.join(stuck)}." if stuck else "Nothing moved."
        raise DiscardError(
            f"Cannot re-initialize: moving the saved policy into {parent} failed ({exc}). {where} "
            "Fix the problem and run again."
        ) from exc

    for path, target in moved:
        logger.info("Re-initializing: moved %s to %s", path, target)
    _prune(parent, set_dir, keep)
    return set_dir


def _new_set_dir(parent: str) -> str:
    os.makedirs(parent, exist_ok=True)
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    path, n = os.path.join(parent, stamp), 0
    while True:
        try:
            os.mkdir(path)
            return path
        except FileExistsError:
            n += 1
            path = os.path.join(parent, f"{stamp}-{n}")


def _move_back(moved: list[tuple[str, str]]) -> list[str]:
    """Undo a partial move; returns the files that would not go back."""
    stuck = []
    for path, target in reversed(moved):
        try:
            replace(target, path)
        except OSError as exc:
            logger.error("Could not move %s back to %s: %s", target, path, exc)
            stuck.append(os.path.basename(path))
    return stuck


def _prune(parent: str, new_set: str, keep: int) -> None:
    """Delete the oldest sets beyond *keep*; *new_set* always stays."""
    older = sorted(
        entry.path
        for entry in os.scandir(parent)
        if _SET_NAME.fullmatch(entry.name)
        and entry.is_dir(follow_symlinks=False)
        and entry.name != os.path.basename(new_set)
    )
    for path in older[: max(0, len(older) - max(0, keep - 1))]:
        try:
            shutil.rmtree(path)
            logger.info("Removed the oldest discarded policy set %s (the newest %d are kept)", path, keep)
        except OSError as exc:
            logger.warning("Could not remove old discarded policy set %s: %s", path, exc)
