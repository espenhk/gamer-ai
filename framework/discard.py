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
        _move(present, root, set_dir, moved)
    except BaseException as exc:
        stuck = _move_back(moved)
        _remove_empty_set(set_dir)
        if not isinstance(exc, OSError):
            raise
        raise DiscardError(
            f"Cannot re-initialize: moving the saved policy into {parent} failed ({exc}). "
            f"{_outcome(stuck, set_dir or parent)} Fix the problem and run again."
        ) from exc

    for path, target in moved:
        logger.info("Re-initializing: moved %s to %s", path, target)
    _prune(parent, set_dir, keep)
    return set_dir


def discarded_sets(weights_file: str) -> list[str]:
    """Names of the sets that can be restored (a symlink is not one)."""
    parent = os.path.join(os.path.dirname(weights_file) or ".", DISCARD_DIR)
    if not os.path.isdir(parent):
        return []
    with os.scandir(parent) as entries:
        return sorted(entry.name for entry in entries if entry.is_dir(follow_symlinks=False))


def restore_discarded(weights_file: str, name: str) -> str | None:
    """Swap the set ``discarded/<name>/`` with the current saved policy.

    The current policy is moved into a new set (its directory is returned, None
    if there was no file to move), then the files of *name* are moved back.  A
    file the chosen set lacks is therefore absent afterwards, never mixed in
    from the current policy.  Either everything moves or nothing does, and
    nothing is ever deleted: only :func:`discard_saved_policy` prunes.

    Only regular files inside a set directory are taken; a symlinked set or
    file is refused.
    """
    root = os.path.dirname(weights_file) or "."
    parent = os.path.join(root, DISCARD_DIR)
    chosen = os.path.join(parent, name)
    sets = discarded_sets(weights_file)
    relative = [os.path.relpath(p, root) for p in saved_policy_paths(weights_file)]
    wanted = [os.path.join(chosen, r) for r in relative if name in sets and os.path.lexists(os.path.join(chosen, r))]
    if not wanted:
        raise DiscardError(f"No saved policy in {chosen!r}. Sets in {parent}: {', '.join(sets) or 'none'}.")
    foreign = [p for p in wanted if not _is_own_file(p, chosen)]
    if foreign:
        raise DiscardError(
            f"Not restoring {chosen}: not a regular file inside the set: {', '.join(foreign)}. Nothing moved."
        )

    present = [p for p in saved_policy_paths(weights_file) if os.path.lexists(p)]
    set_dir = None
    aside: list[tuple[str, str]] = []
    back: list[tuple[str, str]] = []
    try:
        if present:
            set_dir = _new_set_dir(parent)
            _move(present, root, set_dir, aside)
        _move(wanted, chosen, root, back)
    except BaseException as exc:
        stuck = _move_back(back) + _move_back(aside)
        _remove_empty_set(set_dir)
        if not isinstance(exc, OSError):
            raise
        raise DiscardError(
            f"Cannot restore {chosen} ({exc}). {_outcome(stuck, parent)} Fix the problem and run again."
        ) from exc

    for path, target in aside + back:
        logger.info("Restoring: moved %s to %s", path, target)
    _remove_empty_set(chosen)
    return set_dir


def _is_own_file(path: str, set_dir: str) -> bool:
    """True for a regular file that no symlink leads out of *set_dir* to."""
    inside = os.path.join(os.path.realpath(set_dir), os.path.relpath(path, set_dir))
    return os.path.isfile(path) and os.path.realpath(path) == inside


def _move(paths: list[str], source: str, destination: str, moved: list[tuple[str, str]]) -> None:
    """Rename *paths* from under *source* to under *destination*, recording each in *moved*."""
    for path in paths:
        target = os.path.join(destination, os.path.relpath(path, source))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        replace(path, target)
        moved.append((path, target))


def _remove_empty_set(set_dir: str | None) -> None:
    """Remove *set_dir* and ``discarded/`` if they hold nothing."""
    if set_dir is None:
        return
    for directory in (os.path.join(set_dir, "resume"), set_dir, os.path.dirname(set_dir)):
        with contextlib.suppress(OSError):
            os.rmdir(directory)  # only ever removes an empty directory


def _outcome(stuck: list[str], where: str) -> str:
    return f"Could not move these back, look under {where}: {', '.join(stuck)}." if stuck else "Nothing moved."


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
