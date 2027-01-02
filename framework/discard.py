"""Move a saved policy aside, never delete it, before starting over.

``--re-initialize``, ``--bc`` and a grid search's BC warm start use it.

Every file a loader could pick up again is moved into
``<experiment>/discarded/<UTC timestamp>/``, keeping its path relative to the
experiment directory, so moving the files back restores the run.  Only the
newest :data:`DEFAULT_KEEP` such sets are kept.  What an SB3 run without a model
leaves behind goes into ``<timestamp>-leftovers`` sets, which hold no policy and
are counted apart: only the newest :data:`LEFTOVER_KEEP` is kept.  So does the
progress record of a budgeted framework run that has no learner state left.
"""

from __future__ import annotations

import contextlib
import datetime
import logging
import os
import re
import shutil

from framework.fsio import replace
from framework.run_budget import read_progress

logger = logging.getLogger(__name__)

DISCARD_DIR = "discarded"
#: Sets kept under ``discarded/``.  An off-policy set holds the replay buffer, which can be hundreds of MB.
DEFAULT_KEEP = 5
LEFTOVER_KEEP = 1
# Only directories named like this are pruned: a renamed set is kept for good.
_SET_NAME = re.compile(r"\d{8}T\d{6}\.\d{6}Z(-\d+)?")
_LEFTOVER_NAME = re.compile(r"\d{8}T\d{6}\.\d{6}Z-leftovers(-\d+)?")


class DiscardError(RuntimeError):
    """The saved policy could not be moved aside; it is still where it was."""


def _sidecar(weights_file: str) -> str:
    return os.path.splitext(weights_file)[0] + "_obs_scales.json"


def _only_records(paths: list[str], weights_file: str) -> bool:
    """True if *paths* hold nothing but records about a policy, none of the policy itself."""
    return all(p == _sidecar(weights_file) or os.path.basename(p) == "bc_summary.json" for p in paths)


def saved_policy_paths(weights_file: str) -> list[str]:
    """Every file that makes up the saved policy of *weights_file*, present or not."""
    root = os.path.dirname(weights_file) or "."
    stem = os.path.splitext(os.path.basename(weights_file))[0]
    names = [
        stem + "_sb3_model.zip",
        stem + "_sb3_checkpoint.zip",
        stem + "_sb3_replay_buffer.pkl",
        stem + "_sb3_best.json",  # score of the best-reward model
        "run_progress.json",
        "best_lap_trace.json.gz",  # a game's fastest lap and its counters (TMNF, issue #723)
        "best_lap_state.json",
        "bc_summary.json",  # says which BC clone the policy started from
    ]
    return [os.path.join(root, name) for name in names] + _learner_state_paths(weights_file) + [_sidecar(weights_file)]


def _learner_state_paths(weights_file: str) -> list[str]:
    """The files a framework (non-SB3) loop continues from, present or not."""
    root = os.path.dirname(weights_file) or "."
    stem = os.path.splitext(os.path.basename(weights_file))[0]
    weights = [
        os.path.basename(weights_file),
        stem + ".npz",
        stem + "_qtable.npz",
        stem + "_qtable.pkl",  # legacy table: never loaded, but named in a warning
    ]
    names = weights + [stem + "_mean.yaml", "trainer_state.npz", "es_theta.npy"]
    # resume/ holds the latest learner state of a q_learning run under a run budget.
    resume = [os.path.join("resume", name) for name in [*weights, "trainer_state.npz"]]
    return [os.path.join(root, name) for name in names + resume]


def _counts(record: dict) -> bool:
    """True when a progress record holds steps, episodes or a score."""
    return any(record.get(key) for key in ("iterations_done", "episodes", "last_step")) or (
        record.get("best_reward") is not None
    )


def orphaned_progress(weights_file: str) -> bool:
    """True when a framework run would start without a saved policy but with an earlier run's record.

    Such a record must not be counted on from: its best score would stop the new
    policy from ever being saved (issue #748).  Not for SB3, which goes by its model.
    """
    record = read_progress(os.path.join(os.path.dirname(weights_file) or ".", "run_progress.json"))
    return _counts(record) and not any(os.path.lexists(p) for p in _learner_state_paths(weights_file))


def check_movable(weights_file: str) -> None:
    """Raise :class:`DiscardError` if moving the saved policy would move a symbolic link.

    That is a policy file that is a link, or files in a linked ``resume/``:
    the link would go into the set (which is then refused on restore), or the
    linked folder would be emptied.
    """
    root = os.path.dirname(weights_file) or "."
    present = [p for p in saved_policy_paths(weights_file) if os.path.lexists(p)]
    if _only_records(present, weights_file):
        return
    problems = [
        f"{p} is a symbolic link to {os.path.realpath(p)}: replace the link with a copy of that file, "
        "or delete the link (the file it points to stays)"
        for p in present
        if os.path.islink(p)
    ]
    resume = os.path.join(root, "resume")
    if os.path.islink(resume) and any(os.path.dirname(p) == resume for p in present):
        problems.append(
            f"{resume} is a symbolic link to {os.path.realpath(resume)}: replace the link with a folder "
            "holding copies of its files, or delete the link (the folder it points to stays)"
        )
    if problems:
        raise DiscardError(f"Cannot move the saved policy aside, nothing was moved. {'; '.join(problems)}.")


def discard_saved_policy(weights_file: str, *, keep: int = DEFAULT_KEEP) -> str | None:
    """Move the saved policy of *weights_file* into a new ``discarded/`` set.

    Each file is renamed, never copied.  Returns the set's directory, or None
    when there is nothing to keep (the observation-scale record and the BC summary
    describe no policy, and making a set for them would push a real one out).

    Raises :class:`DiscardError` if a file cannot be moved, after moving the
    others back, or, before moving any, as :func:`check_movable` does.
    """
    root = os.path.dirname(weights_file) or "."
    present = [p for p in saved_policy_paths(weights_file) if os.path.lexists(p)]
    if _only_records(present, weights_file):
        return None
    check_movable(weights_file)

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
            f"Cannot move the saved policy aside: moving it into {parent} failed ({exc}). "
            f"{_outcome(stuck, set_dir or parent)} Fix the problem and run again."
        ) from exc

    for path, target in moved:
        logger.info("Moved %s to %s", path, target)
    _prune(parent, set_dir, keep, _SET_NAME)
    return set_dir


def discard_sb3_leftovers(weights_file: str) -> str | None:
    """Move what a run that starts without a saved policy would otherwise inherit (issues #717, #748).

    That is the recorded best score (``*_sb3_best.json``, ``run_progress.json``), the
    replay buffer and a game's best lap, of a policy whose model files are gone.  They go
    into a new set named ``<UTC timestamp>-leftovers``.  Such sets are pruned among
    themselves: they neither count against the policy sets nor push one out.  Returns the
    new set's path, or None.

    A progress record that counts nothing (a run stopped before its first step) stays.
    """
    root = os.path.dirname(weights_file) or "."
    stem = os.path.join(root, os.path.splitext(os.path.basename(weights_file))[0])
    progress = os.path.join(root, "run_progress.json")
    paths = [stem + "_sb3_best.json", stem + "_sb3_replay_buffer.pkl"]
    paths += [os.path.join(root, name) for name in ("best_lap_trace.json.gz", "best_lap_state.json")]
    record = read_progress(progress)
    # An unreadable record is moved too: under a run budget it would be written over.
    if not record or _counts(record):
        paths.append(progress)
    present = [p for p in paths if os.path.lexists(p)]
    if not present:
        return None
    linked = [p for p in present if os.path.islink(p)]
    if linked:
        raise DiscardError(f"Cannot move {', '.join(linked)} aside: a symbolic link. Delete the link and run again.")

    parent = os.path.join(root, DISCARD_DIR)
    set_dir = None
    moved: list[tuple[str, str]] = []
    try:
        set_dir = _new_set_dir(parent, "-leftovers")
        _move(present, root, set_dir, moved)
    except BaseException as exc:
        stuck = _move_back(moved)
        _remove_empty_set(set_dir)
        if not isinstance(exc, OSError):
            raise
        raise DiscardError(
            f"Cannot move leftover files into {parent} ({exc}). {_outcome(stuck, set_dir or parent)}"
        ) from exc
    _prune(parent, set_dir, LEFTOVER_KEEP, _LEFTOVER_NAME)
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

    check_movable(weights_file)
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


def _new_set_dir(parent: str, suffix: str = "") -> str:
    os.makedirs(parent, exist_ok=True)
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%S.%fZ") + suffix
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


def _prune(parent: str, new_set: str, keep: int, names: re.Pattern) -> None:
    """Delete the oldest sets named like *names* beyond *keep*; *new_set* always stays."""
    older = sorted(
        entry.path
        for entry in os.scandir(parent)
        if names.fullmatch(entry.name)
        and entry.is_dir(follow_symlinks=False)
        and entry.name != os.path.basename(new_set)
    )
    for path in older[: max(0, len(older) - max(0, keep - 1))]:
        try:
            shutil.rmtree(path)
            logger.warning("Removed the oldest discarded set %s (the newest %d of its kind are kept)", path, keep)
        except OSError as exc:
            logger.warning("Could not remove old discarded set %s: %s", path, exc)
