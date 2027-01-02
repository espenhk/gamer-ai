#!/usr/bin/env python
"""Run a long training run in bounded chunks on a throwaway machine (issue #558).

Each invocation: restore the experiment directory from its snapshot branch ->
train for a wall-clock and/or iteration budget -> snapshot again.  Calling it
again (from the same container or a fresh one) continues the run.  See
``docs/long_runs.md`` for the runbook.

::

    python scripts/long_run.py myrun --game gym_classic --max-minutes 50
    python scripts/long_run.py --grid-config my_sac.yaml --game car_racing --max-minutes 50
    python scripts/long_run.py myrun --game gym_classic --status
    python scripts/long_run.py --grid-config my_tmnf.yaml --runner scripts/tmnf_headless/run.sh --max-minutes 50

``--runner`` replaces the Python interpreter that starts ``main.py`` /
``grid_search.py``, for a trainer that has to run somewhere else (TMNF's
Windows Python under Wine).  A runner is started in the repository root and gets
repository-relative paths; it must hand the run-budget variables
(``framework/run_budget.py``) on to the trainer, stop it gracefully on SIGTERM
within ``$GAMER_AI_STOP_WAIT_S`` seconds (``--stop-wait``), and exit with its status.

Exit codes: 0 chunk finished (or nothing to do), 1 training failed, 2 nothing
started (the snapshot branch could not be read, or the arguments or the local
folder conflict with it), 3 another runner owns the run, 4 the final
snapshot could not be pushed (this chunk exists only on this machine).
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import importlib.util
import json
import logging
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from framework import run_budget
from framework.discard import orphaned_progress
from framework.fsio import atomic_path
from framework.snapshot import (
    MANIFEST,
    PAYLOAD,
    STATE_FILE,
    TEMP_PREFIX,
    GitSnapshotStore,
    SnapshotConflict,
    SnapshotError,
    unreadable_files,
)
from framework.version import code_version


def _load_supervisor():
    spec = importlib.util.spec_from_file_location("run_supervised", REPO_ROOT / "scripts" / "run_supervised.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rs = _load_supervisor()
logger = logging.getLogger("long_run")

PROGRESS_FILE = "run_progress.json"
CHUNK_DIR = "chunks"
HISTORY_LIMIT = 50
#: Seconds a runner is told the trainer may take to save (``--stop-wait``).
STOP_WAIT_ENV = "GAMER_AI_STOP_WAIT_S"
#: Seconds on top of that for the runner to shut down before it is killed.
RUNNER_CLEANUP_S = 60.0
#: Logged steps the final saved state may be behind before it is reported.
UNSAVED_STEPS_WARN = 1000
_STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM)
_UNITS = {"sb3": "timesteps", "genetic": "generations", "cmaes": "generations", "q_learning": "episodes"}


def now_iso(epoch: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if epoch is None else epoch, UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def decide_restore(
    remote_sha: str | None, local_sha: str | None, local_exists: bool, pending: str | None = None
) -> str:
    """``"restore"`` the snapshot, ``"keep"`` the local directory, or start ``"fresh"``.

    *pending* is a snapshot whose push was started here but never confirmed.
    """
    if remote_sha is None:
        return "keep" if local_exists else "fresh"
    if local_exists and remote_sha in (local_sha, pending):
        return "keep"
    return "restore"


def other_runner_active(status: dict, stale_after_s: float, now: float) -> bool:
    """True when the snapshot's status says a runner is alive and recently reported."""
    return status.get("state") == "running" and now - float(status.get("updated_at") or 0) < stale_after_s


def read_state(exp_dir: Path) -> dict:
    """``{"snapshot_sha": ..., "pending_sha": ..., "push_failed": ...}`` as far as this machine knows."""
    return run_budget.read_progress(str(exp_dir / STATE_FILE))


def write_state(
    exp_dir: Path, sha: str | None, pending: str | None = None, *, push_failed: bool = False, branch: str | None = None
) -> None:
    exp_dir.mkdir(parents=True, exist_ok=True)
    state = {"snapshot_sha": sha, "pending_sha": pending, "push_failed": push_failed, "branch": branch}
    with atomic_path(exp_dir / STATE_FILE) as tmp:
        Path(tmp).write_text(json.dumps(state), encoding="utf-8")


def left_by_this_machine(state: dict, tip: str | None) -> bool:
    """True when the branch may say ``running`` only because a push from here went wrong.

    ``pending_sha`` is always a commit made on this machine, so finding it on the
    branch is enough.  ``snapshot_sha`` may be a restored commit of another
    machine, so it counts only after this machine gave up pushing on top of it.
    """
    if tip is None:
        return False
    if tip == state.get("pending_sha"):
        return True
    return bool(state.get("push_failed")) and tip == state.get("snapshot_sha")


def restore_experiment(store: GitSnapshotStore, tip: str | None, exp_dir: Path) -> str:
    """Bring *exp_dir* up to the snapshot if needed; returns the decision taken."""
    state = read_state(exp_dir)
    decision = decide_restore(tip, state.get("snapshot_sha"), exp_dir.exists(), state.get("pending_sha"))
    broken = unreadable_files(exp_dir) if decision == "keep" else []
    if broken:
        if tip is None:
            raise SnapshotError(f"unreadable files in {exp_dir} and no snapshot to restore: {', '.join(broken)}")
        logger.warning("local files do not read back (%s); restoring the snapshot", ", ".join(broken))
        decision = "restore"
    if decision == "restore":
        incoming = exp_dir.with_name(exp_dir.name + ".incoming")
        shutil.rmtree(incoming, ignore_errors=True)
        exp_dir.parent.mkdir(parents=True, exist_ok=True)
        store.restore(tip, incoming)
        write_state(incoming, tip, branch=store.branch)
        if exp_dir.exists():
            aside = exp_dir.with_name(f"{exp_dir.name}.pre-restore-{time.strftime('%Y%m%d-%H%M%S')}")
            exp_dir.rename(aside)
            logger.warning("local experiment differed from the snapshot; moved it to %s", aside)
        incoming.rename(exp_dir)
    return decision


class Refusal(Exception):
    """The arguments or this machine disagree with the snapshot; the message says what to do."""


def _is_run_path(path: str) -> bool:
    """True for ``experiments/<game>/<policy_type>/<track>/<name...>``."""
    parts = path.split("/")
    return len(parts) >= 5 and parts[0] == "experiments" and not {"", ".", ".."} & set(parts)


def repo_path(exp_dir: Path) -> str | None:
    """*exp_dir* (resolved) as the snapshot records it: relative to the repository, None outside it."""
    for root, prefix in ((REPO_ROOT, ""), (REPO_ROOT / "experiments", "experiments")):  # the latter may be a link
        with contextlib.suppress(ValueError):
            path = (Path(prefix) / exp_dir.relative_to(root.resolve())).as_posix()
            if _is_run_path(path):
                return path
    return None


def _folder_label(adapter, track: str | None, params: dict | None = None) -> str:
    return os.path.basename(adapter.experiment_dir_root(params or {}, track))


def _stored_file(store: GitSnapshotStore, tip: str, files: dict, rel: str) -> bytes:
    """*rel* of the snapshotted experiment, unpacked; empty if it is not stored."""
    if rel not in files:
        return b""
    raw = store.read(tip, f"{PAYLOAD}/{rel}" + (".gz" if files[rel]["gzip"] else "")) or b""
    while raw[:2] == b"\x1f\x8b":  # chunk files are gzipped before they are stored
        raw = gzip.decompress(raw)
    return raw


def recorded_run(
    store: GitSnapshotStore, tip: str, previous: dict, adapter, name: str | None, track: str | None
) -> tuple[str | None, str | None]:
    """``(experiment folder, --track override)`` of the run on the branch, None where nothing says.

    A snapshot from before both were recorded is read from its chunk data, which
    names the weights file and track.  Before the first finished chunk nothing
    names the track, so *track* must be given (else Refusal, rather than training
    the config's default); the folder of a *name* then follows from the saved
    settings and *track*.
    """
    if "experiment_path" in previous:
        path = previous["experiment_path"]
        if path is not None and not _is_run_path(path):
            raise Refusal(f"{store.branch} records an experiment folder that is not under experiments/: {path!r}")
        return path, previous.get("track")
    files = {e["path"]: e for e in store.read_json(tip, MANIFEST).get("files", [])}
    params = yaml.safe_load(_stored_file(store, tip, files, "training_params.yaml")) or {}
    chunks = sorted(rel for rel in files if rel.startswith(f"{CHUNK_DIR}/"))[-1:]
    for rel in [f"results/{run_budget.CHUNK_DATA_NAME}", *chunks, "results/experiment_data.json"]:
        try:
            data = json.loads(_stored_file(store, tip, files, rel))
            parts = str(data["weights_file"]).replace("\\", "/").split("/")[:-1]
            path = "/".join(parts[len(parts) - 1 - parts[::-1].index("experiments") :])
        except (OSError, EOFError, ValueError, KeyError, TypeError):
            continue
        if not _is_run_path(path):
            continue
        trained = str(data.get("track") or "").removeprefix("sc2_")  # SC2 labels the map sc2_<map>
        if trained.startswith("ALE_"):  # Atari's ids have a "/", which a label cannot
            trained = trained.replace("_", "/", 1)
        if trained and _folder_label(adapter, trained, params) != _folder_label(adapter, None, params):
            return path, trained
        return path, None
    if track is None:
        raise Refusal(
            f"{store.branch} does not record the run's --track, and holds no finished chunk to tell it from. "
            "Run again with --track: the one the run was started with, or else the track/map its settings name "
            "(also the folder after the policy type in the experiment path)."
        )
    if name is None or not previous.get("policy_type"):
        return None, None
    path = adapter.experiment_dir(name, {**params, "policy_type": previous["policy_type"]}, track)
    return (path if _is_run_path(path) else None), None


def locate_experiment(args, store: GitSnapshotStore, tip: str | None, previous: dict) -> Path:
    """The experiment folder to restore and train, which is where the trainer will look.

    Sets ``args.track`` to the run's recorded override when the flag is missing.
    """
    from framework.experiment import ExperimentLookupError, find_experiment
    from framework.game_adapter import GAME_ADAPTERS

    adapter = GAME_ADAPTERS[args.game]()
    by_name = args.experiment is not None and not is_directory(args.experiment)
    recorded = None
    if tip is not None:
        name = args.experiment if by_name else None
        recorded, track = recorded_run(store, tip, previous, adapter, name, args.track)
        have = track or (recorded.split("/")[3] if recorded else None)
        if args.track and have and _folder_label(adapter, args.track) != _folder_label(adapter, have):
            raise Refusal(
                f"--track {args.track} conflicts with {store.branch}, whose run is on {have}. Leave --track out, "
                "or give the new run another --run-name."
            )
        args.track = args.track or track
    target = (REPO_ROOT / recorded).resolve() if recorded else None
    elsewhere = f"Give this run another --run-name, or use the arguments {store.branch} was made with."
    if target is not None and by_name:
        if recorded.split("/", 4)[4] != os.path.normpath(args.experiment).replace(os.sep, "/"):
            raise Refusal(f"{store.branch} holds the run in {recorded}, not one named {args.experiment!r}. {elsewhere}")
        try:  # main.py gets the name, so no other folder may answer to it
            found = find_experiment(adapter, args.experiment, args.track, read_settings=False, base=str(REPO_ROOT))
        except ExperimentLookupError as exc:
            raise Refusal(f"{exc}\n{store.branch} holds the run in {recorded}.") from exc
        other = Path(found.path)
        if found.exists and other.resolve() != target and any(other.iterdir()):
            raise Refusal(
                f"{store.branch} holds the run in {recorded}, but {other} here is another run of that name. "
                "Move that folder away, then run again."
            )
        return target
    exp_dir = rs.resolve_experiment_dir(
        game=args.game,
        experiment=args.experiment,
        grid_config=args.grid_config,
        track=args.track,
        missing_ok=tip is not None,
    )
    if target is not None and exp_dir != target:
        raise Refusal(f"{store.branch} holds the run in {recorded}, but these arguments mean {exp_dir}. {elsewhere}")
    return exp_dir


def trainer_argument(args, exp_dir: Path) -> str | None:
    """What ``main.py`` is given to train exactly *exp_dir*; None for a grid config.

    A directory is passed on resolved: the trainer runs in the repository root.
    Raises Refusal unless ``main.py`` opens *exp_dir* for it, as a chunk trained
    anywhere else would never be stored.
    """
    if args.experiment is None:
        return None
    if is_directory(args.experiment):
        experiment, argument = str(exp_dir), trainer_path(exp_dir, args.runner)
    else:
        experiment = argument = os.path.normpath(args.experiment)
    try:
        opened = rs.resolve_experiment_dir(
            game=args.game, experiment=experiment, grid_config=None, track=args.track, missing_ok=False
        )
    except SystemExit as exc:
        raise Refusal(str(exc)) from exc
    if opened != exp_dir:
        raise Refusal(f"main.py would train {opened} for {argument!r}, not {exp_dir}")
    return argument


def other_run_in(exp_dir: Path, branch: str) -> str | None:
    """Why *exp_dir* must not be replaced by the snapshot on *branch*, or None."""
    if not exp_dir.is_dir() or not any(exp_dir.iterdir()):
        return None
    state = read_state(exp_dir)
    if not (state.get("snapshot_sha") or state.get("pending_sha")):
        owner = f"was not restored from or pushed to {branch}"
    elif state.get("branch") not in (None, branch):
        owner = f"belongs to {state['branch']}, not {branch}"
    else:
        return None
    return (
        f"{exp_dir} already holds a run that {owner}. Move the folder away to restore the snapshot, "
        "or pass another --run-name to keep training the folder under a branch of its own."
    )


def archive_chunk(exp_dir: Path, max_bytes: int) -> None:
    """Move this chunk's data into ``chunks/`` (the next chunk would overwrite it).

    Over *max_bytes*, every other middle chunk is dropped, so the first and the
    newest survive and the rest stay evenly spread across the run.
    """
    source = exp_dir / "results" / run_budget.CHUNK_DATA_NAME
    chunks = exp_dir / CHUNK_DIR
    if source.exists():
        chunks.mkdir(exist_ok=True)
        numbers = [int(p.name.split("_")[1].split(".")[0]) for p in chunks.glob("chunk_*.json.gz")]
        target = chunks / f"chunk_{max(numbers, default=0) + 1:05d}.json.gz"
        with open(source, "rb") as src, gzip.open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
        source.unlink()
    kept = sorted(chunks.glob("chunk_*.json.gz"))
    while len(kept) > 2 and sum(p.stat().st_size for p in kept) > max_bytes:
        for path in kept[1:-1:2]:
            path.unlink()
        kept = sorted(chunks.glob("chunk_*.json.gz"))


def saved_policy_type(exp_dir: Path) -> str | None:
    """``policy_type`` in the experiment's ``training_params.yaml``, or None."""
    try:
        with open(exp_dir / "training_params.yaml", encoding="utf-8") as fh:
            return (yaml.safe_load(fh) or {}).get("policy_type")
    except (OSError, yaml.YAMLError):
        return None


def starting_iteration(exp_dir: Path, progress: dict) -> int:
    """The iteration the trainer will count on from in *exp_dir*, given its progress record.

    The framework loops count on from the record, unless they have no learner
    state left.  SB3 counts the saved model's timesteps: 0 without a checkpoint
    or best model.  In both "nothing saved" cases the trainer moves the record aside.
    """
    recorded = progress.get("iterations_done", 0)
    weights = str(exp_dir / "policy_weights.yaml")
    if unit_for(saved_policy_type(exp_dir)) != "timesteps":
        return 0 if orphaned_progress(weights) else recorded
    from framework.sb3_policies import resume_model_path, saved_timesteps

    model = resume_model_path(weights)
    if model is None:
        return 0
    steps = saved_timesteps(model)
    return recorded if steps is None else steps  # unreadable: the trainer will say so


def build_status(exp_dir: Path, *, meta: dict, state: str, history: list, note: str = "") -> dict:
    progress = run_budget.read_progress(str(exp_dir / PROGRESS_FILE))
    policy_type = saved_policy_type(exp_dir)
    checkpoint = rs.newest_progress_mtime(exp_dir) if exp_dir.is_dir() else None
    return {
        **meta,
        "state": state,
        "note": note,
        "policy_type": policy_type,
        "unit": unit_for(policy_type),
        "iterations_done": progress.get("iterations_done", 0),
        "target": progress.get("target"),
        "best_reward": progress.get("best_reward"),
        "last_checkpoint": now_iso(checkpoint) if checkpoint else None,
        "code_version": code_version(),
        "updated_at": time.time(),
        "updated": now_iso(),
        "history": history[-HISTORY_LIMIT:],
    }


def history_row(progress: dict, *, relaunches: int | None, ended: float | None = None) -> dict:
    """One chunk in the status history; *relaunches* is None when it is not known."""
    return {
        "ended": now_iso(ended),
        "iterations_done": progress.get("iterations_done", 0),
        "best_reward": progress.get("best_reward"),
        "relaunches": relaunches,
    }


def send_run_alert(args, run_name: str, exp_dir: Path, state: str) -> None:
    progress = run_budget.read_progress(str(exp_dir / PROGRESS_FILE))
    rs.send_alert(
        f"[gamer-ai] long run '{run_name}' {state.upper()}: {progress.get('iterations_done', 0)} iterations, "
        f"best reward {progress.get('best_reward')}.",
        webhook_url=args.alert_webhook,
        alert_format=args.alert_format,
    )


def unit_for(policy_type: str | None) -> str:
    """What one "iteration" means for *policy_type*."""
    from framework.policies import POLICY_REGISTRY

    cls = POLICY_REGISTRY.get(policy_type or "")
    if cls is None:  # game-specific types are only registered in the training process
        return "iterations"
    return _UNITS.get(cls.LOOP_TYPE, "sims")


def status_markdown(status: dict) -> str:
    rows = [
        ("State", status["state"]),
        ("Game / experiment", f"{status['game']} / {status['experiment']}"),
        *([("Folder", status["experiment_path"])] if status.get("experiment_path") else []),
        ("Policy", status["policy_type"]),
        ("Progress", f"{status['iterations_done']} of {status['target'] or '?'} {status['unit']}"),
        ("Best reward", status["best_reward"]),
        ("Last checkpoint", status["last_checkpoint"]),
        ("Code version", status["code_version"]),
        ("Updated", status["updated"]),
    ]
    out = f"# Long run: {status['run_name']}\n\n| | |\n|---|---|\n"
    out += "".join(f"| {key} | {value} |\n" for key, value in rows)
    if status["note"]:
        out += f"\n{status['note']}\n"
    if status["history"]:
        out += "\n## Recent chunks\n\n| Ended | Done | Best reward | Relaunches |\n|---|---|---|---|\n"
        for chunk in reversed(status["history"]):
            relaunches = chunk.get("relaunches", 0)  # absent in statuses written before it was counted
            relaunches = "unknown" if relaunches is None else relaunches
            row = (chunk["ended"], chunk["iterations_done"], chunk["best_reward"], relaunches)
            out += "| " + " | ".join(str(v) for v in row) + " |\n"
    return out


_IS_WINDOWS = os.name == "nt"
#: A live process whose start time could not be read: never signal it.
UNKNOWN = "unknown"


def _windows_token(pid: int) -> str | None:
    """Creation time of *pid* through the Win32 API."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None if ctypes.get_last_error() == 87 else UNKNOWN  # 87: no such process
    try:
        handle = wintypes.HANDLE(handle)
        code = wintypes.DWORD()
        if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)) and code.value != 259:  # STILL_ACTIVE
            return None
        times = [wintypes.FILETIME() for _ in range(4)]
        if not kernel32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
            return UNKNOWN
        return str((times[0].dwHighDateTime << 32) | times[0].dwLowDateTime)
    finally:
        kernel32.CloseHandle(wintypes.HANDLE(getattr(handle, "value", handle)))


def process_token(pid: int) -> str | None:
    """Start time of a live process (tells a reused pid apart).

    None when the process is gone, :data:`UNKNOWN` when it is alive but cannot
    be identified.
    """
    if _IS_WINDOWS:
        return _windows_token(pid)
    if Path("/proc/self/stat").exists():
        try:
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            return None
        return None if fields[0] == "Z" else fields[19]  # state, start time
    try:  # no procfs (macOS)
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except OSError:
        return UNKNOWN
    try:
        out = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return UNKNOWN
    return out.stdout.strip() or UNKNOWN


def remove_stale_temp_dirs() -> None:
    """Delete snapshot scratch directories left by harnesses that were killed."""
    for path in Path(tempfile.gettempdir()).glob(f"{TEMP_PREFIX}*"):
        pid = path.name[len(TEMP_PREFIX) :].split("-")[0]
        if pid.isdigit() and process_token(int(pid)) is None:
            shutil.rmtree(path, ignore_errors=True)


def kill_group(pid: int, sig: int) -> None:
    """Signal the process group that *pid* leads (trainer plus its workers)."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, sig)


@contextlib.contextmanager
def stop_signals_ignored():
    """Ignore SIGINT/SIGTERM while something that must not be cut short runs."""
    if threading.current_thread() is not threading.main_thread():
        yield  # only the main thread gets signals, and only it may set handlers
        return
    old = {sig: signal.signal(sig, signal.SIG_IGN) for sig in _STOP_SIGNALS}
    try:
        yield
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


def stop_process(proc: subprocess.Popen, wait_s: float = 120.0, sig: int = signal.SIGINT) -> None:
    """Ask the training process to stop (it saves on Ctrl+C), then kill its whole group.

    *sig* is what asks: a ``--runner`` script gets SIGTERM, which a shell can
    trap even when this harness was started in the background.
    """
    with stop_signals_ignored():  # an impatient second Ctrl+C must not abandon a saving trainer
        if proc.poll() is None:
            try:
                if os.name == "posix":
                    proc.send_signal(sig)
                else:
                    proc.terminate()
                proc.wait(wait_s)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    kill_group(proc.pid, signal.SIGKILL)
                proc.kill()
                proc.wait()
        if os.name == "posix":
            kill_group(proc.pid, signal.SIGKILL)  # workers that outlived the trainer


class RunLock:
    """Who is using an experiment directory on this machine.

    Kept beside the directory, so restoring it does not move the lock away and
    the file is never part of a snapshot.
    """

    def __init__(self, exp_dir: Path) -> None:
        self.path = exp_dir.with_name(f".{exp_dir.name}.lock")

    def _holder(self, record: dict, role: str) -> tuple[int | None, bool]:
        """``(pid, identified)`` of the live process recorded under *role*.

        ``(None, False)`` when it is gone or the pid now belongs to another
        process; ``identified`` is False when that cannot be told.
        """
        pid, token = record.get(role) or (None, None)
        if not pid or pid == os.getpid() or token is None:
            return None, False
        current = process_token(pid)
        if current is None:
            return None, False
        if UNKNOWN in (current, token):
            return pid, False
        return (pid, True) if current == token else (None, False)

    def acquire(self, wait_s: float = 120.0) -> bool:
        """False when the directory is in use.  A trainer whose harness died is stopped.

        A process that cannot be identified is never signalled.
        """
        record = run_budget.read_progress(str(self.path))
        for role in ("harness", "trainer"):
            pid, identified = self._holder(record, role)
            if pid and not identified:
                logger.error(
                    "process %d may be the %s recorded in %s, but that cannot be verified. "
                    "If it is not, delete the lock file and run again.",
                    pid,
                    role,
                    self.path,
                )
                return False
            if pid and role == "harness":
                logger.error("harness %d is still running (lock: %s)", pid, self.path)
                return False
            if pid:
                stop_wait = record.get("stop_wait")
                if stop_wait:  # as long as its own harness would have given it
                    self._stop_orphan(pid, stop_wait + RUNNER_CLEANUP_S, runner=True)
                else:
                    self._stop_orphan(pid, wait_s, runner=bool(record.get("runner")))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.record(None)
        return True

    def _stop_orphan(self, pid: int, wait_s: float, *, runner: bool = False) -> None:
        logger.warning("stopping trainer %d left behind by a dead harness", pid)
        if _IS_WINDOWS:
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
            return
        if runner:  # it shuts its own children down in order; signalling them all would not
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGTERM)
        else:
            kill_group(pid, signal.SIGINT)
        until = time.time() + wait_s
        while process_token(pid) and time.time() < until:
            time.sleep(0.5)
        kill_group(pid, signal.SIGKILL)

    def record(self, trainer: int | None, *, runner: bool = False, stop_wait: float | None = None) -> None:
        record = {"harness": [os.getpid(), process_token(os.getpid())], "runner": runner, "stop_wait": stop_wait}
        if trainer:
            record["trainer"] = [trainer, process_token(trainer)]
        with atomic_path(self.path) as tmp:
            Path(tmp).write_text(json.dumps(record), encoding="utf-8")

    def release(self) -> None:
        self.path.unlink(missing_ok=True)


def _restore_sigint() -> None:
    """In the child: take SIGINT again if this harness was started ignoring it.

    A background job's SIGINT is ignored and children inherit that, so the
    trainer would not notice it is being asked to save.
    """
    signal.signal(signal.SIGINT, signal.SIG_DFL)


def unsaved_steps(progress: dict) -> int:
    """Steps logged after the state that was saved (0 where the loop records none)."""
    return max(int(progress.get("last_step") or 0) - int(progress.get("iterations_done") or 0), 0)


class ChunkRunner:
    """``run`` callable for ``supervise``: trains while snapshotting periodically."""

    def __init__(
        self,
        *,
        env: dict,
        hard_deadline: float | None,
        interval_s: float,
        snapshot,
        on_start=None,
        deadline: float | None = None,
        stop_signal: int = signal.SIGINT,
        stop_wait_s: float = 120.0,
    ) -> None:
        self.env = env
        self.deadline = deadline
        self.stop_signal = stop_signal
        self.stop_wait_s = stop_wait_s
        #: Attempts started, and the exit code of the last one.
        self.attempts = 0
        self.last_code = 0
        #: Exit code of an attempt that failed with no budget left to relaunch in.
        self.late_failure: int | None = None
        self.hard_deadline = hard_deadline
        self.interval_s = interval_s
        self.snapshot = snapshot
        self.on_start = on_start
        self.conflict: SnapshotConflict | None = None
        self.overran = False
        self._next = time.time() + interval_s

    def _stop(self, proc: subprocess.Popen) -> None:
        stop_process(proc, wait_s=self.stop_wait_s, sig=self.stop_signal)

    def __call__(self, cmd, cwd=None) -> subprocess.CompletedProcess:
        # supervise() waits before a relaunch, so the budget may be over by now.
        if self.attempts and self.deadline is not None and time.time() >= self.deadline:
            logger.warning("the budget is spent; not relaunching")
            self.late_failure = self.last_code
            return subprocess.CompletedProcess(cmd, 0)
        self.attempts += 1
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=self.env,
            start_new_session=True,
            preexec_fn=_restore_sigint if os.name == "posix" else None,
        )
        try:
            if self.on_start is not None:
                self.on_start(proc.pid)
            while proc.poll() is None:
                time.sleep(0.5)
                if self.hard_deadline is not None and time.time() > self.hard_deadline:
                    logger.warning("chunk overran its budget plus grace period; stopping training")
                    self.overran = True
                    self._stop(proc)
                    return subprocess.CompletedProcess(cmd, 0)
                if time.time() >= self._next:
                    self._next = time.time() + self.interval_s
                    try:
                        self.snapshot()
                    except SnapshotConflict as exc:
                        self.conflict = exc
                        self._stop(proc)
                        return subprocess.CompletedProcess(cmd, 0)
                    except (SnapshotError, OSError, subprocess.TimeoutExpired) as exc:
                        logger.warning("periodic snapshot failed, will retry: %s", exc)
        finally:
            self._stop(proc)
        self.last_code = proc.returncode
        if proc.returncode != 0 and self.deadline is not None and time.time() >= self.deadline:
            logger.warning("training exited with code %d and the budget is spent; not relaunching", proc.returncode)
            self.late_failure = proc.returncode
            return subprocess.CompletedProcess(cmd, 0)
        return subprocess.CompletedProcess(cmd, proc.returncode)


def trainer_path(path: Path, runner: str | None) -> str:
    """*path* as the trainer is told it.

    A runner may see the repository at another place (a chroot, a Wine drive),
    so it gets paths relative to the repository root, which is its working
    directory.  Raises ValueError for a path outside the repository.
    """
    if runner is None:
        return str(path)
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        raise ValueError(f"with --runner, {path} must be inside the repository ({REPO_ROOT})") from None


def is_directory(experiment: str) -> bool:
    """True if *experiment* was given as a directory rather than a name."""
    from framework.experiment import is_directory_argument

    return is_directory_argument(experiment) or os.path.isfile(os.path.join(experiment, "training_params.yaml"))


def experiment_label(experiment: str) -> str:
    """The name the run is called after: a directory gives the same as its name would."""
    if not is_directory(experiment):
        return experiment
    parts = os.path.normpath(experiment).split(os.sep)
    # .../experiments/<game>/<policy_type>/<track>/<name...>
    for i in range(len(parts) - 5, -1, -1):
        if parts[i] == "experiments":
            return "/".join(parts[i + 4 :])
    return parts[-1]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("experiment", nargs="?", default=None, help="main.py experiment name (or use --grid-config)")
    p.add_argument("--grid-config", type=Path, default=None, help="single-combo grid-search YAML to run")
    p.add_argument("--game", default=None, help="default: the snapshot's game, else tmnf")
    p.add_argument("--track", default=None, help="track/map override (default: the one the snapshot records)")
    p.add_argument(
        "--runner",
        default=None,
        help="command that runs the trainer instead of this Python, e.g. scripts/tmnf_headless/run.sh",
    )
    p.add_argument(
        "--stop-wait",
        type=int,
        default=90,
        help="with --runner: seconds the trainer gets to save when stopped; the runner is killed "
        f"{RUNNER_CLEANUP_S:.0f} s after that",
    )
    p.add_argument("--run-name", default=None, help="name of the run (default: <game>-<experiment>)")
    p.add_argument("--branch", default=None, help="snapshot branch, under a runs/ prefix (default: runs/<run-name>)")
    p.add_argument("--remote", default="origin", help="git remote name, URL or path")
    p.add_argument("--max-minutes", type=float, default=None, help="wall-clock budget for this chunk")
    p.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="iteration budget for this chunk (timesteps for SB3, else sims/generations/episodes)",
    )
    p.add_argument("--snapshot-interval-min", type=float, default=10.0, help="also snapshot this often while training")
    p.add_argument("--grace-minutes", type=float, default=15.0, help="kill training this long after --max-minutes")
    p.add_argument("--keep", type=int, default=5, help="commits kept on the snapshot branch")
    p.add_argument("--max-file-mb", type=float, default=45.0, help="largest stored file (after compression)")
    p.add_argument("--max-total-mb", type=float, default=150.0, help="cap on all stored files together")
    p.add_argument("--max-history-mb", type=float, default=40.0, help="cap on the archived per-chunk data")
    p.add_argument("--include-replay-buffer", action="store_true", help="store the SB3 replay buffer if under the cap")
    p.add_argument("--max-restarts", type=int, default=3, help="crash restarts within one chunk")
    p.add_argument("--restart-delay", type=float, default=30.0)
    p.add_argument("--retry-delay", type=float, default=2.0, help="seconds before retrying a push (doubles)")
    p.add_argument("--takeover", action="store_true", help="run even if the status says another runner is active")
    p.add_argument("--ignore-marker", action="store_true", help=f"train even if {rs.MARKER_NAME} exists")
    p.add_argument("--status", action="store_true", help="print the run's status from the branch and exit")
    p.add_argument(
        "--alert-webhook",
        default=os.environ.get("GAMER_AI_ALERT_WEBHOOK"),
        help="URL to POST completion/failure alerts to (default: $GAMER_AI_ALERT_WEBHOOK)",
    )
    p.add_argument("--alert-format", choices=("json", "plain"), default="json")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.experiment is None) == (args.grid_config is None):
        parser.error("give exactly one of <experiment> or --grid-config")
    if not args.status and args.max_minutes is None and args.max_iterations is None:
        parser.error("give a budget: --max-minutes and/or --max-iterations")
    if args.stop_wait < 1:
        parser.error("--stop-wait must be at least 1 second")
    logging.basicConfig(level=logging.INFO, format="[long-run %(asctime)s] %(message)s")

    label = experiment_label(args.experiment) if args.experiment else args.grid_config.stem
    run_name = args.run_name or f"{args.game or 'tmnf'}-{label}".replace("/", "-").replace(" ", "-")
    try:
        store = GitSnapshotStore(REPO_ROOT, args.remote, args.branch or f"runs/{run_name}")
    except ValueError as exc:
        parser.error(str(exc))

    try:
        tip = store.remote_tip()
        previous: dict = {}
        if tip:
            store.fetch(tip)
            previous = store.read_json(tip, "status.json")
    except (SnapshotError, subprocess.TimeoutExpired) as exc:
        logger.error("cannot read the snapshot branch, not starting: %s", exc)
        return 2
    if args.status:
        print(status_markdown(previous) if previous else f"No snapshot on {store.branch} yet.")
        return 0

    game = previous.get("game")
    if game and args.game not in (None, game):
        logger.error("--game %s conflicts with %s, which holds a %s run", args.game, store.branch, game)
        return 2
    args.game = game or args.game or "tmnf"
    try:
        exp_dir = locate_experiment(args, store, tip, previous)
        conflict = other_run_in(exp_dir, store.branch) if tip else None
        if conflict:
            raise Refusal(conflict)
    except Refusal as exc:
        logger.error("not starting: %s", exc)
        return 2
    except (SnapshotError, subprocess.TimeoutExpired) as exc:
        logger.error("cannot read the snapshot branch, not starting: %s", exc)
        return 2
    meta = {
        "run_name": run_name,
        "game": args.game,
        "experiment": label,
        "branch": store.branch,
        "experiment_path": repo_path(exp_dir),
        "track": args.track,
    }
    interval_s = args.snapshot_interval_min * 60
    if (
        not args.takeover
        and other_runner_active(previous, 2 * interval_s + 120, time.time())
        and not left_by_this_machine(read_state(exp_dir), tip)
    ):
        logger.error(
            "%s reports a live runner (last update %s). If that machine is gone, re-run with --takeover.",
            store.branch,
            previous.get("updated"),
        )
        return 3
    if args.runner is not None:
        if not shlex.split(args.runner):
            parser.error("--runner is empty")
        try:
            for path in (exp_dir, args.grid_config):
                if path is not None:
                    trainer_path(path, args.runner)
        except ValueError as exc:
            parser.error(str(exc))
    remove_stale_temp_dirs()
    lock = RunLock(exp_dir)
    if not lock.acquire():
        logger.error("another long_run.py is using %s on this machine", exp_dir)
        return 3
    old_handlers = {sig: signal.getsignal(sig) for sig in _STOP_SIGNALS}
    try:
        return run_chunk(args, store, meta, tip, previous, exp_dir, lock)
    finally:
        lock.release()
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)


def run_chunk(args, store, meta: dict, tip: str | None, previous: dict, exp_dir: Path, lock: RunLock) -> int:
    """Restore, train for the budget and snapshot, holding the directory's lock."""
    run_name, interval_s = meta["run_name"], args.snapshot_interval_min * 60
    try:
        logger.info("%s: %s", restore_experiment(store, tip, exp_dir), exp_dir)
    except (SnapshotError, subprocess.TimeoutExpired) as exc:
        logger.error("restore failed, not starting: %s", exc)
        return 2
    try:
        argument = trainer_argument(args, exp_dir)
    except Refusal as exc:
        logger.error("not starting: %s", exc)
        return 2
    marker = exp_dir / rs.MARKER_NAME
    unsent = False  # complete here, but the branch never heard of it
    if marker.exists():
        if args.ignore_marker:
            marker.unlink()
        elif tip is None:  # the branch was deleted
            logger.info("%s exists - run already complete; nothing to do.", marker)
            return 0
        elif previous.get("state") == "complete":
            if left_by_this_machine(read_state(exp_dir), tip):  # the final push landed unconfirmed: no alert yet
                send_run_alert(args, run_name, exp_dir, "complete")
                write_state(exp_dir, tip, branch=store.branch)
            logger.info("%s exists - run already complete; nothing to do.", marker)
            return 0
        else:
            unsent = True
    exp_dir.mkdir(parents=True, exist_ok=True)

    history = list(previous.get("history") or [])
    expected = tip
    attempted = read_state(exp_dir).get("pending_sha")
    #: The branch's newest commit is ours, so a failed push may be retried at once.
    owns_branch = left_by_this_machine(read_state(exp_dir), tip)

    def on_attempt(parent: str | None, sha: str) -> None:
        nonlocal expected, attempted, owns_branch
        if parent is not None and parent == attempted:  # an earlier push from here landed unconfirmed
            owns_branch = True
        expected, attempted = parent, sha
        write_state(exp_dir, parent, sha, branch=store.branch)  # before the push, in case we never hear back

    def snapshot(state: str = "running", note: str = "") -> None:
        nonlocal expected, owns_branch
        status = build_status(exp_dir, meta=meta, state=state, history=history, note=note)
        expected, _ = store.push(
            exp_dir,
            status,
            status_markdown(status),
            expected=expected,
            keep=args.keep,
            max_file_mb=args.max_file_mb,
            max_total_mb=args.max_total_mb,
            include_replay_buffer=args.include_replay_buffer,
            attempted=attempted,
            on_attempt=on_attempt,
        )
        write_state(exp_dir, expected, branch=store.branch)
        owns_branch = True
        logger.info("snapshot %s pushed to %s", expected[:9], store.branch)

    def snapshot_with_retries(state: str = "running", note: str = "") -> int:
        """0 when pushed, else the exit code."""
        for attempt in range(5):
            try:
                snapshot(state, note)
                return 0
            except SnapshotConflict as exc:
                logger.error("%s", exc)
                return 3
            except (SnapshotError, subprocess.TimeoutExpired) as exc:
                if attempt == 4:
                    logger.error("cannot push to the snapshot branch: %s", exc)
                    break
                logger.warning("snapshot failed, retrying: %s", exc)
                time.sleep(args.retry_delay * 2**attempt)
        if owns_branch:  # lets the next call from here past the "running" status
            write_state(exp_dir, expected, attempted, push_failed=True, branch=store.branch)
        return 4

    if unsent:
        logger.info("%s exists but %s is not complete; pushing the final snapshot", marker, store.branch)
        # The branch never got the last chunk's row (its relaunch count is not kept).
        progress = run_budget.read_progress(str(exp_dir / PROGRESS_FILE))
        history.append(history_row(progress, ended=marker.stat().st_mtime, relaunches=None))
        failure = snapshot_with_retries("complete")
        if failure:
            return failure
        send_run_alert(args, run_name, exp_dir, "complete")
        return 0

    # Claim the run (and prove the push works) before spending any time training.
    failure = snapshot_with_retries()
    if failure:
        return failure

    started = time.time()
    progress_path = exp_dir / PROGRESS_FILE
    env = dict(os.environ)
    env[run_budget.PROGRESS_ENV] = trainer_path(progress_path, args.runner)
    env[run_budget.FLUSH_ENV] = str(max(5.0, min(300.0, interval_s / 2)))
    for key in (run_budget.DEADLINE_ENV, run_budget.STOP_AT_ENV, STOP_WAIT_ENV):
        env.pop(key, None)
    stop_wait = None
    if args.runner is not None:
        stop_wait = args.stop_wait
        env[STOP_WAIT_ENV] = str(stop_wait)
    deadline = hard_deadline = None
    if args.max_minutes is not None:
        deadline = started + args.max_minutes * 60
        env[run_budget.DEADLINE_ENV] = str(deadline)
        hard_deadline = started + (args.max_minutes + args.grace_minutes) * 60
    record_before = run_budget.read_progress(str(progress_path))
    done_before = starting_iteration(exp_dir, record_before)  # not always what the record says
    if args.max_iterations is not None:
        env[run_budget.STOP_AT_ENV] = str(done_before + args.max_iterations)

    cmd = [sys.executable] if args.runner is None else shlex.split(args.runner)
    if args.grid_config is not None:
        cmd += ["grid_search.py", trainer_path(args.grid_config.resolve(), args.runner)]
    else:
        cmd += ["main.py", argument]
    cmd += ["--game", args.game, "--no-interrupt"]
    if args.track:
        cmd += ["--track", args.track]

    runner = ChunkRunner(
        env=env,
        hard_deadline=hard_deadline,
        interval_s=interval_s,
        snapshot=snapshot,
        on_start=lambda pid: lock.record(pid, runner=args.runner is not None, stop_wait=stop_wait),
        deadline=deadline,
        stop_signal=signal.SIGINT if args.runner is None else signal.SIGTERM,
        stop_wait_s=120.0 if stop_wait is None else stop_wait + RUNNER_CLEANUP_S,
    )

    def on_stop(signum, frame):
        for sig in _STOP_SIGNALS:  # once stopping has begun, see it through
            signal.signal(sig, signal.SIG_IGN)
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_stop)  # the caller restores both handlers
    if signal.getsignal(signal.SIGINT) != signal.SIG_IGN:  # ignored: a background job, leave it
        signal.signal(signal.SIGINT, on_stop)
    interrupted, completed, code = False, False, 0
    try:
        completed, code, _ = rs.supervise(
            cmd, max_restarts=args.max_restarts, max_fast_failures=3, restart_delay_s=args.restart_delay, run=runner
        )
    except KeyboardInterrupt:
        interrupted = True
        logger.warning("interrupted; taking a final snapshot")
    if runner.conflict is not None:
        logger.error("stopped: %s", runner.conflict)
        return 3

    progress = run_budget.read_progress(str(progress_path))
    note = ""
    # An untouched record says nothing about this chunk.  When the chunk did not
    # start from its count, it describes an earlier run or a state that is gone.
    untouched = progress == record_before
    advanced = not untouched and progress.get("iterations_done", 0) > done_before
    stale = untouched and done_before != record_before.get("iterations_done", 0)
    finished = not stale and progress.get("complete")
    if interrupted:
        state, note = "paused", "The chunk was interrupted."
    elif not completed or (runner.late_failure is not None and not advanced):
        state, note = "failed", f"Training exited with code {runner.late_failure or code}; see the session log."
    elif runner.overran and not advanced and not finished:
        state = "failed"
        note = "No iteration finished within the budget plus grace period; "
        note += "the next chunk may repeat this (see the session log)."
    elif finished:
        state = "complete"
        marker.write_text(f"run '{run_name}' completed {now_iso()}\n", encoding="utf-8")
    else:
        state = "paused"
        if runner.overran:
            note = "Training overran the budget plus grace period and was stopped."
        elif runner.late_failure is not None:
            note = f"Training exited with code {runner.late_failure} after the budget was spent."
    lost = unsaved_steps(progress)
    if lost > UNSAVED_STEPS_WARN:
        warning = (
            f"The saved state is at step {progress.get('iterations_done', 0)}, {lost} steps behind the last "
            f"logged step {progress.get('last_step')}; training after the save will be repeated."
        )
        logger.warning(warning)
        note = f"{note} {warning}".strip()
    archive_chunk(exp_dir, int(args.max_history_mb * 1_000_000))
    history.append(history_row(progress, relaunches=max(runner.attempts - 1, 0)))

    failure = snapshot_with_retries(state, note)
    if failure:
        if failure == 4:
            logger.error("final snapshot FAILED, this chunk exists only on this machine")
        return failure

    if state in ("complete", "failed"):
        send_run_alert(args, run_name, exp_dir, state)
    logger.info("chunk finished: %s", state)
    return 1 if state == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
