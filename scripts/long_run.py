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

Exit codes: 0 chunk finished (or nothing to do), 1 training failed, 2 the
snapshot branch could not be read, 3 another runner owns the run, 4 the final
snapshot could not be pushed (this chunk exists only on this machine).
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from framework import run_budget  # noqa: E402
from framework.snapshot import (  # noqa: E402
    STATE_FILE,
    GitSnapshotStore,
    SnapshotConflict,
    SnapshotError,
)
from framework.version import code_version  # noqa: E402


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
_UNITS = {"sb3": "timesteps", "genetic": "generations", "cmaes": "generations", "q_learning": "episodes"}


def now_iso(epoch: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if epoch is None else epoch, UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def decide_restore(remote_sha: str | None, local_sha: str | None, local_exists: bool) -> str:
    """``"restore"`` the snapshot, ``"keep"`` the local directory, or start ``"fresh"``."""
    if remote_sha is None:
        return "keep" if local_exists else "fresh"
    if local_exists and local_sha == remote_sha:
        return "keep"
    return "restore"


def other_runner_active(status: dict, stale_after_s: float, now: float) -> bool:
    """True when the snapshot's status says a runner is alive and recently reported."""
    return status.get("state") == "running" and now - float(status.get("updated_at") or 0) < stale_after_s


def read_state(exp_dir: Path) -> str | None:
    return run_budget.read_progress(str(exp_dir / STATE_FILE)).get("snapshot_sha")


def write_state(exp_dir: Path, sha: str) -> None:
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / STATE_FILE).write_text(json.dumps({"snapshot_sha": sha}), encoding="utf-8")


def restore_experiment(store: GitSnapshotStore, tip: str | None, exp_dir: Path) -> str:
    """Bring *exp_dir* up to the snapshot if needed; returns the decision taken."""
    decision = decide_restore(tip, read_state(exp_dir), exp_dir.exists())
    if decision == "restore":
        incoming = exp_dir.with_name(exp_dir.name + ".incoming")
        shutil.rmtree(incoming, ignore_errors=True)
        exp_dir.parent.mkdir(parents=True, exist_ok=True)
        store.restore(tip, incoming)
        if exp_dir.exists():
            aside = exp_dir.with_name(f"{exp_dir.name}.pre-restore-{time.strftime('%Y%m%d-%H%M%S')}")
            exp_dir.rename(aside)
            logger.warning("local experiment differed from the snapshot; moved it to %s", aside)
        incoming.rename(exp_dir)
        write_state(exp_dir, tip)
    return decision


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


def build_status(exp_dir: Path, *, meta: dict, state: str, history: list, note: str = "") -> dict:
    progress = run_budget.read_progress(str(exp_dir / PROGRESS_FILE))
    try:
        with open(exp_dir / "training_params.yaml", encoding="utf-8") as fh:
            policy_type = (yaml.safe_load(fh) or {}).get("policy_type")
    except (OSError, yaml.YAMLError):
        policy_type = None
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
        out += "\n## Recent chunks\n\n| Ended | Done | Best reward |\n|---|---|---|\n"
        for chunk in reversed(status["history"]):
            out += f"| {chunk['ended']} | {chunk['iterations_done']} | {chunk['best_reward']} |\n"
    return out


def stop_process(proc: subprocess.Popen, wait_s: float = 120.0) -> None:
    """Ask the training process to stop (it saves on Ctrl+C), then kill it."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            proc.send_signal(signal.SIGINT)
        else:
            proc.terminate()
        proc.wait(wait_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


class ChunkRunner:
    """``run`` callable for ``supervise``: trains while snapshotting periodically."""

    def __init__(self, *, env: dict, hard_deadline: float | None, interval_s: float, snapshot) -> None:
        self.env = env
        self.hard_deadline = hard_deadline
        self.interval_s = interval_s
        self.snapshot = snapshot
        self.conflict: SnapshotConflict | None = None
        self.overran = False
        self._next = time.time() + interval_s

    def __call__(self, cmd, cwd=None) -> subprocess.CompletedProcess:
        proc = subprocess.Popen(cmd, cwd=cwd, env=self.env, start_new_session=True)
        try:
            while proc.poll() is None:
                time.sleep(0.5)
                if self.hard_deadline is not None and time.time() > self.hard_deadline:
                    logger.warning("chunk overran its budget plus grace period; stopping training")
                    self.overran = True
                    stop_process(proc)
                    return subprocess.CompletedProcess(cmd, 0)
                if time.time() >= self._next:
                    self._next = time.time() + self.interval_s
                    try:
                        self.snapshot()
                    except SnapshotConflict as exc:
                        self.conflict = exc
                        stop_process(proc)
                        return subprocess.CompletedProcess(cmd, 0)
                    except (SnapshotError, OSError, subprocess.TimeoutExpired) as exc:
                        logger.warning("periodic snapshot failed, will retry: %s", exc)
        finally:
            stop_process(proc)
        return subprocess.CompletedProcess(cmd, proc.returncode)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("experiment", nargs="?", default=None, help="main.py experiment name (or use --grid-config)")
    p.add_argument("--grid-config", type=Path, default=None, help="single-combo grid-search YAML to run")
    p.add_argument("--game", default="tmnf")
    p.add_argument("--track", default=None, help="track/map override")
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
    p.add_argument("--max-history-mb", type=float, default=40.0, help="cap on the archived per-chunk data")
    p.add_argument("--include-replay-buffer", action="store_true", help="store the SB3 replay buffer if under the cap")
    p.add_argument("--max-restarts", type=int, default=3, help="crash restarts within one chunk")
    p.add_argument("--restart-delay", type=float, default=30.0)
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
    logging.basicConfig(level=logging.INFO, format="[long-run %(asctime)s] %(message)s")

    label = args.experiment or args.grid_config.stem
    run_name = args.run_name or f"{args.game}-{label}".replace("/", "-").replace(" ", "-")
    try:
        store = GitSnapshotStore(REPO_ROOT, args.remote, args.branch or f"runs/{run_name}")
    except ValueError as exc:
        parser.error(str(exc))
    meta = {"run_name": run_name, "game": args.game, "experiment": label, "branch": store.branch}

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

    interval_s = args.snapshot_interval_min * 60
    if not args.takeover and other_runner_active(previous, 2 * interval_s + 120, time.time()):
        logger.error(
            "%s reports a live runner (last update %s). If that machine is gone, re-run with --takeover.",
            store.branch,
            previous.get("updated"),
        )
        return 3

    exp_dir = rs.resolve_experiment_dir(
        game=args.game, experiment=args.experiment, grid_config=args.grid_config, track=args.track
    )
    try:
        logger.info("%s: %s", restore_experiment(store, tip, exp_dir), exp_dir)
    except (SnapshotError, subprocess.TimeoutExpired) as exc:
        logger.error("restore failed, not starting: %s", exc)
        return 2
    marker = exp_dir / rs.MARKER_NAME
    if marker.exists():
        if not args.ignore_marker:
            logger.info("%s exists - run already complete; nothing to do.", marker)
            return 0
        marker.unlink()
    exp_dir.mkdir(parents=True, exist_ok=True)

    history = list(previous.get("history") or [])
    expected = tip

    def snapshot(state: str = "running", note: str = "") -> None:
        nonlocal expected
        status = build_status(exp_dir, meta=meta, state=state, history=history, note=note)
        expected, _ = store.push(
            exp_dir,
            status,
            status_markdown(status),
            expected=expected,
            keep=args.keep,
            max_file_mb=args.max_file_mb,
            include_replay_buffer=args.include_replay_buffer,
        )
        write_state(exp_dir, expected)
        logger.info("snapshot %s pushed to %s", expected[:9], store.branch)

    # Claim the run (and prove the push works) before spending any time training.
    try:
        snapshot()
    except SnapshotConflict as exc:
        logger.error("%s", exc)
        return 3
    except (SnapshotError, subprocess.TimeoutExpired) as exc:
        logger.error("cannot push to the snapshot branch, not starting: %s", exc)
        return 4

    started = time.time()
    progress_path = exp_dir / PROGRESS_FILE
    env = dict(os.environ)
    env[run_budget.PROGRESS_ENV] = str(progress_path)
    env[run_budget.FLUSH_ENV] = str(max(5.0, min(300.0, interval_s / 2)))
    for key in (run_budget.DEADLINE_ENV, run_budget.STOP_AT_ENV):
        env.pop(key, None)
    hard_deadline = None
    if args.max_minutes is not None:
        env[run_budget.DEADLINE_ENV] = str(started + args.max_minutes * 60)
        hard_deadline = started + (args.max_minutes + args.grace_minutes) * 60
    if args.max_iterations is not None:
        done = run_budget.read_progress(str(progress_path)).get("iterations_done", 0)
        env[run_budget.STOP_AT_ENV] = str(done + args.max_iterations)

    if args.grid_config is not None:
        cmd = [sys.executable, "grid_search.py", str(args.grid_config.resolve()), "--game", args.game, "--no-interrupt"]
    else:
        cmd = [sys.executable, "main.py", args.experiment, "--game", args.game, "--no-interrupt"]
    if args.track:
        cmd += ["--track", args.track]

    runner = ChunkRunner(env=env, hard_deadline=hard_deadline, interval_s=interval_s, snapshot=snapshot)

    def on_sigterm(signum, frame):
        raise KeyboardInterrupt

    old_handler = signal.signal(signal.SIGTERM, on_sigterm)
    interrupted, completed, code = False, False, 0
    try:
        completed, code, _ = rs.supervise(
            cmd, max_restarts=args.max_restarts, max_fast_failures=3, restart_delay_s=args.restart_delay, run=runner
        )
    except KeyboardInterrupt:
        interrupted = True
        logger.warning("interrupted; taking a final snapshot")
    finally:
        signal.signal(signal.SIGTERM, old_handler)
    if runner.conflict is not None:
        logger.error("stopped: %s", runner.conflict)
        return 3

    progress = run_budget.read_progress(str(progress_path))
    note = ""
    if interrupted:
        state, note = "paused", "The chunk was interrupted."
    elif not completed:
        state, note = "failed", f"Training exited with code {code}; see the session log."
    elif progress.get("complete"):
        state = "complete"
        marker.write_text(f"run '{run_name}' completed {now_iso()}\n", encoding="utf-8")
    else:
        state = "paused"
        if runner.overran:
            note = "Training overran the budget plus grace period and was stopped."
    archive_chunk(exp_dir, int(args.max_history_mb * 1_000_000))
    history.append(
        {
            "ended": now_iso(),
            "iterations_done": progress.get("iterations_done", 0),
            "best_reward": progress.get("best_reward"),
        }
    )

    for attempt in range(5):
        try:
            snapshot(state, note)
            break
        except SnapshotConflict as exc:
            logger.error("%s", exc)
            return 3
        except (SnapshotError, subprocess.TimeoutExpired) as exc:
            if attempt == 4:
                logger.error("final snapshot FAILED, this chunk exists only on this machine: %s", exc)
                return 4
            logger.warning("final snapshot failed, retrying: %s", exc)
            time.sleep(2 ** (attempt + 1))

    if state in ("complete", "failed"):
        rs.send_alert(
            f"[gamer-ai] long run '{run_name}' {state.upper()}: {progress.get('iterations_done', 0)} iterations, "
            f"best reward {progress.get('best_reward')}.",
            webhook_url=args.alert_webhook,
            alert_format=args.alert_format,
        )
    logger.info("chunk finished: %s", state)
    return 1 if state == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
