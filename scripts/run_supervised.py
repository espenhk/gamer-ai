#!/usr/bin/env python
"""Crash-restart supervisor for a single long-running training run (issue #489).

Restarts the training process whenever it exits non-zero.  Each restart resumes
from the SB3 checkpoint written by the crash-safe resume mechanism (#488), so a
crash costs at most ``checkpoint_freq`` env steps.

Two ways to say *what* to run (exactly one):

* ``--grid-config games/tmnf/config/gs_sac_long_horizon.yaml`` -- supervises
  ``grid_search.py <yaml> --no-interrupt``.  The single-combo grid config is
  re-materialised into its experiment directory on every (re)start and
  ``train_rl`` resumes from the checkpoint found there.  **Use this for the
  SAC long-horizon run**: the experiment lands in
  ``experiments/tmnf/sac/<track>/<base_name>/``.
* ``<experiment>`` positional (a name or a directory) -- supervises
  ``main.py <experiment>``.  A name is looked up as ``main.py`` does it: the one
  existing folder of that name under any ``policy_type`` and track, else a new
  one under the *master* ``training_params.yaml``'s ``policy_type``.

The experiment directory (for the ``RUN_COMPLETE`` marker and alert log) is
computed up front the way both entry points compute it
(``framework/experiment.py`` for ``main.py``).

Runs anywhere Python does -- no cloud account needed::

    poetry run python scripts/run_supervised.py \\
        --grid-config games/tmnf/config/gs_sac_long_horizon.yaml

Optional extras for unattended runs:

* **Alerting** (``--alert-webhook`` / ``GAMER_AI_ALERT_WEBHOOK``): a POST on
  completion, on giving up, and if the VM deallocate fails.  JSON with ``text``
  (Slack) and ``content`` (Discord) keys, or ``--alert-format plain`` (ntfy).
  Every alert is also appended to ``supervisor_alerts.log`` in the experiment
  directory.  Alert failures never crash the supervisor, and the webhook URL is
  never logged.
* **Cost stop** (``--deallocate-azure-vm``): after the final alert, the VM
  deallocates itself via IMDS + ARM.  If that fails, a second alert says the VM
  is still billing.  Needs a managed-identity role allowing
  ``virtualMachines/deallocate`` on the VM (Terraform
  ``enable_self_deallocate = true``).
* **Crash-loop guard**: gives up (alert, then deallocate if enabled) after
  ``--max-fast-failures`` consecutive attempts that each ran shorter than
  ``--fast-failure-s``; the restart delay doubles per consecutive fast failure
  (capped at ``--max-restart-delay``).  A run that crashes occasionally after
  real progress keeps going indefinitely.

* **Stall alert** (opt-in ``--stall-timeout-s``): alert-only heartbeat -- warns
  if no checkpoint/weights file in the experiment dir changes for that long
  (hung process, or crashing before a checkpoint).  Never kills or deallocates.

On clean completion a ``RUN_COMPLETE`` marker is written; if it exists at
startup the supervisor exits 0 without alerting or deallocating (so rebooting
a finished VM to collect results is safe).  Delete it or pass
``--ignore-marker`` to train further.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path

logger = logging.getLogger("run_supervised")

REPO_ROOT = Path(__file__).resolve().parent.parent
MARKER_NAME = "RUN_COMPLETE"
_IMDS = "http://169.254.169.254/metadata"
_ARM = "https://management.azure.com"
_USER_AGENT = "gamer-ai-supervisor/1.0"


# --------------------------------------------------------------------------
# alerting
# --------------------------------------------------------------------------


def send_alert(
    message: str,
    *,
    webhook_url: str | None = None,
    alert_format: str = "json",
    log_path: Path | None = None,
    timeout_s: float = 15.0,
) -> None:
    """Append *message* to the alert log and POST it to the webhook, if any.

    Never raises, and never logs the webhook URL (it is a secret).
    """
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    logger.info("ALERT: %s", message)
    if log_path is not None:
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(f"[{stamp}] {message}\n")
        except OSError as exc:
            logger.warning("could not write alert log %s: %s", log_path, exc)
    if not webhook_url:
        return
    if alert_format == "plain":
        body, ctype = message.encode("utf-8"), "text/plain; charset=utf-8"
    else:
        body = json.dumps({"text": message, "content": message}).encode("utf-8")
        ctype = "application/json"
    try:
        req = urllib.request.Request(
            webhook_url,
            data=body,
            headers={"Content-Type": ctype, "User-Agent": _USER_AGENT},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s):
            pass
    except Exception as exc:
        # Deliberately only the exception type: urllib messages (e.g. the
        # ValueError for a malformed URL) can embed the secret URL.
        logger.warning("webhook alert failed (%s)", type(exc).__name__)


# --------------------------------------------------------------------------
# Azure self-deallocate
# --------------------------------------------------------------------------


def _http_json(url: str, *, method: str = "GET", headers: dict | None = None, timeout_s: float = 15.0):
    req = urllib.request.Request(url, headers=headers or {}, method=method, data=b"" if method == "POST" else None)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read()
    return json.loads(raw) if raw else {}


def deallocate_azure_vm(http: Callable = _http_json) -> tuple[bool, str | None]:
    """Deallocate the VM this process runs on via IMDS + ARM.

    Returns ``(ok, error_text)``.  Deallocate (not OS shutdown) is what stops
    compute billing; disks are kept so results survive.
    """
    try:
        meta = http(f"{_IMDS}/instance/compute?api-version=2021-02-01", headers={"Metadata": "true"})
        token = http(
            f"{_IMDS}/identity/oauth2/token?api-version=2018-02-01&resource={_ARM}/",
            headers={"Metadata": "true"},
        )["access_token"]
        url = (
            f"{_ARM}/subscriptions/{meta['subscriptionId']}"
            f"/resourceGroups/{meta['resourceGroupName']}"
            f"/providers/Microsoft.Compute/virtualMachines/{meta['name']}"
            f"/deallocate?api-version=2024-03-01"
        )
        http(url, method="POST", headers={"Authorization": f"Bearer {token}"})
        logger.info("Azure deallocate requested for VM %s", meta["name"])
        return True, None
    except Exception as exc:
        logger.error("Azure self-deallocate failed (VM keeps billing!): %s", exc)
        return False, f"{type(exc).__name__}: {exc}"


# --------------------------------------------------------------------------
# supervision loop
# --------------------------------------------------------------------------


def supervise(
    cmd: Sequence[str],
    *,
    max_restarts: int = 0,
    restart_delay_s: float = 30.0,
    max_restart_delay_s: float = 900.0,
    max_fast_failures: int = 5,
    fast_failure_s: float = 600.0,
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[bool, int, int]:
    """Run *cmd* until it exits 0 or a give-up bound is hit.

    Gives up when ``max_restarts`` (0 = unlimited) restarts are spent, or when
    ``max_fast_failures`` (0 = unlimited) consecutive attempts each ran for
    less than ``fast_failure_s``.  Returns ``(completed, last_exit_code,
    restarts_used)``.
    """
    attempt = 0
    consecutive_fast = 0
    while True:
        attempt += 1
        logger.info("attempt %d: %s", attempt, " ".join(cmd))
        started = clock()
        code = run(list(cmd), cwd=str(REPO_ROOT)).returncode
        if code == 0:
            return True, 0, attempt - 1
        ran_s = clock() - started
        consecutive_fast = consecutive_fast + 1 if ran_s < fast_failure_s else 0
        restarts_so_far = attempt - 1
        logger.warning("exited with code %d after %.0f s (%d consecutive fast failures)", code, ran_s, consecutive_fast)
        if max_restarts > 0 and restarts_so_far >= max_restarts:
            return False, code, restarts_so_far
        if max_fast_failures > 0 and consecutive_fast >= max_fast_failures:
            return False, code, restarts_so_far
        delay = min(restart_delay_s * (2 ** max(consecutive_fast - 1, 0)), max_restart_delay_s)
        logger.info("waiting %.0f s before restart", delay)
        sleep(delay)


# --------------------------------------------------------------------------
# stall watcher (opt-in, alert only)
# --------------------------------------------------------------------------

_PROGRESS_GLOBS = ("*_sb3_checkpoint.zip", "*_sb3_model.zip", "policy_weights.yaml", "trainer_state.npz")


def newest_progress_mtime(exp_dir: Path) -> float | None:
    """Newest mtime among checkpoint/weights files in *exp_dir* (None if none exist)."""
    times = []
    for pattern in _PROGRESS_GLOBS:
        for f in exp_dir.glob(pattern):
            try:
                times.append(f.stat().st_mtime)
            except OSError:
                pass
    return max(times) if times else None


class StallWatcher:
    """Alert (never kill/deallocate) when no checkpoint/weights file changes for a while.

    Catches a hung training process, or one that keeps crashing before it
    reaches a checkpoint.  One alert per stall; re-arms when progress resumes.
    Meaningful for SB3 runs (``checkpoint_freq`` steps); policies that only
    save on improvement may look stalled legitimately, hence opt-in.
    """

    def __init__(
        self, exp_dir: Path, timeout_s: float, alert: Callable[[str], None], now: Callable[[], float] = time.time
    ):
        self.exp_dir, self.timeout_s, self.alert, self._now = exp_dir, timeout_s, alert, now
        self._started = now()
        self._alerted_for: float | None = None
        self._stop = None

    def check(self) -> bool:
        """Run one check; returns True if an alert was sent."""
        newest = newest_progress_mtime(self.exp_dir)
        ref = max(newest, self._started) if newest is not None else self._started
        if self._now() - ref < self.timeout_s:
            self._alerted_for = None
            return False
        if self._alerted_for == ref:
            return False
        self._alerted_for = ref
        self.alert(
            f"[gamer-ai] STALL: no checkpoint/weights update in {self.exp_dir} for "
            f"{(self._now() - ref) / 60:.0f} min (timeout {self.timeout_s / 60:.0f} min). "
            "The run may be hung or crash-looping; check the machine."
        )
        return True

    def start(self, poll_s: float = 60.0) -> None:
        import threading

        self._stop = threading.Event()

        def loop() -> None:
            while not self._stop.wait(poll_s):
                try:
                    self.check()
                except Exception:
                    logger.exception("stall check failed")

        threading.Thread(target=loop, daemon=True, name="stall-watcher").start()

    def stop(self) -> None:
        if self._stop is not None:
            self._stop.set()


# --------------------------------------------------------------------------
# experiment directory (same computation as main.py / grid_search.py)
# --------------------------------------------------------------------------


def resolve_experiment_dir(
    *,
    game: str,
    experiment: str | None = None,
    grid_config: Path | None = None,
    track: str | None = None,
    missing_ok: bool = False,
) -> Path:
    """Experiment directory the supervised entry point will use (absolute).

    * main.py mode: the folder ``main.py`` opens for the name or directory
      (``framework.experiment.find_experiment``).  *missing_ok* lets a directory
      that does not exist yet through (a snapshot about to be restored).
    * grid mode: ``adapter.experiment_dir(base_name, <the single combo>, track)``
      exactly as ``grid_search.py::_setup_experiment_dir``.  The grid must
      expand to a single combination written with plain values: a one-value
      list makes ``grid_search.py`` train in a sub-folder these scripts would
      not watch or snapshot.  A setting that is itself a list (``hidden_sizes``)
      goes under ``policy_params``; ``screen_layers`` / ``minimap_layers`` are
      plain lists at the top level.
    """

    sys.path.insert(0, str(REPO_ROOT))
    from framework.game_adapter import GAME_ADAPTERS

    adapter = GAME_ADAPTERS[game]()
    if grid_config is not None:
        import grid_search as gs

        base_name, _g, cfg_track, t_spec, r_spec, _d, _b = gs._load_grid_config(str(grid_config))
        combos, varied = gs._expand_grid(t_spec, r_spec)
        list_hint = (
            "A setting that is itself a list (such as hidden_sizes) goes as a plain list "
            "under training_params.policy_params."
        )
        if len(combos) != 1:
            raise SystemExit(
                f"--grid-config must expand to exactly one combination (got {len(combos)} "
                f"from {', '.join(varied)}). {list_hint}"
            )
        swept = [k for k in varied if k not in gs._MAP_AXIS_KEYS]  # a map list adds no sub-folder
        if swept:
            raise SystemExit(
                f"--grid-config: write plain values, not one-value lists, for {', '.join(swept)}. {list_hint}"
            )
        rel = adapter.experiment_dir(base_name, combos[0]["training_params"], track or cfg_track)
    else:
        from framework.experiment import ExperimentLookupError, find_experiment, is_directory_argument

        try:
            # The folder only: main.py reads (or refuses) its settings, after long_run.py restored it.
            rel = find_experiment(adapter, experiment, track, read_settings=False, base=str(REPO_ROOT)).path
        except ExperimentLookupError as exc:
            if not (missing_ok and is_directory_argument(experiment) and not os.path.exists(REPO_ROOT / experiment)):
                raise SystemExit(str(exc)) from exc
            rel = experiment
    return (REPO_ROOT / rel).resolve()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("experiment", nargs="?", default=None, help="main.py experiment name (or use --grid-config)")
    p.add_argument("--grid-config", type=Path, default=None, help="single-combo grid-search YAML to supervise")
    p.add_argument("--game", default="tmnf")
    p.add_argument("--track", default=None, help="track/map override, passed through to the entry point")
    p.add_argument("--max-restarts", type=int, default=0, help="give up after N total restarts (0 = unlimited)")
    p.add_argument(
        "--restart-delay",
        type=float,
        default=30.0,
        help="base seconds before a restart (doubles on repeated fast failures)",
    )
    p.add_argument("--max-restart-delay", type=float, default=900.0)
    p.add_argument(
        "--max-fast-failures",
        type=int,
        default=5,
        help="give up after N consecutive short-lived attempts (0 = unlimited)",
    )
    p.add_argument(
        "--fast-failure-s", type=float, default=600.0, help="an attempt shorter than this counts as a fast failure"
    )
    p.add_argument(
        "--alert-webhook",
        default=os.environ.get("GAMER_AI_ALERT_WEBHOOK"),
        help="URL to POST alerts to (default: $GAMER_AI_ALERT_WEBHOOK)",
    )
    p.add_argument("--alert-format", choices=("json", "plain"), default="json")
    p.add_argument(
        "--alert-log", type=Path, default=None, help="alert log file (default: <experiment dir>/supervisor_alerts.log)"
    )
    p.add_argument(
        "--deallocate-azure-vm",
        action="store_true",
        help="deallocate this Azure VM after the final alert (completion or give-up)",
    )
    p.add_argument(
        "--stall-timeout-s",
        type=float,
        default=0.0,
        help="alert (only) if no checkpoint/weights file in the experiment dir changes for this many seconds (0 = off)",
    )
    p.add_argument("--ignore-marker", action="store_true", help=f"run even if a {MARKER_NAME} marker exists")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.experiment is None) == (args.grid_config is None):
        parser.error("give exactly one of <experiment> or --grid-config")
    logging.basicConfig(level=logging.INFO, format="[supervisor %(asctime)s] %(message)s")

    exp_dir = resolve_experiment_dir(
        game=args.game, experiment=args.experiment, grid_config=args.grid_config, track=args.track
    )
    logger.info("experiment directory: %s", exp_dir)
    marker = exp_dir / MARKER_NAME
    if marker.exists() and not args.ignore_marker:
        logger.info("%s exists - run already complete; nothing to do.", marker)
        return 0

    if args.grid_config is not None:
        cmd = [sys.executable, "grid_search.py", str(args.grid_config), "--game", args.game, "--no-interrupt"]
        label = args.grid_config.stem
    else:
        # A directory is passed on resolved: main.py runs in the repository root.
        experiment = str(exp_dir) if os.path.isfile(os.path.join(args.experiment, "training_params.yaml")) else None
        experiment = experiment or args.experiment
        cmd = [sys.executable, "main.py", experiment, "--game", args.game, "--no-interrupt"]
        label = args.experiment
    if args.track:
        cmd += ["--track", args.track]

    log_path = args.alert_log or (exp_dir / "supervisor_alerts.log")

    def alert(msg: str) -> None:
        send_alert(msg, webhook_url=args.alert_webhook, alert_format=args.alert_format, log_path=log_path)

    watcher = None
    if args.stall_timeout_s > 0:
        watcher = StallWatcher(exp_dir, args.stall_timeout_s, alert)
        watcher.start(poll_s=min(60.0, args.stall_timeout_s / 4))
    try:
        completed, code, restarts = supervise(
            cmd,
            max_restarts=args.max_restarts,
            restart_delay_s=args.restart_delay,
            max_restart_delay_s=args.max_restart_delay,
            max_fast_failures=args.max_fast_failures,
            fast_failure_s=args.fast_failure_s,
        )
    except KeyboardInterrupt:
        logger.info("interrupted; stopping without alert or deallocate")
        return 130
    finally:
        if watcher is not None:
            watcher.stop()

    host = os.environ.get("COMPUTERNAME") or os.environ.get("HOSTNAME") or "host"
    if completed:
        msg = f"[gamer-ai] run '{label}' ({args.game}) COMPLETED on {host} after {restarts} restart(s)."
        try:
            exp_dir.mkdir(parents=True, exist_ok=True)
            marker.write_text(msg + "\n", encoding="utf-8")
        except OSError as exc:
            logger.warning("could not write marker: %s", exc)
    else:
        msg = (
            f"[gamer-ai] run '{label}' ({args.game}) FAILED on {host}: gave up after "
            f"{restarts} restart(s), last exit code {code}."
        )
    alert(msg)
    if args.deallocate_azure_vm:
        ok, err = deallocate_azure_vm()
        if not ok:
            alert(
                f"[gamer-ai] WARNING: VM deallocate FAILED on {host} - the VM is STILL RUNNING and "
                f"billing; stop it manually. Error: {err}"
            )
    return 0 if completed else (code or 1)


if __name__ == "__main__":
    sys.exit(main())
