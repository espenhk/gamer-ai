#!/usr/bin/env python
"""Crash-restart supervisor for a single long-running training run (issue #489).

Runs ``main.py <experiment> --game <game> --no-interrupt`` in a loop and
restarts it whenever it exits non-zero.  Each restart resumes from the SB3
checkpoint written by the crash-safe resume mechanism (issue #488), so a
crash costs at most ``checkpoint_freq`` env steps.

Works anywhere Python does -- on your own machine just run::

    poetry run python scripts/run_supervised.py my_experiment --game tmnf

No cloud account is needed.  Two optional extras exist for unattended runs on
a rented Azure VM:

* **Alerting** (``--alert-webhook`` / ``GAMER_AI_ALERT_WEBHOOK``): an HTTP POST
  is sent when the run completes or the supervisor gives up.  The payload is
  JSON with both ``text`` (Slack-compatible) and ``content``
  (Discord-compatible) keys; ``--alert-format plain`` sends the bare message
  as the body instead (ntfy.sh style).  Every alert is also appended to
  ``--alert-log`` (default ``<experiment dir>/supervisor_alerts.log`` when
  that directory can be located, else ``supervisor_alerts.log`` in the cwd).
  Alert failures are logged and never crash the supervisor.
* **Cost stop** (``--deallocate-azure-vm``): after the final alert, the VM
  deallocates *itself* through the Azure Instance Metadata Service + ARM, so
  compute billing stops.  Requires the VM's managed identity to hold a role
  that allows ``virtualMachines/deallocate`` on itself (the Terraform in
  ``infrastructure/environment`` grants this).  Outside Azure the call fails
  harmlessly and is logged.

A ``RUN_COMPLETE`` marker file is written on clean completion; if it exists
at startup the supervisor exits 0 immediately without alerting or
deallocating, so re-booting a finished VM to inspect results does not
instantly shut it down again.  Delete the marker (or pass ``--ignore-marker``)
to re-run.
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
from pathlib import Path
from typing import Callable, Sequence

logger = logging.getLogger("run_supervised")

REPO_ROOT = Path(__file__).resolve().parent.parent
MARKER_NAME = "RUN_COMPLETE"
_IMDS = "http://169.254.169.254/metadata"
_ARM = "https://management.azure.com"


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

    Never raises: alerting must not take down a multi-day run.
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
        req = urllib.request.Request(webhook_url, data=body, headers={"Content-Type": ctype}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout_s):  # noqa: S310
            pass
    except Exception as exc:  # noqa: BLE001 - alerting is best-effort
        logger.warning("webhook alert failed: %s", exc)


# --------------------------------------------------------------------------
# Azure self-deallocate
# --------------------------------------------------------------------------


def _http_json(url: str, *, method: str = "GET", headers: dict | None = None, timeout_s: float = 15.0):
    req = urllib.request.Request(url, headers=headers or {}, method=method, data=b"" if method == "POST" else None)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
        raw = resp.read()
    return json.loads(raw) if raw else {}


def deallocate_azure_vm(http: Callable = _http_json) -> bool:
    """Deallocate the VM this process runs on via IMDS + ARM.  Returns success.

    Deallocate (not just OS shutdown) is what stops compute billing; disks are
    kept, so experiment results survive for later inspection.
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
        return True
    except Exception as exc:  # noqa: BLE001
        logger.error("Azure self-deallocate failed (VM keeps billing!): %s", exc)
        return False


# --------------------------------------------------------------------------
# supervision loop
# --------------------------------------------------------------------------


def supervise(
    cmd: Sequence[str],
    *,
    max_restarts: int = 0,
    restart_delay_s: float = 30.0,
    run: Callable[..., "subprocess.CompletedProcess"] = subprocess.run,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[bool, int, int]:
    """Run *cmd* until it exits 0 or *max_restarts* restarts are spent.

    ``max_restarts == 0`` means unlimited.  Returns ``(completed, last_exit_code,
    restarts_used)``.
    """
    attempt = 0
    while True:
        attempt += 1
        logger.info("attempt %d: %s", attempt, " ".join(cmd))
        code = run(list(cmd), cwd=str(REPO_ROOT)).returncode
        if code == 0:
            return True, 0, attempt - 1
        restarts_so_far = attempt - 1
        logger.warning("exited with code %d; resumes from last checkpoint on restart", code)
        if max_restarts > 0 and restarts_so_far >= max_restarts:
            return False, code, restarts_so_far
        logger.info("waiting %.0f s before restart", restart_delay_s)
        sleep(restart_delay_s)


def _experiment_dir(experiment: str, game: str) -> Path | None:
    """Best-effort locate of experiments/<...>/<experiment>/ (None if absent)."""
    root = REPO_ROOT / "experiments"
    if not root.is_dir():
        return None
    for cand in sorted(root.glob(f"**/{experiment}")):
        if cand.is_dir() and (cand / "training_params.yaml").exists():
            return cand
    return None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("experiment")
    p.add_argument("--game", default="tmnf")
    p.add_argument("--max-restarts", type=int, default=0, help="give up after N restarts (0 = unlimited)")
    p.add_argument("--restart-delay", type=float, default=30.0, help="seconds to wait before restarting after a crash")
    p.add_argument(
        "--alert-webhook",
        default=os.environ.get("GAMER_AI_ALERT_WEBHOOK"),
        help="URL to POST completion/failure alerts to (default: $GAMER_AI_ALERT_WEBHOOK)",
    )
    p.add_argument("--alert-format", choices=("json", "plain"), default="json")
    p.add_argument(
        "--alert-log", type=Path, default=None, help="alert log file (default: <experiment dir>/supervisor_alerts.log)"
    )
    p.add_argument(
        "--deallocate-azure-vm",
        action="store_true",
        help="deallocate this Azure VM after the final alert (on completion or giving up) to stop billing",
    )
    p.add_argument("--ignore-marker", action="store_true", help=f"run even if a {MARKER_NAME} marker exists")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[supervisor %(asctime)s] %(message)s")
    exp_dir = _experiment_dir(args.experiment, args.game)
    marker = (exp_dir / MARKER_NAME) if exp_dir else None
    if marker and marker.exists() and not args.ignore_marker:
        logger.info("%s exists - run already complete; nothing to do.", marker)
        return 0

    cmd = [sys.executable, "main.py", args.experiment, "--game", args.game, "--no-interrupt"]
    try:
        completed, code, restarts = supervise(cmd, max_restarts=args.max_restarts, restart_delay_s=args.restart_delay)
    except KeyboardInterrupt:
        logger.info("interrupted; stopping without alert or deallocate")
        return 130

    # The experiment dir may only exist after the first main.py run.
    exp_dir = exp_dir or _experiment_dir(args.experiment, args.game)
    log_path = args.alert_log or ((exp_dir / "supervisor_alerts.log") if exp_dir else Path("supervisor_alerts.log"))
    host = os.environ.get("COMPUTERNAME") or os.environ.get("HOSTNAME") or "host"
    if completed:
        msg = f"[gamer-ai] run '{args.experiment}' ({args.game}) COMPLETED on {host} after {restarts} restart(s)."
        if exp_dir:
            try:
                (exp_dir / MARKER_NAME).write_text(msg + "\n", encoding="utf-8")
            except OSError as exc:
                logger.warning("could not write marker: %s", exc)
    else:
        msg = (
            f"[gamer-ai] run '{args.experiment}' ({args.game}) FAILED on {host}: "
            f"gave up after {restarts} restart(s), last exit code {code}."
        )
    send_alert(msg, webhook_url=args.alert_webhook, alert_format=args.alert_format, log_path=log_path)
    if args.deallocate_azure_vm:
        deallocate_azure_vm()
    return 0 if completed else (code or 1)


if __name__ == "__main__":
    sys.exit(main())
