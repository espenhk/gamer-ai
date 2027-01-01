"""
Distributed grid-search worker.

Polls the coordinator for work items, runs train_rl() locally (requires a live
game session), and posts results back.

Authentication: every request carries  Authorization: Bearer <token>.
Supply the token via --token or the TMNF_GRID_TOKEN environment variable.

Usage:
    python -m distributed.worker --coordinator http://<host>:5555 --token <secret>

Options:
    --coordinator URL    Coordinator base URL (required)
    --token SECRET       Shared secret; falls back to TMNF_GRID_TOKEN env var
    --game GAME          Only accept work items for this game (tmnf, sc2, torcs,
                         beamng, car_racing, ... any registered game).  Omit to accept any game.
    --worker-id ID       Identifier shown in coordinator logs (default: hostname)
    --heartbeat-interval Seconds between heartbeat POSTs during a run (default: 15)
    --no-interrupt       Pass --no-interrupt to each train_rl call
    --re-initialize      Re-initialize weights for every experiment
    --post-retries N     Attempts for POST /result before keeping the result on disk (default: 5)
    --max-failed-polls N Consecutive failed GET /work polls before giving up (default: 60; 0: never)
    --log-level LEVEL    DEBUG/INFO/WARNING/ERROR (default: INFO)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request

from framework.env_loader import load_dotenv

load_dotenv()

from distributed.protocol import (
    DEFAULT_GAME,
    ComboSpec,
    ResultPayload,
    combo_from_dict,
    experiment_to_json,
    result_to_dict,
)

logger = logging.getLogger(__name__)

#: Finished results the coordinator has not acknowledged yet are written here
#: (one JSON file per combo, deleted on ack) so a flaky network never costs a
#: finished training run.
DEFAULT_PENDING_DIR = os.path.join("experiments", "_distributed_pending")

#: Cap on saved-but-undelivered results kept on disk.
_MAX_PENDING_FILES = 50

_RETRY_BACKOFF_S = 2.0
_RETRY_BACKOFF_MAX_S = 30.0

_POLL_RETRY_S = 5.0
#: About five minutes of a coordinator that refuses connections.
DEFAULT_MAX_FAILED_POLLS = 60


# ---------------------------------------------------------------------------
# HTTP helpers (stdlib only — no requests dependency)
# ---------------------------------------------------------------------------


def _raise_if_auth_error(exc: urllib.error.HTTPError) -> None:
    """401/403 are configuration errors that retrying cannot fix, so they stop the worker."""
    if exc.code == 401:
        raise PermissionError("401 Unauthorized — check your --token") from exc
    if exc.code == 403:
        raise PermissionError(
            "403 Forbidden — coordinator refuses this client (LAN-only filter? see --allow-non-lan)"
        ) from exc


def _http_get(url: str, headers: dict | None = None) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        _raise_if_auth_error(exc)
        return exc.code, exc.read()


def _http_post(url: str, body: dict | str, headers: dict | None = None) -> tuple[int, bytes]:
    if isinstance(body, dict):
        data = json.dumps(body).encode()
    else:
        data = body.encode() if isinstance(body, str) else body
    h = {"Content-Type": "application/json", "Content-Length": str(len(data))}
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, data=data, headers=h, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        _raise_if_auth_error(exc)
        return exc.code, exc.read()


def _is_retryable(status: int) -> bool:
    """5xx, request timeout and rate limiting are transient; other 4xx are not."""
    return status >= 500 or status in (408, 429)


def _post_with_retry(
    url: str,
    body: dict | str,
    headers: dict,
    attempts: int,
    backoff_s: float | None = None,
    sleep=None,
) -> int | None:
    """POST with exponential backoff. Returns the final HTTP status, or ``None`` if unreachable.

    Stops early on a non-retryable status. ``PermissionError`` (401) propagates.
    """
    sleep = sleep or time.sleep
    status: int | None = None
    delay = _RETRY_BACKOFF_S if backoff_s is None else backoff_s
    for attempt in range(1, max(1, attempts) + 1):
        try:
            status, _ = _http_post(url, body, headers=headers)
            if status == 200 or not _is_retryable(status):
                return status
            logger.warning("POST %s returned %d (attempt %d/%d)", url, status, attempt, attempts)
        except PermissionError:
            raise
        except Exception as exc:
            status = None
            logger.warning("POST %s failed: %s (attempt %d/%d)", url, exc, attempt, attempts)
        if attempt < attempts:
            sleep(delay)
            delay = min(delay * 2, _RETRY_BACKOFF_MAX_S)
    return status


def _pending_path(pending_dir: str, name: str) -> str:
    # The hash keeps names that sanitise to the same string (a/b vs a_b) apart.
    digest = hashlib.sha1(name.encode()).hexdigest()[:10]
    return os.path.join(pending_dir, f"{re.sub(r'[^A-Za-z0-9._-]', '_', name)[:80]}-{digest}.json")


def _prune_pending(pending_dir: str, keep: int = _MAX_PENDING_FILES) -> None:
    """Drop the oldest saved results beyond ``keep`` so the directory cannot grow without bound."""
    try:
        files = [os.path.join(pending_dir, f) for f in os.listdir(pending_dir) if f.endswith(".json")]
    except OSError:
        return
    files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    for stale in files[keep:]:
        logger.warning("Pruning old pending result %s", stale)
        _remove_quietly(stale)


def _save_pending(pending_dir: str, name: str, payload_json: str, run_id: str = "") -> str:
    """Write the result atomically, tagged with the coordinator run it belongs to."""
    os.makedirs(pending_dir, exist_ok=True)
    path = _pending_path(pending_dir, name)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"run_id": run_id, "name": name, "payload": payload_json}, fh)
    os.replace(tmp, path)  # atomic: a crash never leaves a half-written payload
    _prune_pending(pending_dir)
    return path


def _flush_pending(base: str, headers: dict, pending_dir: str, attempts: int = 1) -> None:
    """Re-post results saved by an earlier failed POST /result (single pass, files stay on failure).

    A file is only posted to the coordinator run it was produced for; files from another run are
    deleted, since a deterministic combo name would otherwise let a stale result mask real training.
    """
    if not os.path.isdir(pending_dir):
        return
    files = sorted(f for f in os.listdir(pending_dir) if f.endswith(".json"))
    if not files:
        return
    try:
        s_status, s_body = _http_get(f"{base}/status", headers=headers)
        live_run_id = json.loads(s_body.decode()).get("run_id") if s_status == 200 else None
    except PermissionError:
        raise
    except Exception as exc:
        logger.debug("Cannot reach coordinator to flush pending results: %s", exc)
        return
    if not live_run_id:
        return  # coordinator too old to identify its run; never guess
    for fname in files:
        path = os.path.join(pending_dir, fname)
        try:
            with open(path, encoding="utf-8") as fh:
                saved = json.load(fh)
            payload_json = saved["payload"]
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("Cannot read pending result %s: %s — discarding", path, exc)
            _remove_quietly(path)
            continue
        if saved.get("run_id") != live_run_id:
            logger.warning("Pending result %s belongs to another coordinator run — discarding", fname)
            _remove_quietly(path)
            continue
        status = _post_with_retry(f"{base}/result", payload_json, headers, attempts)
        if status == 200:
            logger.info("Re-posted saved result %s", fname)
            _remove_quietly(path)
        elif status == 400:
            # Malformed or unknown combo: the coordinator will never accept this payload.
            logger.error("Coordinator rejected saved result %s with 400 — discarding", fname)
            _remove_quietly(path)
        else:
            logger.warning("Saved result %s not accepted (status %s) — keeping it", fname, status)
            return


def _remove_quietly(path: str) -> None:
    try:
        os.remove(path)
    except OSError as exc:
        logger.debug("Could not remove %s: %s", path, exc)


class BCWarmStartError(RuntimeError):
    """This worker lacks the BC weights the grid starts from, so it can run none of it."""


class CoordinatorGoneError(RuntimeError):
    """The coordinator did not answer for too many polls in a row."""


def _bc_refusal(bc_files: dict[str, str] | None, bc_warmstart_dir: str | None) -> str | None:
    """Why a combo with these *bc_files* cannot be run here, or None."""
    from grid_search import _bc_file_hashes

    if bc_files is None:
        if bc_warmstart_dir is not None:
            logger.warning("--bc-warmstart-dir ignored: this grid uses no BC warm start")
        return None
    if bc_warmstart_dir is None:
        return (
            "this grid starts from BC weights: restart the worker with --bc-warmstart-dir <a copy of the "
            f"coordinator's BC directory> ({', '.join(bc_files)})"
        )
    try:
        have = _bc_file_hashes(bc_warmstart_dir)
    except FileNotFoundError as exc:
        have, problem = {}, str(exc)
    else:
        differing = sorted(n for n in {*bc_files, *have} if bc_files.get(n) != have.get(n))
        problem = f"these files differ: {', '.join(differing)}" if differing else ""
    if not problem:
        return None
    return (
        f"--bc-warmstart-dir {bc_warmstart_dir} is not the coordinator's BC directory ({problem}): "
        "copy its files here again"
    )


def _report_failure(
    base: str, headers: dict, name: str, exc: BaseException, attempts: int = 3, attempt: int | None = None
) -> None:
    """Tell the coordinator this attempt failed (best effort); a BC refusal is not counted by it."""
    body = {"name": name, "error": f"{type(exc).__name__}: {exc}", "attempt": attempt}
    if isinstance(exc, BCWarmStartError):
        body["refused"] = True  # ignored by a coordinator that knows no such field
    try:
        _post_with_retry(
            f"{base}/fail",
            body,
            headers,
            attempts,
            backoff_s=1.0,
        )
    except PermissionError:
        raise
    except Exception as err:  # never let reporting mask the original failure
        logger.warning("POST /fail failed for %s: %s", name, err)


# ---------------------------------------------------------------------------
# Heartbeat thread
# ---------------------------------------------------------------------------


class _HeartbeatThread(threading.Thread):
    """Sends POST /heartbeat to the coordinator at a fixed interval."""

    def __init__(
        self, coordinator_url: str, combo_name: str, worker_id: str, interval: float, auth_headers: dict
    ) -> None:
        super().__init__(daemon=True, name="worker-heartbeat")
        self._url = f"{coordinator_url.rstrip('/')}/heartbeat"
        self._name = combo_name
        self._worker_id = worker_id
        self._interval = interval
        self._auth_headers = auth_headers
        self._stop_event = threading.Event()

    def run(self) -> None:
        while not self._stop_event.wait(timeout=self._interval):
            try:
                _http_post(self._url, {"name": self._name, "worker_id": self._worker_id}, headers=self._auth_headers)
            except Exception as exc:
                logger.debug("Heartbeat failed: %s", exc)

    def stop(self) -> None:
        self._stop_event.set()


# ---------------------------------------------------------------------------
# Core worker loop
# ---------------------------------------------------------------------------


def run_worker(
    coordinator_url: str,
    token: str,
    worker_id: str,
    heartbeat_interval: float,
    no_interrupt: bool,
    re_initialize: bool,
    game_filter: str | None = None,
    post_retries: int = 5,
    pending_dir: str = DEFAULT_PENDING_DIR,
    bc_warmstart_dir: str | None = None,
    max_failed_polls: int = DEFAULT_MAX_FAILED_POLLS,
) -> None:
    """Poll for work, run experiments, post results. Returns when queue is empty.

    Args:
        coordinator_url: Base URL of the coordinator HTTP server.
        token: Shared secret used for Bearer-token authentication.
        worker_id: Human-readable identifier shown in coordinator status output.
        heartbeat_interval: Seconds between heartbeat POSTs.
        no_interrupt: If True, suppress all interactive prompts.
        re_initialize: If True, ignore existing weights files and start fresh.
        game_filter: When set, the worker only processes work items whose
            ``game`` field matches this value.  Work items for other games are
            skipped (released back to the coordinator via POST /skip so they
            can be reassigned to a compatible worker).  Pass ``None`` to
            accept jobs for any game.
        post_retries: Attempts (with exponential backoff) for ``POST /result``
            before the result is left on disk in ``pending_dir`` and re-posted
            on the next loop iteration instead of retraining.
        pending_dir: Where unacknowledged results are saved.
        bc_warmstart_dir: BC weights (on this machine) that a run without
            progress of its own starts from, as in a local grid search.
        max_failed_polls: Consecutive ``GET /work`` polls without an answer (or with
            an error status) before giving up; 0 retries forever.

    Raises:
        PermissionError: the coordinator rejected the token (401); retrying
            cannot help, so the worker stops.
        BCWarmStartError: the grid uses a BC warm start and *bc_warmstart_dir* is
            missing or holds other files; the combo is reported as refused first.
        CoordinatorGoneError: *max_failed_polls* polls in a row failed.
    """
    base = coordinator_url.rstrip("/")
    auth_headers = {
        "Authorization": f"Bearer {token}",
        "X-Worker-Id": worker_id,
    }
    if game_filter:
        auth_headers["X-Worker-Game"] = game_filter

    from framework.game_adapter import GAME_ADAPTERS
    from framework.run_config import RunConfig
    from framework.training import train_rl
    from grid_search import _build_policy_params, _setup_experiment_dir, _warm_started

    logger.info("Worker %s connecting to %s", worker_id, base)
    failed_polls = 0

    def poll_failed(problem: str) -> None:
        nonlocal failed_polls
        failed_polls += 1
        if max_failed_polls and failed_polls >= max_failed_polls:
            raise CoordinatorGoneError(
                f"Giving up after {failed_polls} failed polls of {base} (last: {problem}). The coordinator "
                "may have finished or stopped; restart the worker if it is still running."
            )
        logger.error("GET /work %s — retrying in %g s", problem, _POLL_RETRY_S)
        time.sleep(_POLL_RETRY_S)

    while True:
        # --- re-post results a previous POST /result could not deliver ---
        _flush_pending(base, auth_headers, pending_dir)

        # --- fetch work item ---
        try:
            status, body = _http_get(f"{base}/work", headers=auth_headers)
        except PermissionError:
            logger.error("Coordinator refused this worker (401/403) — worker %s exiting", worker_id)
            raise
        except Exception as exc:
            poll_failed(f"failed: {exc}")
            continue

        if status in (200, 204):
            failed_polls = 0

        if status == 204:
            # Queue is empty, but items may still be in-progress (assigned to other workers
            # that could crash). Poll /status until done == total before exiting so this
            # worker remains available to pick up any re-queued stale items.
            try:
                s_status, s_body = _http_get(f"{base}/status", headers=auth_headers)
                if s_status == 200:
                    s = json.loads(s_body.decode())
                    if s.get("done", 0) >= s.get("total", 0):
                        logger.info("Grid complete — worker %s exiting", worker_id)
                        return
                    logger.info(
                        "Queue empty but grid not complete (%d/%d done) — waiting for re-queue",
                        s.get("done", 0),
                        s.get("total", 0),
                    )
                    time.sleep(_POLL_RETRY_S)
                    continue
            except PermissionError:
                raise
            except Exception as exc:
                logger.debug("GET /status failed: %s", exc)
            logger.info("Queue empty — worker %s exiting", worker_id)
            return

        if status != 200:
            poll_failed(f"returned {status}")
            continue

        spec: ComboSpec = combo_from_dict(json.loads(body.decode()))
        logger.info("Running experiment: %s (game=%s)", spec.name, spec.game)

        # --- game filter: skip jobs for games this worker doesn't support ---
        job_game = getattr(spec, "game", DEFAULT_GAME)
        if game_filter and job_game != game_filter:
            logger.info(
                "Skipping %s (game=%s, worker accepts only %s) — returning to coordinator",
                spec.name,
                job_game,
                game_filter,
            )
            # Return the item to the coordinator so another worker can take it.
            try:
                _http_post(f"{base}/skip", {"name": spec.name}, headers=auth_headers)
            except PermissionError:
                raise
            except Exception as exc:
                logger.debug("POST /skip failed (coordinator may not support it): %s", exc)
            time.sleep(1)
            continue

        refusal = _bc_refusal(spec.bc_files, bc_warmstart_dir)
        if refusal is not None:
            # Report once and stop: this worker would refuse every combo of this grid.
            error = BCWarmStartError(refusal)
            _report_failure(base, auth_headers, spec.name, error, attempt=spec.attempt or None)
            raise error

        # --- prepare local experiment dir ---
        t = spec.training_params
        r = spec.reward_params
        game_name = job_game
        adapter = GAME_ADAPTERS[game_name]()
        # For TMNF the track comes from training_params["track"]; for other
        # games spec.track carries an explicit override (may be None).
        track_override = spec.track if spec.track else None

        # --- start heartbeat ---
        hb = _HeartbeatThread(base, spec.name, worker_id, heartbeat_interval, auth_headers)
        hb.start()

        # --- run training ---
        t_with_pp = dict(t)
        t_with_pp["policy_params"] = _build_policy_params(t)
        try:
            experiment_dir, weights_file, reward_cfg_file = _setup_experiment_dir(
                adapter, spec.name, t, r, track_override, keep_weights=not re_initialize
            )
            game_spec = adapter.build_game_spec(
                spec.name,
                experiment_dir,
                weights_file,
                reward_cfg_file,
                t_with_pp,
                track_override,
            )
            bc_dir = bc_warmstart_dir if spec.bc_files is not None else None
            with _warm_started(game_spec, bc_dir, re_initialize) as run_spec:
                data = train_rl(
                    game=run_spec,
                    config=RunConfig.from_training_params(t_with_pp),
                    probe=adapter.build_probe(t_with_pp),
                    warmup=adapter.build_warmup(t_with_pp),
                    no_interrupt=no_interrupt,
                    re_initialize=re_initialize,
                )
        except Exception as exc:
            logger.error("train_rl failed for %s: %s", spec.name, exc, exc_info=True)
            hb.stop()
            hb.join(timeout=2)
            _report_failure(base, auth_headers, spec.name, exc, attempt=spec.attempt or None)
            continue
        finally:
            hb.stop()
            hb.join(timeout=2)

        # --- save local results ---
        best = max((s.reward for s in data.greedy_sims), default=float("-inf"))
        logger.info("Finished %s  best_reward=%+.1f", spec.name, best)

        # --- post result to coordinator (saved first so a failed POST never costs the run) ---
        payload_json = json.dumps(result_to_dict(ResultPayload(name=spec.name, data_json=experiment_to_json(data))))
        pending_file = _save_pending(pending_dir, spec.name, payload_json, run_id=spec.run_id)
        status = _post_with_retry(f"{base}/result", payload_json, auth_headers, post_retries)
        if status == 200:
            _remove_quietly(pending_file)
        elif status == 400:
            logger.error("Coordinator rejected result for %s with 400 — discarding saved copy", spec.name)
            _remove_quietly(pending_file)
        else:
            logger.error(
                "Could not deliver result for %s (last status %s) — kept at %s, will retry",
                spec.name,
                status,
                pending_file,
            )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    from framework.game_adapter import GAME_ADAPTERS

    parser = argparse.ArgumentParser(description="Distributed grid-search worker — polls coordinator for work")
    parser.add_argument(
        "--coordinator", required=True, metavar="URL", help="Coordinator base URL, e.g. http://192.168.1.10:5555"
    )
    parser.add_argument(
        "--token", default=None, metavar="SECRET", help="Shared secret; falls back to TMNF_GRID_TOKEN env var"
    )
    parser.add_argument(
        "--game",
        default=None,
        metavar="GAME",
        choices=sorted(GAME_ADAPTERS),
        help="Only accept work items for this game (default: accept all games)",
    )
    parser.add_argument(
        "--worker-id",
        default=socket.gethostname(),
        metavar="ID",
        help="Identifier shown in coordinator status (default: hostname)",
    )
    parser.add_argument(
        "--heartbeat-interval",
        type=float,
        default=15.0,
        metavar="S",
        help="Seconds between heartbeat POSTs (default: 15)",
    )
    parser.add_argument("--no-interrupt", action="store_true", help="Skip all 'Press Enter' prompts")
    parser.add_argument(
        "--re-initialize", action="store_true", help="Ignore existing weights files and restart from scratch"
    )
    parser.add_argument(
        "--bc-warmstart-dir",
        default=None,
        metavar="DIR",
        help="BC weights on this machine that a run without progress of its own starts from",
    )
    parser.add_argument(
        "--post-retries",
        type=int,
        default=5,
        metavar="N",
        help="Attempts (exponential backoff) for POST /result before keeping the result on disk (default: 5)",
    )
    parser.add_argument(
        "--max-failed-polls",
        type=int,
        default=DEFAULT_MAX_FAILED_POLLS,
        metavar="N",
        help="Consecutive failed polls of the coordinator before the worker gives up (default: 60, about "
        "5 minutes; 0: never)",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    token = args.token or os.environ.get("TMNF_GRID_TOKEN")
    if not token:
        parser.error("No token provided. Use --token <secret> or set TMNF_GRID_TOKEN env var.")

    if args.game:
        logger.info("Worker %s will only accept jobs for game: %s", args.worker_id, args.game)

    try:
        _run_worker_cli(args, token)
    except (PermissionError, BCWarmStartError, CoordinatorGoneError) as exc:
        logger.error("%s", exc)
        raise SystemExit(1) from exc


def _run_worker_cli(args: argparse.Namespace, token: str) -> None:
    run_worker(
        coordinator_url=args.coordinator,
        token=token,
        worker_id=args.worker_id,
        heartbeat_interval=args.heartbeat_interval,
        no_interrupt=args.no_interrupt,
        re_initialize=args.re_initialize,
        game_filter=args.game,
        post_retries=max(1, args.post_retries),
        bc_warmstart_dir=args.bc_warmstart_dir,
        max_failed_polls=max(0, args.max_failed_polls),
    )


if __name__ == "__main__":
    main()
