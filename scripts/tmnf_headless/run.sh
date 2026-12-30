#!/usr/bin/env bash
# Start TMNF headless, load a track, then run a repo command in the Windows Python.
# Run install.sh first.
#
#   scripts/tmnf_headless/run.sh main.py my_experiment --game tmnf --no-interrupt
#
# Environment:
#   TMNF_MAP=A03-Race   campaign track (A01..A15) to load
#   TMNF_DRAW=0         1 keeps the game rendering (needed for LIDAR)
#   OMP_NUM_THREADS=1   torch/BLAS threads in the command
#   TMNF_STOP_WAIT=90   seconds the command gets to finish after SIGINT/SIGTERM;
#                       under scripts/long_run.py its --stop-wait is used instead
#   TMNF_ROOT, TMNF_DISPLAY   see common.sh
# The run-budget variables are passed to the command (scripts/long_run.py --runner).
# Exit status is the command's, or non-zero if the game would not start, died or
# froze. A freeze is detected by the TMNF client: no new episode within 120 s
# (600 s for the first one of a session).
set -euo pipefail
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

MAP="${TMNF_MAP:-A03-Race}"
DRAW=false
# long_run.py kills this script a minute after GAMER_AI_STOP_WAIT_S, so that wins.
STOP_WAIT="${GAMER_AI_STOP_WAIT_S:-${TMNF_STOP_WAIT:-90}}"
[ "${TMNF_DRAW:-0}" = 1 ] && DRAW=true

[ $# -gt 0 ] || die "usage: run.sh <python args...>"
require_root
[ -e "$TMNF_ROOT/stamps/pip" ] || die "not installed: run install.sh first"
enter_mount_namespace "$@"
claim_root
mount_chroot
start_xvfb
CMD_PID=
clicker=
loader=
cleanup() {
    # Nothing may cut this short: not set -e (`timeout` signals the whole process
    # group, so the PIDs below may already be gone) and not a second signal.
    set +e
    trap '' INT TERM
    [ -n "$clicker" ] && kill "$clicker" 2>/dev/null || true
    [ -n "$loader" ] && kill "$loader" 2>/dev/null || true
    [ -n "$CMD_PID" ] && kill "$CMD_PID" 2>/dev/null || true
    stop_game
    kill "$XVFB_PID" 2>/dev/null || true
    # A client that was still starting survives the two kills above.
    kill_chroot_processes
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# Injection occasionally hangs on "Please wait", so allow a few attempts.
loaded=0
for attempt in 1 2 3 4 5; do
    log "starting the game (attempt $attempt)"
    start_wine
    start_game
    (
        sleep 20
        while true; do
            click_through_dialogs
            sleep 4
        done
    ) &
    clicker=$!
    # In the background: bash runs a trap only between foreground commands.
    win_python -m games.tmnf.tools.headless_load_map "$MAP" --draw "$DRAW" --timeout 180 &
    loader=$!
    if wait "$loader"; then
        loaded=1
    fi
    loader=
    kill "$clicker" 2>/dev/null || true
    wait "$clicker" 2>/dev/null || true
    clicker=
    [ "$loaded" = 1 ] && break
    save_screenshot
    stop_game
    restart_xvfb
done
[ "$loaded" = 1 ] || die "could not reach a race on $MAP"

log "running: python $*"
# From here a stop goes to the command first, so that it can save.
stop=0
trap 'stop=1' INT TERM
win_python "$@" &
CMD_PID=$!
# Fail at once if the game exits, without waiting for the client's timeout.
while kill -0 "$CMD_PID" 2>/dev/null; do
    if [ "$stop" = 1 ]; then
        log "stop requested: interrupting the command"
        trap '' INT TERM
        interrupt_python || die "the command had not started yet; killing it"
        deadline=$((SECONDS + STOP_WAIT))
        while kill -0 "$CMD_PID" 2>/dev/null && [ "$SECONDS" -lt "$deadline" ]; do
            sleep 1
        done
        kill -0 "$CMD_PID" 2>/dev/null && die "the command did not stop; killing it"
        break
    fi
    game_running || die "the game exited while the command was running"
    sleep 10 &
    wait $! || true
done
status=0
wait "$CMD_PID" || status=$?
CMD_PID=
exit "$status"
