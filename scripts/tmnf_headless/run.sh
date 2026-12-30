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
#   TMNF_ROOT, TMNF_DISPLAY   see common.sh
# Exit status is the command's, or non-zero if the game would not start, died or
# froze. A freeze is detected by the TMNF client: no new episode within 120 s
# (600 s for the first one of a session).
set -euo pipefail
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

MAP="${TMNF_MAP:-A03-Race}"
DRAW=false
[ "${TMNF_DRAW:-0}" = 1 ] && DRAW=true

[ $# -gt 0 ] || die "usage: run.sh <python args...>"
require_root
[ -e "$TMNF_ROOT/stamps/pip" ] || die "not installed: run install.sh first"
enter_mount_namespace "$@"
mount_chroot
start_xvfb
CMD_PID=
clicker=
cleanup() {
    # Nothing may cut this short: not set -e (`timeout` signals the whole process
    # group, so the PIDs below may already be gone) and not a second signal.
    set +e
    trap '' INT TERM
    [ -n "$clicker" ] && kill "$clicker" 2>/dev/null || true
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
    if win_python -m games.tmnf.tools.headless_load_map "$MAP" --draw "$DRAW" --timeout 180; then
        loaded=1
    fi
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
win_python "$@" &
CMD_PID=$!
# Fail at once if the game exits, without waiting for the client's timeout.
while kill -0 "$CMD_PID" 2>/dev/null; do
    game_running || die "the game exited while the command was running"
    sleep 10
done
status=0
wait "$CMD_PID" || status=$?
CMD_PID=
exit "$status"
