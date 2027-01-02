# Shared by install.sh and run.sh. See games/tmnf/README.md, "Headless Linux".
# shellcheck shell=bash

# Canonical, because game_running compares it with resolved /proc/<pid>/root paths.
TMNF_ROOT="$(realpath -m -- "${TMNF_ROOT:-/opt/tmnf-headless}")"
CHROOT="$TMNF_ROOT/root"
TMNF_DISPLAY="${TMNF_DISPLAY:-:77}"
GAME_DIR=/root/pfx/drive_c/TmNationsForever
DOCS=/root/pfx/drive_c/users/root/Documents
PY='C:\Python311\python.exe'
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

log() { echo "[tmnf-headless] $*" >&2; }
die() { log "ERROR: $*"; exit 1; }

require_root() {
    [ "$(id -u)" = 0 ] || die "must run as root (chroot and mounts)"
}

# Re-exec in a private mount namespace, so every mount below disappears with the script.
enter_mount_namespace() {
    if [ -z "${TMNF_IN_NS:-}" ]; then
        exec env TMNF_IN_NS=1 unshare -m --propagation private bash "$0" "$@"
    fi
}

mount_chroot() {
    mount -t proc proc "$CHROOT/proc"
    mount --rbind /sys "$CHROOT/sys"
    mount --rbind /dev "$CHROOT/dev"
    mkdir -p "$CHROOT/root/repo"
    mount --bind "$REPO_DIR" "$CHROOT/root/repo"
}

# Run a command inside the chroot with a clean environment.
# KMP_AFFINITY: torch's OpenMP runtime aborts on Wine's NUMA stubs without it.
in_chroot() {
    chroot "$CHROOT" /usr/bin/env -i HOME=/root PATH=/usr/sbin:/usr/bin:/sbin:/bin \
        LANG=C.UTF-8 DISPLAY="$TMNF_DISPLAY" WINEPREFIX=/root/pfx WINEDEBUG="${WINEDEBUG:--all}" \
        XDG_RUNTIME_DIR=/tmp PYTHONUTF8=1 KMP_AFFINITY=disabled "$@"
}

# Run Windows Python under Wine. It needs a valid stdin and a piped stdout.
# The run budget (framework/run_budget.py) and the connect wait are passed on, and
# nothing else: the variables end up on a command line.
# OMP_NUM_THREADS: one by default, because the game needs the other cores; with
# torch's own default (4 on 4 CPUs) SAC fell several times further behind.
# Not set for the game itself.
win_python() {
    local name vars=("OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}")
    for name in GAMER_AI_PROGRESS_FILE GAMER_AI_DEADLINE GAMER_AI_STOP_AT GAMER_AI_FLUSH_S TMNF_CONNECT_TIMEOUT_S; do
        [ -z "${!name+set}" ] || vars+=("$name=${!name}")
    done
    in_chroot env "${vars[@]}" bash -o pipefail -c \
        'cd /root/repo && wine "$0" -u "$@" </dev/null 2>&1 | cat' "$PY" "$@"
}

# Ctrl+C for the Windows Python(s) of this chroot: Wine turns SIGINT into it.
# Fails when there is none.
interrupt_python() {
    local pid sent=1
    for pid in $(pgrep -x python.exe); do
        [ "$(readlink "/proc/$pid/root")" = "$CHROOT" ] && kill -INT "$pid" 2>/dev/null && sent=0
    done
    return "$sent"
}

# Start time of a live process, to tell a reused pid apart. Nothing for a zombie.
start_time() { sed 's/.*) //' "/proc/$1/stat" 2>/dev/null | awk '$1 != "Z" { print $20 }'; }

# One install.sh or run.sh per TMNF_ROOT. Processes still running in the chroot
# then belong to a run that was killed before it could clean up.
claim_root() {
    mkdir -p "$TMNF_ROOT"
    (
        flock 9
        if read -r pid started 2>/dev/null <"$TMNF_ROOT/run.pid" && [ "$(start_time "$pid")" = "$started" ]; then
            die "$TMNF_ROOT is in use by process $pid"
        fi
        echo "$$ $(start_time $$)" >"$TMNF_ROOT/run.pid"
    ) 9>"$TMNF_ROOT/run.lock"
    kill_chroot_processes
}

start_xvfb() {
    # Not through in_chroot: $! must be Xvfb itself, so that it can be killed.
    chroot "$CHROOT" /usr/bin/env -i /usr/bin/Xvfb "$TMNF_DISPLAY" -screen 0 640x480x24 -nolisten tcp \
        >"$TMNF_ROOT/xvfb.log" 2>&1 &
    XVFB_PID=$!
    sleep 3
    kill -0 "$XVFB_PID" 2>/dev/null || die "Xvfb did not start on $TMNF_DISPLAY (see $TMNF_ROOT/xvfb.log)"
}

# A used display makes the next launch more likely to hang.
restart_xvfb() {
    kill "$XVFB_PID" 2>/dev/null || true
    wait "$XVFB_PID" 2>/dev/null || true
    start_xvfb
}

start_game() {
    in_chroot bash -c "cd $GAME_DIR && exec wine TMInterface.exe" >"$TMNF_ROOT/game.log" 2>&1 &
}

# Run a command or shell function for at most $1 seconds; fails if it takes longer.
# In the background, because bash runs a trap only between foreground commands.
# What it leaves running in the chroot is for the caller to kill.
bounded() {
    local limit=$1 pid end
    shift
    "$@" &
    pid=$!
    end=$((SECONDS + limit))
    while kill -0 "$pid" 2>/dev/null; do
        if [ "$SECONDS" -ge "$end" ]; then
            kill -KILL "$pid" 2>/dev/null
            wait "$pid" 2>/dev/null
            return 1
        fi
        sleep 0.2 &
        wait $!
    done
    wait "$pid"
}

# Start wineserver and the Wine services with no pipes attached. Otherwise they
# inherit win_python's pipe and keep it open after Python has exited.
start_wine() {
    in_chroot bash -c 'wineserver -p; wine cmd /c exit' >/dev/null 2>&1
}

# Stops only the Wine processes of this prefix.
stop_game() {
    # A frozen wineserver does not answer; kill_chroot_processes ends it.
    bounded 10 in_chroot wineserver -k >/dev/null 2>&1 || true
    sleep 3
}

# Kill everything still running inside this chroot, whatever its parent. Matches
# only the exact resolved chroot path, never the host root.
kill_chroot_processes() {
    local root signal proc
    root="$(realpath -e -- "$CHROOT" 2>/dev/null)" || return 0
    [ "$root" != / ] || return 0
    for signal in TERM KILL; do
        for proc in /proc/[0-9]*; do
            if [ "$(readlink "$proc/root" 2>/dev/null)" = "$root" ]; then
                kill -s "$signal" "${proc#/proc/}" 2>/dev/null || true
            fi
        done
        sleep 1
    done
}

game_running() {
    local pid
    for pid in $(pgrep -x TmForever.exe); do
        [ "$(readlink "/proc/$pid/root")" = "$CHROOT" ] && return 0
    done
    return 1
}

click() {
    in_chroot xdotool mousemove "$(($1 - 4))" "$2" sleep 0.3 mousemove "$1" "$2" sleep 0.7 \
        mousedown 1 sleep 0.3 mouseup 1 >/dev/null 2>&1 || true
}

# Ends the map intro. Held down for a moment: the game polls the keyboard once a frame.
press_return() {
    in_chroot xdotool keydown Return sleep 0.5 keyup Return >/dev/null 2>&1 || true
}

# Save what is on the virtual display to $TMNF_ROOT/failure.png, for diagnosis.
save_screenshot() {
    bounded 20 in_chroot import -window root /tmp/failure.png >/dev/null 2>&1 && cp "$CHROOT/tmp/failure.png" "$TMNF_ROOT/failure.png"
    log "screenshot: $TMNF_ROOT/failure.png"
}

# Dialog buttons at 640x480. Each point is inert on the other screens.
click_through_dialogs() {
    click 320 160 # "Select your Profile": the only profile
    click 394 276 # "You are not online": Stay offline
    click 320 276 # "You are running the game with TMInterface": Stay offline
}
