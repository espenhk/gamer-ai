#!/usr/bin/env bash
# Install headless StarCraft II 4.10, the PySC2 minigame maps and a Python 3.11
# virtual environment on a Linux machine. Needs about 10 GB of free disk at the
# peak. Safe to re-run: finished steps are skipped.
#
#   scripts/sc2_headless/install.sh --accept-eula
#   scripts/sc2_headless/install.sh --prefix /data/sc2 --accept-eula --no-smoke-test
#
# --accept-eula (or SC2_ACCEPT_EULA=1) accepts Blizzard's AI and Machine
# Learning License for the downloaded game: read it first.
set -euo pipefail

SC2_URL=https://blzdistsc2-a.akamaihd.net/Linux/SC2.4.10.zip
SC2_BYTES=4115224017
SC2_SHA256=1052f249f30a242bf5e17cc3315324919f9689307ca6dbcdb30bb41ea3004884
SC2_BINARY=Versions/Base75689/SC2_x64
EULA_URL=https://blzdistsc2-a.akamaihd.net/AI_AND_MACHINE_LEARNING_LICENSE.html
# The archive's password is Blizzard's acceptance phrase for the licence above
# (published at https://github.com/Blizzard/s2client-proto#downloads). It is only
# used after --accept-eula / SC2_ACCEPT_EULA=1.
EULA_PASSWORD=iagreetotheeula

# The game archive ships the minigame maps; this is only used if one is missing.
MAPS_URL=https://github.com/google-deepmind/pysc2/releases/download/v1.2/mini_games.zip
MAPS_SHA256=99b14b97cad45e9ca5cf94f09d243eb483bdbfd1e02af15f178502f352dec514
MAPS=(BuildMarines CollectMineralShards CollectMineralsAndGas DefeatRoaches
    DefeatZerglingsAndBanelings FindAndDefeatZerglings MoveToBeacon)

PYTHON_VERSION=3.11
PEAK_KB=$((10 * 1024 * 1024)) # archive + unpacked game + venv
VENV_KB=$((2 * 1024 * 1024))
GAME_KB=$((4800 * 1024))      # the unpacked game (4.7 GiB)
SMOKE_TIMEOUT_S="${SC2_SMOKE_TIMEOUT_S:-300}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
REQUIREMENTS="$HERE/requirements.txt"

log() { printf '[sc2-install] %s\n' "$*"; }
die() {
    printf '[sc2-install] ERROR: %s\n' "$*" >&2
    exit 1
}
usage() { echo "usage: install.sh [--prefix DIR] --accept-eula [--no-smoke-test]"; }

PREFIX=/opt/sc2-headless
ACCEPTED="${SC2_ACCEPT_EULA:-0}"
SMOKE=1
while [ $# -gt 0 ]; do
    case "$1" in
        --prefix)
            [ $# -ge 2 ] || die "--prefix needs a directory"
            PREFIX="$2"
            shift
            ;;
        --prefix=*) PREFIX="${1#*=}" ;;
        --accept-eula) ACCEPTED=1 ;;
        --no-smoke-test) SMOKE=0 ;;
        -h | --help)
            usage
            exit 0
            ;;
        *) die "unknown argument: $1 ($(usage))" ;;
    esac
    shift
done

if [ "$ACCEPTED" != 1 ]; then
    die "StarCraft II is downloaded under Blizzard's AI and Machine Learning License:
  $EULA_URL
Read it, then re-run with --accept-eula (or SC2_ACCEPT_EULA=1) to accept it. Nothing was downloaded."
fi
[ "$(uname -s)-$(uname -m)" = Linux-x86_64 ] || die "the SC2 Linux package runs on x86_64 Linux only"
[ -n "$PREFIX" ] || die "--prefix must not be empty"

mkdir -p "$PREFIX" || die "cannot create $PREFIX (run as root or pass --prefix)"
PREFIX="$(cd "$PREFIX" && pwd)"
GAME="${PREFIX:?}/StarCraftII"
MAP_DIR="$GAME/Maps/mini_games"
VENV="${PREFIX:?}/venv"
PY="$VENV/bin/python"
ARCHIVE="${PREFIX:?}/downloads/SC2.4.10.zip"
MAPS_ARCHIVE="${PREFIX:?}/downloads/mini_games.zip"
STAMPS="${PREFIX:?}/.stamps"
mkdir -p "$PREFIX/downloads" "$STAMPS"
# Two installs writing the same archive would corrupt it.
exec 9>"$PREFIX/.lock"
! command -v flock >/dev/null || flock -n 9 || die "another install.sh is already running in $PREFIX"

APT_UPDATED=0
# A bare container often has empty package lists, where every install fails.
apt_update() {
    [ "$APT_UPDATED" = 0 ] || return 0
    APT_UPDATED=1
    log "refreshing the package lists with apt-get update"
    apt-get update || log "apt-get update failed; trying the install with the package lists already here"
}

need_tool() { # command, apt package
    command -v "$1" >/dev/null && return 0
    if [ "$(id -u)" = 0 ] && command -v apt-get >/dev/null; then
        apt_update
        log "installing $2 with apt-get"
        apt-get install -y --no-remove "$2" || die "could not install $2; install it and re-run"
    else
        die "$1 is missing; install the $2 package and re-run"
    fi
}
need_tool curl curl
need_tool unzip unzip

game_installed() { [ -e "$STAMPS/game" ] && [ -x "$GAME/$SC2_BINARY" ]; }

check_disk() {
    local need=$VENV_KB have part free
    if ! game_installed; then
        have=0
        [ -f "$ARCHIVE" ] && have=$(($(stat -c %s "$ARCHIVE") / 1024))
        # An interrupted unpack left part of the game; unzip -o writes over it.
        if [ -d "$GAME" ]; then
            part=$(du -sk "$GAME" 2>/dev/null | cut -f1) || true
            [[ $part =~ ^[0-9]+$ ]] ||
                die "cannot check the disk: du printed '$part' for $GAME, not a size in KB"
            # Replays or maps added later must not count as unpacked game.
            [ "$part" -le "$GAME_KB" ] || part=$GAME_KB
            have=$((have + part))
        fi
        need=$((PEAK_KB - have))
        [ "$need" -ge "$VENV_KB" ] || need=$VENV_KB
    elif [ -e "$STAMPS/venv" ]; then
        return 0
    fi
    free=$(df -Pk "$PREFIX" | awk 'NR==2 {print $4}') || free=""
    [[ $free =~ ^[0-9]+$ ]] ||
        die "cannot check the disk: df printed '$free' as the free space in $PREFIX, not a size in KB"
    [ "$free" -ge "$need" ] ||
        die "not enough disk in $PREFIX: $((free / 1024)) MB free, $((need / 1024)) MB needed"
}

# curl with resume and retries; the machine's proxy and CA settings apply as they
# are. Returns 1 after the last attempt; exits at once if the network refuses the host.
fetch() { # url destination
    local url="$1" dest="$2" attempt status codes host hint
    for attempt in 1 2 3 4 5; do
        status=0
        codes=$(curl -fL --retry 3 --connect-timeout 30 --speed-limit 1024 --speed-time 120 \
            -C - -o "$dest" -w '%{http_connect} %{http_code} %{url_effective}' "$url") || status=$?
        [ "$status" = 0 ] && return 0
        case "$codes" in
            "403 "* | "407 "* | *" 403 "*)
                host="${codes##* }"
                host="${host#*://}"
                host="${host%%/*}"
                hint=""
                case "$host" in
                    github.com | release-assets.githubusercontent.com)
                        hint="
GitHub release downloads redirect from github.com to release-assets.githubusercontent.com: allow both."
                        ;;
                esac
                die "download of $url was refused (HTTP 403/407). If this machine has a network allowlist,
allow the host $host and re-run.$hint"
                ;;
        esac
        log "download failed (curl exit $status), attempt $attempt of 5"
        [ "$attempt" = 5 ] || sleep $((attempt * 5))
    done
    return 1
}

install_game() {
    if game_installed; then
        log "skip: StarCraft II 4.10 already in $GAME"
        rm -f "${ARCHIVE:?}"
        return
    fi
    local size=0 started=$SECONDS status=0
    [ -f "$ARCHIVE" ] && size=$(stat -c %s "$ARCHIVE")
    [ "$size" -le "$SC2_BYTES" ] || rm -f "${ARCHIVE:?}"
    if [ "$size" != "$SC2_BYTES" ]; then
        log "downloading $SC2_URL ($((SC2_BYTES / 1000000)) MB)"
        fetch "$SC2_URL" "$ARCHIVE" ||
            die "could not download from $(echo "$SC2_URL" | cut -d/ -f3); re-run to resume"
        log "download took $((SECONDS - started)) s"
    fi
    size=$(stat -c %s "$ARCHIVE")
    if [ "$size" -gt "$SC2_BYTES" ]; then
        rm -f "${ARCHIVE:?}"
        die "the download was $size bytes, expected $SC2_BYTES; it was deleted, re-run to download it again"
    fi
    [ "$size" = "$SC2_BYTES" ] || die "$ARCHIVE is $size bytes, expected $SC2_BYTES; re-run to resume"
    log "verifying the archive"
    started=$SECONDS
    if ! echo "$SC2_SHA256  $ARCHIVE" | sha256sum -c --quiet; then
        rm -f "${ARCHIVE:?}"
        die "checksum mismatch for $SC2_URL; the archive was deleted, re-run to download it again"
    fi
    log "checksum took $((SECONDS - started)) s"
    log "unpacking into $GAME"
    started=$SECONDS
    rm -f "${STAMPS:?}/game"
    unzip -q -o -P "$EULA_PASSWORD" "$ARCHIVE" -d "$PREFIX" || status=$?
    [ "$status" -le 1 ] || die "unzip failed (exit $status); free some disk and re-run"
    [ -x "$GAME/$SC2_BINARY" ] || die "no $SC2_BINARY in the unpacked archive"
    touch "$STAMPS/game"
    rm -f "${ARCHIVE:?}"
    log "unpack took $((SECONDS - started)) s; archive deleted"
}

have_maps() {
    local map
    for map in "${MAPS[@]}"; do
        [ -s "$MAP_DIR/$map.SC2Map" ] || return 1
    done
}

install_maps() {
    if have_maps; then
        log "skip: minigame maps already in $MAP_DIR"
        return
    fi
    mkdir -p "$GAME/Maps"
    rm -f "${MAPS_ARCHIVE:?}"
    fetch "$MAPS_URL" "$MAPS_ARCHIVE" ||
        die "could not download $MAPS_URL; allow github.com and release-assets.githubusercontent.com, then re-run"
    if ! echo "$MAPS_SHA256  $MAPS_ARCHIVE" | sha256sum -c --quiet; then
        rm -f "${MAPS_ARCHIVE:?}"
        die "checksum mismatch for $MAPS_URL; re-run to download it again"
    fi
    unzip -q -o "$MAPS_ARCHIVE" -d "$GAME/Maps" || die "could not unpack $MAPS_ARCHIVE"
    rm -f "${MAPS_ARCHIVE:?}"
    have_maps || die "some minigame maps are missing from $MAP_DIR"
    log "minigame maps installed in $MAP_DIR"
}

# Python 3.11 only: the repository needs 3.11 or newer, and 3.11 is the version
# the SC2 runs used with this PySC2.
is_python() { "$1" -c "import sys; sys.exit(sys.version_info[:2] != (3, 11))" >/dev/null 2>&1; }

install_venv() {
    local want system_python="" started=$SECONDS
    want="$(sha256sum "$REQUIREMENTS" | cut -d' ' -f1)"
    if is_python "$PY" && [ "$(cat "$STAMPS/venv" 2>/dev/null)" = "$want" ]; then
        log "skip: virtual environment already in $VENV"
        return
    fi
    rm -f "${STAMPS:?}/venv"
    if command -v "python$PYTHON_VERSION" >/dev/null && is_python "python$PYTHON_VERSION"; then
        system_python="$(command -v "python$PYTHON_VERSION")"
    fi
    if [ -e "$VENV" ] && ! is_python "$PY"; then
        [ -f "$VENV/pyvenv.cfg" ] || die "$VENV exists and is not a virtual environment; remove it and re-run"
        rm -rf "${PREFIX:?}/venv"
    fi
    local pip_hint="could not install the Python packages; if this machine has a network allowlist,
allow pypi.org and files.pythonhosted.org, then re-run"
    if command -v uv >/dev/null; then
        if [ ! -e "$VENV" ]; then
            # Without a system python3.11, uv downloads one.
            uv venv -q -p "${system_python:-$PYTHON_VERSION}" "$VENV" ||
                die "uv could not create a Python $PYTHON_VERSION environment; install python$PYTHON_VERSION and re-run,
or allow the hosts uv downloads it from: releases.astral.sh, or else github.com, which redirects
to release-assets.githubusercontent.com"
        fi
        uv pip install -q -p "$PY" -r "$REQUIREMENTS" || die "$pip_hint"
    else
        [ -n "$system_python" ] ||
            die "no python$PYTHON_VERSION and no uv found; install one of them and re-run"
        if [ ! -e "$VENV" ]; then
            "$system_python" -m venv "$VENV" ||
                die "python$PYTHON_VERSION -m venv failed (on Ubuntu: apt-get install python$PYTHON_VERSION-venv)"
        fi
        "$PY" -m pip install -q -r "$REQUIREMENTS" || die "$pip_hint"
    fi
    echo "$want" >"$STAMPS/venv"
    log "virtual environment ready in $VENV ($((SECONDS - started)) s)"
}

write_env() {
    {
        echo "# Written by scripts/sc2_headless/install.sh; source it."
        printf 'export SC2_HEADLESS_PREFIX=%q\n' "$PREFIX"
        printf 'export SC2PATH=%q\n' "$GAME"
        printf 'export SC2_PYTHON=%q\n' "$PY"
        # One math thread per process: parallel SC2 workers share the cores.
        echo "export OMP_NUM_THREADS=1"
        echo "export MKL_NUM_THREADS=1"
        echo "export OPENBLAS_NUM_THREADS=1"
    } >"$PREFIX/env.sh"
}

SMOKE_PID=""
# The smoke test runs under `timeout`, which leads its own process group; killing
# the group takes the game process with it.
stop_smoke() {
    if [ -n "$SMOKE_PID" ]; then
        kill -KILL -- "-$SMOKE_PID" 2>/dev/null || true
        SMOKE_PID=""
    fi
}

smoke_test() {
    local smoke_log="$PREFIX/smoke_test.log" started=$SECONDS status=0
    log "smoke test: starting the game and playing a few steps of MoveToBeacon (games.sc2.env.make_env)"
    trap stop_smoke EXIT
    trap 'exit 130' INT TERM
    SC2PATH="$GAME" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        timeout -k 10 "$SMOKE_TIMEOUT_S" "$PY" "$HERE/smoke_test.py" >"$smoke_log" 2>&1 &
    SMOKE_PID=$!
    wait "$SMOKE_PID" || status=$?
    stop_smoke
    if [ "$status" != 0 ]; then
        tail -n 30 "$smoke_log" >&2
        log "smoke test: FAIL (exit $status, 124 = timed out after $SMOKE_TIMEOUT_S s; full log: $smoke_log)"
        exit 1
    fi
    log "smoke test: PASS ($((SECONDS - started)) s)"
}

check_disk
install_game
install_maps
install_venv
write_env
if [ "$SMOKE" = 1 ]; then
    smoke_test
else
    log "skip: smoke test (--no-smoke-test)"
fi

log "done. SC2PATH=$GAME"
log "interpreter: $PY"
if [ "$PREFIX" = /opt/sc2-headless ]; then
    log "use it with: source $REPO_ROOT/scripts/sc2_headless/env.sh"
else
    log "use it with: source $(printf %q "$PREFIX/env.sh")"
fi
