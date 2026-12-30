#!/usr/bin/env bash
# Install TMNF + TMInterface 1.4.3 + a Windows Python into an isolated Wine chroot.
# Needs: an Ubuntu host, root, about 6 GB of disk. Safe to re-run.
# Downloads the installers from their publishers; nothing is redistributed.
# Running this accepts the TrackMania Nations Forever and TMInterface licences
# on your behalf (silent install): read them first.
#
#   scripts/tmnf_headless/install.sh          # numpy policies
#   scripts/tmnf_headless/install.sh --sb3    # also torch + SB3 (sac, ppo, ...)
set -euo pipefail
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

TMNF_URL=https://nadeo-download.cdn.ubi.com/trackmaniaforever/tmnationsforever_setup.exe
TMNF_SHA=2f659138ed4409da404970841e18f03d29921beaf6a424824c8312ddb20f6355
TMI_URL=https://donadigo.com/files/TMInterface/TMInterface_1.4.3_Setup.exe
TMI_SHA=e35be3286a9b040774abfcac0ced7849296ef831498d70837ea0aa36b4cc7749
PY_URL=https://api.nuget.org/v3-flatcontainer/python/3.11.9/python.3.11.9.nupkg
PY_SHA=9283876d58c017e0e846f95b490da3bca0fc0a6ee1134b2870677cfb7eec3c67
MIRROR="${TMNF_UBUNTU_MIRROR:-https://archive.ubuntu.com/ubuntu/}"
# Extra CA bundle for TLS-intercepting proxies.
CA_BUNDLE="${TMNF_CA_BUNDLE:-${SSL_CERT_FILE:-}}"

SB3=0
for arg in "$@"; do
    case "$arg" in
        --sb3) SB3=1 ;;
        *) die "usage: install.sh [--sb3]" ;;
    esac
done

require_root
enter_mount_namespace "$@"
claim_root
STAMPS="$TMNF_ROOT/stamps"
mkdir -p "$STAMPS" "$TMNF_ROOT/downloads"

step() { [ ! -e "$STAMPS/$1" ] && log "step: $1"; }
finished() { touch "$STAMPS/$1"; }

fetch() { # url sha256 destination
    [ -f "$3" ] && echo "$2  $3" | sha256sum -c --quiet 2>/dev/null && return 0
    curl -fsSL -o "$3" "$1"
    echo "$2  $3" | sha256sum -c --quiet || die "checksum mismatch for $1"
}

if ! command -v debootstrap >/dev/null; then
    apt-get install -y --no-remove debootstrap
fi

if step chroot; then
    debootstrap --variant=minbase --components=main,universe noble "$CHROOT" "$MIRROR"
    finished chroot
fi

cp /etc/resolv.conf /etc/hosts "$CHROOT/etc/"
APT_OPTS=()
PIP_ENV=()
if [ -n "${HTTPS_PROXY:-}" ]; then
    APT_OPTS+=(-o "Acquire::https::Proxy=$HTTPS_PROXY")
    PIP_ENV+=("HTTPS_PROXY=$HTTPS_PROXY")
fi
if [ -n "$CA_BUNDLE" ]; then
    cp "$CA_BUNDLE" "$CHROOT/tmp/extra-ca.crt"
    chmod 644 "$CHROOT/tmp/extra-ca.crt"
    APT_OPTS+=(-o Acquire::https::CaInfo=/tmp/extra-ca.crt)
    PIP_ENV+=('PIP_CERT=Z:\tmp\extra-ca.crt')
fi
mount_chroot

if step packages; then
    in_chroot dpkg --add-architecture i386
    in_chroot apt-get "${APT_OPTS[@]}" update
    in_chroot env DEBIAN_FRONTEND=noninteractive apt-get "${APT_OPTS[@]}" install -y --no-install-recommends \
        wine wine64 wine32:i386 libgl1-mesa-dri:i386 libgl1:i386 libglx-mesa0:i386 \
        xvfb xauth x11-utils xdotool imagemagick ca-certificates unzip p7zip-full fonts-dejavu-core
    finished packages
fi

mkdir -p "$CHROOT/root/dl"
start_xvfb
# set +e and ignored signals: nothing may cut the cleanup short.
trap 'set +e; trap "" INT TERM; stop_game; kill "$XVFB_PID" 2>/dev/null; kill_chroot_processes' EXIT

if step prefix; then
    in_chroot bash -c 'wineboot -i >/dev/null 2>&1; wineserver -w'
    # Fixed-function rendering only: llvmpipe then manages about 20 fps at
    # 640x480, against 0.2 fps with the game's shaders at 1024x768.
    for key in MaxShaderModelVS MaxShaderModelPS MaxShaderModelGS; do
        in_chroot wine reg add 'HKCU\Software\Wine\Direct3D' /v "$key" /t REG_DWORD /d 0 /f >/dev/null
    done
    in_chroot wineserver -w
    finished prefix
fi

if step game; then
    fetch "$TMNF_URL" "$TMNF_SHA" "$TMNF_ROOT/downloads/tmnf_setup.exe"
    cp "$TMNF_ROOT/downloads/tmnf_setup.exe" "$CHROOT/root/dl/"
    in_chroot bash -c 'rm -rf /root/dl/tmnf && cd /root/dl && 7z x -y -otmnf tmnf_setup.exe >/dev/null'
    in_chroot bash -c 'cd /root/dl/tmnf && wine TmNationsForever_Setup_Tmp.exe /VERYSILENT /SUPPRESSMSGBOXES \
        /NORESTART /SP- "/DIR=C:\\TmNationsForever" >/dev/null 2>&1; wineserver -w'
    [ -f "$CHROOT$GAME_DIR/TmForever.exe" ] || die "TMNF install failed"
    rm -rf "$CHROOT/root/dl/tmnf" "$CHROOT/root/dl/tmnf_setup.exe"
    finished game
fi

if step tminterface; then
    fetch "$TMI_URL" "$TMI_SHA" "$TMNF_ROOT/downloads/tminterface_setup.exe"
    cp "$TMNF_ROOT/downloads/tminterface_setup.exe" "$CHROOT/root/dl/"
    # NSIS: /D must be last and unquoted inside the argument.
    in_chroot bash -c 'cd /root/dl && wine tminterface_setup.exe /S "/D=C:\\TmNationsForever"; wineserver -w'
    [ -f "$CHROOT$GAME_DIR/TMInterface.exe" ] || die "TMInterface install failed"
    finished tminterface
fi

# The console overlay must start closed (it stalls rendering), and Discord presence off.
mkdir -p "$CHROOT$DOCS/TMInterface"
printf 'set discord_presence false\nset skip_map_load_screens true\ntoggle_console\n' \
    >"$CHROOT$DOCS/TMInterface/config.txt"

# Campaign A tracks, where TMInterface's "map" command can find them.
MAPS="$CHROOT$DOCS/TmForever/Tracks/Challenges/My Challenges"
mkdir -p "$MAPS"
cp "$CHROOT$GAME_DIR"/GameData/Tracks/Campaigns/Nations/White/*.Challenge.Gbx "$MAPS/"

if step profile; then
    # Start from a clean display and wineserver: launching in the ones the
    # installers used hung far more often.
    stop_game
    restart_xvfb
    # First launch asks about the network. Escape cancels, which quits the game.
    start_game
    sleep 45
    in_chroot xdotool key Escape
    sleep 10
    stop_game
    # Then: stay offline and create a local profile. No online account is used.
    profile_exists() { compgen -G "$CHROOT$DOCS/TmForever/Profiles/*.Profile.Gbx" >/dev/null; }
    # Injection occasionally hangs on "Please wait", so allow a few attempts.
    for attempt in 1 2 3 4 5; do
        log "creating the local profile (attempt $attempt)"
        start_game
        sleep 40
        for _ in $(seq 1 10); do
            profile_exists && break
            click_through_dialogs
            click 440 328 # "Create a profile": Ok
            sleep 5
        done
        profile_exists && break
        save_screenshot
        stop_game
    done
    profile_exists || die "no profile was created"
    sleep 10
    stop_game
    finished profile
fi

start_wine
if step python; then
    fetch "$PY_URL" "$PY_SHA" "$TMNF_ROOT/downloads/python.nupkg"
    cp "$TMNF_ROOT/downloads/python.nupkg" "$CHROOT/root/dl/"
    in_chroot bash -c 'cd /root/dl && rm -rf nupkg && unzip -q -d nupkg python.nupkg \
        && rm -rf /root/pfx/drive_c/Python311 && cp -r nupkg/tools /root/pfx/drive_c/Python311 && rm -rf nupkg'
    in_chroot bash -c 'wine "$0" -m ensurepip </dev/null 2>&1 | cat' "$PY" >/dev/null
    finished python
fi

pip_install() { # requirements files in scripts/tmnf_headless
    local file args=()
    for file in "$@"; do
        cp "$REPO_DIR/scripts/tmnf_headless/$file" "$CHROOT/root/dl/"
        args+=(-r "Z:\\root\\dl\\$file")
    done
    in_chroot env "${PIP_ENV[@]}" bash -o pipefail -c \
        'wine "$0" -m pip install --no-cache-dir "$@" </dev/null 2>&1 | cat' "$PY" "${args[@]}"
}

if step pip; then
    pip_install requirements-wine.txt
    finished pip
fi

if [ "$SB3" = 1 ] && step pip-sb3; then
    # Together with the base set, so that nothing there is moved.
    pip_install requirements-wine.txt requirements-wine-sb3.txt
    finished pip-sb3
fi

log "installed in $TMNF_ROOT"
