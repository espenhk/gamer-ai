# Source this to use a headless SC2 install made by install.sh:
#   source scripts/sc2_headless/env.sh
#   "$SC2_PYTHON" scripts/long_run.py myrun --game sc2 --max-minutes 50
# Set SC2_HEADLESS_PREFIX first if install.sh was given another --prefix.
# shellcheck shell=bash
_sc2_env="${SC2_HEADLESS_PREFIX:-/opt/sc2-headless}/env.sh"
if [ -f "$_sc2_env" ]; then
    # shellcheck source=/dev/null
    . "$_sc2_env"
    unset _sc2_env
else
    echo "sc2_headless: $_sc2_env not found; run scripts/sc2_headless/install.sh first" >&2
    unset _sc2_env
    return 1 2>/dev/null || exit 1
fi
