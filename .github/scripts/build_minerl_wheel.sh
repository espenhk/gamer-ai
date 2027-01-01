#!/usr/bin/env bash
# Build the patched minerl wheel into <output dir>; used by the minerl-smoke CI job.
#
# The job caches the wheel under a key that hashes this file, so any change here
# rebuilds it; the job's schedule also rebuilds it once a month.  Needs Java 8 and pip<24.1 / setuptools<66 / wheel<0.40.
#
# The Gradle build downloads jars from outside hosts (maven.minecraftforge.net
# among others), so a build that fails on a download is retried after a delay.
set -euo pipefail

VERSION=0.4.4
SHA256=8cdaefade9eac20177044cb87c009fe5b539ef7dd74c59f4103a8b161ae19580
# Seconds to wait before each retry; one retry per entry.
RETRY_DELAYS="${MINERL_RETRY_DELAYS-60 180}"
# Only the artifact forms of "Could not find" / "Could not get": Gradle also says
# "Could not find method ..." and "Could not get unknown property ..." when the
# recipe itself is broken.
DOWNLOAD_FAILURE='Could not (resolve|download|GET|HEAD) |Could not get resource '
DOWNLOAD_FAILURE+='|Could not find [^ ]+\.(jar|pom|zip)|Could not find [^ :]+:[^ :]+'
DOWNLOAD_FAILURE+='|UnknownHostException|java\.net\.[A-Za-z]*Exception'
DOWNLOAD_FAILURE+='|Server returned HTTP response code|SSLHandshakeException|Received status code [0-9]'
DOWNLOAD_FAILURE+='|Connection (timed out|reset|refused)|Read timed out'

out="${1:?usage: build_minerl_wheel.sh <output dir>}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

pip download "minerl==$VERSION" --no-deps --no-binary :all: --no-build-isolation -d "$work/src"
echo "$SHA256  $work/src/minerl-$VERSION.tar.gz" | sha256sum -c -
tar xzf "$work/src/minerl-$VERSION.tar.gz" -C "$work"

# The sdist's Gradle build pins com.github.SpongePowered:MixinGradle:dcfaf61,
# which no configured repository serves any more.
G="$work/minerl-$VERSION/minerl/Malmo/Minecraft/build.gradle"
sed -i "s#com.github.SpongePowered:MixinGradle:dcfaf61#org.spongepowered:mixingradle:0.6-SNAPSHOT#" "$G"
sed -i "0,/maven { url 'https:\/\/jitpack.io' }/s##maven { url 'https://jitpack.io' }\n        maven { url 'https://repo.spongepowered.org/maven' }#" "$G"
grep -n -i -B1 -A1 "spongepowered" "$G" | sed -n '1,20p'

read -r -a delays <<< "$RETRY_DELAYS"
attempts=$((${#delays[@]} + 1))
log="$work/build.log"
for ((attempt = 1; attempt <= attempts; attempt++)); do
    echo "Building the minerl $VERSION wheel (attempt $attempt of $attempts)"
    if pip wheel "$work/minerl-$VERSION" --no-deps -w "$work/wheel" 2>&1 | tee "$log"; then
        break
    fi
    if ! grep -qE "$DOWNLOAD_FAILURE" "$log"; then
        echo "::error title=MineRL wheel build failed::The build failed and its log shows no download error. See the output above."
        exit 1
    fi
    echo "Download errors in attempt $attempt:"
    # Not "| head": it would exit early, grep would die of SIGPIPE, and pipefail
    # with "set -e" would stop the script here instead of retrying.
    grep -E -A3 "$DOWNLOAD_FAILURE" "$log" | sed -n '1,30p'
    if ((attempt == attempts)); then
        echo "::error title=MineRL build could not download a dependency::All $attempts attempts failed fetching files from an outside host (URLs above). The smoke test did not run; re-run the job once the host is back."
        exit 1
    fi
    delay="${delays[attempt - 1]}"
    echo "Retrying in ${delay}s"
    sleep "$delay"
done

# Without the fat jar the client would fall back to a Gradle build at run time;
# never hand such a wheel to the cache.
jar=Malmo/Minecraft/build/libs/MalmoMod-0.37.0-fat.jar
python - "$work"/wheel/minerl-*.whl "$jar" <<'EOF'
import sys
import zipfile

wheel, jar = sys.argv[1:]
if not any(name.endswith(jar) for name in zipfile.ZipFile(wheel).namelist()):
    sys.exit(f"{wheel} does not contain {jar}")
EOF
mkdir -p "$out"
mv "$work"/wheel/minerl-*.whl "$out/"
