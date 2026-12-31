"""Failure classification of ``.github/scripts/build_minerl_wheel.sh``.

The script runs for real with stand-in ``pip`` and ``sha256sum`` commands, so no
download or Gradle build happens: the stand-in ``pip wheel`` prints a given log
and fails.  The download excerpts are copied from failed ``minerl-smoke`` jobs.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / ".github" / "scripts" / "build_minerl_wheel.sh"

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("bash"), reason="the script runs on the Linux CI runner only"
)

_HOST = "https://maven.minecraftforge.net"

DOWNLOAD_LOGS = {
    # job 164057761683
    "find_jar": "   > Could not find trove.jar (trove:trove:1.0.2).",
    # job 163296385925
    "resolve_and_get": (
        "   > Could not resolve net.minecraftforge:forge:1.11.2-13.20.1.2588.\n"
        f"      > Could not get resource '{_HOST}/net/minecraftforge/forge/forge.pom'.\n"
        f"         > Could not GET '{_HOST}/net/minecraftforge/forge/forge.pom'.\n"
        "            > Read timed out"
    ),
    # job 164001525530
    "download": "   > Could not download scala-compiler.jar (org.scala-lang:scala-compiler:2.11.1)",
    # job 164011060884
    "head": f"         > Could not HEAD '{_HOST}/commons-codec/commons-codec/1.6/commons-codec-1.6.pom'.",
    "find_coordinate": "   > Could not find com.nothome:javaxdelta:2.0.1.",
    "unknown_host": 'Exception in thread "main" java.net.UnknownHostException: services.gradle.org',
}

RECIPE_LOGS = {
    "missing_method": "> Could not find method mixin() for arguments [...] on root project",
    "unknown_property": "> Could not get unknown property 'reobf' for root project",
    "javac": "MalmoMod.java:12: error: cannot find symbol",
}

_PIP = """#!/usr/bin/env bash
if [ "$1" = download ]; then
    dest="${@: -1}"
    src="$(mktemp -d)"
    mkdir -p "$src/minerl-0.4.4/minerl/Malmo/Minecraft" "$dest"
    echo "        maven { url 'https://jitpack.io' }" > "$src/minerl-0.4.4/minerl/Malmo/Minecraft/build.gradle"
    tar czf "$dest/minerl-0.4.4.tar.gz" -C "$src" minerl-0.4.4
    rm -rf "$src"
    exit 0
fi
cat "$FAKE_BUILD_LOG"
exit 1
"""


def _run(tmp_path: Path, log: str) -> tuple[int, int, str]:
    """Run the script against a failing build; return (exit code, attempts, output)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (("pip", _PIP), ("sha256sum", "#!/usr/bin/env bash\ncat > /dev/null\n")):
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    log_file = tmp_path / "build.log"
    log_file.write_text(log + "\n")
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "FAKE_BUILD_LOG": str(log_file),
        "MINERL_RETRY_DELAYS": "0 0",
    }
    res = subprocess.run(
        ["bash", str(SCRIPT), str(tmp_path / "out")], env=env, capture_output=True, text=True, timeout=60
    )
    return res.returncode, res.stdout.count("Building the minerl"), res.stdout


@pytest.mark.parametrize("log", DOWNLOAD_LOGS.values(), ids=DOWNLOAD_LOGS)
def test_download_failure_is_retried_and_named(tmp_path, log):
    code, attempts, out = _run(tmp_path, log)
    assert (code, attempts) == (1, 3), out
    assert "::error title=MineRL build could not download a dependency" in out


@pytest.mark.parametrize("log", RECIPE_LOGS.values(), ids=RECIPE_LOGS)
def test_recipe_failure_stops_at_once(tmp_path, log):
    code, attempts, out = _run(tmp_path, log)
    assert (code, attempts) == (1, 1), out
    assert "::error title=MineRL wheel build failed" in out


def test_wide_outage_still_retries_and_reports(tmp_path):
    """A long list of failures must not end the script with SIGPIPE (exit 141)."""
    log = "\n".join(
        f"   > Could not resolve com.example:dependency-{i}:1.0.\n"
        f"      > Could not get resource '{_HOST}/com/example/dependency-{i}.pom'.\n"
        "         > Read timed out"
        for i in range(400)
    )
    code, attempts, out = _run(tmp_path, log)
    assert (code, attempts) == (1, 3), out[-2000:]
    assert "::error title=MineRL build could not download a dependency" in out
