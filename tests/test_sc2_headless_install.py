"""scripts/sc2_headless/: the headless StarCraft II install (issue #711).

Nothing is downloaded or installed here. Beyond the licence check, ``install.sh`` runs
in a temporary prefix with a PATH holding only stub ``curl``, ``unzip``, ``df``, ``uv``,
``apt-get`` and the few real tools it needs; the "archive" is a sparse file.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "scripts" / "sc2_headless"

bash = shutil.which("bash")
pytestmark = pytest.mark.skipif(bash is None or os.name == "nt", reason="needs a POSIX bash")


SC2_BYTES = 4115224017
ARCHIVE_KB = SC2_BYTES // 1024
PEAK_KB = 10 * 1024 * 1024
VENV_KB = 2 * 1024 * 1024
GAME_KB = 4800 * 1024

linux_x86 = pytest.mark.skipif(
    (platform.system(), platform.machine()) != ("Linux", "x86_64"), reason="install.sh runs on x86_64 Linux only"
)

# Tools the script and the stubs use, taken from the real system.
_REAL_TOOLS = [
    "awk",
    "cat",
    "chmod",
    "cp",
    "cut",
    "dirname",
    "du",
    "flock",
    "mkdir",
    "sleep",
    "stat",
    "tail",
    "touch",
    "truncate",
    "uname",
]

_STUBS = {
    # Whatever "rm" is here, run with the caller's PATH: some shells put a wrapper first on it.
    "rm": 'PATH="$CALLER_PATH" exec rm "$@"',
    "df": 'printf "Filesystem 1024-blocks Used Available\\nfake 0 0 %s\\n" "${FAKE_FREE_KB-99999999}"',
    "id": 'echo "${FAKE_UID:-1000}"',
    # Only the archive checks are faked; hashing requirements.txt is real.
    "sha256sum": '[ "$1" = -c ] && { cat >/dev/null; exit 0; }\nexec "$REAL_SHA256SUM" "$@"',
    "curl": """
echo "curl $*" >>"$CALLS"
while [ $# -gt 1 ]; do [ "$1" = -o ] && dest=$2; shift; done
if [ -n "${FAKE_REFUSE:-}" ] && [ "${dest##*/}" = mini_games.zip ]; then
    printf '000 403 %s' "$FAKE_REFUSE"
    exit 22
fi
truncate -s "$FAKE_BYTES" "$dest"
""",
    "unzip": """
echo "unzip $*" >>"$CALLS"
while [ $# -gt 1 ]; do [ "$1" = -d ] && dest=$2; shift; done
bin=$dest/StarCraftII/Versions/Base75689
mkdir -p "$bin" "$dest/StarCraftII/Maps/mini_games"
truncate -s 0 "$bin/SC2_x64"
cat "$FAKE_PARTIAL" >"$bin/data"
chmod +x "$bin/SC2_x64"
[ -z "${FAKE_UNPACK_KILLED:-}" ] || exit 137
[ -n "${FAKE_NO_MAPS:-}" ] && exit 0
for map in BuildMarines CollectMineralShards CollectMineralsAndGas DefeatRoaches \\
    DefeatZerglingsAndBanelings FindAndDefeatZerglings MoveToBeacon; do
    echo map >"$dest/StarCraftII/Maps/mini_games/$map.SC2Map"
done
""",
    "uv": """
echo "uv $*" >>"$CALLS"
[ "$1" = venv ] || exit 0
[ -z "${FAKE_UV_FAILS:-}" ] || exit 1
venv="${@: -1}"
mkdir -p "$venv/bin"
printf '#!%s\\nexit 0\\n' "$BASH" >"$venv/bin/python"
chmod +x "$venv/bin/python"
""",
}

_APT_GET = """
echo "apt-get $*" >>"$CALLS"
if [ "$1" = update ]; then exit "${FAKE_UPDATE_STATUS:-0}"; fi
cp "$STUB_STORE/${@: -1}" "$STUB_BIN/"
"""


class Sandbox:
    def __init__(self, root: Path, missing: tuple[str, ...] = (), apt: bool = False):
        self.prefix = root / "sc2"
        self.calls_file = root / "calls"
        bin_dir, store = root / "bin", root / "store"
        bin_dir.mkdir()
        store.mkdir()
        for tool in _REAL_TOOLS:
            (bin_dir / tool).symlink_to(shutil.which(tool))
        stubs = dict(_STUBS, **({"apt-get": _APT_GET} if apt else {}))
        for name, body in stubs.items():
            path = (store if name in missing else bin_dir) / name
            path.write_text(f"#!{bash}\n{body}\n", encoding="utf-8")
            path.chmod(0o755)
        partial = root / "partial"
        partial.write_bytes(b"x" * 1024 * 1024)
        self.env = {
            "PATH": str(bin_dir),
            "CALLER_PATH": os.environ["PATH"],
            "CALLS": str(self.calls_file),
            "STUB_BIN": str(bin_dir),
            "STUB_STORE": str(store),
            "REAL_SHA256SUM": shutil.which("sha256sum"),
            "FAKE_BYTES": str(SC2_BYTES),
            "FAKE_PARTIAL": str(partial),
        }

    def run(self, **env) -> subprocess.CompletedProcess:
        self.calls_file.write_text("", encoding="utf-8")
        return subprocess.run(
            [bash, str(SCRIPT_DIR / "install.sh"), "--prefix", str(self.prefix), "--accept-eula", "--no-smoke-test"],
            capture_output=True,
            text=True,
            env={**self.env, **{key: str(value) for key, value in env.items()}},
            timeout=60,
        )

    def calls(self) -> list[str]:
        return self.calls_file.read_text(encoding="utf-8").splitlines()


@linux_x86
def test_fresh_install_then_rerun_does_nothing(tmp_path):
    box = Sandbox(tmp_path)
    first = box.run()
    assert first.returncode == 0, first.stderr
    assert (box.prefix / "env.sh").is_file()
    assert not (box.prefix / "downloads" / "SC2.4.10.zip").exists()
    # No disk is needed for a complete install, and nothing is fetched or unpacked again.
    second = box.run(FAKE_FREE_KB=0)
    assert second.returncode == 0, second.stderr
    assert box.calls() == []
    assert "skip: StarCraft II" in second.stdout
    assert "skip: virtual environment" in second.stdout


@linux_x86
def test_rerun_after_interrupted_unpack_counts_the_partial_game(tmp_path):
    box = Sandbox(tmp_path)
    killed = box.run(FAKE_UNPACK_KILLED=1)
    assert killed.returncode != 0
    assert "unzip failed" in killed.stderr
    # Fits only if the 1 MiB the unpack left behind is subtracted as well as the archive.
    again = box.run(FAKE_FREE_KB=PEAK_KB - ARCHIVE_KB - 1000)
    assert again.returncode == 0, again.stderr
    # The killed unpack left an executable binary: only the missing stamp makes it unpack again.
    assert any(call.startswith("unzip") and "SC2.4.10.zip" in call for call in box.calls())
    assert not any(call.startswith("curl") for call in box.calls())
    assert (box.prefix / ".stamps" / "game").is_file()


@linux_x86
@pytest.mark.parametrize(
    ("game_kb", "needed_kb"),
    [
        (GAME_KB - 1024 * 1024, PEAK_KB - GAME_KB + 1024 * 1024),
        (GAME_KB, PEAK_KB - GAME_KB),
        # Extra files in the game folder are not credited beyond the game's size.
        (3 * GAME_KB, PEAK_KB - GAME_KB),
    ],
)
def test_disk_credit_for_a_partial_game_is_capped(tmp_path, game_kb, needed_kb):
    box = Sandbox(tmp_path)
    du = tmp_path / "bin" / "du"
    du.unlink()
    du.write_text(f"#!{bash}\nprintf '{game_kb}\\t%s\\n' \"$2\"\n", encoding="utf-8")
    du.chmod(0o755)
    (box.prefix / "StarCraftII").mkdir(parents=True)
    needed_kb = max(needed_kb, VENV_KB)
    refused = box.run(FAKE_FREE_KB=needed_kb - 1)
    assert "not enough disk" in refused.stderr
    assert f"{needed_kb // 1024} MB needed" in refused.stderr
    assert box.run(FAKE_FREE_KB=needed_kb).returncode == 0


@linux_x86
@pytest.mark.parametrize("printed", ["abc", "-", ""])
def test_disk_check_refuses_a_non_numeric_du(tmp_path, printed):
    box = Sandbox(tmp_path)
    du = tmp_path / "bin" / "du"
    du.unlink()
    du.write_text(f"#!{bash}\nprintf '%s\\t%s\\n' '{printed}' \"$2\"\n", encoding="utf-8")
    du.chmod(0o755)
    (box.prefix / "StarCraftII").mkdir(parents=True)
    result = box.run()
    assert result.returncode != 0
    assert f"du printed '{printed}'" in result.stderr
    assert box.calls() == []


@linux_x86
@pytest.mark.parametrize("printed", ["abc", "-", ""])
def test_disk_check_refuses_a_non_numeric_df(tmp_path, printed):
    box = Sandbox(tmp_path)
    result = box.run(FAKE_FREE_KB=printed)
    assert result.returncode != 0
    assert f"df printed '{printed}' as the free space" in result.stderr
    assert box.calls() == []


@linux_x86
def test_too_little_disk_downloads_nothing(tmp_path):
    box = Sandbox(tmp_path)
    result = box.run(FAKE_FREE_KB=PEAK_KB - 1)
    assert result.returncode != 0
    assert "not enough disk" in result.stderr
    assert box.calls() == []


@linux_x86
@pytest.mark.parametrize("update_status", [0, 100])
def test_apt_get_updates_once_before_installing_missing_tools(tmp_path, update_status):
    box = Sandbox(tmp_path, missing=("curl", "unzip"), apt=True)
    result = box.run(FAKE_UID=0, FAKE_UPDATE_STATUS=update_status)
    assert result.returncode == 0, result.stderr
    apt = [call for call in box.calls() if call.startswith("apt-get")]
    assert apt == [
        "apt-get update",
        "apt-get install -y --no-remove curl",
        "apt-get install -y --no-remove unzip",
    ]
    assert ("apt-get update failed" in result.stdout) == (update_status != 0)


@linux_x86
@pytest.mark.parametrize(("apt", "uid"), [(False, 0), (True, 1000)])
def test_missing_tool_without_apt_or_root_says_what_to_install(tmp_path, apt, uid):
    box = Sandbox(tmp_path, missing=("curl",), apt=apt)
    result = box.run(FAKE_UID=uid)
    assert result.returncode != 0
    assert "install the curl package" in result.stderr
    assert box.calls() == []


@linux_x86
def test_refused_github_redirect_names_both_hosts(tmp_path):
    box = Sandbox(tmp_path)
    result = box.run(FAKE_NO_MAPS=1, FAKE_REFUSE="https://release-assets.githubusercontent.com/x")
    assert result.returncode != 0
    assert "allow the host release-assets.githubusercontent.com" in result.stderr
    assert "from github.com to release-assets.githubusercontent.com: allow both" in result.stderr


@linux_x86
def test_failing_uv_names_the_python_download_hosts(tmp_path):
    result = Sandbox(tmp_path).run(FAKE_UV_FAILS=1)
    assert result.returncode != 0
    for host in ("releases.astral.sh", "github.com", "release-assets.githubusercontent.com"):
        assert host in result.stderr


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split("."))


def _pins() -> dict[str, tuple[int, ...]]:
    lines = (SCRIPT_DIR / "requirements.txt").read_text(encoding="utf-8").splitlines()
    pins = {}
    for line in lines:
        if line and not line.startswith("#"):
            match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([0-9.]+)", line)
            assert match, f"not an exact pin: {line!r}"
            pins[match[1].lower()] = _version(match[2])
    return pins


@pytest.mark.parametrize("name", ["install.sh", "env.sh"])
def test_script_parses(name):
    subprocess.run([bash, "-n", str(SCRIPT_DIR / name)], check=True)


@pytest.mark.parametrize("accept", [None, "0"])
def test_refuses_without_licence_acceptance(tmp_path, accept):
    env = {key: value for key, value in os.environ.items() if key != "SC2_ACCEPT_EULA"}
    if accept is not None:
        env["SC2_ACCEPT_EULA"] = accept
    prefix = tmp_path / "sc2"
    result = subprocess.run(
        [bash, str(SCRIPT_DIR / "install.sh"), "--prefix", str(prefix)],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert result.returncode != 0
    assert "AI_AND_MACHINE_LEARNING_LICENSE" in result.stderr
    assert "--accept-eula" in result.stderr
    assert not prefix.exists()


def test_env_sh_fails_without_an_install(tmp_path):
    result = subprocess.run(
        [bash, "-c", 'source "$1"', "bash", str(SCRIPT_DIR / "env.sh")],
        capture_output=True,
        text=True,
        env={**os.environ, "SC2_HEADLESS_PREFIX": str(tmp_path)},
    )
    assert result.returncode != 0
    assert "install.sh" in result.stderr


def test_pins_satisfy_the_poetry_groups():
    poetry = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["poetry"]
    wanted = [poetry["dependencies"], poetry["group"]["sc2"]["dependencies"]]
    pins = _pins()
    for dependencies in wanted:
        for name, constraint in dependencies.items():
            if name == "python":
                continue
            assert name in pins, f"{name} is not pinned"
            for clause in constraint.split(","):
                op, bound = re.fullmatch(r"(>=|<)([0-9.]+)", clause.strip()).groups()
                ok = pins[name] >= _version(bound) if op == ">=" else pins[name] < _version(bound)
                assert ok, f"{name} pin {pins[name]} does not satisfy {clause}"
