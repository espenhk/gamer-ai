"""scripts/sc2_headless/: the headless StarCraft II install (issue #711).

Nothing is downloaded or installed here: the script is only parsed and run up to
its licence check.
"""

from __future__ import annotations

import os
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
