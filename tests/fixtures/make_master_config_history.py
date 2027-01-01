"""Write ``master_config_history.json.xz``: every version of every game's master ``training_params.yaml``.

``main.py`` copies the master config into an experiment, so each of these is a file an old folder
can hold.  CI checks out one commit, hence the fixture.  Run from a full clone, with the pull request
heads too, since a version may only ever have lived on a branch::

    git fetch origin '+refs/pull/*/head:refs/remotes/pr/*'
    python tests/fixtures/make_master_config_history.py [ref]   # default --all
"""

from __future__ import annotations

import json
import lzma
import subprocess
import sys
from pathlib import Path

#: Also where the configs lived before: ``config/`` was TMNF's, ``games/assetto/`` Assetto Corsa's.
PATHS = ("games/*/config/training_params.yaml", "config/training_params.yaml")


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def main(ref: str = "--all") -> None:
    versions: dict[tuple[str, str], str] = {}
    commit = ""
    for line in _git("log", ref, "--full-history", "--format=@%H", "--name-only", "--", *PATHS).splitlines():
        if line.startswith("@"):
            commit = line[1:]
        elif line and "_template" not in line:
            try:
                versions.setdefault((line, _git("show", f"{commit}:{line}")), commit)
            except subprocess.CalledProcessError:
                continue  # deleted by this commit
    rows = [{"path": path, "commit": commit[:8], "text": text} for (path, text), commit in versions.items()]
    rows.sort(key=lambda r: (r["path"], r["commit"]))
    target = Path(__file__).with_name("master_config_history.json.xz")
    target.write_bytes(lzma.compress(json.dumps(rows).encode(), preset=9))
    print(f"{len(rows)} versions -> {target} ({target.stat().st_size} bytes)")


if __name__ == "__main__":
    main(*sys.argv[1:])
