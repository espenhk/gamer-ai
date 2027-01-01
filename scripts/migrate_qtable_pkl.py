"""One-off converter: legacy ``*_qtable.pkl`` -> pickle-free ``*_qtable.npz``.

Unpickling executes arbitrary code, so run this only on files you produced
yourself or fully trust. Framework policies no longer read ``.pkl`` Q-tables,
and they refuse the converted file too: its states were formed another way
(see "How states are formed" in docs/policies/hyperparameters.md). The
conversion is only for inspecting an old table.

    python scripts/migrate_qtable_pkl.py experiments/<track>/<name>/policy_weights_qtable.pkl
"""

from __future__ import annotations

import argparse
import pathlib
import pickle
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


from framework.policies import save_qtable_npz


def migrate(pkl_path: pathlib.Path) -> pathlib.Path:
    with open(pkl_path, "rb") as f:
        q_table, n_sa, n_s = pickle.load(f)
    n_actions = len(next(iter(q_table.values()))) if q_table else 0
    out = pkl_path.with_suffix(".npz")
    save_qtable_npz(str(out), q_table, n_sa, n_s, n_actions)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pkl", nargs="+", type=pathlib.Path, help="legacy *_qtable.pkl file(s)")
    for p in ap.parse_args().pkl:
        print(f"{p} -> {migrate(p)}")


if __name__ == "__main__":
    main()
