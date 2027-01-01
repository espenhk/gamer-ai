"""The weight-count / CMA-ES memory table of games/sc2/README.md matches the code (issue #695).

Nothing here builds a CMA-ES distribution: the figures are computed from the
observation presets, the function subsets and the framework's memory estimate.
"""

from __future__ import annotations

from pathlib import Path

from framework.cmaes import _full_covariance_bytes
from games.sc2.actions import FN_SUBSET_PRESETS, resolve_fn_subset
from games.sc2.adapter import _get_obs_spec
from games.sc2.obs_spec import _PRESETS
from games.sc2.sc2_policies import SC2MultiHeadLinearPolicy

_README = Path(__file__).resolve().parents[1] / "games" / "sc2" / "README.md"
_SUBSETS = ["all", *FN_SUBSET_PRESETS]


def _size(n_bytes: int) -> str:
    for unit, scale in (("TiB", 2**40), ("GiB", 2**30), ("MiB", 2**20)):
        if n_bytes >= scale:
            value = n_bytes / scale
            return f"{value:,.0f} {unit}" if value >= 10 else f"{value:.1f} {unit}"
    return "<1 MiB"


def _cell(preset: str, belief: bool, subset: str) -> str:
    spec = _get_obs_spec("DefeatRoaches", preset, belief)
    try:
        n = len(SC2MultiHeadLinearPolicy(spec, fn_ids=resolve_fn_subset(subset)).to_flat())
    except ValueError:  # the subset needs inputs this preset does not have
        return "—"
    return f"{n:,} / {_size(_full_covariance_bytes(n))}"


def _table() -> str:
    header = ["`obs_spec_preset`", "Belief", "Inputs", *(f"`{s}`" for s in _SUBSETS)]
    rows = [header, ["---", "---", "---:", *["---:"] * len(_SUBSETS)]]
    for belief in (False, True):
        for preset in _PRESETS:
            dim = _get_obs_spec("DefeatRoaches", preset, belief).dim
            rows.append(
                [f"`{preset}`", "on" if belief else "off", f"{dim:,}", *(_cell(preset, belief, s) for s in _SUBSETS)]
            )
    return "".join(f"| {' | '.join(row)} |\n" for row in rows)


def test_readme_table_matches_the_code():
    expected = _table()
    assert expected in _README.read_text(encoding="utf-8"), f"games/sc2/README.md needs this table:\n{expected}"
