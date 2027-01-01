"""SC2Client's hardcoded PySC2 names and columns against the installed PySC2 (issues #633, #634, #644).

CI's test job has no PySC2 and skips this file; the Integration Tests ``sc2`` job runs it.
"""

import pytest

import games.sc2  # noqa: F401  (patches random.shuffle, so before pysc2 on Python 3.11)
from games.sc2 import client

features = pytest.importorskip("pysc2.lib.features")
units = pytest.importorskip("pysc2.lib.units")


def _unit_names() -> set[str]:
    return {m.name for race in (units.Terran, units.Protoss, units.Zerg, units.Neutral) for m in race}


def test_attack_range_table_uses_pysc2_unit_names():
    assert not set(client._UNIT_ATTACK_RANGE_GU) - _unit_names()
    assert len(client.SC2Client._build_attack_range_lookup()) == len(client._UNIT_ATTACK_RANGE_GU)


def test_immobile_names_are_pysc2_unit_names():
    assert not client._IMMOBILE_NAMES - _unit_names()


def test_unit_columns_are_pysc2s():
    columns = {name: value for name, value in vars(client._FU).items() if not name.startswith("_")}
    assert columns == {name: int(features.FeatureUnit[name]) for name in columns}
