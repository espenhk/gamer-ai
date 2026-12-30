"""Tests for build_centerline.update_registry() (issue #14 multi-track support)."""

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from games.tmnf.tools import build_centerline
from games.tmnf.tools.build_centerline import TRACK_REGISTRY, update_registry


class TestUpdateRegistry(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.mkdtemp()
        self.registry_path = Path(self._tmp) / "registry.yaml"

    def tearDown(self):
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_creates_registry_when_absent(self):
        self.assertFalse(self.registry_path.exists())
        update_registry(self.registry_path, "a03", Path("tracks/a03_centerline.npy"), "replays/a03.Replay.Gbx")
        self.assertTrue(self.registry_path.exists())

    def test_entry_fields(self):
        update_registry(self.registry_path, "a03", Path("tracks/a03_centerline.npy"), "replays/a03.Replay.Gbx")
        data = yaml.safe_load(self.registry_path.read_text())
        entry = data["a03"]
        self.assertEqual(Path(entry["centerline_path"]).as_posix(), "tracks/a03_centerline.npy")
        self.assertEqual(Path(entry["source_replay"]).as_posix(), "replays/a03.Replay.Gbx")
        self.assertIn("default_par_time_s", entry)

    def test_upsert_overwrites_existing_track(self):
        update_registry(self.registry_path, "a03", Path("tracks/a03_old.npy"), "replays/old.Replay.Gbx")
        update_registry(self.registry_path, "a03", Path("tracks/a03_new.npy"), "replays/new.Replay.Gbx")
        data = yaml.safe_load(self.registry_path.read_text())
        self.assertEqual(Path(data["a03"]["centerline_path"]).as_posix(), "tracks/a03_new.npy")

    def test_upsert_preserves_other_tracks(self):
        update_registry(self.registry_path, "a03", Path("tracks/a03_centerline.npy"), "replays/a03.Replay.Gbx")
        update_registry(self.registry_path, "b05", Path("tracks/b05_centerline.npy"), "replays/b05.Replay.Gbx")
        data = yaml.safe_load(self.registry_path.read_text())
        self.assertIn("a03", data)
        self.assertIn("b05", data)
        self.assertEqual(Path(data["b05"]["centerline_path"]).as_posix(), "tracks/b05_centerline.npy")

    def test_multiple_tracks_sorted_keys(self):
        update_registry(self.registry_path, "z99", Path("tracks/z99.npy"), "replays/z99.Replay.Gbx")
        update_registry(self.registry_path, "a03", Path("tracks/a03.npy"), "replays/a03.Replay.Gbx")
        data = yaml.safe_load(self.registry_path.read_text())
        keys = list(data.keys())
        self.assertEqual(keys, sorted(keys))

    def test_upsert_keeps_the_par_time(self):
        shutil.copy(TRACK_REGISTRY, self.registry_path)
        update_registry(self.registry_path, "a03", Path("tracks/a03_new.npy"), "replays/new.Replay.Gbx")
        data = yaml.safe_load(self.registry_path.read_text())
        self.assertEqual(data["a03"]["default_par_time_s"], 30.0)


class TestMain(unittest.TestCase):
    """The script itself, adding a track to a copy of the shipped registry (issue #588)."""

    def test_registry_is_shipped_next_to_the_tracks(self):
        self.assertTrue(TRACK_REGISTRY.is_absolute())
        self.assertIn("a03", yaml.safe_load(TRACK_REGISTRY.read_text()))

    def test_adds_a_track_from_any_directory(self):
        before = yaml.safe_load(TRACK_REGISTRY.read_text())
        positions = np.array([[float(x), 0.0, 0.0] for x in range(20)], dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            registry = Path(tmp) / "registry.yaml"
            shutil.copy(TRACK_REGISTRY, registry)
            output = Path(tmp) / "b05_centerline.npy"
            argv = ["build_centerline", "b05.Replay.Gbx", "--output", str(output), "--track-name", "b05"]
            cwd = os.getcwd()
            os.chdir(tmp)  # no tracks/ directory here
            try:
                with (
                    patch.object(sys, "argv", argv),
                    patch.object(build_centerline, "TRACK_REGISTRY", registry),
                    patch.object(build_centerline, "extract_positions", return_value=positions),
                    patch.object(build_centerline.logging, "basicConfig"),
                ):
                    build_centerline.main()
            finally:
                os.chdir(cwd)
            after = yaml.safe_load(registry.read_text())
            self.assertTrue(output.exists())

        added = after.pop("b05")
        self.assertEqual(
            added,
            {"centerline_path": output.as_posix(), "default_par_time_s": None, "source_replay": "b05.Replay.Gbx"},
        )
        self.assertEqual(after, before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
