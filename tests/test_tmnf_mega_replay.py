"""Tests for the TMNF mega-replay tooling (games/tmnf/tools)."""

import csv
import io
import json
import shutil
import struct
import zipfile
from pathlib import Path

import pytest

from games.tmnf.tools import ghost_batch, lzo1x, mega_replay, skins
from games.tmnf.tools.episodes import Episode, collect_episodes, gradient_colour, select_episodes
from games.tmnf.tools.gbx_replay import CHUNK_SKIN, GbxError, parse_replay, read_replay_info

REPLAYS = Path(__file__).resolve().parents[1] / "games" / "tmnf" / "replays"
FIXTURE = REPLAYS / "a03_centerline.Replay.Gbx"
OTHER_MAP = REPLAYS / "a01_race_centerline.Gbx"


def _body(data: bytes) -> bytes:
    offset = 17 + struct.unpack_from("<I", data, 13)[0] + 8
    size, compressed = struct.unpack_from("<II", data, offset)
    return lzo1x.decompress(data[offset + 8 : offset + 8 + compressed], size)


def _copies(directory: Path, n: int) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for i in range(1, n + 1):
        shutil.copy(FIXTURE, directory / f"ep_{i}.Replay.Gbx")
    return directory


@pytest.mark.parametrize("path", sorted(REPLAYS.glob("*.Gbx")), ids=lambda p: p.name)
def test_unmodified_rewrite_keeps_the_body_byte_exact(path):
    data = path.read_bytes()
    replay = parse_replay(data)
    assert replay.body() == _body(data)
    rewritten = parse_replay(replay.to_bytes())
    assert rewritten.body() == replay.body()
    assert rewritten.user_data == replay.user_data
    assert read_replay_info(path) == (replay.map_uid, replay.ghosts[0].race_time_ms)


@pytest.mark.parametrize("size", [0, 1, 3, 4, 237, 238, 239, 273, 528, 529, 70_000])
def test_literal_lzo_round_trip(size):
    data = bytes(i % 251 for i in range(size))
    assert lzo1x.decompress(lzo1x.compress_literal(data), size) == data


def test_decompress_matches_python_lzo():
    lzo = pytest.importorskip("lzo")
    data = _body(FIXTURE.read_bytes()) * 4 + bytes(5000)
    for level in (1, 9):
        assert lzo1x.decompress(lzo.compress(data, level, False), len(data)) == data


def test_decompress_rejects_truncated_input():
    with pytest.raises(ValueError, match="corrupt LZO"):
        lzo1x.decompress(lzo1x.compress_literal(b"abcdef" * 100)[:20], 600)


def test_merge_copies_sets_per_ghost_metadata(tmp_path):
    out = mega_replay.build(_copies(tmp_path / "in", 5), tmp_path / "out", cars=0)
    merged = parse_replay(out.read_bytes())
    source = parse_replay(FIXTURE.read_bytes()).ghosts[0]

    assert len(merged.ghosts) == 5
    assert merged.map_uid == "mWxQhvvPOoNfPaq18j3dokLqyO7"
    colours = [gradient_colour(i, 1, 5, mega_replay.DEFAULT_COLOURS) for i in range(1, 6)]
    for number, (ghost, rgb) in enumerate(zip(merged.ghosts, colours, strict=True), start=1):
        paths, nickname, avatar = ghost.skin()
        assert paths == [skins.skin_reference(rgb)]
        assert nickname.endswith(f"#{number}")
        assert avatar == source.skin()[2]
        assert ghost.race_time_ms == source.race_time_ms
        assert struct.unpack("<fff", ghost.chunk(0x03092009).parts[0]) == pytest.approx([c / 255 for c in rgb])
        # Sample data, checkpoints and inputs are carried over untouched.
        for chunk_id in (0x0303F005, 0x0309200B, 0x03092019):
            assert ghost.chunk(chunk_id).parts == source.chunk(chunk_id).parts
    assert (colours[0], colours[-1]) == ((255, 0, 0), (0, 255, 0))
    # Lookback strings are shared between ghosts, so each is stored once.
    assert merged.body().count(struct.pack("<I", 10) + b"StadiumCar") == 1
    assert merged.body().count(struct.pack("<I", 18) + b"_FakeIsRaceRunning") == 1

    for rgb in set(colours):
        archive = tmp_path / "out" / "Skins" / "Vehicles" / "StadiumCar" / skins.skin_file_name(rgb)
        assert archive.is_file()
    with open(tmp_path / "out" / "mega_replay_cars.csv", encoding="utf-8", newline="") as f:
        assert [row["episode"] for row in csv.DictReader(f)] == ["1", "2", "3", "4", "5"]


def test_merge_can_keep_original_skins_and_nicknames(tmp_path):
    out = mega_replay.build(_copies(tmp_path / "in", 2), tmp_path / "out", use_skins=False, rename=False)
    source = parse_replay(FIXTURE.read_bytes()).ghosts[0]
    for ghost in parse_replay(out.read_bytes()).ghosts:
        assert ghost.chunk(CHUNK_SKIN).parts == source.chunk(CHUNK_SKIN).parts
    assert not (tmp_path / "out" / "Skins").exists()


def test_mixing_maps_is_rejected(tmp_path):
    source = _copies(tmp_path / "in", 2)
    shutil.copy(OTHER_MAP, source / "ep_3.Replay.Gbx")
    with pytest.raises(GbxError, match="different map"):
        mega_replay.build(source, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_cli_exits_nonzero_without_replays(tmp_path):
    with pytest.raises(SystemExit):
        mega_replay.main([str(tmp_path), "--output", str(tmp_path / "out")])


def test_non_replay_input_is_rejected():
    with pytest.raises(GbxError):
        parse_replay(b"not a gbx file at all")


def test_merged_replay_is_readable_by_pygbx(tmp_path):
    pygbx = pytest.importorskip("pygbx")
    out = mega_replay.build(_copies(tmp_path / "in", 4), tmp_path / "out", cars=0)
    ghosts = pygbx.Gbx(str(out)).get_classes_by_ids([pygbx.GbxType.CTN_GHOST])
    assert [g.race_time for g in ghosts] == [23850] * 4
    assert [len(g.records) for g in ghosts] == [250] * 4
    assert [g.cp_times for g in ghosts] == [[11110, 23850]] * 4
    assert ghosts[0].light_trail_color.as_array() == [1.0, 0.0, 0.0]
    assert ghosts[-1].light_trail_color.as_array() == [0.0, 1.0, 0.0]


def test_skin_zip_holds_solid_dds_textures():
    with zipfile.ZipFile(io.BytesIO(skins.skin_zip((255, 0, 0)))) as archive:
        assert archive.namelist() == ["Diffuse.dds", "Icon.dds"]
        diffuse = archive.read("Diffuse.dds")
    magic, header_size, _, height, width, _, _, mipmaps = struct.unpack_from("<4s7I", diffuse)
    assert (magic, header_size, height, width, mipmaps) == (b"DDS ", 124, 256, 256, 9)
    assert diffuse[84:88] == b"DXT5"
    blocks = sum(max(1, (256 >> i) // 4) ** 2 for i in range(9))
    assert len(diffuse) == 128 + 16 * blocks
    assert struct.unpack_from("<HH", diffuse, 128 + 8) == (0xF800, 0xF800)  # RGB565 red
    assert skins.skin_zip((255, 0, 0)) == skins.skin_zip((255, 0, 0))


def _episodes(rewards):
    return [Episode(i, Path(f"ep_{i}"), reward=r) for i, r in enumerate(rewards, start=1)]


def test_selection_evenly_keeps_first_and_last():
    chosen = select_episodes(_episodes([0.0] * 101), 5)
    assert [e.episode for e in chosen] == [1, 26, 51, 76, 101]
    assert [e.episode for e in select_episodes(_episodes([0.0] * 3), 1)] == [3]


def test_selection_improvements_uses_reward_then_manifest_flag():
    rewards = [1.0, 0.5, 2.0, 2.0, 3.0]
    assert [e.episode for e in select_episodes(_episodes(rewards), 0, "improvements")] == [1, 3, 5]
    flagged = [Episode(i, Path(f"ep_{i}"), improved=i == 2) for i in range(1, 4)]
    assert [e.episode for e in select_episodes(flagged, 0, "improvements")] == [2]


def test_selection_improvements_falls_back_to_finished_race_times():
    episodes = [
        Episode(1, Path("a"), time_ms=30_000),
        Episode(2, Path("b"), time_ms=10_000, finished=False),
        Episode(3, Path("c"), time_ms=31_000),
        Episode(4, Path("d"), time_ms=29_000),
    ]
    assert [e.episode for e in select_episodes(episodes, 0, "improvements")] == [1, 4]


def test_gradient_is_quantised():
    assert len({gradient_colour(i, 0, 999, 8) for i in range(1000)}) == 8
    assert gradient_colour(7, 7, 7, 8) == (0, 255, 0)


def test_episode_numbers_come_from_manifest_then_file_name():
    files = [Path("run_10.Replay.Gbx"), Path("run_2.Replay.Gbx")]
    assert [e.episode for e in collect_episodes(files, {})] == [2, 10]
    manifest = {"run_10.Replay.Gbx": {"episode": 1, "reward": 4.0}}
    assert [(e.episode, e.reward) for e in collect_episodes(files, manifest)] == [(1, 4.0), (2, None)]
    unnumbered = [Path("b.Replay.Gbx"), Path("a.Replay.Gbx")]
    assert [e.path.name for e in collect_episodes(unnumbered, {})] == ["a.Replay.Gbx", "b.Replay.Gbx"]


def test_script_end_reads_every_time_format():
    text = "0 press up\n# 99.00 ignored\n1.20-1:02.34 press left; 500 steer 100 # 900000\n"
    assert ghost_batch.script_end_ms(text) == 62_340


def test_ghost_batch_queues_selected_scripts(tmp_path):
    source = tmp_path / "scripts"
    source.mkdir()
    for i in range(1, 4):
        (source / f"ep_{i}.txt").write_text(f"0 press up\n{i}000 rel up\n", encoding="utf-8")
    (source / "episodes.json").write_text(
        json.dumps({"episodes": [{"episode": 3, "script": "ep_3.txt", "reward": 9.0, "end_time_ms": 4200}]}),
        encoding="utf-8",
    )
    ghost_batch.prepare(source, tmp_path / "tmi", tmp_path / "ghosts", cars=2)

    plugin = (tmp_path / "tmi" / "Plugins" / "MegaGhostBatch.as").read_text(encoding="utf-8")
    assert 'g_scripts = {"mega_00000001.txt", "mega_00000003.txt"};' in plugin
    assert "g_endTimes = {2000, 4200};" in plugin
    assert (tmp_path / "tmi" / "Scripts" / "mega_00000003.txt").is_file()
    manifest = json.loads((tmp_path / "ghosts" / "ghosts_manifest.json").read_text(encoding="utf-8"))
    assert [(e["episode"], e["file"]) for e in manifest["episodes"]] == [
        (1, "mega_00000001.Replay.Gbx"),
        (3, "mega_00000003.Replay.Gbx"),
    ]
