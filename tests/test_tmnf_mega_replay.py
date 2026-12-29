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
from games.tmnf.tools.gbx_replay import CHUNK_SKIN, Chunk, GbxError, Id, parse_replay, read_replay_info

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


@pytest.mark.parametrize("rename", [True, False])
def test_later_ghosts_back_reference_the_shared_lookback_table(tmp_path, rename):
    out = mega_replay.build(_copies(tmp_path / "in", 2), tmp_path / "out", rename=rename)
    merged = parse_replay(out.read_bytes())
    ghosts = merged.body()[len(merged.prefix) :]

    def second(chunk_id: int, words: int) -> tuple:
        start = ghosts.index(struct.pack("<I", chunk_id), ghosts.index(struct.pack("<I", chunk_id)) + 4) + 4
        return struct.unpack_from(f"<{words}I", ghosts, start)

    # Table after the first ghost, 1-based: uid (1), nickname (2), StadiumCar (3),
    # Vehicles (4), Nadeo (5), then the five input names (6-10).
    assert second(0x0309200E, 1) == (0x80000001,)
    assert second(0x03092018, 3) == (0x40000003, 0x40000004, 0x40000005)
    if not rename:
        assert second(0x03092015, 1) == (0x40000002,)


def _one_map_replays(directory: Path) -> list[Path]:
    """Every fixture's ghost, moved onto the a03 header and map (different uids and input tables)."""
    directory.mkdir(parents=True)
    sources = sorted(REPLAYS.glob("*.Gbx"))
    for number, path in enumerate(sources, start=1):
        replay = parse_replay(FIXTURE.read_bytes())
        replay.ghosts = parse_replay(path.read_bytes()).ghosts
        (directory / f"ep_{number}.Replay.Gbx").write_bytes(replay.to_bytes())
    return sources


def _ids(ghost, chunk_id: int) -> list[str]:
    return [part.text for part in ghost.chunk(chunk_id).parts if isinstance(part, Id)]


def test_merge_of_differing_ghosts_keeps_each_ghosts_strings(tmp_path):
    sources = _one_map_replays(tmp_path / "in")
    out = mega_replay.build(tmp_path / "in", tmp_path / "out", cars=0)
    merged = parse_replay(out.read_bytes()).ghosts
    originals = [parse_replay(p.read_bytes()).ghosts[0] for p in sources]

    assert len({_ids(g, 0x0309200E)[0] for g in originals}) == len(sources)
    for ghost, original in zip(merged, originals, strict=True):
        assert _ids(ghost, 0x0309200E) == _ids(original, 0x0309200E)
        assert _ids(ghost, 0x03092019) == _ids(original, 0x03092019)


def test_skippable_chunk_that_could_hold_strings_is_rejected():
    replay = parse_replay(FIXTURE.read_bytes())
    replay.ghosts[0].chunks.append(Chunk(0x03092FFF, True, [b"\x00" * 4]))
    with pytest.raises(GbxError, match="0x03092FFF"):
        parse_replay(replay.to_bytes())


def test_competition_patch_chunk_is_carried_over():
    replay = parse_replay(FIXTURE.read_bytes())
    payload = struct.pack("<I", 3) + b"abc"
    replay.ghosts[0].chunks.append(Chunk(0x0304F001, True, [payload]))
    assert parse_replay(replay.to_bytes()).ghosts[0].chunk(0x0304F001).parts == [payload]


def test_unreadable_replay_is_named(tmp_path):
    source = _copies(tmp_path / "in", 2)
    (source / "ep_2.Replay.Gbx").write_bytes(FIXTURE.read_bytes()[:400])
    with pytest.raises(GbxError, match=r"ep_2\.Replay\.Gbx"):
        mega_replay.build(source, tmp_path / "out")
    # Improvements mode reads only the header first, so break that too.
    (source / "ep_2.Replay.Gbx").write_bytes(FIXTURE.read_bytes()[:40])
    with pytest.raises(GbxError, match=r"ep_2\.Replay\.Gbx"):
        mega_replay.build(source, tmp_path / "out", select="improvements")


@pytest.mark.parametrize("colours", [1, 0, -3])
def test_fewer_than_two_colours_is_rejected(tmp_path, colours):
    with pytest.raises(ValueError, match="colours"):
        mega_replay.build(_copies(tmp_path / "in", 2), tmp_path / "out", colours=colours)


def test_improvements_needs_flags_or_rewards_in_a_manifest(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for i in range(1, 4):
        (scripts / f"ep_{i}.txt").write_text("0 press up\n", encoding="utf-8")
    ghosts = tmp_path / "ghosts"
    ghost_batch.prepare(scripts, tmp_path / "tmi", ghosts)
    for i in range(1, 4):
        shutil.copy(FIXTURE, ghosts / f"mega_{i:08d}.Replay.Gbx")
    with pytest.raises(ValueError, match="'improved' or 'reward'"):
        mega_replay.build(ghosts, tmp_path / "out", select="improvements")
    assert mega_replay.build(ghosts, tmp_path / "out").is_file()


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

    def read(path):
        return pygbx.Gbx(str(path)).get_classes_by_ids([pygbx.GbxType.CTN_GHOST])

    sources = _one_map_replays(tmp_path / "in")
    ghosts = read(mega_replay.build(tmp_path / "in", tmp_path / "out", cars=0))
    originals = [read(p)[0] for p in sources]
    assert len(ghosts) == len(originals)
    for ghost, original in zip(ghosts, originals, strict=True):
        for name in ("uid", "login", "race_time", "cp_times", "control_names"):
            assert getattr(ghost, name) == getattr(original, name), name
        assert len(ghost.records) == len(original.records)
        assert [(e.time, e.event_name, e.enabled) for e in ghost.control_entries] == [
            (e.time, e.event_name, e.enabled) for e in original.control_entries
        ]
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


def test_ghost_batch_gives_finished_runs_time_to_reach_the_line(tmp_path):
    source = tmp_path / "scripts"
    source.mkdir()
    (source / "episode_000000.txt").write_text("0 press up\n", encoding="utf-8")
    entry = {"script": "episode_000000.txt", "episode": 0, "finished": True, "improved": True, "end_time_ms": 4200}
    (source / "manifest.json").write_text(json.dumps({"episodes": [entry]}), encoding="utf-8")
    ghost_batch.prepare(source, tmp_path / "tmi", tmp_path / "ghosts")
    plugin = (tmp_path / "tmi" / "Plugins" / "MegaGhostBatch.as").read_text(encoding="utf-8")
    assert f"g_endTimes = {{{4200 + ghost_batch.LINE_GRACE_MS}}};" in plugin
