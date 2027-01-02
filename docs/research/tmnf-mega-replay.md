# TMNF mega-replay: one replay with many cars (issue #562)

Goal: one TrackMania Nations Forever `.Replay.Gbx` holding one ghost per sampled
training episode, each car coloured from red (start of training) to green (end).

**Status: the merged file has not been loaded in the real game.** It parses with
two independent readers (see [Verification](#verification)). Follow the
[manual check](#manual-check-in-the-game) before relying on it.

Tools, in `games/tmnf/tools/`:

| Module | Role |
|---|---|
| `ghost_batch.py` | Stage A: input scripts to per-episode replays (needs the game; **untested**) |
| `mega_replay.py` | Stage B: N replays to one coloured replay plus skin pack (no game needed) |
| `gbx_replay.py`, `lzo1x.py` | Minimal Gbx replay reader/writer |
| `skins.py`, `episodes.py` | Skin archives; selection and gradient |

## 1. File format

A replay is a Gbx file (version 6, magic `GBX`, format bytes `BUCR`), class
`0x03093000` (`CGameCtnReplayRecord`, legacy id `0x2407E000` in TMNF files):

- **Header user data**, uncompressed: chunk `0x03093000` (map uid, collection,
  author, best time, player nickname and login) and `0x03093001` (XML summary).
- **Node count**, **external reference count** (0 for replays), then the body as
  uncompressed size, compressed size and an LZO1X stream.
- **Body**:
  - `0x03093002`: the whole map Gbx as a byte array.
  - `0x03093007` (skippable).
  - `0x03093014`: list version `10`, ghost count, then per ghost a node index
    (1, 2, ...), class id `0x03092000` and its chunks ending in `0xFACADE01`;
    then record duration and an array of 8-byte "show times".
  - `0x03093015`: MediaTracker clip node reference (`-1` when absent).

Ghost chunks seen in all five fixtures (`CGameCtnGhost` extends `CGameGhost`):

| Chunk | Content |
|---|---|
| `0x0303F005` | zlib-compressed samples: position, rotation, speed and car state every 100 ms |
| `0x03092005` / `08` / `0A` / `0B` | race time / respawns / stunt score / checkpoint times (skippable) |
| `0x03092009` | light-trail colour, 3 floats RGB (skippable) |
| `0x0309200C`, `0x0309200E`, `0x0309200F` | unknown int / ghost uid / login |
| `0x03092010`, `0x03092012` | validation map uid / security key |
| `0x03092013`, `0x03092014` | two unknown ints / ghost version (skippable) |
| `0x03092015` | nickname as a lookback string |
| `0x03092017` | skin pack descriptors, nickname, avatar path (skippable) |
| `0x03092018` | player model (`StadiumCar`, `Vehicles`, `Nadeo`) |
| `0x03092019` | recorded inputs and game version |

A **pack descriptor** is a version byte (2 in TMNF; 3 adds a 32-byte checksum),
a file path relative to `Documents\TmForever` (for example
`Skins\Vehicles\StadiumCar\NOR.zip`) and, when the path is set, a locator URL.

**Lookback strings** matter for merging: a body writes a version number `3`
once, then each string once; later uses are 1-based indices into that table.
Ghost bytes therefore cannot be concatenated as they are: the indices have to be
renumbered against one shared table. The embedded map is its own Gbx with its
own table, so it is copied opaquely.

Sources: [GBX.NET](https://github.com/BigBang1112/gbx-net) chunk layouts
(`Src/GBX.NET/Engines/Game/*.chunkl`), [the Xaseco GBX
page](https://wiki.xaseco.org/wiki/GBX), `pygbx`, and the fixture replays.

## 2. Merge approach

**Chosen: a small pure-Python reader/writer.** It copies the fastest finished
replay's header and map, then every ghost node with only these changes: lookback
indices renumbered, skin, nickname, light-trail colour. The MediaTracker clip is
dropped. Rewriting an unmodified fixture reproduces its body byte for byte.
An unknown ghost chunk is an error, not a guess. That includes skippable ones,
which may hold lookback strings: only `0x03092005`, `08`, `09`, `0A`, `0B`,
`13`, `14`, `17` and the Competition Patch's `0x0304F001` (a byte array) are
copied unread.

| | Pure Python (chosen) | .NET helper with GBX.NET |
|---|---|---|
| Writes replays | yes | **no**: `CGameCtnReplayRecord` is marked `WriteNotSupported` in GBX.NET 2.5 |
| Extra toolchain | none | .NET SDK |
| Licence | MIT, this repo | GBX.NET is MIT, but reading a replay body needs `GBX.NET.LZO`, which is GPL-3.0 |
| Format coverage | TMF replays only | all TrackMania titles |

So GBX.NET is not a dependency of this repository; it was only used to check the
output. Licence note: the existing optional `tmnf` group already installs
`pygbx` (GPL-3.0) and with it `python-lzo` (GPL-2.0). `lzo1x.py` decompresses
in pure Python and uses `python-lzo` for compression only when it is installed;
without it the body is stored as a valid but uncompressed LZO1X literal run
(a larger file).

## 3. Colour

- **No per-ghost car-colour field** exists in the TMF ghost layout. Car
  appearance comes from the skin pack descriptor in chunk `0x03092017`.
- The **replay embeds the map but not skins**. The game loads the referenced zip
  from the local user folder, or downloads it from the locator URL if one is
  set. The tools write local files and no URL, so other people need the skin
  pack too.
- **Light-trail colour** (`0x03092009`) is per ghost and is set to the same
  colour. It only shows where the game draws trails (dark moods, MediaTracker).
- **Nicknames** are set to `$rgb#<episode>`; `$rgb` is TrackMania's inline text
  colour, so the name label carries the gradient even without skins.
- **Skin archives** hold `Diffuse.dds` (256x256) and `Icon.dds` (64x64), both
  DXT5 with mipmaps, which [a community FAQ](https://inmania.ucoz.com/faq/)
  names as the minimum for a repaint. There is no `Details.dds`, so wheels and
  interior are expected to stay default. The diffuse alpha (believed to be
  gloss) is set to 64. Neither assumption is checked in-game.
- The gradient runs in hue from red (first episode) through orange and yellow to
  green (last episode), in `--colours` steps (default 16, so at most 16 zips).

## 4. Where the ghosts come from

### Stage A: replay the recorded inputs in the game

Training uses TMInterface 1.4.x, which has no command to save a replay.
TMInterface 2.2.0 added [`save_replay`](https://donadigo.com/tminterface/) but
removed the Python API, so stage A drives 2.2+ with a generated AngelScript
plugin. `finish` ([commands](https://donadigo.com/tminterface/commands)) forces
an end for crashed or timed-out episodes, which could otherwise not be saved.

`ghost_batch.py` expects one TMInterface [input
script](https://donadigo.com/tminterface/script-syntax) per episode (`*.txt`)
and optionally a manifest (`episodes.json`, `manifest.json` or
`ghosts_manifest.json`; a list, `{"episodes": [...]}` or JSON lines):

```json
{"script": "ep_000120.txt", "episode": 120, "reward": 812.5,
 "improved": true, "finished": false, "end_time_ms": 14300}
```

The recorder of issue #561 writes exactly these: `python -m games.tmnf.recording
<experiment_dir> <scripts_dir>` gives `episode_NNNNNN.txt` and `manifest.json`
(`docs/tmnf_recording_format.md`, added by that issue). Before #599 it counted a
finish at 98 % track progress, so such a script may end before the line. The plugin
therefore holds the last inputs for 5 s more on `finished` episodes before
forcing a finish; unfinished ones end at `end_time_ms`. Whether a short script
still reaches the line is untested.

Untested assumptions, check them on the first run with `--cars 2`:

- the plugin compiles and `load` + `press delete` replays from the start;
- `save_replay <name>` accepts a bare file name (note where it saves it);
- `finish` keeps the samples recorded so far;
- inputs recorded under TMInterface 1.4.x reproduce the same run under 2.2+.

Fallback without the plugin, per episode: `load <script>`, restart, then
"Save replay" on the finish screen.

A forced finish gives a race time that is not a real finish time. Keep
`finished: false` in the manifest so it is not treated as a record.

### Alternative: encode samples from a state trace

Feasible, not implemented. The sample stream is documented well enough (state
version 9, 61 bytes: position, rotation, velocity, wheel rotation, steer, gas,
brake and more; about a quarter of the record is
[unidentified](https://kalmarv.github.io/engine-wiki/engines/gamebox/gameplay/ghosts/)).
One would take a real ghost as template, overwrite position, rotation and
velocity every 100 ms, keep the unknown bytes, set the race time and checkpoints
and blank the inputs. It needs no game and no stage A, but requires #561 to store
x, y, z and orientation at 10 Hz or better, and wheels and effects would be
approximate. Such a ghost cannot pass in-game validation, which viewing does not
need.

## Usage

```bash
# Stage A (Windows, game running): prepare the files, then run `mega_ghosts`
python -m games.tmnf.tools.ghost_batch <scripts_dir> \
    --tminterface-dir <Documents/TMInterface> --output ghosts_out --cars 100
# copy the saved mega_*.Replay.Gbx files into ghosts_out, then stage B (anywhere)
python -m games.tmnf.tools.mega_replay ghosts_out --output mega_out
```

Stage B takes a directory of single-ghost replays, or an experiment directory
with a `ghosts/` or `replays/` subfolder. Training order is the manifest's
`episode`, else the last number in the file name. Options: `--cars` (default
100, 0 = all), `--select evenly|improvements`, `--colours`, `--name`,
`--manifest`, `--no-skins`, `--keep-nicknames`. `--colours` must be at least 2.
`--select improvements` uses the manifest's `improved`, else `reward`; with a
manifest holding neither it stops with an error, and without any manifest it
uses race times. All replays must be of one map.
It writes `Tracks/Replays/<name>.Replay.Gbx`, `Skins/Vehicles/StadiumCar/*.zip`
and `<name>_cars.csv` (car, episode, colour, time).

## Ghost-count limit

No source found states a hard limit. The nearest statement is that
[many replays imported into a track's MediaTracker make the map file
large](https://tm.mania.exchange/threadshow/1264), which is about upload size.
A short track costs roughly 12 KB per ghost before compression, so file size is
unlikely to matter; frame rate with hundreds of skinned cars probably will.
The default is 100. Try 10, then 100, then more.

## Install and manual check in the game

1. Copy the `Tracks` and `Skins` folders from the output directory into
   `Documents\TmForever\` (merge with the existing folders).
2. Start TrackMania Nations Forever: **Editors > Edit a replay**, pick
   `mega_replay`, then **View** (or Launch).
3. Check, using `--cars 3` for the first try:
   - the replay is listed and opens without an error;
   - three cars drive, not one;
   - they are red, yellow and green, and labelled `#<episode>`;
   - they follow the track like the source replays.
4. If only one car appears: in the replay editor choose **Edit**, and in the
   MediaTracker use **Import ghosts** to add the others from the same file.
5. If cars have default paint: check that the zips are directly in
   `Skins\Vehicles\StadiumCar\`, and that the game is not set to hide other
   players' skins. In the MediaTracker, a ghost's skin button shows which file
   it asks for.
6. If the file does not open: rerun with `--no-skins --keep-nicknames --cars 1`
   to separate the merge from the edits, and report which variant fails.

## Verification

Done on Linux, without the game:

- Unit tests: `tests/test_tmnf_mega_replay.py` (byte-exact rewrite of all five
  fixtures, merge metadata, map mismatch rejection, skins, selection).
- `pygbx` reads the merged replay: ghost count, times, checkpoints, samples,
  trail colours.
- GBX.NET 2.5.3 with GBX.NET.LZO (run once, not committed) reads merged replays
  of 6 and 30 ghosts: ghost count, map uid, nicknames, skin paths, player model,
  250 samples and 131 inputs per ghost.
- Pillow reads the generated DDS textures (run once).

The fixtures are each on a different map, so differing ghosts were tested by
moving each fixture's ghost onto one fixture's header and map. Such a file is not
a meaningful replay, and real runs of one map are untested.
