# TMNF episode recording format

What `games/tmnf/recording.py` writes during training when `record_episodes: true`
(issue #561), and how to read it. Schema version 1.

`main.py <experiment> --game tmnf --eval` writes the same format under
`<experiment>/eval_laps/<UTC time>/recordings/`, with every episode kept
([README](../games/tmnf/README.md#laps-from-a-saved-model)).

## Reader API

The module has no Windows-only imports, so recordings can be processed anywhere.

```python
from games.tmnf.recording import iter_episodes

for episode in iter_episodes("experiments/tmnf/genetic/a03_centerline/myrun"):
    episode.script        # TMInterface script text of the episode's primary race
    episode.episode, episode.reward, episode.improved, episode.finished, episode.end_time_ms
    for race in episode.races:
        race.script, race.trace
```

Episodes come in episode order and are read lazily. Recordings are sampled, so
episode numbers have gaps.

For tools that want plain files, `export_scripts(experiment_dir, out_dir)`, or

```bash
python -m games.tmnf.recording <experiment_dir> <out_dir>
```

writes `episode_NNNNNN.txt` per episode and `manifest.json`:

| Manifest field | Source |
|---|---|
| `script` | file name of the `.txt` holding `EpisodeRecord.script` |
| `episode` | `EpisodeRecord.episode` |
| `reward` | `EpisodeRecord.reward` (episode total) |
| `improved` | `EpisodeRecord.improved`: set a new best progress or finish time |
| `finished` | `EpisodeRecord.finished` (primary race) |
| `end_time_ms` | `EpisodeRecord.end_time_ms` (primary race) |

## Files

Under `<experiment dir>/recordings/`:

| File | Content |
|---|---|
| `sample_NNNNNN.jsonl.gz` | every Nth episode |
| `best_NNNNNN.jsonl.gz` | episodes that improved best progress or finish time (also when they are an Nth episode) |
| `state.json` | episode counter, env-step counter and bests, for resumed runs |

Each chunk is gzip-compressed JSON lines, one episode per line, at most
`record_chunk_episodes` lines. Every episode is its own gzip member; a member cut
short by a killed process ends the reading of that chunk with a warning. A resumed
run starts new chunks and continues the numbering, also after `--re-initialize`.
The numbering starts after both the counter in `state.json` and the last episode on
disk, so it does not repeat if that file is behind or lost. A failed write also
moves on to a new chunk.

## Episode line

| Field | Meaning |
|---|---|
| `schema` | format version, `1` |
| `episode` | 0-based count of finished env episodes, all training phases included |
| `env_step` / `episode_steps` | cumulative env steps at episode end / steps in this episode |
| `reward` | episode total |
| `progress` | track progress (0-1) at episode end |
| `finish_time_ms` | fastest finish among the races, or null |
| `termination_reason` | `finish`, `crash`, `no_progress`, `hard_crash`, `timeout`, `watchdog` or null |
| `track`, `code_version` | `track_name` from the reward config, `framework.version.code_version()` |
| `game_speed`, `action_window_ticks` | settings in effect |
| `races` | list, see below |
| `dropped_races` | oldest races discarded because an episode had more than 33 |
| `kept_because` | any of `progress`, `finish_time`, `sample` |

An episode normally has one race. With auto-respawn on finish (the default) each
lap restarts the race, so the episode has one entry per restart and each script
starts again at time 0. The **primary race** is the fastest finished one, else the
one with the highest `max_progress`.

## Race

| Field | Meaning |
|---|---|
| `script` | TMInterface input script |
| `end_time_ms` | race time where capture ended |
| `finished`, `finish_time_ms` | whether and when the env counted a finish |
| `max_progress` | furthest track progress |
| `truncated` | a memory cap (60 000 input changes or trace samples) was hit |
| `trace` | rows of `[time_ms, x, y, z, qw, qx, qy, qz, speed_ms]` |

`trace` is sampled every `record_trace_every_ticks` physics ticks (10 = 10 Hz,
1 = 100 Hz, 0 = none): position in world coordinates, orientation as the game's
quaternion, speed in m/s.

## Script

Only changes are written, one command per line, times in integer milliseconds of
race time (multiples of 10). A fresh race starts with nothing pressed and the
steering centred.

```
0 press up
1250 steer -18234
3400 rel up
3400 press down
```

Commands used: `press up`, `rel up`, `press down`, `rel down`, and `steer <v>` with
`v` in `[-65536, 65536]` (negative is left). See the TMInterface
[script syntax](https://donadigo.com/tminterface/script-syntax).

Times are when the input is in effect. The client's `set_input_state` call made on
the tick at race time `t` applies on the next physics tick, so it is recorded as
`t + 10`. Inputs set during the countdown are recorded at time 0.

To replay: copy the script into TMInterface's `Scripts` folder, `load <name>.txt`
in the console and restart the race on the same map.

## Reproducibility limits

None of the following could be checked against a running game.

- The `t + 10` offset and the treatment of countdown inputs follow the TMInterface
  documentation. An off-by-one tick would make a replay drift.
- At high game speed TMInterface does not guarantee that an injected input lands on
  the next tick. Recordings assume it does.
- Manual key presses or a manual restart during training are not captured (a
  restart discards what was recorded of that race).
- `finish_time_ms` is the game's finish time. For a finish the game did not report
  (a warning in the log) it is when the car passed the end of the centreline, and in
  recordings made before issue #599 when progress passed 0.98; neither is the game's
  official time. A script recorded before #599 can stop short of the line; the last
  inputs stay held after the script ends.
- While recording, the braking phase before an episode sends all three inputs
  (no throttle, brake, straight) instead of the brake alone, so that nothing left
  over from the previous race is applied unrecorded.

## Best-lap trace (`best_lap_trace.json.gz`)

Separate from episode recording: every TMNF training run keeps the fastest lap finished so far,
with its controls, in `<experiment dir>/best_lap_trace.json.gz`, whatever `record_episodes` says.
`track_best_lap: false` turns it off. Every lap the game reported, of every episode, counts, in every training
phase (not the demonstrator's laps of `--bc`, nor the probe laps of a `--re-initialize`, which are
driven before the old file is moved). The file is replaced (atomically) only by a faster lap, also after a resume. It is part of
the saved policy: `--re-initialize` and `--bc` move it to `discarded/`, and run snapshots keep it.
`--eval` writes its own under `eval_laps/<UTC time>/` and leaves the run's alone.

One gzip-compressed JSON object, schema version 1:

| Key | Meaning |
|---|---|
| `schema` | `1` |
| `lap_time_ms` | the game's finish time (before #599: when progress passed 0.98) |
| `note` | how `lap_time_ms` was taken, as a sentence |
| `episode` | 0-based count of env episodes finished before this one, since tracking began |
| `total_steps` | env steps taken when the lap ended, since tracking began |
| `track`, `code_version`, `game_speed`, `action_window_ticks` | as in the episode recording |
| `columns` | `["time_ms", "x", "y", "z", "speed_ms", "steer", "throttle", "brake"]` |
| `samples` | one row per game tick (10 ms of race time) from the start to the finish |

`time_ms` is race time (countdown ticks are left out), `x`/`y`/`z` world metres, `speed_ms` m/s,
`steer` -1 (full left) to 1, `throttle` and `brake` 0 or 1. The controls in a row are the ones in
effect at that time, as applied to the game. A tick the game did not report is simply missing.

`episode` and `total_steps` come from `best_lap_state.json`, written beside it after each episode.
On a run that started on older code both count from the first episode driven with this code, and
the file holds the best lap driven since then: earlier laps' controls were never recorded.

```python
from games.tmnf.best_lap import read_best_lap

lap = read_best_lap("experiments/tmnf/sac/a03_centerline/myrun")  # None if there is none
rows = [dict(zip(lap["columns"], row)) for row in lap["samples"]]
```

A lap longer than 30,000 ticks (5 minutes) is not considered. A 20 s lap is 2,001 rows, about
90 KB of JSON and 33 KB on disk.
