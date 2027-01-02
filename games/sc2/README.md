# StarCraft II

StarCraft II (PySC2) integration for the tmnf-ai reinforcement learning framework.

- [Installation](#installation)
  - [SC2 binary](#sc2-binary)
  - [Maps](#maps)
  - [Python dependencies](#python-dependencies)
- [Running SC2](#running-sc2)
- [Configuration](#configuration)
- [Available maps](#available-maps)
  - [Minigames](#minigames)
  - [Ladder maps](#ladder-maps)
- [Observation space](#observation-space)
  - [How a step's observation is built](#how-a-steps-observation-is-built)
  - [Choosing a preset](#choosing-a-preset)
  - [Preset: `minigame` (15 dims)](#preset-minigame-15-dims)
  - [Preset: `ladder` (46 dims)](#preset-ladder-46-dims)
  - [Preset: `rich` (323 dims)](#preset-rich-323-dims)
  - [Preset: `move_attack` (74 dims)](#preset-move_attack-74-dims)
  - [Backward compatibility / weight migration](#backward-compatibility--weight-migration)
- [Action space](#action-space)
- [Rewards](#rewards)
- [Example commands](#example-commands)
  - [Single experiment](#single-experiment)
  - [Grid search](#grid-search)
- [Supported policies](#supported-policies)
  - [`sc2_genetic` — SC2GeneticPolicy](#sc2_genetic--sc2geneticpolicy)
  - [`sc2_cnn` — SC2CNNEvolutionPolicy](#sc2_cnn--sc2cnnevolutionpolicy)
- [Behaviour cloning from replays](#behaviour-cloning-from-replays)
  - [Getting replay data](#getting-replay-data)
  - [Validating a replay directory](#validating-a-replay-directory)
  - [Running behaviour cloning](#running-behaviour-cloning)
  - [Version-matching guidance](#version-matching-guidance)
- [Analytics output](#analytics-output)
  - [Files written per experiment](#files-written-per-experiment)
  - [Plot reference](#plot-reference)
  - [Markdown report sections](#markdown-report-sections)
  - [Grid-search summary](#grid-search-summary)

---

## Installation

### Headless Linux: one script

On an x86_64 Linux machine (a cloud session, a VM),
[`scripts/sc2_headless/install.sh`](../../scripts/sc2_headless/install.sh) does the whole
installation: StarCraft II 4.10, the minigame maps and a Python 3.11 virtual environment
with pinned packages ([`requirements.txt`](../../scripts/sc2_headless/requirements.txt)).

```bash
scripts/sc2_headless/install.sh --accept-eula      # default prefix /opt/sc2-headless
source scripts/sc2_headless/env.sh                 # SC2PATH, SC2_PYTHON, one math thread
"$SC2_PYTHON" scripts/long_run.py myrun --game sc2 --max-minutes 50
```

- `--accept-eula` (or `SC2_ACCEPT_EULA=1`) accepts Blizzard's
  [AI and Machine Learning License](https://blzdistsc2-a.akamaihd.net/AI_AND_MACHINE_LEARNING_LICENSE.html),
  which covers the download. Without it nothing is downloaded.
- `--prefix DIR` installs elsewhere; then `source DIR/env.sh`. `--no-smoke-test` skips the
  final check (start the game, play a few steps of MoveToBeacon).
- It needs about 10 GB of free disk at the peak, and `python3.11` or `uv`. Without
  `python3.11`, `uv` downloads one from `releases.astral.sh`, or else from `github.com`
  (redirects to `release-assets.githubusercontent.com`).
- If `curl` or `unzip` is missing and it runs as root, it installs them with `apt-get`,
  after an `apt-get update`.
- It downloads from `blzdistsc2-a.akamaihd.net` and PyPI (`pypi.org`,
  `files.pythonhosted.org`). The game archive ships the minigame maps; only if one is
  missing does it fetch PySC2's `mini_games.zip` from `github.com` (redirects to
  `release-assets.githubusercontent.com`).
- The game tries to send telemetry to `telemetry-in.battle.net`. A network that refuses
  that host logs the refusals; the game runs all the same.
- Safe to re-run: finished steps are skipped and an interrupted download resumes.
- The environment has no torch or Stable-Baselines3; install them into it if a policy needs them.
- In your own scripts, import `games.sc2` before `pysc2.env.sc2_env`: a bare PySC2 import
  fails on Python 3.11 (see [Python dependencies](#python-dependencies)).

The sections below are the manual steps, for other systems.

### SC2 binary

- **Linux (headless):** Download the Linux headless build from https://github.com/Blizzard/s2client-proto#linux-packages and set the `SC2PATH` environment variable to the install root.
- **Windows / macOS:** Install the regular StarCraft II client from Battle.net; PySC2 will find it at the default path (`~/StarCraftII/`).

### Maps

Download the PySC2 minigame maps from https://github.com/Blizzard/s2client-proto#downloads and unzip them into the `Maps/` folder under the SC2 install root.

### Python dependencies

```bash
poetry install --with sc2
```

PySC2 4.0 does not import on Python 3.11+ (`random.shuffle` lost an argument); `games/sc2/pysc2_compat.py` patches that when `games.sc2` is imported, so no manual fix is needed.

---

## Running SC2

No manual game startup is required. `SC2Env` launches and stops the StarCraft II process automatically via PySC2 each time a training session starts and ends. Just run the training command directly.

---

## Configuration

| File | Purpose |
|---|---|
| `games/sc2/config/training_params.yaml` | Map name, episode settings, policy type, hyperparams |
| `games/sc2/config/reward_config.yaml` | Reward weights |
| `games/sc2/config/belief_config.yaml` | Fog-of-war belief and scouting-drive parameters (`enable_belief: true` only) |

Key config parameters:

| Parameter | Default | Description |
|---|---|---|
| `map_name` | `MoveToBeacon` | SC2 map / minigame to play |
| `agent_race` | `random` | Agent race (`terran`, `zerg`, `protoss`, `random`) |
| `bot_difficulty` | `very_easy` | Bot difficulty for 1v1 ladder maps |
| `step_mul` | `8` | Game steps per agent action |
| `screen_size` | `64` | Screen resolution in pixels |
| `minimap_size` | `64` | Minimap resolution in pixels |
| `in_game_episode_s` | `120.0` | Wall-clock seconds before truncation (use `600.0` for ladder maps) |
| `obs_spec_preset` | *(map-based)* | Override observation preset: `"minigame"` (15 dims), `"ladder"` (46 dims), `"rich"` (323 dims), `"move_attack"` (74 dims, never a default), `"move_attack_split"` (84 dims, never a default), `"move_attack_targets"` (94 dims, never a default), `"move_attack_spread"` (96 dims, never a default). Unset = map-name default. |
| `spread_line_params` | *(see [spread line](#spread-line-issue-691))* | `standoff_px`, `gap_px` and `hold` of the `spread_line` action. |
| `screen_layers` | `[]` | Spatial feature-layer names for `sc2_cnn` (e.g. `[player_relative, unit_hit_points]`). Ignored by all other policies. |
| `minimap_layers` | `[]` | Minimap channels for `sc2_cnn`. Concatenated with screen channels; requires `screen_size == minimap_size`. |
| `adaptive_mutation` | `true` | Apply the 1/5 success rule to adapt mutation scale during the greedy phase. |
| `patience` | `0` | Stop early if no improvement for this many consecutive sims (`0` = run all). |
| `max_apm` | *(null)* | Actions-per-minute cap via rolling token-bucket. Unset = no limit. |
| `apm_burst_s` | `2.0` | Token-bucket burst window in seconds (default allows ~2 s of burst). |
| `enable_belief` | `false` | Activate fog-of-war belief + info-gain observation extension. Adds 3,072 dims with the shipped 32×32 grid. |

---

## Available maps

### Minigames

Default observation preset: `minigame` (15 dims).

| Map name | Task |
|---|---|
| `MoveToBeacon` *(default)* | Move marine to a moving beacon |
| `CollectMineralShards` | Collect mineral shards with two marines |
| `FindAndDefeatZerglings` | Find and kill Zerglings on a larger map |
| `DefeatRoaches` | Defeat Roaches with marines |
| `DefeatZerglingsAndBanelings` | Defeat mixed Zerg forces |
| `CollectMineralsAndGas` | Economy management minigame |
| `BuildMarines` | Production-chain minigame |

### Recommended action set per minigame

For `sc2_genetic` and `sc2_cmaes` (the policies that take [`fn_subset`](#function-subset-fn_subset)). For `DefeatZerglingsAndBanelings`, [per-unit control](#per-unit-control-issue-766) scores far higher than any function set below.

| Map | `obs_spec_preset` | `policy_params.fn_subset` | Evidence |
|---|---|---|---|
| `MoveToBeacon` | `minigame` | `minigame_move` | trained well above random ([benchmark](#minigame-benchmark-issue-486)) |
| `CollectMineralShards` | `move_attack_targets` | `[no_op, select_army, select_slot_0, select_slot_1, move_target_0, move_target_1]` plus the [starting prior](#starting-prior-initial_fn_bias) | 92 from a hand-set `move_target_0` start; not shown from the default start |
| `FindAndDefeatZerglings` | `move_attack` | `minigame_move` | untested |
| `DefeatRoaches` | `move_attack_targets` | `minigame_targets` | untested |
| `DefeatZerglingsAndBanelings` | `move_attack_spread` | `minigame_spread` plus `initial_fn_bias: {spread_line: 4.0, attack_target_0: 2.0}` ([spread line](#spread-line-issue-691)) | 129 ± 49 from the start of the search, without training (20 episodes; attacking as one ball scored 36) |
| `CollectMineralsAndGas` | `minigame` | unset (`all`) | untested |
| `BuildMarines` | `minigame` | unset (`all`) | untested |

**Attack orders are masked on `CollectMineralShards`** (issue #667). An attack order on a mineral
shard does not move the marines: hand-set aiming weights scored 96.5 with `Move_screen` and 4.0 with
`Attack_screen`. There, `Attack_screen`, `Attack_minimap` and `attack_target_j` are left out of
`info["available_fn_ids"]` / `info["available_target_fn_ids"]` for every policy, and one that arrives
anyway is sent as `no_op`. Function rows are kept, so saved weights load unchanged, but a saved policy
that chose an attack now takes its next-best function (which may be `no_op` or `select_army`):
re-score it. A `--bc` policy cloned from replays that attack-ordered is affected the same way.
`MoveToBeacon` is **not** masked: an attack order moves the marine to the beacon (scripted
`Attack_screen` scored 29, `Move_screen` 27, one episode each). A finished `long_cmaes_mtb` champion,
which plays `Attack_screen` on 239 of 240 steps, scored 13, 24, 21, 16 and 2 (mean 15.2).

**Why target orders on `CollectMineralShards`.** With the `x` / `y` head, `x = sigmoid(k * target_0_x)`
scored 96.5 at k = 2.4 but 38.8 at 2.0 and 14.8 at 3.0: a click a few pixels short leaves the marines
short of the shard, the inputs stop changing and the same click repeats. Two CMA-ES arms over `x` / `y`
scored 6 and 9, random play 13 and a scripted nearest-shard player 95 (30 episodes each). Starting
such a run logs a warning. `move_target_j` showed no such stuck case in the
[in-game check on #649](https://github.com/espenhk/gamer-ai/issues/649): 96% of 124 orders collected
the shard, and no click was repeated without the score changing in 224 consecutive orders.

**Ties.** Where function scores tie, as with CMA-ES's all-zero initial mean, the policy takes
`move_target_0`, else `Move_screen`, else the first function that is not `no_op` (it used to take
`no_op` for ever). Only exact ties with `no_op` change. This does not move the start of a search:
CMA-ES evaluates candidates sampled around the mean, not the mean, and for those use the starting
prior below.

### Ladder maps

Default observation preset: `ladder` (46 dims). Any standard 1v1 map (e.g. `Simple64`, `AbyssalReef`) runs the agent against a built-in bot and uses the extended observation that adds economy, score-cumulative and minimap-visibility features.

---

## Observation space

The flat observation vector is assembled per step from PySC2's structured fields (`obs.player`, `obs.score_cumulative`, `obs.feature_screen`, `obs.feature_minimap`, `obs.feature_units`, `obs.available_actions`). Eight named **presets** decide which feature blocks land in the vector — `minigame` (15 dims), `ladder` (46 dims, default for non-minigame maps), `rich` (323 dims, opt-in superset), `move_attack` (74 dims, opt-in, for the move-and-attack minigames) and `move_attack_split` (84 dims, `move_attack` plus what is selected, for [slot selection](#slot-selection-issue-641)) `move_attack_targets` (94 dims, for [target orders](#target-orders-issue-649)) and `move_attack_spread` (96 dims, for the [spread line](#spread-line-issue-691)). `per_unit` (21 dims per unit) is different in kind: a matrix with one row per own unit, for [per-unit control](#per-unit-control-issue-766).

### How a step's observation is built

1. `SC2Client._timestep_to_obs_info()` calls one extractor per feature group: `_player_features`, `_selected_features`, `_screen_summary_features`, `_minimap_summary_features`, `_score_features`, `_screen_hp_features`, `_topk_enemy_features`, `_per_unit_type_features`, `_quadrant_features`, `_available_actions_features`, `_last_action_features`. Each returns a `{name: float}` dict; missing PySC2 fields default to `0.0` so unit tests with mocked timesteps don't crash.
2. The extractor outputs are merged into a single name-indexed dict.
3. The flat ndarray is built by **projecting** that dict onto the active preset's `spec.names` (`np.array([feats.get(n, 0.0) for n in spec.names], dtype=np.float32)`). Unused features are computed but discarded; missing keys silently default to zero.
4. Each feature has a per-`ObsDim` **scale** (see tables below). Policies divide raw values by `spec.scales` to normalise inputs into roughly the same magnitude before the linear / MLP / LSTM layer.

This name-driven assembly is why **switching presets is just a config change** — no extractor logic depends on which preset is active, and existing weight files migrate cleanly via "missing key → 0.0".

### Own units under another unit (issue #758)

A screen layer holds one unit per pixel, the one drawn on top, so a beacon or an enemy over an own unit used to remove
it from `player_relative`. Runs now add those pixels back: a pixel that two or more units cover (`unit_density`), that
is not drawn as own, and that lies in an own unit's circle (`feature_units`) counts as that unit's
(`games/sc2/own_units.py`). With nothing on an own unit the observation is unchanged, and enemy and neutral pixels are
never taken away. The one rare exception: the circle is a little larger than what is drawn, so two *other* units
overlapping right beside an own unit can add a pixel or two (none seen in 5,807 real frames).

| What | Affected features |
|---|---|
| `minigame`, `ladder`, `rich` | `screen_self_count`, `screen_self_cx`, `screen_self_cy` |
| `ladder`, `rich` | `screen_self_hp_mean`, `topk_enemy_*` (measured from the own centroid) |
| `rich` | `screen_self_*_count` (quadrants), `screen_self_shield_mean`, `screen_self_energy_mean` |
| `sc2_cnn` spatial input | the `player_relative`, `unit_type`, `unit_hit_points*`, `unit_shields*`, `unit_energy*`, `selected` and `player_id` screen layers |
| `move_attack*`, `per_unit` | no input (they read `feature_units` / `raw_units`); the `screen_self_*` values that rewards use |
| all presets, rewards | distance and idle terms that use the own centroid now work while a unit is covered |

Not affected: `unit_count_*` and the weapon cooldown (already from `feature_units`), and the minimap.

**Saved policies see what they were trained on.** The record beside the weights (`policy_weights_obs_scales.json`) lists
`"behaviours": ["own_units_on_top_v1"]` for runs that started with this. A saved policy without it (everything saved
before) is resumed, evaluated (`--eval`, `--play`, the benchmark, the episode recorder) and warm-started from a BC clone
as before. A run that
starts over (new name or `--re-initialize`) uses the new observation. To try an old policy with it, copy the experiment
directory and add that key to the copy's record (`{"names": [...], "scales": [...], "behaviours": [...]}`).

Measured on SC2 4.10, `MoveToBeacon`, the search mean of the finished `sc2_cmaes` run (trained without), seeds
100000 to 100099:

| Observation | Score (mean, SE) | Std |
|---|---|---|
| as trained (beacon hides the marine) | 17.53 (0.73) | 7.3 |
| with `own_units_on_top_v1` | 23.80 (0.18) | 1.8 |

Paired difference +6.27 (SE 0.75): 62 episodes higher, 38 the same, none lower. Under the beacon the policy had no
own pixel at all in 13% of the steps played the old way. A policy trained with the new observation was not measured.

That gain is specific to `MoveToBeacon`. On two other maps a hidden own unit is rare (random actions, changed every 12
steps): 3 of 746 frames of `DefeatZerglingsAndBanelings` (4 episodes) and 0 of 241 of `CollectMineralShards`
(1 episode).

### Choosing a preset

Set `obs_spec_preset` in `games/sc2/config/training_params.yaml` (or the per-experiment copy under `experiments/`):

```yaml
# obs_spec_preset: minigame   # 15 dims — default for the 7 minigames
# obs_spec_preset: ladder     # 46 dims — default for ladder maps
obs_spec_preset: rich         # 323 dims — research-tier superset
# obs_spec_preset: move_attack  # 74 dims — unit slots and nearest targets
# obs_spec_preset: move_attack_split  # 84 dims — the same plus which slots are selected
# obs_spec_preset: move_attack_targets  # 94 dims — targets ranked from the selection, plus busy flags
# obs_spec_preset: move_attack_spread  # 96 dims — the same plus the spread_line state
```

Leave it unset for the historic map-based default. Setting `rich` explicitly upgrades any map (including minigames) to the full superset.

### Preset: `minigame` (15 dims)

Compact spec for the 7 standard PySC2 minigames. Unchanged since before issue #126 so existing minigame champion weight files keep loading.

| # | Name | Scale | Description |
|---|---|---:|---|
| 0 | `minerals` | 1000 | Current mineral count |
| 1 | `vespene` | 1000 | Current vespene count |
| 2 | `food_used` | 200 | Supply used |
| 3 | `food_cap` | 200 | Supply cap |
| 4 | `army_count` | 100 | Total army units |
| 5 | `selected_count` | 50 | Number of units currently selected |
| 6 | `selected_avg_hp` | 100 | Mean HP of selected units |
| 7 | `screen_self_count` | 200 | Friendly unit pixel count on screen |
| 8 | `screen_enemy_count` | 200 | Enemy unit pixel count on screen |
| 9 | `screen_self_cx` | 64 | Friendly unit centroid x (screen) |
| 10 | `screen_self_cy` | 64 | Friendly unit centroid y (screen) |
| 11 | `screen_enemy_cx` | 64 | Enemy unit centroid x (screen) |
| 12 | `screen_enemy_cy` | 64 | Enemy unit centroid y (screen) |
| 13 | `minimap_enemy_cx` | 64 | Enemy (beacon) centroid x on minimap |
| 14 | `minimap_enemy_cy` | 64 | Enemy (beacon) centroid y on minimap |

**Block view:** player base (5) + selected summary (2) + screen summary (6) + minimap beacon (2) = 15.

On `MoveToBeacon` and `CollectMineralShards` the beacon and shards are *neutral* units, so in the observation vector the `screen_enemy_*` and `minimap_enemy_*` dims include neutral pixels on those two maps. Reward shaping still sees true enemies only.

### Preset: `ladder` (46 dims)

Default for non-minigame maps. Adds the supply/economy split, minimap stats, the full `score_cumulative` breakdown, screen HP summaries, top-K enemy counts, and an alert scalar.

| # | Name | Scale | Description |
|---|---|---:|---|
| 0–14 | *(15 minigame features above)* | — | — |
| 15 | `idle_worker_count` | 50 | Idle worker count |
| 16 | `warp_gate_count` | 20 | Warp gate count |
| 17 | `larva_count` | 20 | Larva count |
| 18 | `food_workers` | 200 | Supply tied up in workers |
| 19 | `food_army` | 200 | Supply tied up in army units |
| 20 | `minimap_self_count` | 200 | Friendly pixel count on minimap |
| 21 | `minimap_enemy_count` | 200 | Enemy pixel count on minimap (visible only) |
| 22 | `minimap_visible_frac` | 1 | Fraction of minimap currently visible |
| 23 | `minimap_explored_frac` | 1 | Fraction of minimap ever explored |
| 24 | `minimap_camera_x` | 64 | Camera centroid x on minimap |
| 25 | `minimap_camera_y` | 64 | Camera centroid y on minimap |
| 26 | `game_loop` | 20000 | Current game loop tick |
| 27 | `score_total` | 10000 | Cumulative environment score |
| 28 | `idle_production_time` | 10000 | Time structures spent idle (sum) |
| 29 | `idle_worker_time` | 10000 | Time workers spent idle (sum) |
| 30 | `total_value_units` | 10000 | Mineral+vespene value of all units built |
| 31 | `total_value_structures` | 10000 | Mineral+vespene value of all structures built |
| 32 | `killed_value_units` | 10000 | Mineral+vespene value of enemy units killed |
| 33 | `killed_value_structures` | 10000 | Mineral+vespene value of enemy structures killed |
| 34 | `collected_minerals` | 10000 | Cumulative minerals collected |
| 35 | `collected_vespene` | 10000 | Cumulative vespene collected |
| 36 | `collection_rate_minerals` | 2000 | Mineral collection rate (per minute) |
| 37 | `collection_rate_vespene` | 2000 | Vespene collection rate (per minute) |
| 38 | `spent_minerals` | 10000 | Cumulative minerals spent |
| 39 | `spent_vespene` | 10000 | Cumulative vespene spent |
| 40 | `screen_unit_density_mean` | 16 | Mean unit density across screen |
| 41 | `screen_self_hp_mean` | 100 | Mean friendly unit HP on screen |
| 42 | `screen_enemy_hp_mean` | 100 | Mean enemy unit HP on screen |
| 43 | `topk_enemy_within_8` | 50 | Enemy units within 8 px of friendly centroid |
| 44 | `topk_enemy_within_24` | 50 | Enemy units within 24 px of friendly centroid |
| 45 | `alert_count` | 2 | Number of active alerts (0–2); >0 means under major attack |

**Block view:** minigame (15) + player extras (5) + minimap summary (7) + score-cumulative (13) + screen HP (3) + top-K counts (2) + alerts (1) = 46.

### Preset: `rich` (323 dims)

Full superset for research / ablation / CNN-conditioning experiments.

| # | Name | Scale | Description |
|---|---|---:|---|
| 0–45 | *(46 ladder features above)* | — | — |
| 46 | `unit_count_Marine` | 50 | Friendly count of unit type Marine |
| 47 | `unit_count_SCV` | 50 | Friendly count of unit type SCV |
| 48 | `unit_count_Zergling` | 50 | Friendly count of unit type Zergling |
| 49 | `unit_count_Drone` | 50 | Friendly count of unit type Drone |
| 50 | `unit_count_Probe` | 50 | Friendly count of unit type Probe |
| 51 | `unit_count_Stalker` | 50 | Friendly count of unit type Stalker |
| 52 | `unit_count_Roach` | 50 | Friendly count of unit type Roach |
| 53 | `unit_count_Mutalisk` | 50 | Friendly count of unit type Mutalisk |
| 54 | `screen_self_NE_count` | 100 | Friendly count, NE screen quadrant |
| 55 | `screen_self_NW_count` | 100 | Friendly count, NW screen quadrant |
| 56 | `screen_self_SE_count` | 100 | Friendly count, SE screen quadrant |
| 57 | `screen_self_SW_count` | 100 | Friendly count, SW screen quadrant |
| 58 | `screen_enemy_NE_count` | 100 | Enemy count, NE screen quadrant |
| 59 | `screen_enemy_NW_count` | 100 | Enemy count, NW screen quadrant |
| 60 | `screen_enemy_SE_count` | 100 | Enemy count, SE screen quadrant |
| 61 | `screen_enemy_SW_count` | 100 | Enemy count, SW screen quadrant |
| 62 | `topk_enemy_0_rel_x` | 64 | Top-1 closest enemy: rel x to friendly centroid |
| 63 | `topk_enemy_1_rel_x` | 64 | Top-2 closest enemy: rel x to friendly centroid |
| 64 | `topk_enemy_2_rel_x` | 64 | Top-3 closest enemy: rel x to friendly centroid |
| 65 | `topk_enemy_0_rel_y` | 64 | Top-1 closest enemy: rel y to friendly centroid |
| 66 | `topk_enemy_1_rel_y` | 64 | Top-2 closest enemy: rel y to friendly centroid |
| 67 | `topk_enemy_2_rel_y` | 64 | Top-3 closest enemy: rel y to friendly centroid |
| 68 | `topk_enemy_0_hp_ratio` | 1 | Top-1 closest enemy: HP / max HP |
| 69 | `topk_enemy_1_hp_ratio` | 1 | Top-2 closest enemy: HP / max HP |
| 70 | `topk_enemy_2_hp_ratio` | 1 | Top-3 closest enemy: HP / max HP |
| 71–186 | `available_fn_{0..115}` | 1 | Binary mask of currently-available SC2 function ids |
| 187–302 | `last_fn_{0..115}` | 1 | One-hot of the last *executed* fn_idx (post-fallback) |
| 303 | `enemy_count_Marine` | 50 | Enemy count of unit type Marine |
| 304 | `enemy_count_SCV` | 50 | Enemy count of unit type SCV |
| 305 | `enemy_count_Zergling` | 50 | Enemy count of unit type Zergling |
| 306 | `enemy_count_Drone` | 50 | Enemy count of unit type Drone |
| 307 | `enemy_count_Probe` | 50 | Enemy count of unit type Probe |
| 308 | `enemy_count_Stalker` | 50 | Enemy count of unit type Stalker |
| 309 | `enemy_count_Roach` | 50 | Enemy count of unit type Roach |
| 310 | `enemy_count_Mutalisk` | 50 | Enemy count of unit type Mutalisk |
| 311 | `screen_self_shield_mean` | 100 | Mean shield of friendly units on screen |
| 312 | `screen_enemy_shield_mean` | 100 | Mean shield of enemy units on screen |
| 313 | `screen_self_energy_mean` | 200 | Mean energy of friendly units on screen |
| 314 | `minimap_creep_frac` | 1 | Fraction of minimap covered by Zerg creep |
| 315 | `upgrade_count` | 30 | Number of completed upgrades |
| 316 | `build_queue_size` | 20 | Units/structures currently under construction |
| 317 | `cargo_count` | 10 | Units currently in transports |
| 318 | `selected_avg_shields` | 100 | Mean shield of currently selected units |
| 319 | `selected_avg_energy` | 200 | Mean energy of currently selected units |
| 320 | `screen_visibility_frac` | 1 | Fraction of screen tiles currently visible |
| 321 | `screen_unit_density_aa_mean` | 16 | Mean anti-air unit density across screen |
| 322 | `self_weapon_cooldown_mean` | 50 | Mean weapon cooldown for friendly units (0 = all ready) |

**Block view:** ladder (46) + per-unit-type counts (8) + screen quadrants (8) + top-3 closest enemies × {rel_x, rel_y, hp_ratio} (9) + available-actions mask (116) + last-action one-hot (116) + enemy unit-type counts (8) + shield/energy means (3) + creep (1) + economy pipeline (3) + selected extras (2) + screen visibility (1) + anti-air density (1) + weapon cooldown (1) = 323.

> The unit-type lookup uses `pysc2.lib.units` lazily — when PySC2 isn't installed (e.g. CI), the eight `unit_count_*` and `enemy_count_*` features stay at zero and the rest of the preset still works.

> Before #581 the `available_fn_*` inputs were always 0 on a real install. `rich` champions saved before that fix may behave differently now: retrain them.

### Preset: `move_attack` (74 dims)

For `MoveToBeacon`, `CollectMineralShards`, `DefeatRoaches`, `DefeatZerglingsAndBanelings` and `FindAndDefeatZerglings` (issue #637). Own units are described one by one instead of as one centre point, which pushes a policy to move the army as one ball. It has no economy, supply, upgrade, build-queue or creep inputs. It is never a map default, and it is not a superset of the other presets: weights trained under them do not carry over.

```yaml
obs_spec_preset: move_attack
policy_params:
  fn_subset: minigame_move    # sc2_genetic / sc2_cmaes
```

| # | Name | Description |
|---|---|---|
| 0–39 | `own_{i}_count`, `own_{i}_x`, `own_{i}_y`, `own_{i}_hp` | 10 own-unit slots. `count` is 0 for an empty slot, 1 for a single unit, more for a cluster; `hp` is mean HP / max HP |
| 40–64 | `target_{i}_present`, `_x`, `_y`, `_hp`, `_baneling` | 5 nearest targets, `target_0` closest |
| 65 | `selected_count` | Units selected (scale 50) |
| 66 | `self_weapon_cooldown_mean` | Mean own weapon cooldown (scale 50) |
| 67 | `screen_visibility_frac` | Fraction of screen tiles currently visible |
| 68–71 | `available_fn_{0..3}` | `no_op`, `select_army`, `Move_screen`, `Attack_screen` available. `available_fn_0` is always 1, so it also acts as the constant input the linear policies lack |
| 72–73 | `minimap_enemy_cx`, `minimap_enemy_cy` | As in the other presets (scale 64; neutral objective on `MoveToBeacon` / `CollectMineralShards`) |

All other scales are 1.

**Positions** are screen positions mapped to -1 (left / top) … 1 (right / bottom), 0 at the centre, so `action_x = (obs_x + 1) / 2`. A sigmoid head copies a position roughly with a weight of about 2 on it (`sigmoid(2v)` is within 0.12 of `(v + 1) / 2`). Targets are absolute for the same reason: the click is absolute.

**Own-unit slots.** Own units on screen only (PySC2 `feature_units`).

- Up to 10 units: one slot per unit, at its exact position.
- More than 10: the two closest groups are merged until 10 are left (centroid linkage); each slot is a cluster centroid. About 0.25 ms per step for 25 units and 8 ms for 200.
- **Slot order** is kept from step to step by unit tag: a slot keeps its unit, and a cluster takes the slot it shares most units with. When a cluster splits, the larger part keeps the slot, and one anchor member decides ties. A fixed spatial order was rejected because units would change slot every time one passed another.
- **Clusters still churn.** Above 10 units, marching units change slot in about a fifth to a third of unit-steps in simulation: pixel rounding changes which units get merged, and tags cannot remove that.
- **Tags** come from PySC2's `raw_units` (`feature_units` has `tag = 0`), which this preset alone requests (`use_raw_units`); the action interface is unchanged. It costs PySC2 about 0.4 ms per step at 30 units and 1.4 ms at 120. Without tags, groups are matched by position, and a tight group that moves several pixels per step mixes its slots up.
- The tracker stores one position and the member tags per slot and is cleared at episode reset.

**Targets** are enemy units, plus neutral ones on `MoveToBeacon` and `CollectMineralShards`. "Nearest" is the distance to the closest own unit (not to the army's centre), or to the screen centre when no own unit is visible. Five covers all four Banelings of `DefeatZerglingsAndBanelings` when they are the closest; if Zerglings are closer, some Banelings are left out.

**Size.** Weight counts per preset are in the two tables under
[Covariance: full or diagonal](#covariance-full-or-diagonal). Use `fn_subset: minigame_move` for the
evolutionary policies: CMA-ES keeps a full covariance matrix, which needs about 14 MiB at 444 weights and 5.1 GiB at 8,732. 444 is still five times the 15-dim search, so expect slower convergence. The tabular policies are not suited to 74 dims. No training run has used this preset yet.

**Actions.** `fn_subset: minigame_move` orders whatever is selected, which after `select_army` is everyone. To order single units or clusters, see [slot selection](#slot-selection-issue-641).

**Camera.** Units and targets off screen are not listed.

### Backward compatibility / weight migration

- Existing minigame champions (15-dim) keep loading under `minigame`, `ladder` and `rich` because the minigame block is the prefix of those three presets and `WeightedLinearPolicy.from_cfg` / `SC2MultiHeadLinearPolicy.from_cfg` default missing weights to zero.
- Existing pre-#126 ladder champions (21-dim) load against the new 46-dim ladder spec the same way: weights for the new feature names initialise to zero, weights for the original 21 keys load unchanged.
- Pre-#122 weight files with `spatial_{0..8}_weights` keys are silently ignored; the new `x_weights` / `y_weights` initialise to zero (sigmoid head emits the centre of the screen until training drifts the weights).

---

## APM limiting

Set `max_apm` in `training_params.yaml` to constrain the agent to at most that many real actions per minute, using a rolling token-bucket:

```yaml
max_apm: 300      # e.g. 300 APM ≈ human intermediate level
apm_burst_s: 2.0  # allow bursts up to 2 seconds of budget
```

`no_op` actions (fn_idx 0) are always free and never consume a token — they are not counted in real SC2 APM either. When the budget is exhausted, the intended action is replaced by `no_op`. Leave `max_apm` unset (null) for no limit.

---

## Fog-of-war belief system

Set `enable_belief: true` in `training_params.yaml` to activate the belief + info-gain observation extension:

```yaml
enable_belief: true
```

This adds **three extra dims per minimap cell** to the chosen preset (value, confidence and staleness): 3,072 with the shipped 32×32 `region_grid`. The belief module tracks last-known enemy supply per region and decays confidence exponentially over time. A small intrinsic scouting reward (`scout_drive_weight` in `belief_config.yaml`) incentivises the agent to visit stale regions.

Belief parameters live in `games/sc2/config/belief_config.yaml`:

| Key | Default | Description |
|---|---|---|
| `region_grid` | `[32, 32]` | Minimap partition (rows × cols); determines belief vector length |
| `decay_tau` | `30.0` | Confidence half-life in seconds |
| `scout_drive_weight` | `0.1` | Coefficient on intrinsic per-step scouting reward |
| `scout_horizon_s` | `60.0` | Seconds until a region reaches full staleness |
| `stale_threshold` | `0.5` | Confidence below which re-discovery is rewarded |
| `never_seen_bonus` | `2.0` | Multiplier for first-time region discovery |

---

## Action space

Continuous: `Box([0, 0, 0, 0], [5, 1, 1, 1], shape=(4,))`

| Output | Range | Description |
|---|---|---|
| `fn_idx` | [0, 5] | Integer selecting the SC2 function to call |
| `x` | [0, 1] | Normalised screen X coordinate |
| `y` | [0, 1] | Normalised screen Y coordinate |
| `queue` | [0, 1] | Whether to queue the action (0 or 1) |

`SC2MultiHeadLinearPolicy` (the `sc2_genetic` default) emits **continuous** `(x, y)` via a sigmoid head, so it can target any pixel on the screen rather than collapsing onto a fixed grid (issue #122).

Tabular / discrete-output policies (`epsilon_greedy`, `ucb_q`, `sc2_neural_dqn`, the discrete LSTM head) read from `DISCRETE_ACTIONS` in `games/sc2/actions.py`, which has `2 + N×N` rows (default `N = SCREEN_GRID_RESOLUTION = 8`, so 66 rows):

- Row 0: `no_op` (issue #127 — required for "stand still and shoot" tactics)
- Row 1: `select_army` (also the warmup action; the deferred-action queue described below auto-emits it when a chosen action requires any unit selected and none is)
- Rows 2…65: `Move_screen` to each cell centre of an 8×8 grid covering the screen at one-cell-per-8-pixels granularity

**Tech-tree-gated mask + deferred-action queue (issue #346).** Every fn_idx has a `Preconditions` record in [`games/sc2/tech_tree.py`](tech_tree.py) with (a) required buildings (OR-sets in DNF form, e.g. `Spire` needs `Lair OR Hive`), (b) required upgrades/research, (c) required selection type (none, any unit, or one of a named set of unit-types). `info["available_fn_ids"]` is now race ∩ PySC2 `available_actions` ∩ tech-tree ∩ selection-filtered, so an action like `Build_FusionCore_screen` is masked off until a Starport actually exists on the map. The PySC2 part describes the current selection only, so it is applied to an action only when its selection requirement is already met; an action that still needs a `select_*` goes through the deferred-action queue and stays in the mask only when that selection can be made (`select_army`, `select_idle_worker`, or a `select_point` on a unit of the right type that is on screen). A producer that is not on screen therefore hides its `Train_*` actions. For the move, attack, stop and hold functions that `select_point` goes on a unit that can move, a worker last, never on one that cannot move (a building, a larva, an egg, most cocoons and burrowed forms); with no army and nothing else on screen they are not offered. `Rally_*` orders are for buildings, so a building also counts for them. PySC2 spells four names differently (`Train_Viking_quick` is `Train_VikingFighter_quick`; `Train_Ravager_quick`, `Train_BroodLord_quick` and `Train_Lurker_quick` are `Morph_*`): `PYSC2_NAMES` in [`games/sc2/actions.py`](actions.py) translates them. fn_idx 106 and 115 are both `Morph_BroodLord_quick`. PySC2's `available_actions` is documented to check unit/ability requirements but **not** building prerequisites or arguments (PySC2 issues [#163](https://github.com/google-deepmind/pysc2/issues/163), [#291](https://github.com/google-deepmind/pysc2/issues/291)) — this hardcoded table closes that gap. Previous race-only filtering (PR #311) and reactive `select_army` substitution (PRs #307, #322) have been removed; their job is now done by the mask plus the queue.

**Self-play** (`self_play: true`): each player has its own copy of the client's per-player state (`_PLAYER_STATE` in [`client.py`](client.py)): the last function, the score, the explored map, `available_actions`, the function mask, the buildings seen and the unit positions. The opponent's order is checked against its own `available_actions`. It has no deferred-action queue.

When the policy emits an action whose selection requirement is unmet, `SC2Client._resolve_action()` emits the right `select_*` *this* tick and stores the original action in a 1-slot deferred-action FIFO so it replays *next* tick. The selector prefers `select_idle_worker` for Build actions, but falls back to `select_point` on a visible worker when no worker is idle (every SCV is mining/building) — issue #346 specifically required workers that aren't idle to still be selectable. For Train_* and Morph_* the resolver `select_point`s the producing building (Barracks, Stargate, Lair, …) cached from `feature_units` each step; with none on screen the action is not offered. A 1-step `select_army` warmup is still issued at the start of every episode (via `SC2Adapter.build_warmup`).

When DEBUG logging is enabled, `SC2Client` also dumps a readable game-state snapshot every ~10 s of wall-clock time: currently-owned friendly units (counts), currently-owned buildings, completed upgrades/research, currently-selected unit type, and the available action set with the unit/building each action needs selected. This makes it easy to verify the mask is doing the right thing without tailing 22.4 obs/s of raw step logs.

**Refinery target snap (issue #402).** `Build_Refinery_screen`, `Build_Assimilator_screen`, and `Build_Extractor_screen` only succeed when the target pixel sits on a vespene geyser; the policy's continuous `(x, y)` almost never lines up. `SC2Client` tracks every visible neutral vespene geyser each step (`alliance == 3` rows in `feature_units` whose unit-type name is in `GEYSER_NAMES`) and, before issuing the PySC2 call, rewrites the target coordinates of any Refinery-style action to the nearest cached geyser. Geysers with a refinery already on top vanish from the neutral list (the friendly building takes their place), so occupied geysers are implicitly excluded. When no geyser is on screen the action passes through unchanged — PySC2 will then no-op it, identical to the pre-snap behaviour.

### Slot selection (issue #641)

`select_slot_0` … `select_slot_9` select the unit or cluster in that own-unit slot; the next `Move_screen` / `Attack_screen` then orders only those units, and `select_army` goes back to the whole army. Opt-in:

```yaml
policy_type: sc2_cmaes            # or sc2_genetic
obs_spec_preset: move_attack_split
policy_params:
  fn_subset: minigame_split       # no_op, select_army, Move_screen, Attack_screen, select_slot_0..9
```

**`move_attack_split` (84 dims)** is `move_attack` (inputs 0–73, unchanged) plus `own_{i}_selected` (inputs 74–83): the share of slot `i`'s units that are selected. It is a separate preset so that weights already saved under `move_attack` keep their shape. Slot actions are rejected with a preset that has no slots. Plain `move_attack` has them, so it is accepted too, but the policy then sees only how many units are selected (`selected_count`), not which slots.

**Translation** (`SC2Client`, from the slot tracker's last observation):

- One unit: `select_point` on the unit's screen position.
- A cluster: `select_rect` over the bounding box of its members (widened by one pixel each way if they all share one pixel). **The box also selects other own units inside it**, which is likely when clusters interleave. Nothing prevents this; `own_{i}_selected` shows the policy what was actually selected. Clusters only exist above 10 own units.
- Empty slot: masked out of the policy's action choice (`info["available_slot_fn_ids"]`); if one still arrives it is a `no_op`, never a click.
- **Overlap.** A click selects one unit, and not always the intended one when two stand close. Checked in a running game ([#649](https://github.com/espenhk/gamer-ai/issues/649), two marines): 74 of 74 selections were right with the marines more than 1.5 px apart, but 8 of 11 at 1 px or less and 12 of 17 at 1 to 1.5 px; a second run of 173 checks had every miss at 2 px or closer. A miss selected the other marine, never none or both, and `own_{i}_selected` reported it. Two marines on one pixel and the units a cluster box catches are not checked. [Per-unit control](#per-unit-control-issue-766) orders units by tag and has none of these limits.

**Why ten functions rather than one with a slot argument.** The action stays `[fn_idx, x, y, queue]`, each empty slot can be masked on its own, and the existing argmax head needs no change. A single slot output would be a number cut into ten bins, which puts an order on the slots that means nothing and cannot skip empty ones. PySC2 raw actions (`Move_pt` with `unit_tags`) need no selection step, but `use_raw_actions` replaces the whole screen interface, so the slot actions do not use them; [per-unit control](#per-unit-control-issue-766) does.

**Cost.** Every function row is one weight per input: `minigame_split` is (14 + 2) × 84 = 1,344 weights, against 444 for `move_attack` with `minigame_move`. CMA-ES keeps a 1,344² covariance matrix (about 124 MiB at its peak) and adapts it slowly. A list with only the slots a map can fill is cheaper, e.g. two marines on `CollectMineralShards`: `[no_op, select_army, Move_screen, select_slot_0, select_slot_1]` = 588.

**What a linear policy can and cannot do with it.** It can learn which slot to select (each row sees every slot's count and selected flag). The `x` / `y` head is shared and linear, so it can shift the target by which slot is selected but cannot switch to "the shard nearest the selected unit"; [target orders](#target-orders-issue-649) add that. The equal-budget comparison of the action sets is still open ([#649](https://github.com/espenhk/gamer-ai/issues/649)).

**Other policies.** Only `sc2_genetic` and `sc2_cmaes` take `fn_subset` ([why](#which-policies-can-use-which-action-set)). The function table, `fn_subset: all` (116 functions), `DISCRETE_ACTIONS` and the rich preset are unchanged, so no other policy can emit a slot action or target order. A replay's `select_point` still clones as `select_point`; no replay action maps to `select_slot_*`, so with `--bc` those rows start at zero.

---

### Target orders (issue #649)

The linear policies have one `x` / `y` head for all functions, so after [selecting a slot](#slot-selection-issue-641) they cannot say "go to the shard nearest this marine". Ten more opt-in functions can:

| Function | Sends | To |
|---|---|---|
| `move_target_0` … `move_target_4` | `Move_screen` | the j-th nearest target to the selected units |
| `attack_target_0` … `attack_target_4` | `Attack_screen` | the same target |

```yaml
# training_params.yaml
obs_spec_preset: move_attack_targets
policy_params:
  fn_subset: minigame_targets     # minigame_split plus the ten functions above
  # or a short list for two marines on CollectMineralShards:
  # fn_subset: [no_op, select_army, select_slot_0, select_slot_1, move_target_0, move_target_1]
```

So `select_slot_0`, `move_target_0`, `select_slot_1`, `move_target_0` sends two marines to the shard nearest each.

**`move_attack_targets` (94 dims)** has the inputs of `move_attack_split`, in the same order and under the same names, with two differences:

- `target_{j}_*` (and so `move_target_{j}`) ranks targets by distance to the **selected** own units, to the nearest of them if several are selected, and to any own unit if none is. With the whole army selected this is the `move_attack` ranking.
- It adds `own_{i}_busy` (inputs 84–93): the share of slot `i`'s units that have an order. A linear policy has no memory, so without it nothing says that the selected marine has already been sent and the next one is due.

**Translation** (`SC2Client`): the click is the pixel of target `j` in the last observation; the action's `x` / `y` are ignored. Reward shaping and analytics see what was sent (`action_fn_idx` 2 or 3 and the real click); the action counts keep the function's own name.

**Mask.** A function is offered only while target `j` exists and PySC2 lists `Move_screen` / `Attack_screen` (`info["available_target_fn_ids"]`). `attack_target_j` is never offered on [`CollectMineralShards`](#recommended-action-set-per-minigame). One that arrives anyway, or under another preset, is a `no_op`. The functions are rejected at start-up without this preset, because the other presets rank targets differently.

**Weights** (CMA-ES or genetic, per function row one weight per input, plus the two `x` / `y` rows):

| Choice | Function rows | on 84 inputs | on 94 inputs |
|---|---:|---:|---:|
| `minigame_split` (slots only) | 14 | 1,344 | 1,504 |
| `minigame_targets` | 24 | 2,184 | 2,444 |
| two marines, list above | 6 | 672 | 752 |

(84 is `move_attack_split`, shown for comparison; target orders need the 94-input preset.)

**Designs not taken.**

- *One compound "slot i: go to its nearest target" function.* 10 rows (20 with an attack form), so no cheaper. It takes two game steps per order, can never pick the second-nearest target, so two units with the same nearest target cannot be told apart, and it writes the greedy split into the action. What would be left to learn is which slot to order and when.
- *The `x` / `y` head as an offset from the selected slot.* No extra rows, but the offset to a target is a product of "which slot is selected" and positions, which a linear head cannot form. With selection-ranked targets in the observation, the existing absolute head can copy `target_0_x` / `_y` only approximately (a sigmoid is not a straight line), and shards are a few pixels wide.

**What is scripted and what is learned.** `move_target_0` does the pathing: the nearest shard to a selected marine needs no learning. The policy still has to learn which slot to select, when to order and when to leave it, which target rank (two marines can have the same nearest shard, and nothing in the observation says where the other one is heading), move or attack, and, with `Move_screen` still in the subset, where to run from Banelings. Hand-set weights in `tests/test_sc2_target_orders.py` show that a linear policy can express the two-marine split; no run has shown that training finds it.

**Checked in a running game** ([#649](https://github.com/espenhk/gamer-ai/issues/649)): the click on a
shard and on a roach, `order_length` behind `own_{i}_busy`, and `attack_target_0` on a shard (no
movement in 12 trials). **A move onto an enemy follows it**: on `DefeatZerglingsAndBanelings`,
`move_target_j` and `attack_target_j` on a zergling or baneling issue an order that holds that unit's
tag, not the clicked point; `move_target_j` follows while approaching and then turns into an attack
order ([#639](https://github.com/espenhk/gamer-ai/issues/639), 2 trials each).

**Other policies.** Only `sc2_genetic` and `sc2_cmaes`. With `--bc`, no replay action maps to a target order, so those rows start at zero.

### Spread line (issue #691)

`spread_line` sends the own units to a line in front of the enemy. A scripted
player that did this at every wave of `DefeatZerglingsAndBanelings` scored
129 ± 49, spreading once scored 70 ± 7 and attacking as one ball 36 ± 16
(20 episodes each, issue #639). "`spread_line` when offered, else
`attack_target_0`" scores 129.2 ± 49.3 in the game, the same as the script seed
by seed (SC2 4.10, 20 episodes).

```yaml
# training_params.yaml
map_name: DefeatZerglingsAndBanelings
obs_spec_preset: move_attack_spread
# spread_line_params: {standoff_px: 18, gap_px: 9, hold: true}
policy_params:
  fn_subset: minigame_spread
  initial_fn_bias: {spread_line: 4.0, attack_target_0: 2.0}
```

One action id covers the whole manoeuvre, and each use sends at most one order:

1. For each own unit in turn: select it, then on the next use move it to its
   point. If another order (not `no_op`) comes in between, the unit is selected
   again.
2. While any unit has an order, wait (`no_op`), so that an attack order does not
   pull the line apart or restart a fight. Between waves it also waits. Units
   that block each other keep a move order for ever, so after 5 observations in
   which no own unit moved and none had a weapon cooldown, orders are no longer
   waited for.
3. Reselect the army, so that the next order goes to every unit.

Then the action is masked until a unit gets an order again (it waits through it)
or a new wave appears. A policy that picks `spread_line` whenever it is offered
and `attack_target_0` otherwise therefore plays the measured script, with one
difference: the script attacked the nearest baneling first, `attack_target_0`
attacks the nearest target. In the game this made no difference (10 episodes).
The bias above starts a search from that policy.

The line stands `standoff_px` short of the enemy centroid, perpendicular to the
line between the two centroids, with `gap_px` between units, ordered by where
each unit already stands along it. It is planned at the first use of a wave; a
wave is new when the visible enemy count rises by more than 3 in one step.

| `spread_line_params` key | Default | Meaning |
|---|---|---|
| `standoff_px` | 18 | Distance from the enemy centroid to the line, in pixels of a 64-pixel screen (scaled with `screen_size`) |
| `gap_px` | 9 | Distance between neighbouring units, same unit |
| `hold` | true | `false`: no waiting; the army is reselected and the action masked as soon as the last unit is ordered |

The 9-pixel gap and 18-pixel standoff are the measured values. `hold: false`
scored 81.0 ± 19.7, against 138.9 with `hold` on the same 10 seeds.

The action needs visible enemies. The adapter rejects it on the minigames that
have none (`MoveToBeacon`, `CollectMineralShards`, `BuildMarines`,
`CollectMineralsAndGas`). On a map where the enemy is not visible at the start
(`FindAndDefeatZerglings`) it only waits until an enemy comes on screen, so use
`hold: false` there or leave it out.

**`move_attack_spread` (96 dims)** is `move_attack_targets` (inputs 0–93,
unchanged) plus `spread_unplaced` (own units not yet ordered to the line, scaled
by 10) and `spread_available` (1 while the action is offered).

`minigame_spread` is `Move_screen` (the retreat: the policy chooses the point),
`attack_target_0` and `spread_line`: 3 functions and 480 weights under
`sc2_cmaes`, against 2,444 for `minigame_targets`. It needs no `select_army`
(step 3 reselects) and no `no_op` (step 2 waits). A `Move_screen` while
`spread_line` is waiting moves only the selected units, which until step 3 is the
last unit placed.

A ready-made run is in `config/long_cmaes_dzb_spread.yaml`.

Replay extraction for behaviour cloning leaves the two spread inputs at 0, and
demonstrations never contain the action.

### Per-unit control (issue #766)

Every action above orders the selected units together. With
`obs_spec_preset: per_unit`, one small shared policy looks at each own unit's
own view and gives that unit its own order, all units in the same game step.

```yaml
# training_params.yaml
map_name: DefeatZerglingsAndBanelings
obs_spec_preset: per_unit
policy_type: sc2_cmaes            # or sc2_genetic
policy_params:
  initial_weights: spread_focus        # the best hand-written reference
```

A ready-made run is in `config/long_cmaes_dzb_per_unit.yaml`.

**How orders are issued.** The client asks PySC2 for its raw interface
(`use_raw_actions`, `use_raw_units`, `raw_resolution` 512) and sends one raw
command per unit (`Attack_unit`, `Move_pt`, `HoldPosition_quick` with that
unit's tag) in a single `step`. Checked in a running game (SC2 4.10): nine
marines given nine different move points in one step each walked towards their
own, and seven `Attack_unit` orders each held the requested enemy's tag. Units
are read from PySC2's unit list, not from the drawn screen, so a unit under
another one is still seen and can still be ordered
([#758](https://github.com/espenhk/gamer-ai/issues/758) does not apply to this
preset). The screen actions, and every other preset, are unchanged.

**Observation.** A matrix with one row per own unit (32 rows, tag order, zero
padding). `ObsSpec` describes one row. Distances are in game units (the map's
playable area is 22 x 16), scaled by the values shown:

| Input (prefix `unit_`) | Scale | Meaning |
|---|---|---|
| `present` | 1 | 1 for a unit, 0 for padding; the constant input |
| `hp`, `weapon_ready` | 45, 1 | own health; weapon off cooldown |
| `baneling_present`, `baneling_dist`, `baneling_dx`, `baneling_dy` | 1, 10, 10, 10 | nearest baneling, relative to the unit (distance 20 when none) |
| `banelings_in_blast`, `banelings_in_range` | 4 | banelings within 2.6 / 5.75 |
| `baneling_on_me`, `baneling_near` | 1 | a baneling within 5 has this unit as its nearest / is within 5 of it |
| `zergling_present`, `zergling_dist`, `zergling_dx`, `zergling_dy` | 1, 10, 10, 10 | the same for the nearest other enemy |
| `zerglings_in_blast`, `zerglings_in_range` | 4 | |
| `ally_present`, `ally_dist`, `allies_in_blast` | 1, 10, 4 | nearest own unit; own units within 2.6 |
| `threatened_crowded` | 1 | `baneling_near` with an own unit within 2.6 |

**Orders.** The policy scores seven orders per unit and takes the highest:

| Order | What the unit is told |
|---|---|
| `attack_nearest` / `attack_baneling` / `attack_zergling` | attack that enemy |
| `attack_focus` | attack the lowest-health enemy in range (ties: banelings, then closest to the army); the nearest if none is in range |
| `retreat_baneling` | move 3 units directly away from the nearest baneling (sideways at a wall) |
| `spread` | move 3 units away from the own units within 2.6, or from the nearest one |
| `hold` | hold position |

An order with nothing to act on is not considered. The weights are 7 orders x 21
inputs = **147**, whatever the army size.

**What is specific to `DefeatZerglingsAndBanelings`.** Enemies of type Baneling
form one class and every other enemy is the "zergling" class, and the radii are
a marine's range and a baneling's blast. `DefeatRoaches` and
`FindAndDefeatZerglings` are accepted (roaches fall in the zergling class), but
untested, and there is no camera order, so units cannot go looking for unseen
enemies. Other maps, ladder play, self-play, `--play`, `--bc`, `enable_belief`
and `max_apm` are refused.

**Scores** (game score, SC2 4.10, seeds 100000..100099, `benchmark score
--seeds 100`, current episode seeding (`episode_seeding: 2`), one process each;
difference paired by seed against the whole-army play):

| Play | Mean ± standard error | Median | Min / max | Paired difference |
|---|---|---|---|---|
| Whole army, spread every wave (`spread_line` when offered, else `attack_target_0`) | 114.7 ± 4.2 | 113 | 26 / 257 | |
| Whole army, search centre of the first run at generation 100 ([#639](https://github.com/espenhk/gamer-ai/issues/639)) | 121.0 ± 4.4 | 118 | 26 / 273 | +6.3 ± 4.6 |
| Per unit, `nearest`: everyone attacks the nearest enemy | 35.1 ± 1.7 | 30 | 11 / 72 | -79.6 ± 4.6 |
| Per unit, `focus`: everyone attacks the weakest enemy in range | 42.5 ± 1.9 | 31 | 16 / 82 | -72.2 ± 4.8 |
| Per unit, `spread_focus`: step apart while a unit is within 2.6, else focus | **307.4 ± 7.6** | 328 | 118 / 416 | +192.7 ± 8.1 |
| Per unit, `spread_focus_calm`: as above, but a unit with one neighbour stays when a baneling is close | 303.4 ± 9.0 | 347 | 77 / 423 | +188.7 ± 9.1 |

The points are in not standing together: a per-unit policy that only shoots
scores below the whole-army spread, and the same policy with spacing scores 2.7
times it. Spread-and-focus variants that also shot banelings first or stepped
back from them scored lower on the tuning seeds (124 to 160 against 310, 20
episodes each). A human scores about 700.

The references were chosen on other seeds (200000..200019), so the 100 seeds
above played no part in picking them.

**Long run** (`config/long_cmaes_dzb_per_unit.yaml`: `sc2_cmaes` from
`spread_focus`, population 24, 4 episodes per candidate, 20 confirmation
episodes, 3 game workers, up to 350 generations). Measured in a trial of five
generations on a 4-core machine through `scripts/long_run.py` (three, a
snapshot, then a resume for two): about 3 minutes a generation and 5 when a new
champion is confirmed, so 350 generations are about 18 to 25 hours. Episodes get
longer as play improves, so expect the upper end. The trial's champion scored
449.9 ± 18.0 on seeds 100000..100019, where `spread_focus` scores 292.9 (paired
difference +157 ± 31); its search centre scored 345.7. `--eval` and `benchmark score` play a saved
per-unit champion; `--play` does not.

### Which policies can use which action set

| Action set | `sc2_genetic`, `sc2_cmaes` | `sc2_reinforce`, `sc2_lstm`, `sc2_neural_net`, `sc2_neural_dqn`, `sc2_hierarchical`, `sc2_cnn`, `epsilon_greedy`, `ucb_q` |
|---|---|---|
| default functions | yes | yes |
| `fn_subset` (`minigame_move`, slots, target orders, spread line) | yes | refused at start-up |
| `obs_spec_preset: per_unit` | yes | refused at start-up |

The others are refused, not silently ignored. Each of them has its own fixed
action encoding (a softmax or scalar over the 6 default functions, or the
`DISCRETE_ACTIONS` table), so each would need a new action head, and the
gradient and Q-learning types would also need to learn from many units sharing
one reward.

## Rewards

Configured in `games/sc2/config/reward_config.yaml`.

| Parameter | Default | Description |
|---|---|---|
| `score_weight` | 0.0 | Multiplied by the PySC2 cumulative-score delta each step. `0.0` for ladder (rely on `economy_weight`, the progression block, and terminal bonuses); raise to ~`0.05–1.0` for minigames where the cumulative score is the task signal. |
| `beacon_distance_weight` | 0.0 | Training-only dense signal for `MoveToBeacon`. Each step pays `beacon_distance_weight × (previous − current marine-to-beacon distance) / screen size`; moving away costs the same, so oscillating earns nothing. The step on which the score rises is skipped (the beacon has jumped), as is a step where the marine or beacon is not visible (the next visible step is compared with the last one). It changes the training reward, and so champion selection and the training curves, but not the score reported by `python -m games.sc2.benchmark score`. The `long_*_mtb` configs use `1.0`: closing in on a typical beacon is worth about 0.4, against 1 for reaching it. On `CollectMineralShards` the target is the centroid of all shards, so leave it at `0.0` there. |
| `win_bonus` | 100.0 | One-time reward when `player_outcome > 0` (win). Only fires on ladder maps — minigames never set `player_outcome`. |
| `loss_penalty` | −100.0 | One-time penalty when `player_outcome < 0` (loss). Only fires on ladder maps. Always active regardless of `score_weight`. |
| `step_penalty` | −0.002 | Flat per-step time cost. |
| `idle_penalty` | 0.0 | Per-step penalty when `army_count == 0` and `food_used < food_cap`. Nudges the agent to build or train units on economy-focused maps (BuildMarines, CollectMineralsAndGas). |
| `idle_worker_penalty` | −0.1 | Per-step penalty scaled by `idle_worker_count`. Workers should always be mining or building — each idle worker subtracts this amount per step. Recommended range for economy/ladder maps: `−0.05` to `−0.5`. |
| `idle_bonus` | 0.0 | Per-step bonus when the agent issues `no_op` AND friendly units are within effective attack range of a visible enemy. Off for ladder; enable on combat minigames. Makes "stand still and shoot" learnable on combat minigames (DefeatRoaches, DefeatZerglingsAndBanelings). Uses a curated unit-range table in `games/sc2/client.py`; a 5% inside-range margin prevents edge-of-range stalling. |
| `move_exploration_bonus` | 0.02 | Per-step bonus when a `Move_screen` command is issued and the friendly-unit centroid lands in a currently-unexplored cell of the screen grid. Small on ladder (screen-cell coverage is a weak proxy for useful movement); larger on movement minigames. Combats hyperfixation on one corner. Moves sub-threshold (`_MOVE_MIN_MEANINGFUL_FRAC` ≈ 9% of screen width) from the previous target receive no bonus. |
| `move_exploration_grid_size` | 8 | Cells per axis of the screen exploration grid (8 → 8×8 = 64 cells). Higher = finer granularity, harder to fully explore. |
| `move_exploration_decay_steps` | 50 | Steps before an explored cell can be rewarded again on a return visit. `0` = never expire (once per cell per episode); larger keeps areas "explored" longer. |
| `move_repeat_penalty` | −0.02 | Penalty when a `Move_screen` target is within `_MOVE_MIN_MEANINGFUL_FRAC` of the previous move target. Covers both exact repeats and stutter steps. |
| `move_self_penalty` | −0.02 | Penalty for issuing `Move_screen` to the centroid of currently-visible friendly units. Discourages "move where we already are". |
| `attack_move_bonus` | 0.0 | Per-step bonus when the agent issues `Attack_screen` (fn_idx 3) targeting empty ground while enemies are visible (A-move). On ladder, combat shaping is folded into the single `attack_bonus`. Encourages units to fight rather than retreat or idle. |
| `click_attack_bonus` | 0.0 | Per-step bonus when the agent issues `Attack_screen` directly on a visible enemy unit. Set higher than `attack_move_bonus` to favour precision targeting over A-moves. Subject to `click_attack_cooldown_steps`. |
| `click_attack_cooldown_steps` | 8 | Minimum steps between rewarded target switches for `click_attack_bonus`. Clicking the same unit again passes immediately; rapidly switching targets is withheld until this many steps have elapsed. |
| `attack_bonus` | 0.1 | Per-step bonus whenever `Attack_screen` (fn_idx 3) is issued, regardless of whether the target is a unit or open ground. Kept small on ladder so it nudges engagement without dominating the return. Simpler alternative to enabling `attack_move_bonus` and `click_attack_bonus` separately; all three can be active simultaneously. |
| `attack_friendly_penalty` | −10.0 | Per-step penalty when an `Attack_screen` target lands on or near the centroid of visible friendly units (ally fire). Penalised heavily to deter friendly-fire regardless of intent. |
| `unit_loss_penalty` | −1.0 | Penalty per army unit lost each step (drop in `army_count`). Two units dying simultaneously yields 2× the penalty. |
| `damage_taken_penalty` | −0.01 | Penalty per raw HP+shield point lost across visible friendly units each step (issue #401). Small per-HP weight so a 40-HP Marine loss costs ~0.4 — comparable to a single `unit_loss_penalty` hit — while staying tolerant of feature_units off-screen noise (units that walk off-camera also lower `total_self_hp`). Set to `0.0` to disable, or raise on combat minigames where the whole fight is on screen. |
| `passive_under_fire_penalty` | 0.0 | Per-step penalty when enemies are within attack range of friendly units and the agent did not issue `Attack_screen`. Discourages retreating or idling under fire. Disabled by default; discrete SC2 policies cannot issue `Attack_screen`. |
| `small_selection_bonus` | 0.0 | Per-step bonus for unit-targeted commands (`Move_screen` / `Attack_screen` / `Harvest_Gather_screen`) when the active selection is a single unit or under 50% of visible friendlies. Encourages micro over full-army commands. |
| `economy_weight` | 0.01 | Coefficient on the (minerals + vespene) delta each step. Recommended `0.01` for ladder maps; `0.0` for minigames to avoid double-counting with `score_weight`. |
| `new_action_unlock_bonus` | 5.0 | One-shot bonus the first time a tech-gated fn_idx becomes fully executable in an episode. An action is tech-gated if its preconditions include a required building (e.g. `Train_Marauder_quick` needs BarracksTechLab) **or** its selection target is a production building that itself requires construction (e.g. `Train_Marine_quick` needs Barracks; `Train_Hellion_quick` needs Factory; `Train_Zealot_quick` needs Gateway). Basic-worker trains (`Train_SCV_quick`, `Train_Drone_quick`, `Train_Probe_quick`) and always-available actions (`no_op`, `select_army`, `Move_screen`, `Attack_screen`) are excluded. Recommended range: `1.0–10.0`. |
| `new_action_usage_bonus` | 0.1 | Per-step bonus when the agent actually issues a tech-gated fn_idx that has already been unlocked this episode. Same fn_idx filter as `new_action_unlock_bonus`. Complements it by rewarding sustained use, not just first discovery. Fires up to `new_action_usage_max_uses` times per fn_idx per episode then goes silent. Recommended range: `0.1–2.0` (keep smaller than `new_action_unlock_bonus`). |
| `new_action_usage_max_uses` | 50 | Cap on how many times per fn_idx per episode `new_action_usage_bonus` fires. After this many uses the bonus is silenced for that fn_idx for the rest of the episode. |
| `build_bonus` | 0.5 | Per-step bonus when the agent issues a build (structure) category action — supply depots, barracks, factories, refineries, and all other construction fn_idxs (issue #416). Encourages investing mineral income into infrastructure. Fires once per env step; scaled by `n_ticks`. Recommended range: `0.2–1.0`. Set `train_bonus` to `4×` this value. |
| `build_repeat_penalty` | −0.5 | Per-step penalty when the agent issues the same build fn_idx on two consecutive env steps. The first issuance is always unpenalised; any subsequent repetition of the *same* fn_idx without an intervening non-build action fires the penalty. Catches "Can't find placement location" spam loops. Set to `−build_bonus` to make repeated build spam net-zero. Recommended range: `−0.3` to `−1.0`. The shipped ladder config uses `−0.5`. |
| `train_bonus` | 2.0 | Per-step bonus when the agent issues a train (unit production) category action — workers, marines, zealots, and all other unit-production fn_idxs. Intended to be `4 × build_bonus` to reflect that unit production has more immediate combat impact than placing a structure. Fires once per env step; scaled by `n_ticks`. Default: `2.0` (= `4 × 0.5`). |
| `train_repeat_penalty` | −2.0 | Per-step penalty when the agent issues the same train fn_idx on two consecutive env steps. Mirrors `build_repeat_penalty` — catches spam loops where the agent re-queues the same unit without waiting for production to complete. Set to `−train_bonus` to make repeated train spam net-zero. Recommended range: `−0.8` to `−4.0`. The shipped ladder config uses `−2.0`. |
| `resource_banking_penalty` | −0.0005 | Per-step penalty proportional to excess minerals above `mineral_banking_threshold` or vespene above `gas_banking_threshold`. Nudges the agent to invest hoarded resources. Recommended range: `−0.0001` to `−0.001`. |
| `mineral_banking_threshold` | 300.0 | Minerals above this count as "banked" for `resource_banking_penalty`. |
| `gas_banking_threshold` | 200.0 | Vespene above this count as "banked" for `resource_banking_penalty`. |
| `supply_block_penalty` | −0.1 | Per-step penalty while supply-blocked (`food_used >= food_cap` and `food_cap < 200`). Production halts when capped — the most common ladder macro failure. Recommended range: `−0.05` to `−0.5`. |
| `supply_growth_bonus` | 1.0 | Bonus per point of `food_cap` increase (build supply structures / expand — a new base also raises the cap). Only increases are rewarded. Recommended range: `0.5–3.0`. |
| `worker_growth_bonus` | 1.0 | Bonus per point of `food_workers` increase (train workers). Pairs with `idle_worker_penalty`. Only increases are rewarded. Recommended range: `0.5–3.0`. |
| `army_growth_bonus` | 1.0 | Bonus per point of `food_army` increase (produce combat units). Only increases are rewarded — losses are handled by `unit_loss_penalty`. Recommended range: `0.5–3.0`. |
| `tech_building_bonus` | 5.0 | One-shot bonus the first time each friendly structure *type* is seen this episode (climbing the build tree). Fires once per structure type per episode. Recommended range: `2.0–10.0`. |
| `expansion_bonus` | 10.0 | One-shot bonus each time the friendly town-hall count reaches a new episode maximum (an expansion). Counted from currently-visible town halls (a base built fully off-camera may be missed); the running maximum keeps the signal monotonic and never rewards the starting base. Recommended range: `5.0–25.0`. |
| `scout_bonus` | 20.0 | Bonus proportional to the increase in `minimap_explored_frac` each step (revealing new map). Captures scouting that screen-local `move_exploration_bonus` cannot. The per-step fraction delta is tiny, so the weight is large. Recommended range: `5.0–50.0`. |

### Recommended presets

The bundled file **ships tuned for ladder play** (`score_weight: 0.0`, outcome-driven bonuses, and the macro-progression block enabled). It is the default; no override is needed for Simple64-style 1v1 maps.

**Combat / movement minigame:** raise `score_weight` to ~`0.05–1.0` (the cumulative score is the task signal), zero the macro-progression block (`supply_block_penalty`, `supply_growth_bonus`, `worker_growth_bonus`, `army_growth_bonus`, `tech_building_bonus`, `expansion_bonus`, `scout_bonus`, `new_action_unlock_bonus`, `new_action_usage_bonus`, `resource_banking_penalty`, `build_bonus`, `build_repeat_penalty`, `train_bonus`, `train_repeat_penalty`), and enable the combat shaping (`idle_bonus`, `attack_move_bonus`, `click_attack_bonus`); for BuildMarines set `idle_penalty: -0.05`.

**Ladder essentials (already the shipped defaults):**

```yaml
score_weight: 0.0
win_bonus: 100.0
loss_penalty: -100.0
step_penalty: -0.002
economy_weight: 0.01
supply_block_penalty: -0.1
supply_growth_bonus: 1.0
worker_growth_bonus: 1.0
army_growth_bonus: 1.0
tech_building_bonus: 5.0
expansion_bonus: 10.0
scout_bonus: 20.0
new_action_usage_bonus: 0.1
```

The reward calculator exposes a per-component breakdown via `compute_with_components()`. `SC2Env` accumulates per-episode totals into `info["episode_reward_components"]`, plotted as `reward_components.png` in the analytics output so you can attribute episode reward to individual terms.

---

## Example commands

### Single experiment

```bash
# MoveToBeacon (default map)
python main.py my_sc2_run --game sc2
```

To use a different map, edit `map_name` in `games/sc2/config/training_params.yaml` before running.

Results are saved to `experiments/sc2_<map>/my_sc2_run/results/`.

### Interactive play (human vs. trained agent)

```bash
python main.py my_sc2_run --game sc2 --play
```

Loads the champion policy from a completed experiment and launches a two-player PySC2 session. You control one side via the normal SC2 UI; the trained agent drives the other. No weight updates occur. An episode summary (score, game loop, outcome) is printed at game end.

### Grid search

Create a YAML file modelled on `games/torcs/config/grid_search_template.yaml` with `game: sc2` and list-valued parameters, then run:

```bash
python grid_search.py my_sc2_grid.yaml --game sc2
```

To fan out a grid search across multiple SC2 instances on the same machine,
use distributed mode plus local worker auto-spawn:

```bash
python grid_search.py my_sc2_grid.yaml --game sc2 --distribute --local-workers 4
```

This starts one coordinator and four local `distributed.worker` subprocesses.
Each worker runs one experiment at a time, so up to four combinations run in
parallel (CPU/RAM permitting).

---

## Minigame benchmark (issue #486)

Sanity check that the evolutionary search converges at all on the easiest SC2 tasks, before more ladder reward-shaping work. Two grids cover `MoveToBeacon` and `CollectMineralShards` with `obs_spec_preset: minigame` and `step_mul: 8` (as in DeepMind SC2LE; 240 policy steps per episode):

| Grid (`games/sc2/config/`) | Sweep | Episodes per run | Total |
|---|---|---|---|
| `gs_minigame_benchmark.yaml` (`sc2_genetic`) | `population_size` `[20, 40]` × `elite_k` `[4, 8]` × `mutation_scale` `[0.05, 0.15]` × `eval_episodes` `[1, 2]` | 2,000–8,000 | 144,000 |
| `gs_minigame_benchmark_cmaes.yaml` (`sc2_cmaes`) | `population_size` `[20, 40]` × `initial_sigma` `[0.3, 1.0]`, `eval_episodes: 2` | 4,000–8,000 | 48,000 |

Both use `n_sims: 100`. Sweep axes are written as top-level `training_params` lists (nested `policy_params` lists are not expanded by `grid_search.py`).

```bash
# 1. Train (needs the SC2 binary; add `n_workers: N` to the YAML for parallel evaluation)
python grid_search.py games/sc2/config/gs_minigame_benchmark.yaml --game sc2 --no-interrupt
python grid_search.py games/sc2/config/gs_minigame_benchmark_cmaes.yaml --game sc2 --no-interrupt

# 2. Score each champion over 100 fresh, unseeded episodes (no weight updates, not real-time, no rendering)
python -m games.sc2.benchmark score experiments/sc2/sc2_*/*/gs_sc2_minigame_bench*/*/  # long runs: experiments/sc2/sc2_*/*/long_*/

# 3. Table: best run per map and policy against the published scores
python -m games.sc2.benchmark report experiments/sc2 --output benchmark_table.md
```

`score` writes `results/benchmark_score.json` into each experiment directory; a directory it cannot score is logged and skipped, and the command then exits non-zero. A `long_*` run is one directory: `experiments/sc2/sc2_genetic/MoveToBeacon/long_genetic_mtb`. Use it rather than `--eval` for benchmarking: `--eval` runs in real time (two minutes per episode). `report` marks a row **preliminary** when the run recorded fewer than 2,000 training episodes or was scored over fewer than 100, **partial budget** when it recorded fewer than its `training_params.yaml` asks for, and **no usable result** when its mean is at or below random play. It picks the best run by that same score, so with many runs per map the winner is biased upward a little; re-score it once more before quoting it.

### Seeded evaluation and paired comparison

There are two kinds of score, and they are not interchangeable:

| Command | Episodes | Written to | Use it for |
|---|---|---|---|
| `score <dir>...` (default) | `--episodes` (100) fresh, **unseeded** | `results/benchmark_score.json` | the `report` table against published means |
| `score <dir> --seeds N --out <file>` | the **fixed seeds** `--seed-start` .. `--seed-start + N - 1` (default start 100000) | one JSON line per episode in `<file>` | long-run reports; comparing policies on the same episodes |

```bash
# 100 seeded episodes of the champion; replay the first 3 and fail on any difference
python -m games.sc2.benchmark score <experiment_dir> --seeds 100 --out champion.jsonl --verify 3
python -m games.sc2.benchmark score <experiment_dir> --seeds 100 --out mean.jsonl --eval-model mean

# Paired comparison on the same seeds (B minus A)
python -m framework.compare_eval champion.jsonl mean.jsonl --out comparison.json
```

- `--eval-model final` (default) plays the saved champion, `policy_weights.yaml`; `mean` plays the search mean,
  `policy_weights_mean.yaml`, where the policy saves one. An `sc2_cmaes` experiment from before that file existed has
  the mean only in `trainer_state.npz`; write the file first (`D` is the experiment directory):

  ```bash
  python - "$D" <<'PY'
  import sys, numpy as np, yaml
  from games.sc2.play import _load_champion_policy
  d = sys.argv[1]
  params = yaml.safe_load(open(d + "/training_params.yaml"))
  champion = _load_champion_policy(d + "/policy_weights.yaml", params["map_name"], params)
  champion.with_flat(np.load(d + "/trainer_state.npz")["mean"]).save(d + "/policy_weights_mean.yaml")
  PY
  ```
- Each row holds `seed`, `score`, `steps` (env steps, the warm-up included), `action_hash`, `policy_sha256` (of the
  weights file; of it and its `.npz` companions for `epsilon_greedy`, `ucb_q` and `sc2_cnn`), `model`, `policy_type`,
  `code_version`, `map_name` and `settings` (what besides weights and seed can change the score: map, step_mul, episode
  length, screen and minimap size, race, obs preset, action set, APM limit, belief, spread-line parameters).
- The weights are copied before they are loaded, so a live run overwriting them does not matter.
- `--out` is never overwritten. Rows go to `<file>.partial` as episodes finish; it is renamed to `<file>` once every
  seed was played and `--verify` passed. A failed run leaves the `.partial` file; delete it or pick another name.
- Seeds use [`SC2Env.set_episode_seed`](#common-episode-seeds-minigames): single-agent minigames only. Each new seed
  creates a game (a few seconds per episode).
- A policy that samples its actions (`sc2_lstm`, `sc2_reinforce`, a Q-table in an unseen state) has its random
  generator seeded from the episode seed, and LSTM memory starts empty, so a seed replays.
- `--verify K` replays in the same process. To check across processes, score twice and compare: `compare_eval` must
  report every episode as `same`.
- **Do not put a seeded mean beside an unseeded or a published one.** Compare a seeded score only with another
  seeded score on the same seeds. Seeded and unseeded play are close but not the same mixture of
  [draw orders](#seeded-and-unseeded-scores): over 50 seeds the marine was in the higher unit slot after 1 to 16
  restarts in 32% of cases (never after 1 or 2 restarts, or after 5, 8, 11 or 14; about half the time otherwise),
  against 25% in unseeded play. With about 9.5 points between the two groups on `MoveToBeacon`, that leaves seeded
  scores roughly 0.7 higher.
- Seeded `MoveToBeacon` scores from before `episode_seeding` 2 (a file with no `episode_seeding` in `settings`)
  read low and cannot be compared with new ones.

`compare_eval` is described in [`docs/analytics.md`](../../docs/analytics.md#paired-comparison-frameworkcompare_eval).

### Recording episodes and the replay viewer

SC2 saves no replay of a quickloaded game, so a seeded episode is shown by logging it from the env and drawing it in a
browser. Both commands are in `games/sc2/tools/`. Single-agent minigames only.

```bash
# 1. Record: one file per policy, on the same seeds (default 100000 to 100004)
python -m games.sc2.tools.record_episodes <experiment_dir> --out learned.json.gz --label Learned \
    --check champion.jsonl
python -m games.sc2.tools.record_episodes start.weights.yaml --params training_params.yaml \
    --out start.json.gz --label Start

# 2. Build the viewer (the first file is the left / upper map)
python -m games.sc2.tools.build_viewer start.json.gz learned.json.gz --out viewer.html
python -m games.sc2.tools.build_viewer start.json.gz learned.json.gz --fragment --out viewer_fragment.html
```

**`record_episodes`** takes an experiment name or folder, or a weights file.

| Option | Meaning |
|---|---|
| `--out` | Recording to write (gzip JSON). Required, never overwritten. Nothing else is written. |
| `--seeds` | Episode seeds, at most 20. |
| `--map` | Minigame map, instead of the one in the training parameters. |
| `--params` | `training_params.yaml` for a weights file (default: the one beside it). A long-run config with a `training_params:` block works too. |
| `--eval-model` | `final` (champion) or `mean` (search mean) of an experiment. |
| `--check` | A `benchmark score --seeds` file: the policy and settings must be the same, and each episode must have the same score, steps and action hash. |
| `--verify` | Play every seed a second time and compare. |

Policies are loaded by the same code as `score --seeds` (so a `fn_subset` that does not fit the weights is refused, and
changed observation scales are warned about) and played the same way. The settings are read as `--eval` reads them, so an
old grid folder that `score` accepts may be refused until `settings_format` is settled as the message says. One game
process is started. A failed check or a crash leaves the data in `<out>.partial`; remove it before the next run with the
same `--out`. Per step the recording holds every unit in `feature_units` (type, screen position, health),
the chosen function and its arguments, the function actually sent, the clicked pixel and the score. It is capped at 3000
steps per episode and 200 units per side per step; play goes on past the caps, so the score is still the episode's, and
the file says what was cut. `feature_units` covers the screen only, which on the minigames is the whole map except where
a map is larger than the camera (`FindAndDefeatZerglings`). The format is documented in
`games/sc2/tools/recording.py`.

**`build_viewer`** writes one file with style, script and data inline: no network, no external fonts. With two
recordings it shows the seeds both hold, side by side on a wide screen and stacked on a phone, with one scrubber, play /
pause and an episode picker; each map has its score, the chosen function (and what was sent, if different), unit counts
and a strip of the orders over the episode. Colours follow `prefers-color-scheme`. `--label` renames a recording,
`--fragment` writes only the block to embed in another page, and equal input gives a byte-identical file. Recordings of
different maps, screen sizes or episode seeding are refused; other setting differences are listed in the viewer.

**Cost.** Short runs did roughly 0.9–1.6 episodes per second with two workers on two shared CPU cores of a busy machine, so the two grids (192,000 episodes) are roughly 1.5–2.5 days at that throughput. More free cores should shorten it.

**Long single runs.** `long_{genetic,cmaes}_{mtb,cms}.yaml` are single-combination versions (40,000 episodes, `n_workers: 4`; roughly 7–12 hours each at the throughput above) for the chunked long-run harness ([`docs/long_runs.md`](../../docs/long_runs.md)):

```bash
python scripts/long_run.py --grid-config games/sc2/config/long_genetic_mtb.yaml --game sc2 \
    --run-name sc2-genetic-mtb --max-minutes 50
```

The `mtb` configs use [`fn_subset: minigame_move`](#function-subset-fn_subset) (90 parameters), [`beacon_distance_weight: 1.0`](#rewards) and [`common_episode_seeds: true`](#common-episode-seeds-minigames); the `cms` configs keep all functions and use neither. A run of the earlier `mtb` configs can be resumed, but its champion reward was on another fitness.

- `long_cmaes_mtb`: `population_size: 32`, 625 generations, `initial_sigma: 1.0`. The standard default population for n = 90 is 4 + ⌊3 ln 90⌋ = 17; 32 is about double because a two-episode fitness is noisy and the larger rank-μ update averages that out. Over 625 generations the covariance learning rates (about 0.002 per generation) add up to roughly one time constant, so the covariance does adapt. σ₀ = 1.0 because the spatial head has no bias term (the near-constant `selected_avg_hp` stands in for one) and needs weights of a few units to follow the beacon.
- `long_genetic_mtb`: population, elites and mutation settings are as before, but `adaptive_mutation` is
  [off under common episode seeds](#common-episode-seeds-minigames). Not yet shown to learn on real SC2.
- `long_dqn_mtb` (issue #712): `sc2_neural_dqn`, `hidden_sizes: [32, 32]`, 20,000 episodes (about 240 steps each; roughly
  16 hours of training on one 4-core machine, one game instance), epsilon from 1.0 to 0.05 over the first 300,000 steps.
  Same map, observation and reward as `long_cmaes_mtb`; no `fn_subset` (the policy picks from `DISCRETE_ACTIONS`) and no
  common episode seeds. Two short real-game chunks resumed with step count, epsilon and replay buffer intact, also
  from the snapshot branch alone; the settings themselves are not yet shown to solve the map.

For `long_cmaes_mtb`, check at about 200 generations before spending the rest: score both the champion and the
distribution mean (they can differ widely, see Results), over 100 fresh episodes each. Continue if the mean is clearly
above random play (0.68), say 5 or more. If it is still around 1 or below and `sigma` has not dropped from about 0.95,
stop and change the search. Score the mean with `games.sc2.benchmark score
<experiment_dir> --eval-model mean` (written to `results/benchmark_score_mean.json`, which `report` does not read).

The `cmaes` configs need no extra flags: `trainer_state.npz` is about 12 MB with all functions and tens of kB with the subset, under the harness's default 45 MB per-file cap.

Without the harness, `grid_search.py` runs them as they are. Run the `mtb` ones; the `cms` ones cannot yet test the search (see the centroid limitation under Results).

**Resuming.** Restarting a grid starts again from its first combination. A combination that already has `policy_weights.yaml` is seeded from that champion (CMA-ES also restores `trainer_state.npz`) and runs another `n_sims` generations; `experiment_data.json`, and so the reported training-episode count, covers only the latest run.

**Reading the training output.** In the `cms` configs every reward term except `score_weight: 1.0` is zeroed, so `reward` in the analytics is the raw PySC2 episode score; in the `mtb` configs it also includes the distance term (about 0.4 per beacon). The per-generation and champion rewards there are maxima over many noisy episodes, so they are biased upward and **must not be compared with published mean scores**; use the `score` output. `in_game_episode_s` is a wall-clock cap in SC2, set to 600 s so the 25/50/75% episode-time schedule never cuts a minigame short.

**Published scores** (machine-readable, with sources, in [`config/benchmark_references.yaml`](config/benchmark_references.yaml); all for the 2-minute minigames):

| Map | Random | DeepMind FullyConv (best mean) | Reaver A2C (mean of 100) | DeepMind Relational | GrandMaster |
|---|---|---|---|---|---|
| `MoveToBeacon` | 1 | 26 | 26.3 | 27 | 28 |
| `CollectMineralShards` | 17 | 103 | 102.8 | 196 | 177 |

Sources: [SC2LE](https://arxiv.org/abs/1708.04782) Table 1 (Random, FullyConv, GrandMaster; agents trained 600M steps), [Reaver](https://github.com/inoryy/reaver#results) README, [Relational Deep RL](https://arxiv.org/abs/1806.01830) Table 1. Reaver reports training `MoveToBeacon` in 2,304 episodes and `CollectMineralShards` in 311,426 ([Training Details](https://github.com/inoryy/reaver#training-details)). Those agents see spatial feature layers; the `minigame` preset here is a small hand-built vector.

**Results (PRELIMINARY, under-trained; not a verdict on the search).** One run each with `population_size: 20`, `eval_episodes: 1`, 25 generations (500 training episodes, 1–6% of a full run of either grid), champion scored over 100 episodes:

| Map | `sc2_genetic` mean ± std | `sc2_cmaes` mean ± std | Random, this env (mean of 100) | Reaver A2C |
|---|---|---|---|---|
| `MoveToBeacon` | 0.2 ± 0.4 | 0.0 ± 0.2 | 0.78 ± 0.81 | 26.3 |
| `CollectMineralShards` | 2.9 ± 3.0 | 4.9 ± 3.2 | 14.22 ± 2.66 | 102.8 |

These champions show no learning: all four score below uniform random play through the same env (a random choice among the available functions with random `x`/`y`).

**With `fn_subset: minigame_move` (90 parameters, `MoveToBeacon`, also preliminary).**

| Policy | Mean ± std | Episodes scored |
|---|---|---|
| Uniform random choice among the subset's functions, random `x`/`y` | 0.68 ± 0.85 | 100 |
| Random standard-normal weights, new policy each episode | 0.04 ± 0.20 | 100 |
| Hand-set linear weights in the same 90-parameter space (move to the beacon centroid) | 24.6 ± 4.8 | 30 |
| `sc2_cmaes` champion after 30 generations (1,920 episodes) | 0.09 ± 0.29 | 100 |

A linear policy of this size can solve the map, but 1,920 training episodes are too few: the champion sends the marine to one screen corner whatever the beacon position. Almost every candidate scores 0 or 1 until its target already follows the beacon, so the search starts on a near-flat fitness landscape. In a crude non-SC2 simulation of the map (used only to compare search settings), CMA-ES with these settings (without the two additions below) learned the task within 40,000 episodes in 4 of 8 seeds, a default population of 17 in 2 of 8, and the `long_genetic_mtb` settings in 1 of 6. Expect a long run to need more than one seed.

**With the distance term and common episode seeds (issue #583, `MoveToBeacon`, one run, preliminary).** `long_cmaes_mtb` settings with `n_workers: 3`, stopped after 55 generations (about 3,600 episodes), each champion scored over 100 fresh episodes on the native minigame score:

| Policy | Mean ± std | Note |
|---|---|---|
| `sc2_cmaes` champion | 18.2 ± 9.2 | 77 of 100 episodes scored 10 or more, 3 scored 0. A second 100 episodes, after the `available_actions` fix of #589, scored 17.5 ± 8.7 |
| Mean of the final CMA-ES distribution | 0.19 ± 0.42 | |

So the settings can produce a champion that follows the beacon, where 1,920 episodes without them scored 0.09. It is not converged: the champion is one candidate sampled at generation 48, and later generations' candidates still scored far below it. The distribution mean follows the beacon too, but misses by a constant offset: it issues `Move_screen`, its target is within a few pixels of the beacon in `x` but about 7 px off in `y`, and the marine parks just outside the scoring radius. Moving the target back by 7 px raised its score from 0.2 to 3.8 (10 episodes; 6.4 in a second measurement). The policy can represent the correction: the spatial head has no bias input, but near-constant observations (`selected_avg_hp`, `screen_enemy_count`) supply one, and the champion and hand-set weights use them. So this is a search that had not converged, not a limit of the policy. One seed, and the run does not separate the effect of the distance term from that of the shared seeds. It predates the stride between episodes, so its two episodes per generation shared most beacons. Fourteen more generations with the stride (continuing the same state) left the champion unchanged (15.0 ± 9.8 over 50 episodes) and the mean at 0.32 ± 0.55.

**Only `MoveToBeacon` is currently a test of the search.** The `minigame` preset gives the centroid and pixel count of all mineral shards, never the position of any one shard. A scripted `Move_screen` to that centroid scores 26.5 on `MoveToBeacon` but 3.35 on `CollectMineralShards` (20 episodes each): the marines park mid-field. A low `CollectMineralShards` score therefore does not separate "the search does not converge" from "the input lacks the target"; a nearest-shard observation is needed first.

If `sc2_genetic` cannot approach the reference range at the full budget on `MoveToBeacon`, the SC2 evolutionary search itself needs fixing before further ladder reward work. A working config/threshold found here is a candidate baseline for #484.

### Seeded and unseeded scores

Where two units overlap, the feature layers (`player_relative`, which the observation is built from) draw only the
unit in the higher unit slot on top. Which of the two that is changes with the restart history. The game itself plays
the same either way, but on `MoveToBeacon` the observation does not: with the beacon on top, the marine disappears
from the screen (`screen_self_count` 0, self centroid 0, 0) when it is under the beacon. The measurements below are of
that observation; runs started since [issue #758](#own-units-under-another-unit-issue-758) see the marine.

Measured on SC2 4.10 with the search mean of one finished `sc2_cmaes` run (issue #734):

| Episode | Share of unseeded episodes | Score (mean, SE) |
|---|---|---|
| Marine drawn over the beacon | about a quarter | 23.2 (0.4) |
| Beacon drawn over the marine | the rest | 13.7 (0.8) |

The two groups scored the same in seeded play (23.7 and 13.7). A policy that walks straight to the beacon scored the
same seeded and unseeded (26.7 and 26.3, 30 each).

A quickload puts the unit slots back, so until `episode_seeding` 2 the beacon was on top in episode 0 of every seed
(the seeded score), and seeded scores ran low: 13.76 (100 episodes) against 16.06 unseeded (120 episodes). Each seed
now adds 0 to 15 restarts of its own, and the marine is on top in about a third of seeded episodes: 16.79 seeded
(150 episodes), +3.8 (SE 0.95) over the old seeding on the same 100 seeds.

- `CollectMineralShards` showed no seeded/unseeded difference with or without the change (30 to 60 episodes each,
  SE about 1.3), and `DefeatZerglingsAndBanelings` none that stood out of its noise (110 to 280 episodes each,
  SE 4 to 6 on scores near 125).
- A score seeded before the change is not comparable with one seeded after it. The files of `--seeds` record
  `episode_seeding` in `settings`, so `compare_eval` refuses to pair them.
- `MoveToBeacon` runs trained with `common_episode_seeds` before the change played the first episode of every
  generation with the beacon on top (in the second the marine was on top for 16 of 30 seeds). Every candidate saw
  the same, so the ranking within a generation was fair.
- A run resumed across the change switches to the new episodes at its next generation. That is safe for the search,
  because all candidates and the champion are scored again on each generation's episodes, but the rewards logged
  before and after are of different episodes, and on `MoveToBeacon` they step up. The `code_version` in each chunk's
  `experiment_data.json` is the only record of where.

---

## Common episode seeds (minigames)

`training_params.common_episode_seeds: true` (default `false`) gives common random numbers to the population loops
(`sc2_genetic`, `sc2_cmaes`, `sc2_hierarchical`, `sc2_lstm`, `sc2_cnn`): every candidate of a generation plays the
same episodes, each generation gets new ones, and `n_workers > 1` sees the same ones in every worker. The champion is
re-scored on each generation's episodes and keeps the title only if no candidate beats it there, so
`champion_reward` is the champion's latest score, not the best ever seen. `episode_seed_base` (default 0) picks the
sequence. Ladder maps, self-play, play mode and other games are rejected before any worker starts.

Two other things change with it:

- `sc2_genetic` turns `adaptive_mutation` off, so `mutation_scale` stays at its configured value. Its 1/5 success
  rule would read "a candidate beat the champion on this generation's two episodes" as success, which noise alone
  achieves in most generations, and drive the scale to its cap.
- By default the champion is replaced as soon as one candidate beats it on `eval_episodes` episodes, and
  `policy_weights.yaml` keeps no earlier copy, so a lucky weaker candidate can take the title for good.
  `training_params.champion_confirm_episodes` (default 0; see
  [confirming a new champion](../../docs/policies/README.md#confirming-a-new-champion)) makes the challenger win a
  second set of episodes first. Either way, **score the CMA-ES distribution mean (`policy_weights_mean.yaml`) as well
  as the final champion.**

In the training records, a generation's `reward`, info and reward components are those of its best candidate; the
champion's score on the same episodes is kept beside them as `game_extras["champion_reward"]`.

How it works, as measured on SC2 4.10 `MoveToBeacon`:

- PySC2 takes a seed only when a game is *created* (`SC2Env(random_seed=...)`). One seed and episode gives the same
  marine start and first beacon to every policy, in every process. Later beacons come from the same list, but play can
  make one policy skip a beacon that others get, sometimes as early as the second.
- `env.reset()` is an in-game restart. It is cheap, but the random state of the next episode depends on how the
  previous one was played, so from the second restart on, candidates would see different beacons.
- So each worker creates one game per seed and quicksaves it (seconds, once per generation). For episode `k` of a
  candidate it quickloads and restarts `30 k + j + 1` times without playing in between (`j`: the seed's own 0 to 15).
- The stride of 30 is there because one restart moves the random stream on by little more than a marine start and a
  first beacon: with neighbouring restarts, episode 1 was episode 0 with its first beacons skipped. With the stride,
  two episodes of a seed shared beacon positions only as often as episodes of unrelated seeds do (8%), and no two
  consecutive beacons. Rewinding to episode 1 takes about 0.6 s, to episode 0 about 0.2 s.
- Cost: with 2 workers, 32 candidates and 2 episodes each, evaluation took about 30% longer than without seeds
  (0.90 against 1.16 episodes per second, on a shared machine).
- Each seed also adds 0 to 15 restarts of its own (`EPISODE_SEED_OFFSETS`), so that seeded episodes do not all
  start with the same units on top; see [seeded and unseeded scores](#seeded-and-unseeded-scores).
- SC2 records no replay of a quickloaded game, so training with common seeds saves no new-best replays
  (parallel runs never did). `--eval` is unaffected.
- The client uses PySC2 internals for this (`_create_join`, the protocol client's quicksave/quickload), tied to
  the pinned `pysc2` 4.0.

---

## Supported policies

SC2-compatible policies are listed below. The framework's generic `hill_climbing`, `neural_net`, and base `genetic` policies are **not** compatible with SC2: their output encoding clips `fn_idx` to `[−1, 1]` and thresholds `x`/`y` to binary, which is unsuitable for the SC2 action space — use SC2-specific equivalents such as `sc2_neural_net`, `sc2_genetic`, or `sc2_cmaes`.

| `policy_type` | Algorithm | Notes |
|---|---|---|
| `sc2_genetic` | Population of `SC2MultiHeadLinearPolicy`, evolutionary crossover+mutation | **Recommended default.** SC2-native multi-head individuals; separate fn_idx (6×obs_dim) and sigmoid spatial (2×obs_dim) heads |
| `sc2_hierarchical` | Population of `SC2HierarchicalLinearPolicy`, same evolutionary mechanics | **Hierarchical action space (issue #388).** First selects a meta-category (move/attack/build/train/upgrade), then a specific fn_idx within it; also learns a queue flag. Narrower effective action space at each stage. |
| `sc2_neural_net` | TMNF-style hill-climbing MLP | Uses `hidden_sizes` list (e.g. `[16, 64, 64, 16]`); outputs SC2-native `[fn_idx, x, y, queue]` |
| `sc2_reinforce` | Two-head REINFORCE MLP (softmax fn + Gaussian spatial) | Gradient-trained |
| `sc2_cmaes` | (μ/μ_w, λ)-CMA-ES over `SC2MultiHeadLinearPolicy` flat weights | CMA-ES search |
| `sc2_lstm` | LSTM with SC2-native action encoding, trained by isotropic ES | Memory across steps |
| `sc2_cnn` | CNN (two conv layers + FC) + isotropic ES | **Requires `screen_layers` to be non-empty**; processes raw feature-layer pixels; fundamentally different observation pipeline from every other policy |
| `epsilon_greedy` | Tabular Q-learning, ε-greedy | Classical RL baseline; selects from `DISCRETE_ACTIONS` |
| `ucb_q` | UCB1 Q-learning (formerly `mcts`) | More systematic exploration than ε-greedy |
| `sc2_neural_dqn` | Deep Q-network, experience replay | Selects from `DISCRETE_ACTIONS`; prefer `sc2_reinforce` |

`--play`, `--eval` and the benchmark load champions of all of these except `sc2_cnn`, whose champion is an `.npz` file they refuse with an error. They also refuse any other file they cannot read, rather than playing a different policy.

All three use one loader, which builds the policy from the experiment's `training_params.yaml`: `agent_race` (the race action mask), `obs_spec_preset`, `enable_belief` and, where the weights file does not record them, `policy_params`. A value recorded in the weights file wins. `initial_fn_bias` only shapes the start of a run and is not applied. `--play` refuses a champion trained with `enable_belief: true`, because the play session has no belief observations.

The bare names `cmaes`, `reinforce`, `lstm` and `neural_dqn` are rejected for SC2 with a pointer to the
`sc2_` type that replaces them.

Policy-specific hyperparameters go under `policy_params:` in `training_params.yaml`. See the root `README.md` or `games/tmnf/README.md` for full param reference.

### `sc2_genetic` — SC2GeneticPolicy

An SC2-optimised variant of the genetic algorithm. Unlike the generic `genetic` policy (which uses a single linear head per output), `sc2_genetic` maintains a population of `SC2MultiHeadLinearPolicy` individuals, each with:

- **fn_idx head** — n_functions×obs_dim weight matrix; `argmax` selects the SC2 function ID.
- **spatial head** — 2×obs_dim weight matrix; sigmoid produces continuous `(x, y) ∈ [0, 1]²` screen coordinates (issue #122).

This gives each individual **(n_functions + 2) × obs_dim** parameters: with all 116 functions (the default) 1,770 for minigames; with `fn_subset: minigame_move`, 90. See [Function subset](#function-subset-fn_subset).

```yaml
policy_type: sc2_genetic
policy_params:
  population_size: 30      # larger search space benefits from a bigger population
  elite_k: 5
  eval_episodes: 2         # average fitness over 2 noisy episodes per individual
  mutation_scale: 0.1
  mutation_share: 0.3      # sparse mutation — mutate 30% of weights per step
```

With `population_size: 30` and `eval_episodes: 2`, total episodes per generation = `population_size × eval_episodes = 60`. At `n_sims: 50` generations that is 3,000 episodes.

Champion weights are saved in `SC2MultiHeadLinearPolicy` YAML format.

---

### `sc2_reinforce` — SC2REINFORCEPolicy

Two-head REINFORCE (Monte Carlo policy gradient) for SC2. A **shared MLP trunk** (default `[128, 64]`) feeds two independent output heads:

- **fn_head** — 6 logits, softmax → `fn_idx ∈ {0…5}`; unavailable function IDs are masked to `−∞` before sampling.
- **spatial_head** — 2 logits, sigmoid → mean of a Gaussian with standard deviation `spatial_std`; the sampled `(x, y)` is clipped to `[0, 1]²` screen coordinates.

Both heads are trained together by the policy gradient, once per episode. By default (`baseline: value`) each step is scored with generalised advantage estimation against a linear value head on the trunk; `running_mean` and `none` use normalised discounted returns, which did not learn at `gamma` `0.995` on a toy task (see the [hyperparameter notes](../../docs/policies/hyperparameters.md#sc2-reinforce-sc2_reinforce)). Only steps whose function takes a screen or minimap point update the spatial head.

`--play`, `--eval` and the benchmark click at the mean (the function is still sampled, as before) and do not learn: weights are left unchanged. A `sc2_neural_dqn` champion does not learn there either and plays greedily (epsilon 0, whatever `epsilon` it was saved with). Each command states how actions are chosen, and `benchmark_score.json` records it as `action_selection`. `sc2_lstm` samples its function and click cell there. A `sc2_neural_dqn`, `epsilon_greedy` or `ucb_q` score written without that field was not measured greedily: score the run again before comparing (`report` marks such rows).

Weight files saved before `spatial_std` existed, including those written by `--bc`, load unchanged: their spatial weights become the Gaussian mean and the std comes from `policy_params` (default `0.1`). Spatial weights *trained* before this change were not updated by a policy gradient (issue #652), so retrain with `--re-initialize` for a fair comparison. Spatial weights cloned by `--bc` are a valid starting point.

```yaml
policy_type: sc2_reinforce
policy_params:
  hidden_sizes: [128, 64]   # shared trunk widths
  learning_rate: 0.0003
  gamma: 0.995
  entropy_coeff: 0.05       # entropy regularisation for the function head
  baseline: value           # "value", "running_mean" or "none"
  gae_lambda: 0.95          # "value" only
  spatial_std: 0.1          # std of the click position (fraction of the screen)
```

Network weights, including the value head, are saved to `policy_weights.yaml`; the running-mean baseline and the value head's regression statistics are saved to `trainer_state.npz`. Both are reloaded on restart.

---

### `sc2_neural_net` — SC2NeuralNetPolicy

TMNF-style MLP trained with the same mutation-and-keep hill-climbing loop as `neural_net`, but with SC2 action encoding:

- `fn_idx`: sigmoid-scaled to `[0, N_FUNCTION_IDS-1]` and snapped to an available function ID.
- `x`, `y`: sigmoid outputs in `[0, 1]`.
- `queue`: thresholded to `{0, 1}`.

```yaml
policy_type: sc2_neural_net
policy_params:
  hidden_sizes: [16, 64, 64, 16]
```

Grid-search template for very large networks:

```bash
python grid_search.py games/sc2/config/gs_sc2_neural_net_template.yaml --game sc2
```

---

### `sc2_cmaes` — SC2CMAESPolicy

(μ/μ_w, λ)-CMA-ES over the concatenated flat weight vector of `SC2MultiHeadLinearPolicy` .

```yaml
policy_type: sc2_cmaes
policy_params:
  population_size: 30   # λ
  initial_sigma: 0.5    # starting step size (adapts automatically)
  eval_episodes: 2
  # covariance: diagonal  # one variance per weight, see below
```

The distribution parameters (mean, σ, covariance) are saved to `trainer_state.npz`: only the upper
triangle of the covariance, compressed (about 12 MiB on a minigame with all functions, far less with
an `fn_subset`); the eigendecomposition is recomputed on load. With `covariance: diagonal` the
file holds one variance per weight instead.

#### Covariance: full or diagonal

CMA-ES keeps by default a full covariance matrix, weights × weights. `policy_params.covariance:
diagonal` replaces it with one variance per weight
([sep-CMA-ES](../../docs/policies/hyperparameters.md#diagonal-covariance-sep-cma-es), also for
`cmaes` on other games). Use it

- above a few thousand weights: at the population sizes used here the full covariance barely
  changes over a whole run (at 5,000 weights and λ = 30 its learning rate is about 6e-7 per
  generation, against 1e-3 for the diagonal);
- whenever the full one does not fit, which is somewhere above ten to twenty thousand weights on
  the machines used here. The run refuses to start and names this setting.

Below that, keep `full`: it learns which weights move together, and the diagonal mode cannot.

Weights per observation preset and action set (`fn_subset`), and the estimated peak memory of the
full covariance (9 × 8 × weights² bytes). "—": the action set needs inputs the preset lacks.
Belief "on" is `enable_belief: true` with the shipped `belief_config.yaml`. The diagonal mode needs
memory linear in the weights: under 0.4 GiB at 400,610 weights and λ = 30.
`per_unit` is in neither table: it has 7 orders instead of functions, so 7 x 21 = 147 weights
(full covariance 1.5 MiB), with `sc2_genetic` and `sc2_cmaes` only.

| `obs_spec_preset` | Belief | Inputs | `all` | `minigame_move` | `minigame_split` | `minigame_targets` | `minigame_spread` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `minigame` | off | 15 | 1,770 / 215 MiB | 90 / <1 MiB | — | — | — |
| `ladder` | off | 46 | 5,428 / 2.0 GiB | 276 / 5.2 MiB | — | — | — |
| `rich` | off | 323 | 38,114 / 97 GiB | 1,938 / 258 MiB | — | — | — |
| `move_attack` | off | 74 | 8,732 / 5.1 GiB | 444 / 14 MiB | 1,184 / 96 MiB | — | — |
| `move_attack_split` | off | 84 | 9,912 / 6.6 GiB | 504 / 17 MiB | 1,344 / 124 MiB | — | — |
| `move_attack_targets` | off | 94 | 11,092 / 8.2 GiB | 564 / 22 MiB | 1,504 / 155 MiB | 2,444 / 410 MiB | — |
| `move_attack_spread` | off | 96 | 11,328 / 8.6 GiB | 576 / 23 MiB | 1,536 / 162 MiB | 2,496 / 428 MiB | 480 / 16 MiB |
| `minigame` | on | 3,087 | 364,266 / 8.7 TiB | 18,522 / 23 GiB | — | — | — |
| `ladder` | on | 3,118 | 367,924 / 8.9 TiB | 18,708 / 23 GiB | — | — | — |
| `rich` | on | 3,395 | 400,610 / 11 TiB | 20,370 / 28 GiB | — | — | — |
| `move_attack` | on | 3,146 | 371,228 / 9.0 TiB | 18,876 / 24 GiB | 50,336 / 170 GiB | — | — |
| `move_attack_split` | on | 3,156 | 372,408 / 9.1 TiB | 18,936 / 24 GiB | 50,496 / 171 GiB | — | — |
| `move_attack_targets` | on | 3,166 | 373,588 / 9.1 TiB | 18,996 / 24 GiB | 50,656 / 172 GiB | 82,316 / 454 GiB | — |
| `move_attack_spread` | on | 3,168 | 373,824 / 9.2 TiB | 19,008 / 24 GiB | 50,688 / 172 GiB | 82,368 / 455 GiB | 15,840 / 17 GiB |

Weights of the other policies per preset, at their default layer sizes: `hidden_sizes` `[128, 64]`
(`sc2_reinforce`, without its value head), `[16, 16]` (`sc2_neural_net`) and `[64, 64]`
(`sc2_neural_dqn`, one of its two networks), `sc2_lstm` at the `hidden_size` in the column head, and
`sc2_cnn` with two spatial layers. None of them keeps a covariance matrix.

| `obs_spec_preset` | Belief | Inputs | `sc2_reinforce` | `sc2_neural_net` | `sc2_neural_dqn` | `sc2_lstm` 16 | `sc2_lstm` 64 | `sc2_lstm` 128 | `sc2_cnn` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `minigame` | off | 15 | 17,974 | 596 | 229,759 | 4,173 | 28,605 | 89,853 | 331,861 |
| `ladder` | off | 46 | 21,942 | 1,092 | 231,743 | 6,157 | 36,541 | 105,725 | 339,797 |
| `rich` | off | 323 | 57,398 | 5,524 | 249,471 | 23,885 | 107,453 | 247,549 | 410,709 |
| `move_attack` | off | 74 | 25,526 | 1,540 | 233,535 | 7,949 | 43,709 | 120,061 | 346,965 |
| `move_attack_split` | off | 84 | 26,806 | 1,700 | 234,175 | 8,589 | 46,269 | 125,181 | 349,525 |
| `move_attack_targets` | off | 94 | 28,086 | 1,860 | 234,815 | 9,229 | 48,829 | 130,301 | 352,085 |
| `move_attack_spread` | off | 96 | 28,342 | 1,892 | 234,943 | 9,357 | 49,341 | 131,325 | 352,597 |
| `minigame` | on | 3,087 | 411,190 | 49,748 | 426,367 | 200,781 | 815,037 | 1,662,717 | 1,118,293 |
| `ladder` | on | 3,118 | 415,158 | 50,244 | 428,351 | 202,765 | 822,973 | 1,678,589 | 1,126,229 |
| `rich` | on | 3,395 | 450,614 | 54,676 | 446,079 | 220,493 | 893,885 | 1,820,413 | 1,197,141 |
| `move_attack` | on | 3,146 | 418,742 | 50,692 | 430,143 | 204,557 | 830,141 | 1,692,925 | 1,133,397 |
| `move_attack_split` | on | 3,156 | 420,022 | 50,852 | 430,783 | 205,197 | 832,701 | 1,698,045 | 1,135,957 |
| `move_attack_targets` | on | 3,166 | 421,302 | 51,012 | 431,423 | 205,837 | 835,261 | 1,703,165 | 1,138,517 |
| `move_attack_spread` | on | 3,168 | 421,558 | 51,044 | 431,551 | 205,965 | 835,773 | 1,704,189 | 1,139,029 |

### Function subset (`fn_subset`)

`sc2_genetic` and `sc2_cmaes` take `policy_params.fn_subset`, which limits the fn_idx head to the
functions a map needs. It changes the action head only; observations are unaffected.

| Value | Functions | Parameters (`minigame` obs, 15 dims) |
|---|---|---|
| unset or `all` (default) | all 116 | 1,770 |
| `minigame_move` | `no_op`, `select_army`, `Move_screen`, `Attack_screen` (`Attack_screen` is masked on `CollectMineralShards`) | 90 |
| `minigame_split` | `minigame_move` plus `select_slot_0..9`; needs own-unit slots, use it with `move_attack_split` ([slot selection](#slot-selection-issue-641)) | not usable (needs slots) |
| `minigame_targets` | `minigame_split` plus `move_target_0..4` and `attack_target_0..4`; needs `move_attack_targets` ([target orders](#target-orders-issue-649)) | not usable (needs slots) |
| `minigame_spread` | `Move_screen`, `attack_target_0`, `spread_line`; needs `move_attack_spread` ([spread line](#spread-line-issue-691)) | not usable (needs slots) |
| a list, e.g. `[no_op, Move_screen]` or `[0, 2]` | as listed (ids or names from `games/sc2/actions.py`) | (k + 2) × 15 |

```yaml
policy_type: sc2_cmaes
policy_params:
  fn_subset: minigame_move
```

`minigame_move` is meant for `MoveToBeacon`. On a real 4.10 `MoveToBeacon` game, PySC2 offers only
`no_op`, `move_camera` and the `select_*` functions before the marine is selected; after
`select_army` it adds `Move_*`, `Attack_*`, `Stop_quick`, `HoldPosition_quick`, `Smart_*` and
`Patrol_*`. The preset keeps one way to select, the two ways to send the marine to a screen point,
and `no_op`. On `CollectMineralShards` `Attack_screen` is masked
([why](#recommended-action-set-per-minigame)); a list without it saves its weights.

- Set it under `policy_params`. At the top level of `training_params` the run stops with an error (a list there would be a grid axis).
- Weights saved with a subset hold only its `fn_idx_{id}` rows plus a `fn_subset` list. Loading
  weights (or a CMA-ES `trainer_state.npz`) that do not match the configured subset raises an
  error; retrain with `--re-initialize` or set the matching value. `--play`, `--eval` and
  `benchmark score` follow the experiment's `training_params.yaml` in the same way.
- `--bc` fits only the subset's rows and drops demonstration steps that use other functions.
- A subset with nothing but `no_op` for `agent_race` (or nothing but `no_op` and masked attack
  orders for the map) is rejected. If none of the subset is
  available at a given step, the policy emits `no_op`.

---

### Starting prior (`initial_fn_bias`)

`sc2_cmaes` and `sc2_genetic` can start a new run from a preference for some functions:
`policy_params.initial_fn_bias` maps function names to a weight on the constant input
`available_fn_0`, with all other weights zero. It is off by default, and then nothing changes.

```yaml
obs_spec_preset: move_attack_targets   # or move_attack, move_attack_split, rich
policy_params:
  fn_subset: [no_op, select_army, select_slot_0, select_slot_1, move_target_0, move_target_1]
  initial_fn_bias: {move_target_0: 3.0}
```

`games/sc2/config/gs_cmaes_shard_targets.yaml` is this setup for `CollectMineralShards`:

```bash
python grid_search.py games/sc2/config/gs_cmaes_shard_targets.yaml --game sc2 --no-interrupt
```

- **`sc2_cmaes`**: the initial mean is the prior, so candidates are sampled around it.
  **`sc2_genetic`**: the first population is the prior and mutations of it, instead of random weights.
- **Size it against the noise.** Candidates for `CollectMineralShards` with the action set above,
  `initial_sigma: 0.3`, 24 per bias, one episode each with the same noise and episode seeds (SC2
  4.10, issue #667):

  | `move_target_0` bias | Mean score | Median | Scored 0 | Scored 60 or more (random play: 60) |
  |---|---|---|---|---|
  | none | 8.5 | 0 | 15 | 1 |
  | 2.0 | 46.7 | 36.5 | 6 | 10 |
  | 3.0 | 62.2 | 90.5 | 3 | 14 |
  | 5.0 | 88.2 | 94 | 0 | 22 |

  A larger bias keeps more candidates alive, but at 5.0 nearly all of them just play the prior, so
  their ranking is mostly episode noise and the search starts far from anything else. 3.0, the
  shipped value, keeps most alive with a real spread.
- **This is prior knowledge put in.** `move_target_0` alone scores about 93, so a result near that is
  the starting point, not something training found.
- Only a new run (or `--re-initialize`) uses it. A resumed run takes its saved weights, which already
  contain it.
- A function that is not in `fn_subset` (or not usable by the race), one masked on the map, or a
  preset without the constant input (`minigame`, `ladder`) stops the run with an error.
- The other SC2 evolutionary policies (`sc2_hierarchical`, `sc2_lstm`, `sc2_cnn`) do not take it, nor
  `fn_subset`, so they have no target orders.

### `sc2_lstm` — SC2LSTMEvolutionPolicy

LSTM recurrent policy with SC2-native action encoding, trained by isotropic Gaussian ES (1/5 success rule). The LSTM hidden state is optionally reset between episodes (`reset_on_episode: true`, default).

```yaml
policy_type: sc2_lstm
policy_params:
  hidden_size: 64        # LSTM hidden / cell state dim
  population_size: 20    # λ
  initial_sigma: 0.03    # smaller than CMAESPolicy because the LSTM weight space is larger
  reset_on_episode: true
```

Saved champion weights are incompatible across different `hidden_size` or obs_spec values — use `--re-initialize` when changing either.

---

### `sc2_cnn` — SC2CNNEvolutionPolicy

The CNN policy is **the only SC2 policy that consumes spatial (pixel-level) observations**. All other policies receive a flat `np.ndarray`; `sc2_cnn` receives a `dict` with two keys:

- `obs["flat"]` — the standard flat obs vector (15/46/323 dims, selected by `obs_spec_preset`)
- `obs["spatial"]` — a `(C, 64, 64)` float32 array of normalised feature-layer values, where `C = len(screen_layers) + len(minimap_layers)`

This dual-stream input is the **foundational difference** relative to every other policy in the framework. It is what makes the CNN uniquely capable of detecting spatial structure — enemy formations, unit clusters, HP gradients across the map — that flat scalar summaries (enemy centroid, screen pixel counts) necessarily discard.

#### Architecture

```
spatial input (C, 64, 64)
    │
Conv2d(C → 32, 3×3, ReLU)       valid padding; output (32, 62, 62)
Conv2d(32 → 64, 3×3, ReLU)      valid padding; output (64, 60, 60)
AdaptiveAvgPool2d(4×4)           output (64, 4, 4) → flatten → (1024,)
    │
Concat with normalised flat obs (obs_dim,)
    │                            fused vector: (1024 + obs_dim,)
FC(1024 + obs_dim → 256, ReLU)   single shared trunk
    │
  ┌───┴────────┐
fn_head        spatial_head
Linear(256→116) Linear(256→65)
argmax→fn_idx  argmax→screen point (x, y)
```

The network is **evolved, not gradient-trained**. Weights are updated by an isotropic Gaussian ES with the 1/5 success rule (same algorithm used by `sc2_lstm`); no backpropagation occurs at any stage. This makes the implementation purely numpy and avoids the need for a deep learning framework.

#### Parameter count

With `C` spatial channels and `obs_dim`-dimensional flat obs:

```
CONV1 (weights + biases) : 32 × C × 9 + 32
CONV2 (weights + biases) : 64 × 32 × 9 + 64    = 18,496  (fixed)
FC   (weights + biases)  : 256 × (1024 + obs_dim) + 256
fn_head                  : 116 × 256 + 116       = 29,812  (fixed)
spatial_head             : 65 × 256 + 65           = 16,705  (fixed)
```

Example totals:

| C | obs_dim (preset) | Total params |
|---|---|---|
| 2 | 15 (minigame) | 331,861 |
| 2 | 323 (rich) | 410,709 |
| 4 | 15 (minigame) | 332,437 |

The FC layer `256 × (1024 + obs_dim)` dominates. The spatial head has one output per distinct
screen point of `DISCRETE_ACTIONS` (an 8×8 grid and the centre). It used to have one per action row
(3,455 outputs, 871,230 weights more); a champion saved that way still loads and resumes
training with its own head. For the linear and LSTM search spaces on the same presets, see the
[weight tables](#covariance-full-or-diagonal).

#### What is fundamentally different from every other SC2 policy

| Dimension | All other SC2 policies | `sc2_cnn` |
|---|---|---|
| **Observation type** | Flat `np.ndarray` (scalar summaries) | `dict` with `"flat"` + `"spatial"` keys |
| **`screen_layers` required** | Ignored (silently set to `[]`) | **Mandatory** — must be non-empty |
| **Spatial information** | Pre-aggregated scalars (centroid, pixel count) | Raw feature-layer pixels; CNN learns its own aggregation |
| **Learning mechanism** | Gradient descent **or** ES | Isotropic ES only (no backprop) |
| **Parameter space** | see the [weight tables](#covariance-full-or-diagonal) | 0.33 M params or more (above) |
| **Champion save format** | YAML (`*_weights` keys) | NumPy `.npz` (`flat`, `n_channels`, `obs_dim`, `flat_dim`) |
| **Weight loading** | `policy.load_champion(weights_file)` on a `.yaml` path | `policy.load_champion(weights_file.replace(".yaml", ".npz"))` |

Because the observations are structurally incompatible, **you cannot warm-start a `sc2_cnn` run from a champion saved by any other policy type** (and vice versa).

#### Configuration

Add `screen_layers` to your `training_params.yaml`:

```yaml
policy_type: sc2_cnn
screen_layers:
  - player_relative    # friend / foe / neutral (values 0–4) — most informative single channel
  - unit_hit_points    # per-cell HP; lets the CNN learn health-aware spatial decisions
minimap_layers: []     # optional; adds minimap channels as extra input planes
obs_spec_preset: minigame   # flat part of the obs; CNN handles all spatial information
policy_params:
  population_size: 20
  initial_sigma: 0.01
  eval_episodes: 1
```

**Choosing `screen_layers`**: any subset of the PySC2 feature-layer names is valid (e.g. `player_relative`, `selected`, `unit_hit_points`, `unit_density`, `unit_type`, `visibility_map`). Two channels is a good starting point for minigames. Adding more channels increases `C`, which slightly increases `flat_dim` (the CONV1 term grows by `32 × 9 = 288` params per extra channel) and does not change the rest of the network.

**`minimap_layers`**: minimap channels are concatenated with screen channels along the channel axis, so `n_channels = len(screen_layers) + len(minimap_layers)`. Both must have the same spatial resolution (`screen_size == minimap_size`) because the conv stack treats them identically.

#### Hyperparameter tuning

| Param | Default | Range to explore | Notes |
|---|---|---|---|
| `population_size` (λ) | 20 | 10–30 | Larger λ reduces fitness-estimate noise per generation; 20 is a reasonable default for ~1.2 M dims |
| `initial_sigma` | 0.01 | 0.005–0.02 | **Start small.** The 1/5 success rule adapts σ automatically, but σ > 0.05 typically collapses weights before the distribution converges. If σ decays to < 1e-5 after a few generations, try a warm restart with `--re-initialize` |
| `eval_episodes` | 1 | 1–3 | Averaging over multiple episodes reduces stochastic noise in fitness; doubles/triples episode budget per generation |
| `n_sims` | 40–60 | — | One sim = one ES generation. With λ=20 and `eval_episodes=1`, 40 sims = 800 episodes |
| `screen_layers` | `[player_relative]` | 1–4 layers | More channels → marginally larger search space; diminishing returns beyond 3–4 layers |

**Episode budget**: `n_sims × population_size × eval_episodes`. At λ=20, `n_sims=40`, `eval_episodes=1` this is 800 episodes — roughly comparable to a short `sc2_cmaes` or `sc2_lstm` run.

#### Grid search

```bash
python grid_search.py games/sc2/config/gs_sc2_cnn_template.yaml --game sc2
```

The provided template sweeps `population_size ∈ {10, 20, 50}` and `initial_sigma ∈ {0.005, 0.01}` on Simple64 with the `rich` flat-obs preset, nine screen and two minimap channels. That is 3 × 2 = 6 combinations, each running 100 generations.

In a grid config, a plain list for `screen_layers` / `minimap_layers` is one set of channels, not a sweep. To compare sets, give a list of lists, e.g. `screen_layers: [[player_relative], [player_relative, unit_hit_points]]`. Use the PySC2 layer names exactly: an unknown name silently gives an all-zero channel.

Champion weights are saved as `<experiment_dir>/weights.npz`. Trainer state (ES mean vector and current σ) is saved as `<experiment_dir>/trainer_state.npz` and is reloaded automatically on restart.

---

## Behaviour cloning from replays

Offline behaviour cloning (BC) lets you base-train a policy from human (or
high-level AI) SC2 gameplay before any RL fine-tuning:

```bash
# 1. Behaviour-clone from a folder of replays (winner of each game, Terran-only)
python main.py myrun --game sc2 --bc --replay-dir /path/to/replays --bc-race terran

# 2. Fine-tune from the BC weights; the clone is of the configured policy_type
python main.py myrun --game sc2
```

Give `--track` to both steps or to neither: the clone is fitted on that map's
observation.

`--bc` is game-agnostic — any game whose `GameAdapter` exposes a
`BCAdapter` can use it.  The mode flag is mutually exclusive with
`--play` / `--eval`. `--bc` reads `hidden_sizes`, `n_bins` and `hidden_size` from
`policy_params`, else from the top level of `training_params`; the BC-only
`bc_lstm_hidden_size` wins over `hidden_size`.  The resulting `policy_weights.yaml` (and optional
`trainer_state.npz`) are written to the standard experiment directory;
the normal SC2 training loop auto-loads them on the next run, so step 2
is just a regular training run.  A policy already saved there is moved to `discarded/` first
([details](../../README.md#behaviour-cloning-over-a-saved-policy)).  The orchestration lives in
`framework/bc.py` (see
[`docs/framework/bc_adapter.md`](../../docs/framework/bc_adapter.md)
for the full contract) and the SC2-specific implementation in
`games/sc2/bc_adapter.py` — `games/sc2/replay_bc.py` still owns the
replay parser and per-target fitters.

Replays are read by the installed SC2 binary, so they must come from a build it
can play. The replay's map is looked up under `$SC2PATH/Maps` and sent with the
replay when found. Actions PySC2 cannot reverse are skipped, with a warning per
replay and a total in `bc_summary.json` (`n_actions_unreversible`).

**What the clone is fitted on** is what the live agent would have seen before
each action: fog of war as in training, the same observation features (on
`MoveToBeacon` and `CollectMineralShards`, going by the replay's map, the
neutral beacon or shards count as targets), and the observation from before the
action. Where a replay cannot give that:

- An order that changes nothing, such as `select_army` with the army already
  selected, is not recorded in a replay. Such a step is not cloned, and the next
  observation of the `rich` preset does not have it as last action: in two
  scripted `MoveToBeacon` episodes read at the live `step_mul`, 8 of 33 and 5 of
  13 `rich` pairs differed from live in the `last_fn_*` inputs only. With a
  `bc_step_mul` finer than `step_mul` those inputs are almost always "no_op".
- The `enable_belief` inputs and the two `spread_line` inputs are 0.
- The replay is read every `bc_step_mul` ticks (empty: `step_mul`). Of several
  actions in one such window, the first in our action set other than `no_op` is
  kept. A window is skipped if it has none, or if that one takes screen
  coordinates and the camera moved before it.

**Clones made before replay extraction version 2** (`replay_extraction` missing
from `bc_summary.json`) were fitted with fog of war off, on the state after each
action and without neutral targets. A run or grid warm start from one logs a
warning; run `--bc` on the replays again. An inline grid `bc:` section reuses its
`<base_name>__bc_warmstart` directory, so delete that directory first.

### Getting replay data

**Blizzard official replay packs** are the recommended source. They are the
same packs DeepMind's AlphaStar was trained on (via
[`google-deepmind/alphastar`](https://github.com/google-deepmind/alphastar)).

1. Clone the Blizzard [`s2client-proto`](https://github.com/Blizzard/s2client-proto) repo.
2. Accept the **Blizzard AI & ML License** (found in the repo root). The
   replay files are password-protected behind this license; you must agree to
   it before downloading.
3. Run the provided download helper to fetch `.SC2Replay` files grouped by
   game version:

   ```bash
   python samples/replay-api/download_replays.py \
       --key <your-api-key> \
       --version 4.9.3 \
       --save-dir /data/sc2_replays
   ```

4. Unzip the downloaded archives; the resulting `*.SC2Replay` files are what
   `--replay-dir` / `bc_replay_dir` expects.

> **License note.** The replay packs may **not** be redistributed or bundled
> with this project. Always fetch them directly from Blizzard under the terms
> of the AI & ML License. Tests in this repository use only synthetic mocked
> replays — no real `.SC2Replay` files are included.

### Validating a replay directory

Use `validate_replay_dir()` in `games/sc2/replay_bc` to check a folder before
kicking off a potentially slow `build_dataset` run:

```python
from games.sc2.replay_bc import validate_replay_dir

replays = validate_replay_dir(
    "/data/sc2_replays",
    race="terran",      # warn if cross-race replays will be dropped
    version="4.9.3",    # warn if filenames suggest a different SC2 build
)
print(f"Found {len(replays)} replay(s)")
```

`validate_replay_dir` raises `ValueError` if the directory is missing or empty,
and emits `WARNING` log messages when:

- `race` is non-null and non-`"any"` (cross-race replays will be silently
  skipped by `build_dataset`).
- `version` is provided but one or more filenames do not contain the version
  string (Blizzard packs encode the SC2 build in filenames, e.g.
  `4.9.3.77379`; a mismatch means replays may fail to load against your binary).

### Running behaviour cloning

| CLI flag | Config key | Default | Description |
|---|---|---|---|
| `--bc` | *(mode flag)* | — | Enable BC mode (SC2 only) |
| `--replay-dir DIR` | `bc_replay_dir` | — | Folder of `*.SC2Replay` files |
| `--bc-player winner\|1\|2` | `bc_player_id` | `winner` | Which player to clone |
| `--bc-race RACE` | `bc_race` | `any` | Race filter (`terran`, `zerg`, `protoss`, or `any`) |
| `--bc-target POLICY` | `bc_target` | `policy_type` | Target policy family for BC fit (see table below) |
| *(config only)* | `bc_max_replays` | *(null)* | Cap number of replays processed; `null` = all |
| *(config only)* | `bc_step_mul` | `step_mul` | Game ticks per replay step (usually matches `step_mul`) |
| *(config only)* | `bc_epochs` | `10` | Gradient-descent passes over the dataset (MLP/LSTM targets only) |
| *(config only)* | `bc_learning_rate` | `0.001` | Step size for gradient updates (MLP/LSTM targets only) |
| *(config only)* | `bc_batch_size` | `256` | Mini-batch size for gradient updates (MLP/neural_net targets only) |
| *(config only)* | `bc_ignore_noop` | `true` | Drop `fn_idx=0` (no-op) steps before fitting so the fn head isn't swamped |
| *(config only)* | `bc_lstm_hidden_size` | `64` | LSTM hidden-state size (`sc2_lstm` target only) |

CLI flags override the corresponding `bc_*` keys in `training_params.yaml`.

### Per-policy warm-start support

All nine SC2-compatible policy types accept a BC warm-start. The fit method
differs by architecture:

| `bc_target` | Warm-start method | Compatible fine-tune policies |
|---|---|---|
| `sc2_reinforce` | Mini-batch gradient descent (CE fn + MSE spatial) | `sc2_reinforce` only |
| `sc2_genetic` | Closed-form least-squares (`SC2MultiHeadLinearPolicy`) | `sc2_genetic`, `sc2_cmaes` |
| `sc2_cmaes` | Same lstsq as `sc2_genetic`, then seeds CMA-ES distribution mean | `sc2_cmaes`, `sc2_genetic` |
| `sc2_neural_net` | Mini-batch MSE regression (logit-transformed fn/x/y targets) | `sc2_neural_net` only |
| `sc2_neural_dqn` | Pre-fills replay buffer with demo transitions matched to nearest `DISCRETE_ACTIONS` row by L1 | `sc2_neural_dqn` only |
| `sc2_lstm` | Trains LSTM output head (`W_out`/`b_out`) via CE SGD over episode sequences; gate weights stay frozen | `sc2_lstm` only |
| `sc2_cnn` | Random obs→FC projection; lstsq for fn and spatial heads; seeds `_champion` and `_mean` | `sc2_cnn` only |
| `epsilon_greedy` | Seeds Q-table and visit counts from binned demo (state, action) pairs | `epsilon_greedy` only |
| `ucb_q` | Same as `epsilon_greedy` | `ucb_q` only |

`sc2_genetic` ↔ `sc2_cmaes` are cross-compatible because both use
`SC2MultiHeadLinearPolicy` as the underlying weight format. All other pairs are
incompatible — the weight layout differs.

Without `--bc-target` or `bc_target` the target is the experiment's `policy_type`. `--bc` refuses
a target that the `policy_type` cannot load, before anything is written, and says which key to
set: for a new experiment `policy_type` in the master `games/sc2/config/training_params.yaml`,
for an existing one in its own copy. Experiments copied from an older master config hold
`bc_target: sc2_reinforce`; empty that key. `sc2_hierarchical` cannot be cloned.
A run also refuses a saved weights file of another policy's format, which it used to read as
all-zero weights or replace with a random policy.

**What the clone takes from the config.** `hidden_sizes`, `n_bins`, `hidden_size`, `covariance`,
`fn_subset` and `agent_race` are the training run's own (`agent_race` is recorded in the
`sc2_reinforce`, `sc2_neural_net` and `sc2_neural_dqn` champions). An `sc2_cnn` clone has one input
channel per entry of `screen_layers` and `minimap_layers`. An `sc2_cnn` champion that does not fit
the run's layers or observation settings (such as a one-channel clone made before this) is refused;
pass `--re-initialize` to start over.

**What the training run takes from the clone.** What was learned and its shape; every setting,
`initial_sigma` and `epsilon` included, is the run's own and so can be swept in a grid. The
precedence, per target, and what clones made by older versions do is in
[What a warm start takes from a clone](../../docs/framework/bc_adapter.md#what-a-warm-start-takes-from-a-clone).
The `sc2_neural_dqn` clone's replay buffer holds up to `replay_buffer_size`
demonstration transitions (the largest of a grid's; each combination keeps the newest that fit).
A combination that has trained is resumed, not warm-started again. A folder that holds a clone
that never trained is warm-started again only while the BC directory still holds the same files.
If the BC directory is the combination's own folder, a grid ignores it and resumes the folder;
with `--re-initialize` the grid is refused before anything is written, since there is no separate
clone to start again from.

**Grid search (`bc:` section or `--bc-warmstart-dir`).** One clone serves every combination, so the
grid may not vary a setting the clone is built with (`hidden_sizes`, `hidden_size`, `n_bins`,
`covariance`, `dueling`, the number of spatial layers), and `bc:` may not contradict it. Such a grid stops
before anything is written: run one grid per value, each with its own `base_name`. A clone whose
sizes differ from a combination's is refused the same way. With differing `agent_race` values the
inline clone records `random`.
A clone also has one observation size, so a grid that varies it (`enable_belief`, or an
`obs_spec_preset` or map with another number of features) is refused the same way, with an inline
`bc:` section or a saved clone. The exceptions load a linear clone's weights by feature name, so
features the clone lacks start at weight zero: combinations of an `sc2_genetic` clone, and those of an
`sc2_cmaes` clone with `policy_type: sc2_genetic`, or `sc2_cmaes` with the default `fn_subset`.

### Coordinate and resolution caveats

The BC dataset encodes spatial coordinates as normalised `[0, 1]` fractions of
the feature-layer grid used during recording. The coordinates are meaningless
against a different grid resolution. **Always use the same `screen_size` and
`minimap_size` for both the `--bc` step and the subsequent fine-tune run.**
The default is `64 × 64` for both; if you change either in
`training_params.yaml`, set `bc_step_mul` accordingly and re-run `--bc` to
rebuild the dataset.

### Version-matching guidance

Replays are tied to the SC2 build they were recorded on. If you replay a
`4.9.3` replay against a `5.0.x` binary, PySC2 may fail to start the replay
or produce garbled observations.

Practical steps to ensure alignment:

1. Check the version string encoded in the replay filename (e.g.
   `4.9.3.77379` → build `4.9.3`).
2. Confirm your SC2 binary is on the same version. On Linux:
   ```bash
   SC2PATH/Versions/BaseXXXXX/SC2_x64 --version
   ```
3. Alternatively, download the pack version that matches your binary.
4. Use `validate_replay_dir(..., version="4.9.3")` to get a warning for any
   replays whose filename does not contain that string.

Mixed-version folders are not rejected outright — PySC2 will attempt to load
each replay and log a warning if it fails; `build_dataset` skips failed
replays and continues.

---

## Analytics output

Every training run automatically calls `games/sc2/analytics.py::save_experiment_results` at the end of the experiment. The module declares `SC2_ANALYTICS = GameAnalytics(supports_throttle=False, supports_path=False, supports_finish_time=False, ...)` (the old `SUPPORTS_THROTTLE` / `SUPPORTS_PATH` module constants were replaced by these fields), confirming that racing-specific plots (throttle/brake timelines, bird's-eye path traces, weight heatmaps) are intentionally excluded for SC2.

### Files written per experiment

Output directory: `experiments/sc2_<map>/<name>/results/`.

| File | Produced when | Tool |
|---|---|---|
| `probe_rewards.png` | `data.probe_results` is non-empty | `framework.analytics.plot_probe_rewards` |
| `cold_start_best_rewards.png` | `data.cold_start_restarts` is non-empty | `plot_cold_start_rewards` |
| `greedy_rewards.png` | `data.greedy_sims` is non-empty | `plot_greedy_rewards` |
| `reward_components.png` | At least one greedy sim has non-zero `reward_components` (i.e. the reward calculator returned a per-term breakdown) | `plot_reward_components` |
| `action_frequency.png` | At least one greedy sim has non-empty `action_counts` | `plot_action_frequency` |
| `obs_averages.png` | At least one greedy sim has non-empty `obs_averages` AND at least one feature value is non-zero | `plot_obs_averages` |
| `spatial_heatmap.png` | At least one greedy sim has a non-zero `xy_hist` | `plot_spatial_heatmap` |
| `outcome_breakdown.png` | At least one greedy sim has a non-None `termination_reason` | `plot_outcome_breakdown` |
| `skipped_frames.png` | At least one greedy sim has non-None `skipped_frames` telemetry | `plot_skipped_frames` |
| `supply_capped.png` | At least one greedy sim has a non-None `supply_capped_fraction` | `plot_supply_capped` |
| `resource_series.png` | The best greedy sim has a non-empty `resource_series` | `plot_resource_series` |
| `army_count.png` | The best greedy sim has a non-empty `army_count_series` | `plot_army_count` |
| `build_order.png` | The best greedy sim has a non-empty `build_order` | `plot_build_order` |
| `reward_trajectory.png` | Always | `plot_reward_trajectory` |
| `results.md` | Always | Markdown report stitching the plots above with summary tables |
| `experiment_data.json` | Always (by `framework.analytics.save_experiment_data_json`) | JSON dump of `ExperimentData` for cross-experiment analysis |

Probe / cold-start / greedy phases are only run by certain policy types (only `hill_climbing` runs probe + cold-start; everything else jumps straight to greedy). Their plot files are skipped when the corresponding phase is empty.

### Plot reference

#### `probe_rewards.png` — Probe phase
Bar chart showing total episode reward for each fixed-action probe (e.g. `no_op`, `select_army`, `move_centre`, `move_top_left`, `move_bottom_right`). The best-scoring probe bar is highlighted yellow; a horizontal red dashed line marks the best probe action (at probe length). The cold-start gate (that action re-run at full episode length) is drawn on the cold-start plot.

#### `cold_start_best_rewards.png` — Cold-start phase
Bar chart, one bar per random restart, showing the best episode reward in that restart's hill-climbing run. Bars are coloured **green** (beat the probe floor) or **red** (below it). The cold-start floor (best probe action re-measured at full episode length) is drawn as a horizontal dashed line. Cold-start search stops as soon as one restart beats the floor.

#### `greedy_rewards.png` — Greedy / generation phase
Per-simulation reward over the greedy (or per-generation, for evolutionary policies) phase. For genetic / CMA-ES / LSTM-ES this is the fitness of the best individual in each generation. Improvements (sims that updated the champion) are marked, and a running-best curve is overlaid so you can see the staircase of progress.

#### `reward_components.png` — Per-term reward attribution (issue #128/2b)
One line per active reward component (e.g. `score`, `economy`, `idle_penalty`, `idle_bonus`, `move_exploration`, `move_repeat_penalty`, `move_self_penalty`, `step_penalty`, `terminal`). Each line is the per-episode sum across the greedy sim. Components that are zero in *every* sim are omitted, so this plot is silently skipped on minigame runs where only `score` and `step_penalty` contribute. The horizontal `0` line is dashed for reference. Highest-value diagnostic: tells you whether the agent is winning by collecting score, by economy growth, by surviving longer, or by shaping terms such as `idle_bonus` / movement exploration.

#### `action_frequency.png` — Action-type breakdown (issue #128/2a)
Three-panel figure:
1. **Top** — stacked bar per greedy sim showing the fraction of steps spent on each function ID (`no_op`, `select_army`, `Move_screen`, …). Reveals whether the policy is stuck preferring one action.
2. **Middle** — aggregate total-step bar chart across all greedy sims. Quick read on how diverse the policy's repertoire is.
3. **Bottom** — per-sim action entropy *H = −Σ pᵢ log₂ pᵢ*. Should increase early as the policy diversifies; collapse indicates the policy has converged to a single action.

#### `obs_averages.png` — Game-state feature averages (issue #128/2c)
Multi-panel line chart, one panel per tracked observation feature (`army_count`, `food_used`, `food_cap`, `minerals`, `vespene`, `screen_self_count`, `screen_enemy_count`). The x-axis is the greedy-sim index. Reveals things like "army was wiped out in sim 40 and never recovered" or "economy plateaued early". Improvement sims are marked with a triangle.

#### `spatial_heatmap.png` — Action-target spatial distribution (issue #128/2d)
Aggregate 8×8 heatmap of normalised `(x, y)` screen coordinates targeted by the policy across all greedy-sim steps. Displayed log-scaled (log1p) so infrequent cells remain visible. For `MoveToBeacon`, a good policy should spread coverage across the beacon area rather than targeting one fixed corner.

#### `outcome_breakdown.png` — Episode termination reasons (issue #128/2e)
Stacked-bar chart, one bar per greedy sim, showing the termination category: **win** (green), **finish** (light green), **timeout** (orange), **loss** (red), **other** (grey). Useful for ladder maps where win/loss outcomes are meaningful. On pure minigames all bars will be `finish` or `timeout`, confirming the plot is non-noisy in that setting.

#### `skipped_frames.png` — Skipped frames per sim (2f)
Bar chart of per-sim skipped-frame count. A skipped frame means the SC2 `game_loop` advanced by more than `step_mul` since the previous action (the action arrived too late for those extra loops). Bars are green at `0` and red above `0`. Improvement sims are marked with a dark triangle so you can compare whether larger models trade quality for responsiveness.

#### `supply_capped.png` — Time supply-capped per sim (2g)
Bar chart showing the fraction of each greedy sim's steps where `food_used >= food_cap`. Bars are colour-coded: **green** (≤25%), **orange** (25–50%), **red** (>50%). Supply-cap time is a classic SC2 macro-management metric: a high fraction indicates the agent should be training more units rather than idling production. Improvement sims are marked with a dark triangle.

#### `resource_series.png` — Resources available over time (2h)
Line chart of `minerals + vespene` over game time (seconds) for the **best** greedy sim (last improved, or last sim if none improved). A shaded region fills under the curve; a red dashed line marks the episode average. High average resources indicate the agent is collecting but not spending — an economy bottleneck rather than a production bottleneck.

#### `army_count.png` — Army count over time (2i)
Line chart of `army_count` (total friendly army units) over game time for the **best** greedy sim. A shaded region fills under the curve. Reveals when army grows (training units) or collapses (combat losses). Flat at zero indicates the agent never builds an army.

#### `build_order.png` — Unit-build timeline (2j)
Horizontal scatter plot of unit-count increase events for the **best** greedy sim. Each row on the y-axis is a distinct unit type (e.g. Marine, SCV, Zergling); each dot marks a game-time moment when that unit type's count increased above its previous observed value (i.e. a unit of that type was built or spawned). Multiple dots per unit type are possible if several units are built over the episode. Starting units present at episode reset are excluded from the baseline so they are not recorded as "built" events. A secondary x-axis above the chart shows `mm:ss` wall-clock labels. Only unit types recognised by the rich observation preset (`Marine`, `SCV`, `Zergling`, `Drone`, `Probe`, `Stalker`, `Roach`, `Mutalisk`) appear in the plot.

#### `reward_trajectory.png` — All phases on a single timeline
Scatter plot of per-episode reward across **all** phases on one cumulative-simulation x-axis: probe (blue), cold-start (purple), greedy (orange), with vertical dotted boundaries between phases. A black step-line traces the running best-so-far. Useful for spotting how much of the gain came from each phase and whether the greedy phase plateaued early.

### Markdown report sections

`results.md` contains, in order:

1. **Title + game label** — `# Experiment: <name>` / `**Game:** StarCraft 2`
2. **Timing breakdown** — wall-clock time spent in each phase (`_timings_md`)
3. **Summary** — single paragraph with policy type, total sims, best reward, etc. (`_summary_md`)
4. **Probe Phase** *(if probes were run)* — table of `(action, reward)` pairs + the probe-rewards plot
5. **Cold-start Phase** *(if cold-start was run)* — table of `(restart, best_reward, beat_floor)` + the cold-start plot
6. **Greedy Phase** *(if any greedy sims)* — table of `(sim, reward, improved, sigma, …)` + the greedy plot, and — when populated — the reward-components, action-frequency, obs-averages, spatial-heatmap, outcome-breakdown, skipped-frames, supply-capped, resource-series, army-count, and build-order plots
7. **Reward trajectory** — the best-episode trajectory plot

### Grid-search summary

When `grid_search.py` runs many SC2 experiments, `games/sc2/analytics.py::save_grid_summary` delegates to `framework.analytics.save_grid_summary` and then appends SC2-specific cross-run plots. Output goes to the configured summary directory (typically `experiments/sc2_<map>/grid_search_<base_name>/`):

| File | Description |
|---|---|
| `comparison_rewards.png` | One curve per grid combination overlaying best-reward-so-far over the greedy-sim axis — direct visual comparison of hyperparameter settings, ranked by final best reward |
| `comparison_task_metrics.png` | Same axis, plotted against the task-progress metric (track progress / minigame progress when available). For SC2 minigames this metric is currently zero everywhere, so the plot exists but is informative only on TMNF/TORCS |
| `comparison_action_entropy.png` | Cross-run bar chart of mean per-sim action entropy (bits), summarising how diverse each run's action mix was |
| `comparison_outcomes.png` | Stacked cross-run outcome fractions (win / finish / timeout / loss / other) over greedy sims per experiment |
| `comparison_skipped_frames.png` | Cross-run bar chart of mean skipped frames per greedy sim (lower is better responsiveness) |
| `comparison_supply_capped.png` | Cross-run bar chart of average fraction of time each experiment spent supply-capped |
| `comparison_spatial_heatmap.png` | Aggregate spatial-target heatmap built from all greedy sims across all runs (SC2 screen-target concentration overview) |
| `summary.md` | Framework tables plus an appended **SC2-specific cross-run charts** section embedding the SC2 summary plots above |

---

## Framework reference (moved from CLAUDE.md)

SC2 scope, setup, config knobs, rewards, action/observation spaces and parallel evaluation moved from `CLAUDE.md` (#539).

**Scope**: 7 standard PySC2 minigames and full 1v1 RL training against a built-in bot on any ladder map (e.g. `Simple64`). Fog-of-war belief machinery is deferred to a future issue.

### Setup

1. Install the Blizzard StarCraft 2 binary. On Linux use the [headless build](https://github.com/Blizzard/s2client-proto#linux-packages); on Windows/Mac the regular client works.
2. Set `SC2PATH` to the install root (Linux), or place the install in `~/StarCraftII/` (the PySC2 default).
3. Download the [PySC2 maps](https://github.com/Blizzard/s2client-proto#downloads) (mini-games + ladder maps) and unzip them into `Maps/` under the install root.
4. Install the optional sc2 dependency group:
   ```bash
   poetry install --with sc2
   ```

### Running

```bash
# Default minigame (MoveToBeacon)
python main.py myrun --game sc2

# Choose a different minigame: edit games/sc2/config/training_params.yaml
# (or the per-experiment copy under experiments/) and set map_name.

# 1v1 ladder training against a very_easy bot on Simple64:
#   1. Edit experiments/sc2_Simple64/<name>/training_params.yaml:
#        map_name: Simple64
#        in_game_episode_s: 600.0
#        policy_type: sc2_genetic    # or sc2_cmaes, sc2_reinforce, sc2_lstm
#   2. Edit experiments/sc2_Simple64/<name>/reward_config.yaml:
#        score_weight: 0.0
#        economy_weight: 0.001
#   3. Run:
python main.py myrun --game sc2 --no-interrupt

# Interactive human-vs-AI play (loads champion from a completed experiment):
python main.py myrun --game sc2 --play

# Evaluation: replay the champion against the bot for N episodes and report
# aggregate win rate / avg score / avg game length (no weight updates):
python main.py myrun --game sc2 --eval --num-episodes 10

# Behaviour cloning from replays (pre-train weights, then fine-tune):
python main.py myrun --game sc2 --bc --replay-dir /path/to/replays --bc-race terran
python main.py myrun --game sc2   # fine-tune from BC weights
```

The first run creates `experiments/sc2_<map>/<name>/` and copies both master configs in. Edit the experiment-local copies to tune without affecting other runs.

`--play` launches a two-player PySC2 session; you control one side via the SC2 UI while the trained champion policy drives the other. No weight updates occur.

`--eval` (SC2 only) loads the champion and runs it against the AI bot for `--num-episodes` episodes, reporting aggregate statistics. Nothing is learned during these episodes; a `sc2_neural_dqn` champion plays greedily (epsilon 0). `--bot-difficulty` overrides the opponent difficulty and `--eval-speed` overrides `step_mul` for the eval run.

`--bc` runs SC2 offline behaviour cloning into the experiment directory.
SC2 reads `.SC2Replay` files (with `--replay-dir`, `--bc-race`,
`--bc-player`).  The framework BC contract and TMNF details are in the
game-agnostic `--bc` section under **Running** above and in
[`docs/framework/bc_adapter.md`](../../docs/framework/bc_adapter.md).

### Config knobs

| Key | Default | Notes |
|---|---|---|
| `map_name` | `MoveToBeacon` | Any of the 7 minigame names or a ladder map (e.g. `Simple64`). |
| `agent_race` | `random` | `protoss` / `terran` / `zerg` / `random`. |
| `bot_difficulty` | `very_easy` | Only for ladder maps; ignored for minigames. |
| `step_mul` | `1` | Game ticks per env step. `1` = finest granularity; the policy can act every engine tick (22.4 ticks/s). Higher values coarsen control and raise the effective APM ceiling (e.g. `step_mul=8` ≈ 168 game-time APM max). With `step_mul=1`, `max_apm` is the sole throttle on action rate. |
| `screen_size`, `minimap_size` | `64` | Square feature-layer resolutions. |
| `in_game_episode_s` | `120.0` | Seconds before truncation; use `600.0` for ladder maps. |
| `obs_spec_preset` | *(map-based)* | Override observation preset: `"minigame"` (15 dims), `"ladder"` (46 dims), `"rich"` (323 dims), `"move_attack"` (74 dims), `"move_attack_split"` (84 dims), `"move_attack_targets"` (94 dims), `"move_attack_spread"` (96 dims). Unset = minigame names → minigame, others → ladder. |
| `spread_line_params` | *(see [spread line](#spread-line-issue-691))* | `standoff_px`, `gap_px` and `hold` of the `spread_line` action. |
| `screen_layers` | `[]` | Spatial feature-layer names for `sc2_cnn` (e.g. `[player_relative, unit_hit_points]`). Ignored by all other policies. |
| `minimap_layers` | `[]` | Minimap channel names to concatenate with screen channels for `sc2_cnn`. |
| `adaptive_mutation` | `true` | Apply the 1/5 success rule to adapt `mutation_scale` during the greedy phase. |
| `patience` | `0` | Stop the greedy loop early if no improvement for this many consecutive sims (0 = run all). |
| `log_stats_every_n_sims` | `10` | Log reward-component totals and action-frequency ratios every N sims/generations across all SC2 greedy loops (`0` = disable). |
| `max_apm` | *(null)* | APM cap using a rolling token-bucket limiter measured in **game time** (`game_loop / 22.4`). `max_apm=300` means exactly 300 in-game actions per in-game minute regardless of training speed. Leave unset for no limit. |
| `apm_burst_s` | `2.0` | Token-bucket burst window in seconds. |
| `enable_belief` | `false` | Activate the fog-of-war belief + info-gain observation extension (adds 3,072 dims for the shipped 32×32 grid). |
| `bc_replay_dir` | *(null)* | Directory of `.SC2Replay` files for `--bc` mode. Also settable via `--replay-dir`. |
| `bc_player_id` | `winner` | Which player to clone: `winner`, `1`, or `2`. |
| `bc_race` | `any` | Race filter: `terran`, `zerg`, `protoss`, or `any`. |
| `bc_target` | *(empty: `policy_type`)* | Policy architecture to pre-train. Supported: `sc2_reinforce`, `sc2_genetic`, `sc2_cmaes`, `sc2_neural_net`, `sc2_neural_dqn`, `sc2_lstm`, `sc2_cnn`, `epsilon_greedy`, `ucb_q`. |
| `bc_max_replays` | *(null)* | Cap on how many replays to process; `null` = all. |
| `bc_step_mul` | `step_mul` | Game ticks per replay step (should match the training `step_mul`). |
| `bc_epochs` | `10` | Gradient-descent passes (MLP/LSTM BC targets only). |
| `bc_learning_rate` | `0.001` | Learning rate for gradient BC targets. |
| `bc_batch_size` | `256` | Mini-batch size for gradient BC targets. |
| `bc_ignore_noop` | `true` | Drop `fn_idx=0` (no-op) steps before fitting. |
| `bc_lstm_hidden_size` | `64` | LSTM hidden-state size (`sc2_lstm` BC target only). |

### Supported policies

SC2-specific policies and tabular framework policies work on both the 15-dim
minigame and 46-dim ladder observation spaces.  The framework's generic linear
policies (`hill_climbing`, `neural_net`, and the base `genetic`) are **not**
compatible with SC2 because their output encoding clips `fn_idx` to `[-1, 1]`
and thresholds `x`/`y` to binary — use `sc2_genetic` instead.

| `policy_type` | Algorithm | Notes |
|---|---|---|
| `sc2_genetic` | Evolutionary (population of `SC2MultiHeadLinearPolicy`) | Default; recommended. Separate fn_idx (6×obs_dim) and sigmoid spatial (2×obs_dim) heads. |
| `sc2_hierarchical` | Evolutionary (population of `SC2HierarchicalLinearPolicy`) | Hierarchical action space (issue #388): first selects meta-category (move/attack/build/train/upgrade), then fn_idx within it, then spatial + queue. |
| `sc2_reinforce` | Two-head REINFORCE MLP (softmax fn + Gaussian spatial) | `games/sc2/sc2_policies.py`; gradient-trained per episode |
| `sc2_cmaes` | (μ/μ_w, λ)-CMA-ES over `SC2MultiHeadLinearPolicy` flat weights | `games/sc2/sc2_policies.py` |
| `sc2_lstm` | LSTM with SC2-native action encoding, trained by isotropic ES | `games/sc2/sc2_policies.py` |
| `sc2_cnn` | CNN (two conv layers + FC) + isotropic ES; spatial pixel obs | `games/sc2/cnn_policy.py`; requires non-empty `screen_layers` |
| `sc2_neural_net` | TMNF-style MLP (pure numpy) with SC2-native multi-head action encoding; mutate-and-keep evolutionary search | `games/sc2/sc2_policies.py`; hyperparam `hidden_sizes` |
| `epsilon_greedy` | Tabular Q-learning over `DISCRETE_ACTIONS` | Framework tabular policy |
| `ucb_q` | UCB1 online Q-learning over `DISCRETE_ACTIONS` | Framework tabular policy (renamed from `mcts`) |

With `obs_spec_preset: per_unit`, `sc2_genetic` and `sc2_cmaes` search over a shared per-unit policy
instead and the action is one order per unit; see [Per-unit control](#per-unit-control-issue-766).

> **Breaking change vs. earlier versions:** The bare-name `cmaes`, `reinforce`, `lstm`, and `neural_dqn` policy_types are no longer valid for SC2. Migrate configs to `sc2_cmaes`, `sc2_reinforce`, `sc2_lstm`, and `sc2_neural_dqn` respectively.

### Reward tuning (`reward_config.yaml`)

| Reward param | Default | Description |
|---|---|---|
| `score_weight` | `1.0` | Coefficient on the PySC2 cumulative `score` delta. |
| `win_bonus` / `loss_penalty` | `100` / `-100` | Terminal reward on `player_outcome > 0` / `< 0` (ladder maps only). |
| `step_penalty` | `-0.001` | Per-tick time cost. |
| `idle_penalty` | `0.0` | Per-step penalty when `army_count == 0 and food_used < food_cap` (BuildMarines / economy maps). |
| `idle_worker_penalty` | `0.0` | Per-step penalty scaled by `idle_worker_count` from PySC2 (issue #358).  Each idle worker subtracts this amount per step — workers should always be mining or building.  Opt-in default `0.0`; recommended range for economy/ladder maps: `-0.05` to `-0.5`. |
| `idle_bonus` | `0.0` | Per-step bonus when the agent issues `no_op` AND friendly units are within combat range of an enemy on screen.  Issue #127 — opt-in, default `0.0`.  Useful for combat minigames (DefeatRoaches, DefeatZerglingsAndBanelings) where standing still lets units shoot. |
| `move_exploration_bonus` | `0.01` | Bonus when a `Move_screen` is issued and the friendly-unit centroid is in a currently-unexplored cell of a `move_exploration_grid_size`² screen grid (default 8×8). A cell stays explored while the centroid keeps refreshing it and expires `move_exploration_decay_steps` env steps after the centroid leaves. A stationary centroid never re-triggers (blocks command spam); the decay stops the bonus going permanently silent once the screen is covered (which otherwise makes freezing optimal). |
| `move_exploration_grid_size` | `8` | Cells per axis of the move-exploration screen grid (higher = finer cells / smaller meaningful relocation). |
| `move_exploration_decay_steps` | `50` | Env steps before an explored cell may be rewarded again on a return visit. `0` = never expire (once per cell per episode); larger keeps an area "explored" longer. |
| `move_repeat_penalty` | `-0.02` | Penalty when a `Move_screen` command is less than `_MOVE_MIN_MEANINGFUL_FRAC` from the previous move target (covers both exact repeats and tiny stutter steps). |
| `move_self_penalty` | `-0.01` | Penalty for issuing `Move_screen` to the centroid of currently-visible friendly units. |
| `attack_move_bonus` | `0.0` | Per-step bonus when the agent issues `Attack_screen` (fn_idx 3) with the target on empty ground while enemies are visible (A-move). Opt-in. |
| `click_attack_bonus` | `0.0` | Per-step bonus when the agent issues `Attack_screen` with the target directly on a visible enemy unit. Subject to `click_attack_cooldown_steps`. Opt-in. |
| `click_attack_cooldown_steps` | `8` | Minimum env steps between rewarded target switches for `click_attack_bonus`. |
| `attack_bonus` | `0.0` | Per-step bonus whenever the agent issues `Attack_screen` (fn_idx 3), regardless of target type (A-move or click-to-attack). Simpler alternative to enabling both `attack_move_bonus` and `click_attack_bonus`. Opt-in. |
| `attack_friendly_penalty` | `-10.0` | Per-step penalty when an `Attack_screen` target lands on/near the centroid of visible friendly units (ally fire). Penalised heavily; set `0.0` to disable. |
| `economy_weight` | `0.0` | Coefficient on (minerals + vespene) delta — recommended `0.001` for ladder maps. |
| `resource_banking_penalty` | `0.0` | Per-step penalty proportional to excess minerals/gas above the thresholds (issue #372). Fires when `minerals > mineral_banking_threshold` or `vespene > gas_banking_threshold`. Nudges agent to invest banked resources rather than hoard them. Recommended range for ladder maps: `-0.0001` to `-0.001`. Opt-in. |
| `mineral_banking_threshold` | `300.0` | Minerals above this level are considered "banked" for `resource_banking_penalty`. |
| `gas_banking_threshold` | `200.0` | Vespene above this level is considered "banked" for `resource_banking_penalty`. |
| `unit_loss_penalty` | `0.0` | Penalty per army unit lost this step (army_count drop). Opt-in. |
| `damage_taken_penalty` | `0.0` | Penalty per raw HP+shield point lost across visible friendly units. Only on-screen units counted — keep weight small. Opt-in. |
| `passive_under_fire_penalty` | `0.0` | Per-step penalty when enemies are within attack range of friendlies and the agent did not issue `Attack_screen`. Opt-in. |
| `small_selection_bonus` | `0.0` | Per-step bonus for unit-targeted commands (`Move_screen` / `Attack_screen` / `Harvest_Gather_screen`) when the active selection is a single unit or under 50% of visible friendlies. Encourages micro over full-army commands. Opt-in. |
| `new_action_unlock_bonus` | `0.0` | One-shot bonus per tech-gated fn_idx that appears in `available_fn_ids` for the first time in an episode (issue #360). Tech-gated = has a required-building precondition **or** selection target is a production building that itself requires construction (e.g. `Train_Marine_quick` via Barracks, `Train_Zealot_quick` via Gateway). Basic-worker trains and always-available actions excluded. Recommended range: `1.0–10.0`. Opt-in. |
| `new_action_usage_bonus` | `0.0` | Per-step bonus when the agent issues a tech-gated fn_idx that has already been unlocked this episode (issue #400). Fires up to `new_action_usage_max_uses` times per fn_idx per episode. Complements `new_action_unlock_bonus`. Recommended range: `0.1–2.0`. Opt-in. |
| `new_action_usage_max_uses` | `50` | Cap on how many times per fn_idx per episode `new_action_usage_bonus` fires. After this many uses the bonus is silenced for that fn_idx for the rest of the episode. |
| `build_bonus` | `0.0` | Per-step bonus when the agent issues a "build" (structure) category action (issue #416). Covers all construction fn_idxs for all three races. Encourages building infrastructure over idle movement. Recommended range: `0.2–1.0`. Opt-in. |
| `build_repeat_penalty` | `0.0` | Per-step penalty when the same build fn_idx is issued on two consecutive steps. Set to `−build_bonus` to break placement-spam loops. Opt-in. |
| `train_bonus` | `0.0` | Per-step bonus when the agent issues a "train" (unit production) category action. Intended to be `4 × build_bonus` — unit production has more immediate combat impact than placing a structure. Opt-in. |
| `train_repeat_penalty` | `0.0` | Per-step penalty when the same train fn_idx is issued on two consecutive steps. Set to `−train_bonus` to break production-spam loops. Opt-in. |
| `supply_block_penalty` | `0.0` | Per-step penalty while supply-blocked (`food_used >= food_cap` and `food_cap < 200`). Production halts when capped — the most common macro failure. Range `-0.05` to `-0.5`. Opt-in. |
| `supply_growth_bonus` | `0.0` | Bonus per point of `food_cap` increase (build supply structures / expand). Only increases rewarded. Range `0.5–3.0`. Opt-in. |
| `worker_growth_bonus` | `0.0` | Bonus per point of `food_workers` increase (train workers). Pairs with `idle_worker_penalty`. Range `0.5–3.0`. Opt-in. |
| `army_growth_bonus` | `0.0` | Bonus per point of `food_army` increase (produce combat units). Only increases rewarded (losses → `unit_loss_penalty`). Range `0.5–3.0`. Opt-in. |
| `tech_building_bonus` | `0.0` | One-shot bonus the first time each friendly structure *type* is seen this episode (climbing the build tree). Range `2.0–10.0`. Opt-in. |
| `expansion_bonus` | `0.0` | One-shot bonus each time the friendly town-hall count reaches a new episode max (an expansion). Counted from visible town halls; running max keeps it monotonic and never rewards the starting base. Range `5.0–25.0`. Opt-in. |
| `scout_bonus` | `0.0` | Bonus proportional to the increase in `minimap_explored_frac` (revealing new map). Captures scouting beyond the screen. Per-step delta is tiny, so the weight is large. Range `5.0–50.0`. Opt-in. |

The bundled `reward_config.yaml` ships **tuned for 1v1 ladder play**:
`score_weight: 0.0` (PySC2's spiky cumulative score would swamp the win/loss
outcome over a full game), outcome-driven `win_bonus`/`loss_penalty`, and the
macro-progression block (supply / worker / army growth, supply-block, tech
unlock + usage, tech-building, expansion, scouting) enabled. Combat/movement
shaping is dialled down from the combat-minigame values. The minimal ladder
essentials are:

```yaml
score_weight: 0.0
win_bonus: 100.0
loss_penalty: -100.0
step_penalty: -0.002
economy_weight: 0.01
supply_block_penalty: -0.1
supply_growth_bonus: 1.0
worker_growth_bonus: 1.0
army_growth_bonus: 1.0
tech_building_bonus: 5.0
expansion_bonus: 10.0
scout_bonus: 20.0
new_action_usage_bonus: 0.1
```

`win_bonus` and `loss_penalty` are always active for ladder maps regardless of `score_weight`.

### Action space (issues #122, #127)

Continuous `Box([fn_idx, x, y, queue], shape=(4,))`.  `DISCRETE_ACTIONS` (used by tabular policies) is now ``[no_op, select_army, Move_screen × N×N]`` where ``N = SCREEN_GRID_RESOLUTION`` (default 8 → 64-cell grid, 66 rows total).

- Row 0 is `no_op` so tabular policies can elect to do nothing (issue #127) — necessary for "stand still and shoot" tactics.
- Row 1 is `select_army` (also the warmup action).
- Rows 2..N-1 are `Move_screen` calls at cell centres of an 8×8 grid covering the screen at one-cell-per-8-pixels granularity.

`SC2MultiHeadLinearPolicy` (the `sc2_genetic` default) now emits **continuous** `(x, y) ∈ [0, 1]²` coordinates via a sigmoid head (issue #122).  Pre-#122 weight files (with `spatial_{0..8}_weights` keys) load with the new `x_weights` / `y_weights` defaulting to zero.

**Tech-tree mask + deferred-action queue (issue #346).** `info["available_fn_ids"]` is now race ∩ PySC2 `available_actions` ∩ tech-tree ∩ selection-filtered (the PySC2 part only for actions whose selection is already met, see [above](#action-space)). Preconditions live in `games/sc2/tech_tree.py` (`Preconditions` records with required buildings as DNF OR-sets, required upgrades/research, and a `SelectionReq` — `NONE` / `ANY_UNIT` / `OF_TYPE` with a `selection_target` set). Closes the gap that prior PRs (#307, #311, #315, #317, #322, #339) didn't: PySC2 reports `Build_FusionCore_screen` as available with an SCV selected regardless of whether a Starport exists; the hardcoded tech tree now drops it from the mask, and the extreme-random sampler reads the filtered set rather than raw PySC2 IDs. When the policy's chosen action needs a different selection, `SC2Client._resolve_action()` emits the right `select_*` this tick (preferring `select_idle_worker`, falling back to `select_point` on a mining/busy worker — issue #346 explicitly required workers that aren't idle to still be selectable) and queues the original action in a 1-slot FIFO so it replays on the next tick. The reactive `select_army` substitution from `_action_to_call` and the proactive guard at `step()` were removed. With DEBUG logging enabled, `SC2Client` also dumps a readable game-state snapshot (current units / buildings / upgrades / available actions with per-action selection hints) every ~10 s.

### Observation space (issue #126)

Seven preset specs, opt-in via the `obs_spec_preset` training param:

| Preset | Dim | Default for | Notes |
|---|---|---|---|
| `minigame` | 15 | All minigame names | Player totals, selected-unit summary, screen `player_relative` summary, and minimap beacon centroid (`minimap_enemy_cx`/`minimap_enemy_cy`). |
| `ladder` | 46 | All non-minigame maps | Adds `food_workers`/`food_army`, idle worker / warp gate / larva counts, minimap stats (`minimap_self_count`, `minimap_enemy_count`, `minimap_visible_frac`, `minimap_explored_frac`, `minimap_camera_x/y`, `game_loop`), the 13 PySC2 score-cumulative entries, screen unit-density / mean-HP, top-K enemy counts (`topk_enemy_within_8`, `topk_enemy_within_24`), and `alert_count` (non-zero when under major attack). |
| `rich`  | 323 | Opt-in only | Adds 8 friendly unit-type counts (Marine…Mutalisk), 8 screen-quadrant counts (NE/NW/SE/SW × self/enemy), top-3 closest enemies (rel_x, rel_y, hp_ratio), available-actions binary mask (116), last-action one-hot (116), 8 enemy unit-type counts, screen shield/energy means (self_shield, enemy_shield, self_energy), minimap creep fraction, economy pipeline (upgrade_count, build_queue_size, cargo_count), selected-unit shield/energy averages, screen visibility fraction, anti-air density, and mean weapon cooldown. |
| `move_attack` | 74 | Opt-in only | 10 own-unit slots, 5 nearest targets and a few scalars for the move-and-attack minigames; see [the preset](#preset-move_attack-74-dims). |
| `move_attack_split` | 84 | Opt-in only | `move_attack` plus one "selected" input per own-unit slot; see [slot selection](#slot-selection-issue-641). |
| `move_attack_targets` | 94 | Opt-in only | `move_attack_split` with targets ranked from the selection, plus one "busy" input per own-unit slot; see [target orders](#target-orders-issue-649). |
| `move_attack_spread` | 96 | Opt-in only | `move_attack_targets` plus two `spread_line` state inputs; see [spread line](#spread-line-issue-691). |

Set `obs_spec_preset: rich` in `training_params.yaml` to opt into the rich preset on any map.  Existing weight files migrate via the standard "missing key → 0.0" path — old champions can be loaded under `ladder` or `rich`, and the new feature weights default to zero.

### Intra-run parallel evaluation (issue #229)

Population-based policies (`sc2_genetic`, `sc2_cmaes`, `sc2_lstm`,
`sc2_cnn`) can evaluate individuals concurrently across multiple local
SC2 binaries.  Each worker holds one persistent `SC2Env` so the
~10–20 s binary startup is paid once per run, not once per generation.

Set `n_workers > 1` in `training_params.yaml`:

| Key | Default | Notes |
|---|---|---|
| `n_workers` | `1` | Number of parallel SC2 binaries.  `1` keeps the existing serial behaviour, zero overhead.  Capped automatically at `population_size` (extra workers would just idle). |
| `worker_start_stagger_s` | `5.0` | Sleep between spawning child workers so PySC2's port-picker / `absl.flags` init don't race. |
| `worker_warmup_timeout_s` | `90.0` | Per-worker startup budget folded into the evaluator's per-job deadline. |
| `worker_base_seed` | `0` | Worker `i` is seeded with `base_seed + i`. |

**Semantics.** Evaluation is generation-synchronous: every individual in
the generation is scored before the distribution update runs, so
`sc2_cmaes`/`sc2_lstm`/`sc2_cnn` and `sc2_genetic` produce the same
champion sequence as the serial loop (just faster wallclock).  True
asynchronous ES is deferred — see `plans/issue-229-...md` §9.

**Sizing.** One headless SC2 binary on Linux uses ≈1 CPU + ≈1.5 GB RSS;
a 16-core / 32 GB box sustains roughly 8 binaries with overhead for the
trainer process.  Total binaries = `n_workers + 1`: each worker holds
its own SC2 env, plus the main process keeps one extra env so the
greedy loop can call `env.get_episode_time_limit()` / scale episode
length per generation.  Budget your `n_workers` accordingly.

**Scope.**  Only the four population-based SC2 policies are eligible.
Setting `n_workers > 1` for tabular / gradient-based policies
(`epsilon_greedy`, `ucb_q`, `sc2_reinforce`, `sc2_neural_dqn`)
fails fast in `train_rl` before any binary spawns.  This is intra-run
parallelism; for inter-run parallelism (one experiment per worker)
keep using `python grid_search.py --local-workers N` (PR #244).
