# TMNF — Trackmania Nations Forever

Trackmania Nations Forever integration for the tmnf-ai reinforcement learning framework.

- [Installation \& Setup](#installation--setup)
  - [Prerequisites](#prerequisites)
  - [Automated installation (recommended)](#automated-installation-recommended)
  - [Manual installation](#manual-installation)
- [Running TMNF](#running-tmnf)
- [Example commands](#example-commands)
  - [Single experiment](#single-experiment)
  - [Grid search](#grid-search)
- [Medal times](#medal-times)
- [Configuration](#configuration)
- [Policy Guide](#policy-guide)
- [Background: What Is a Policy?](#background-what-is-a-policy)
- [What the Car Can Sense (Observations)](#what-the-car-can-sense-observations)
- [What the Car Can Do (Actions)](#what-the-car-can-do-actions)
- [Rewards](#rewards)
- [Episode Warmup](#episode-warmup)
- [Supported policies](#supported-policies)
- [Policies](#policies)
  - [1. `hill_climbing` — WeightedLinearPolicy](#1-hill_climbing--weightedlinearpolicy)
  - [2. `neural_net` — NeuralNetPolicy](#2-neural_net--neuralnetpolicy)
  - [3. `epsilon_greedy` — EpsilonGreedyPolicy](#3-epsilon_greedy--epsilongreedypolicy)
  - [4. `ucb_q` — UCBQPolicy](#4-ucb_q--ucbqpolicy)
  - [5. `genetic` — GeneticPolicy](#5-genetic--geneticpolicy)
  - [6. `cmaes` — CMAESPolicy](#6-cmaes--cmaespolicy)
  - [7. `neural_dqn` — NeuralDQNPolicy](#7-neural_dqn--neuraldqnpolicy)
  - [8. `reinforce` — REINFORCEPolicy](#8-reinforce--reinforcepolicy)
  - [9. `lstm` — LSTMEvolutionPolicy](#9-lstm--lstmevolutionpolicy)
- [Algorithm Comparison Summary](#algorithm-comparison-summary)
- [Choosing an Algorithm](#choosing-an-algorithm)
- [Config Quick-Reference](#config-quick-reference)

---

## Installation & Setup

### Prerequisites

- **Windows 10/11** — `pywin32`, the `mss` window-capture backend, and the `tminterface` Python bindings all attach to the live game process. Without a Windows machine, see [Headless Linux (Wine)](#headless-linux-wine).
- **Trackmania Nations Forever** installed (free from Ubisoft / Nadeo).
- **TMInterface 1.4.x** — later versions changed the Python API and are **not** compatible. Official installer: https://donadigo.com/tminterface
- **Python 3.11+** and **Poetry**.

### Automated installation (recommended)

The repo ships with a PowerShell bootstrap script that installs Python, Git, Poetry, and TMInterface 1.4, runs `poetry install --with tmnf`, launches TMInterface, and invokes the command you pass it:

```powershell
.\setup_and_run.ps1 "python main.py my_experiment"
```

The script is idempotent — re-running it on an already-configured machine skips the install steps and goes straight to launching TMInterface + your command. Pass `-DryRun` to preview without executing.

### Manual installation

1. Install Windows, TMNF, TMInterface 1.4.x, Python 3.11+, and Poetry (see Prerequisites above).
2. From the repo root, install the Python dependencies:
   ```bash
   poetry install --with tmnf
   ```
3. Verify the install:
   ```bash
   poetry run python -m pytest tests/
   ```

---

### Headless Linux (Wine)

TMNF also runs unattended on Linux with no GPU or display: the game,
TMInterface 1.4.3 and a Windows Python run under Wine in a chroot, on a virtual
screen. Needs Ubuntu, root and about 6 GB of disk. Findings, speeds and limits:
[`docs/research/tmnf-headless-linux.md`](../../docs/research/tmnf-headless-linux.md).

Read the TMNF and TMInterface licences first: the install is silent and accepts
them. No online account is used.

```bash
# once, about 10 minutes
scripts/tmnf_headless/install.sh
# for the SB3 policies (sac, td3, ppo, ...), add CPU torch and Stable-Baselines3
# (about 0.7 GB more); safe on an existing install
scripts/tmnf_headless/install.sh --sb3

# loads A03, then runs the command with this repo as working directory
scripts/tmnf_headless/run.sh main.py my_experiment --game tmnf --no-interrupt
```

Before a run, set these in the experiment's `training_params.yaml` (or the
masters):

- `n_lidar_rays: 0`. The master default is 8, and LIDAR is unverified under Wine.
- `speed: 5.0` or less. Higher speeds may not be reached.
- With `sac` the requested speed is often not reached while updates run, and the
  game does not wait for them, so steps cover a varying amount of game time.
  Lowering `speed` to 1.0 did not change that; below 1.0 is untested (see the
  research note).

| Variable | Default | Description |
|---|---|---|
| `TMNF_MAP` | `A03-Race` | campaign A track to load; match it to `track` in the config |
| `TMNF_DRAW` | `0` | `1` keeps the game rendering (needed for LIDAR) |
| `TMNF_STOP_WAIT` | `90` | seconds the command gets to save after SIGINT or SIGTERM to `run.sh`; under `long_run.py`, its `--stop-wait` applies instead |
| `TMNF_ROOT` | `/opt/tmnf-headless` | where the chroot and downloads live |
| `TMNF_DISPLAY` | `:77` | X display for Xvfb |
| `OMP_NUM_THREADS` | `1` | torch and BLAS threads in the command |
| `TMNF_LOAD_TIMEOUT` | `180` | seconds each launch attempt has to reach a running race |
| `TMNF_LOAD_ATTEMPTS` | `5` | launch attempts before `run.sh` gives up |
| `TMNF_CONNECT_TIMEOUT_S` | `120` | seconds the command waits for TMInterface, over all its connection attempts (also read on Windows) |
| `TMNF_CA_BUNDLE` | `$SSL_CERT_FILE` | extra CA certificate for TLS-intercepting proxies (`install.sh`) |

A game that exits or freezes during a run ends `run.sh` with a non-zero status;
a freeze takes about three minutes to detect. `run.sh` itself does not restart
it. SIGINT or SIGTERM to `run.sh` during a run interrupts the command as Ctrl+C
would, so that it can save, before the game is shut down.

**How a launch ends.** Each attempt ends in one of two states within
`TMNF_LOAD_TIMEOUT` (plus a minute for a hung Wine): a race whose clock has
advanced by a second, or a logged failure that names the stage, after which the
game and everything it started is killed and the next attempt begins. Starting Wine itself, before that, has 60 s. The command
is only run after the first; after the last failed attempt `run.sh` exits
non-zero. Start it again then (`long_run.py` relaunches by itself).

| Stage in the error | Meaning |
|---|---|
| `server` | the game never started TMInterface |
| `connect` | TMInterface started but never answered: the game hangs, often on "Please wait..." |
| `menu` | TMInterface answers, but the map did not load (still in the dialogs or menus) |
| `intro` | the map loaded but the race did not start |
| `countdown` | the race started but its clock did not advance |

The map command is ignored while the menus load, so it is sent again, after 30,
then 60, 90, ... seconds, but not once the map is loaded, because it would start
the load over. While the map intro shows, `run.sh` presses Return to end it.

**Connecting.** The game answers a new client only from its own loop, which can
stall on a loaded machine. The command waits up to `TMNF_CONNECT_TIMEOUT_S`, and
asks again if 15 s pass without an answer or if the game refuses the client
(an older one not yet dropped); each failed attempt is logged as a warning.

For long runs in chunks, with snapshots on a git branch and relaunch after a
freeze, start it through `scripts/long_run.py --runner scripts/tmnf_headless/run.sh`:
see [`docs/long_runs.md`](../../docs/long_runs.md#tmnf-on-headless-linux).

Only one `install.sh` or `run.sh` can use a `TMNF_ROOT` at a time: a second one
is refused. Processes left in the chroot by a run that was killed outright are
stopped by the next one.

If the game cannot be brought to a race, `failure.png` in `TMNF_ROOT` shows the
screen. Of the SB3 policies only `sac` has been run this way, for a few minutes.

---

## Running TMNF

1. **Launch TMInterface** and open Trackmania Nations Forever through it.
2. **Run the training command:**

   ```bash
   # default game is TMNF — both forms are equivalent
   python main.py my_experiment
   python main.py my_experiment --game tmnf
   ```

Have a track loaded, or load one within 10 minutes: the run waits that long for
the first race, then stops with an error. Once training has started, do not leave
the game paused. A pause or freeze ends the run after about 3 minutes (60 s to cut
the episode short, then 120 s waiting for the next one).

Results are saved to `experiments/<track>/my_experiment/results/`.
Start with `summary.md` and `long_run_dashboard.png`; the plots are described in
[`docs/analytics.md`](../../docs/analytics.md). Regenerate them for a saved run with
`python redo_analytics.py experiments/<track>/my_experiment`.

---

## Example commands

### Single experiment

```bash
python main.py my_experiment
```

### Behaviour cloning warm-start (SimplePolicy source)

`--bc` drives a one-shot warm-start: connect to TMNF, drive
`SimplePolicy` for `bc_n_demo_laps` laps (default `3`), and least-squares-fit
a `WeightedLinearPolicy` on the demonstrations.  The resulting
`policy_weights.yaml` is loaded automatically by the next normal training
run. A policy already saved in the experiment is moved to `discarded/` first
([details](../../README.md#behaviour-cloning-over-a-saved-policy)).

```bash
# 1. One-off BC warm-start (no --replay-dir → SimplePolicy live demos)
python main.py my_experiment --game tmnf --bc

# 2. Fine-tune as usual; the BC weights are picked up automatically
python main.py my_experiment --game tmnf
```

`--bc` also needs the lap-counting fix of issue #608 (PR #622): without it a
lap finished under auto-respawn is not counted, whatever the episode length.
A lap also has to fit inside `in_game_episode_s` (default 30 s).
`SimplePolicy` caps its speed at 25 m/s, and the model car below needs about
32 s for A05 and 93 s for A01, so set at least 120 for the BC run, and more on
A01.  Whether it finishes laps in the real game is not verified (see
[SimplePolicy](#simplepolicy-hand-written-driver)).

This replaces the legacy `do_pretrain: true` config knob (removed in
issue #395).  `.Replay.Gbx` replay-file ingest is not currently
supported — running without `--replay-dir` (SimplePolicy source) is
the only BC mode available for TMNF today.

Settings in `training_params.yaml` (only `bc_target: hill_climbing` is
supported):

The demonstrations and the fit use the experiment's observation, including
`n_lidar_rays`, `n_lookahead_points` and `lookahead_step_spacing`. If those are
changed between `--bc` and the training run, the run warns that the weights were
saved with other features; run `--bc` again.

| Key | Default | Description |
|---|---|---|
| `bc_n_demo_laps` | `3` | Laps to record. Every finish counts, including those followed by an automatic respawn. |
| `bc_max_demo_steps` | `100000` | Cap on recorded steps. |
| `bc_max_demo_time_s` | `1800` | Wall-clock limit in seconds, counted from the first reset. |

If either limit is reached before the laps are done, `--bc` exits with an
error and writes no weights. A lap only finishes if it fits inside
`in_game_episode_s`, which spans all the laps of one episode.

### SimplePolicy (hand-written driver)

```
steer = clip(-(16 * lateral_m + 8 * Δlateral_m + 350 * yaw_error_rad) / 100, -1, 1)
accel = speed < 25 m/s
brake = speed > 30 m/s
```

The policy reads the raw observation (metres, radians, m/s), so observation
scales do not enter.  `SimplePolicy(lateral_gain=..., derivative_gain=...,
heading_gain=..., max_speed_ms=...)` overrides the values.

**Heading gain.**  Let `u = -(kψ·ψ + ke·e)` be the steer, with `ke` = 0.16 per
metre and `kψ` the heading gain per radian, and let `κ` be the path curvature
(1/m) of the car at full steer.  Then `de/ds = ψ` and `dψ/ds = κ·u` over
distance `s`, so `e'' + κ·kψ·e' + κ·ke·e = 0`, with damping ratio
`ζ = (kψ/2)·√(κ/ke)`.  `κ` was estimated from the steering inputs and positions
in `games/tmnf/replays/` by `python -m games.tmnf.tools.estimate_curvature`
(needs `pygbx`): per speed bin, a least-squares fit through the origin of path
curvature on steer duty cycle over 0.3 s windows.  The bins are 8-20, 20-30,
30-40, 40-50 and 50-90 m/s:

| Speed (m/s) | 15 | 25 | 35 | 45 | 65 |
|---|---|---|---|---|---|
| `κ` at full steer (1/m, approx.) | 0.07 | 0.045 | 0.025 | 0.018 | 0.013 |

`ζ = 1/√2` at 35 m/s gives `kψ = √2·√(0.16/0.025)` = 3.6, i.e. a gain of
about 350 (full steer at 16° of heading error).  It keeps `ζ` between 0.5 and
1.2 over the table.  The old gain of 5 gave `ζ` below 0.02.

The table is rough: the drivers tapped the keys, so only 12 of 415 windows are
near full steer (duty above 0.7), and the lowest bin has 6 windows.  With 0.6 s
or 0.8 s windows (`--window 6` or `8`) the values range from 16% below to 57%
above the table.

**Speed cap.**  Neither the gain of 350 nor the cap has been driven in the
game.  The cap rests on a kinematic model of the car built from the table (no
slip, slopes or walls).  There, "leaves the line" means more than 10 m from the
centreline; that does not end a lap in the game (`crash_threshold_m` is 25).
At full throttle the model car leaves the line on A01, A02 and A05 with a gain
of 100, 350 or 1000; with the cap it stays within 6 m on A01, A02, A03 and A05.

The model can be compared with the game at one setting, gain 100 and full
throttle (issue #609: 5 episodes per track, 5x speed, 90 s limit):

| | A01 | A02 | A03 | A05 |
|---|---|---|---|---|
| Model: progress when 10 m off the line | 0.036 | 0.097 | 0.204 | 0.124 |
| Game: mean progress | 0.059 | 0.647 | 0.897 | 0.957 |
| Game: laps finished | 0/5 | 2/5 | 1/5 | 3/5 |

The game finished laps on A02, A03 and A05, so the model is pessimistic there
and does not show that those tracks need the cap.  A01 is different: the trial
stopped at 0.058 to 0.059 at every gain, about 140 m in, in the first bends on
flat ground.  That points to speed rather than gain, although the trial did not
record speed.

**Real-game check, not yet run.**  On A01, A02, A03 and A05, 5 episodes each,
at 1x and at the training speed: the default `SimplePolicy`, and gain 350
without the cap (`SimplePolicy(max_speed_ms=math.inf)`), so that a pass or a
failure can be put down to one of the two changes.  Use an episode limit of at
least 120 s, and 180 s on A01.  Record laps finished, largest lateral offset
and lap time.

### Grid search

A ready-made grid search template is included:

```bash
python grid_search.py games/tmnf/config/grid_search_template.yaml
```

You can also copy one of the pre-built grid configs in `games/tmnf/config/` (e.g. `gs_cmaes.yaml`, `gs_genetic.yaml`, `gs_hill_climbing.yaml`) as a starting point.
`gs_sac_long_horizon.yaml` (Windows, LIDAR) and `gs_sac_long_horizon_headless.yaml`
([below](#long-sac-run-headless)) describe the long SAC run.

### Long SAC run, headless

`config/gs_sac_long_horizon_headless.yaml` is the 3,000,000-step SAC run on A03 (issue
#489) for Linux under Wine. It needs `install.sh --sb3` ([above](#headless-linux-wine)),
root, and `numpy gymnasium pyyaml matplotlib` in the host Python. From the repository root:

```bash
export TMNF_MAP=A03-Race OMP_NUM_THREADS=1
# export TMNF_ROOT=/path/to/install   # if not /opt/tmnf-headless
chunk=(python scripts/long_run.py
    --grid-config games/tmnf/config/gs_sac_long_horizon_headless.yaml --game tmnf
    --run-name tmnf-sac-a03 --runner scripts/tmnf_headless/run.sh
    --max-minutes 110 --grace-minutes 10 --stop-wait 90 --snapshot-interval-min 30)

"${chunk[@]}"      # one chunk; snapshots to the branch runs/tmnf-sac-a03 on origin
```

Unattended, in the same shell (start it under `nohup` or `tmux`):

```bash
trap 'exit 130' INT TERM
marker=experiments/tmnf/sac/a03_centerline/gs_sac_long_horizon_headless/RUN_COMPLETE
failures=0
while [ "$failures" -lt 3 ]; do
    "${chunk[@]}"
    code=$?
    case $code in
        0)  failures=0
            "${chunk[@]}" --status | grep -q '| State | complete |' && break
            if [ -e "$marker" ]; then
                echo "run complete here, but the branch does not say so" >&2
                break
            fi
            sleep 60 ;;
        2|3|4) sleep 600 ;;
        *)  failures=$((failures + 1))
            sleep 120 ;;
    esac
done
```

The loop relies on `long_run.py`'s exit codes: `0` chunk finished or nothing to do, `1`
training failed, `2` branch unreadable, `3` another runner holds the run, `4` push failed.
Only `1` and unexpected codes count towards the three failures. After `2`, `3` or `4` it waits
10 minutes and tries again, for as long as it takes, so watch `STATUS.md` for a run that stops
advancing (a refused push permission looks the same as an outage).

A chunk whose final push failed can leave the branch at `running`. The next call on the same
machine is not refused for that, unless someone else has pushed to the branch since. A lost
container looks the same from the branch: on a new machine, start with `--takeover` to skip the
wait of about an hour (two snapshot intervals plus 2 minutes). Such a loss costs up to 30
minutes since the last snapshot, and up to 15,000 steps since the last checkpoint. If the final
push of a *completed* run fails, the loop's next call pushes it again and sends the completion
alert.

**Differences from `gs_sac_long_horizon.yaml`:**

| Key | Headless | Was | Why |
|---|---|---|---|
| `n_lidar_rays` | 0 | 16 | LIDAR reads zero under Wine (observation is 21 values) |
| `speed` | 5.0 | 10.0 | higher speeds may not be reached; with updates running the game is held below 1x anyway |
| `learning_starts` | 5000 | 10000 | paid again on every resume without a replay buffer |
| `checkpoint_freq` | 15000 | 20000 | a killed chunk loses at most 10 minutes at 25 steps/s (13 at 19) |
| `no_progress_patience_ticks` | 600 | 0 (off) | ends a stuck episode; see below |
| `no_progress_min_ticks` | 1000 | 0 | no such end before this tick |
| `centerline_weight` | −0.001 | −0.083 | −0.005 before scaling; see below |
| `progress_weight` | 2000 | 10000 | × 0.2 |
| `speed_weight` | 0.0084 | 0.042 | × 0.2 |
| `step_penalty` | −0.01 | −0.05 | × 0.2 |
| `accel_bonus` | 0.1 | 0.5 | × 0.2 |
| `airborne_penalty` | −0.166 | −0.83 | × 0.2 |
| `finish_bonus` | 1000 | 5000 | × 0.2 |
| `finish_time_weight` | −10 | −50 | × 0.2; the clip at half of `finish_bonus` still starts 50 s over par |
| `lidar_wall_weight` | 0.0 | −5.0 | no rays |

`total_timesteps`, `buffer_size`, `batch_size`, `tau`, `gamma`, `train_freq`, the episode
length, action window, `centerline_exp` and `crash_threshold_m` are unchanged.

**Centerline weight.** At the master's −0.083 the penalty cancels the driving reward 5 m off
the line at 20 m/s, and 14 m off an untrained car does better standing at the start than
driving into the first corner. −0.005 lets progress lead while the line still counts. It is a
judgement, not a measurement: the progress-only comparison in issue #491 is still open.

**Reward scale.** Every weight is 0.2 × the value meant for TMNF, to bring the per-step reward
closer to what SAC has handled well elsewhere. **Rewards reported for this run are five times
smaller than in other TMNF runs, and the centerline weight differs too, so they cannot be
compared directly.** Do not change a weight during the run: stored transitions keep their old
rewards.

**Stuck episodes.** The crash limit (25 m off the line) is rarely reached: 16 of 17 episodes
in an earlier trial ran the full 60 s. With the two keys above, an episode ends
(`no_progress`, a terminal state for SAC) once the episode's best `track_progress` has not
been raised for 600 game ticks (6 s) in a row, and at the earliest 1000 ticks into the
episode. Both count from the episode's first state, so the start countdown is included: in
recorded A03 episodes the car first moved 400 to 480 ticks in, so do not set the patience
much lower. A new best has to be more than 0.77 m further along the centerline than the old
one, on every track, so a car rocking against a wall does not reset the count, and backing away from a wall
only helps if the car is past its old best within the 6 s.

Until issue #613 any forward step reset the count. A run started before that and resumed on
newer code ends stuck episodes earlier from then on; transitions already in the replay buffer
keep their old terminal flags.

**Reward per step** at 4.4 ticks per step, from `RewardCalculator` with this config (car level
with the line, wheels on the ground):

| Case | Per step | Same state for 60 s |
|---|---|---|
| Standing on the line | −0.044 | −60 |
| 10 m/s on the line (accelerating) | +0.90 (+1.34) | +1,228 (+1,828) |
| 20 m/s on the line | +1.84 | +2,515 |
| 5 m off, standing / 10 m/s / 20 m/s | −0.15 / +0.79 / +1.73 | −210 / +1,078 / +2,365 |
| 15 m off, standing / 20 m/s | −1.03 / +0.85 | −1,410 / +1,165 |
| Finishing step, lap of 30 / 45 / 60 s | +1,000 / +850 / +700, plus the terms above | |

The "60 s" column extrapolates one state; a real lap ends when the car finishes.

**Stop early if it is not learning.** After the first two chunks (about 250,000 steps,
roughly 4 hours), stop the run if typical episodes still end near the first corner, about 5%
progress. The median end progress of each chunk:

```bash
python -c "
import gzip, json, statistics, sys
for f in sorted(sys.argv[1:]):
    sims = json.load(gzip.open(f))['greedy_sims']
    print(f[-20:], len(sims), statistics.median(s['final_track_progress'] for s in sims))
" experiments/tmnf/sac/a03_centerline/gs_sac_long_horizon_headless/chunks/*.json.gz
```

**Irregular step length.** Nothing in the config deals with it, and there is no setting
that would. The game does not wait for updates, so one step covers a varying amount of game
time (about 4.4 ticks on average in a trial run, about 1.6 during the initial random
steps), while SAC discounts every step by the same `gamma`. See the
[research note](../../docs/research/tmnf-headless-linux.md#limitation-for-learning-irregular-step-length).

**Memory and the replay buffer.** A transition takes 192 bytes, so `buffer_size: 750000`
is 144 MB of RAM once full, and a 144 MB file from the first checkpoint (288 MB of disk
while it is rewritten). The trainer's peak memory in the trial was 0.9 GB, the game's
0.7 GB. Do not add `--include-replay-buffer`: gzipped it was about 115 bytes per stored
transition, which passes the 45 MB per-file cap after about 390,000 steps and would reach
about 87 MB. On the same machine the local buffer is reused. On a new one the model and
optimiser are restored, but the buffer starts empty: 5000 random steps, then updates from
only what has been collected since.

**Speed.** Two trial chunks on 4 CPUs shared with other training (load about 9) ran at
19 steps/s with updates, which puts 3,000,000 steps at about 44 hours of training, plus 3
to 4 minutes of launch per chunk. On a quieter machine 20 to 30 steps/s has been measured
(28 to 42 hours).

---

## Medal times

Seconds, from the header XML (`<times>`) of the map embedded in each file of `games/tmnf/replays/`.
`tracks/registry.yaml` holds the same values as `medal_times_s`; rewrite them from the replays with
`python -m games.tmnf.tools.medal_times` (`build_centerline` also stores them for a track it adds).

The finish-time plots (`finish_progression.png`, the dashboard and `task_metrics.png`) draw them as
dash-dotted lines, named in the legend. A medal far outside the run's lap times is listed under the axis instead, so the
times are not squashed. Lap times are the game's own finish times, so they compare with the medals
directly ([Termination](#termination)). Times recorded before issue #599 were taken at 98%
centre-line progress and do not: they are late on A03 and A05 (0.36 to 1.3 s) and early on A02
(0.2 to 0.4 s).

| Map | Bronze | Silver | Gold | Author |
|---|---|---|---|---|
| A01-Race | 38.03 | 29.19 | 25.87 | 24.54 |
| A02-Race | 24.28 | 19.47 | 17.27 | 16.25 |
| A03-Race | 28.61 | 22.29 | 19.84 | 18.75 |
| A04-Acrobatic | 9.62 | 7.15 | 6.36 | 5.95 |
| A05-Race | 25.43 | 20.26 | 18.05 | 16.91 |

## Configuration

| File | Purpose |
|---|---|
| `games/tmnf/config/training_params.yaml` | Track, episode length, policy type, hyperparams |
| `games/tmnf/config/reward_config.yaml` | Reward weights |
| `games/tmnf/config/grid_search_template.yaml` | Grid search starting point |

## Episode recording

Set `record_episodes: true` in the experiment's `training_params.yaml` to keep the
inputs of training episodes for later ghost replays. Output goes to
`<experiment dir>/recordings/`; the format, reader API, script export and known
reproducibility limits are in
[`docs/tmnf_recording_format.md`](../../docs/tmnf_recording_format.md).

| Key | Default | Description |
|---|---|---|
| `record_episodes` | `false` | Turn recording on |
| `record_every_n_episodes` | `10` | Sampling interval; episodes that improve best progress or finish time are always kept |
| `record_trace_every_ticks` | `10` | Position/orientation sample interval in 100 Hz ticks (`10` = 10 Hz, `0` = no trace) |
| `record_chunk_episodes` | `50` | Episodes per compressed file |
| `record_max_mb` | `500` | Disk cap. Sampled chunks are thinned first (keeping the spread over the run), then the oldest improvement chunks; if nothing can go, new episodes are not written |

### Best lap

Training keeps the fastest finished lap so far, with position, speed, steering, throttle and brake
at every game tick, in `<experiment dir>/best_lap_trace.json.gz`, independent of
`record_episodes`. It is replaced only by a faster lap, also across resumes. A trace saved before
issue #599 holds a 98% time and is compared as it is: delete it to start over
([format](../../docs/tmnf_recording_format.md#best-lap-trace-best_lap_tracejsongz)).

| Key | Default | Description |
|---|---|---|
| `track_best_lap` | `true` | Keep the best-lap trace |

### Laps from a saved model

For a run that trained without recording, drive its saved model again with recording on:

```bash
# Windows
python main.py <experiment> --game tmnf --eval
# headless Linux (use the TMNF_ROOT that has the run's dependencies; --sb3 for SB3 policies)
TMNF_MAP=A03-Race OMP_NUM_THREADS=1 TMNF_ROOT=/opt/tmnf-headless \
    scripts/tmnf_headless/run.sh main.py <experiment> --game tmnf --eval --num-episodes 3
```

`<experiment>` is the experiment's name, or its directory inside the repository. The saved
policy drives `--num-episodes` episodes (default 3) with deterministic actions and the
experiment's own settings, except that every episode is recorded. It takes the SB3 policies
and `hill_climbing`, `genetic`, `neural_net` and `cmaes`; for SB3, `--eval-model best` takes the
best-reward model instead of the latest checkpoint. Nothing is trained and no existing file
of the experiment is changed. Each evaluation adds `<experiment>/eval_laps/<UTC time>/` with
`recordings/` (the format above), `best_lap_trace.json.gz` (the fastest lap of this evaluation), `eval_<model>.json` (lap times; `--eval-output` puts it
elsewhere) and `best_lap_trace.png`. Lap times are the game's finish times
([Termination](#termination)). The figure can be redrawn with
`python -m games.tmnf.lap_trace <experiment>/eval_laps/<UTC time>`.

Only one `run.sh` can use a `TMNF_ROOT` at a time, so this cannot run beside a training run
on the same install.

---

## Policy Guide

This section explains every training algorithm available in this project in plain language. You don't need a machine learning background to follow along — the goal is to give you enough intuition to pick the right algorithm and tune it confidently.

---

## Background: What Is a Policy?

The car needs to decide, many times per second, what to do next: steer left or right, press the accelerator, press the brake. A **policy** is the decision-making program that takes the current situation (what the car can sense right now) and outputs those control signals.

Training means iteratively improving that program by letting the car drive, measuring how well it did, and adjusting the policy so it does better next time.

---

## What the Car Can Sense (Observations)

Every policy receives the same vector of numbers describing the car's current state. There are 15 fixed base features + a configurable lookahead block (6 features, i.e. 21 total, by default) plus optional LIDAR rays:

| Feature | What it means |
|---|---|
| `speed_ms` | How fast the car is moving, in m/s |
| `lateral_offset_m` | How far left/right the car is from the track centreline (positive = right) |
| `vertical_offset_m` | How far above/below the centreline (useful on banked sections) |
| `yaw_error_rad` | The angle between the car's heading and the track direction (positive = the car points right of the track) |
| `pitch_rad` | Whether the nose is pointing up or down |
| `roll_rad` | Whether the car is tilted left or right |
| `track_progress` | What fraction of the lap is complete, 0 → 1 |
| `turning_rate` | The car's current steering angle, −1 (full left) to 1 (full right) |
| `wheel_N_contact` | Whether each of the 4 wheels is touching the ground |
| `angular_vel_x/y/z` | How fast the car is rotating around each axis |
| `lookahead_{step}_lat` | Lateral offset of the centreline `step` points ahead (default: 3 points at steps 10, 25, 50) |
| `lookahead_{step}_yaw` | Heading change of the centreline `step` points ahead (same steps as `_lat`; positive = the track turns left) |

The lookahead features are the car's "windshield view" — they tell it whether a curve is coming up and how sharp it is. They default to the legacy 3-point schedule (`[10, 25, 50]`, i.e. ~20/50/100 m ahead at the default 2 m centerline point spacing), but are configurable (issue #493) via `training_params.yaml`'s `n_lookahead_points` / `lookahead_step_spacing`, which switch to an evenly-spaced schedule (`spacing, 2*spacing, ..., n*spacing`). External evidence (Linesight's 40-point, ~400 m lookahead — see [`docs/research/tmrl-linesight-reward-obs.md`](../../docs/research/tmrl-linesight-reward-obs.md)) suggests longer/denser schedules may help; sweep both keys in a grid search the same way `n_lidar_rays` is swept. Existing weight files auto-migrate to a changed lookahead schedule via the standard "missing key → 0.0" rule, so switching schedules is not a breaking change — but expect the champion to relearn from a poorer starting point since the affected weights reset to zero.

All features are divided by a scale factor before being fed to the policy, so they all live roughly in the range [−1, 1]. This prevents any single feature from dominating just because it has larger numbers.

---

## What the Car Can Do (Actions)

Every policy ultimately outputs three numbers:

| Output | Range | Effect |
|---|---|---|
| `steer` | [−1, 1] | Full left to full right |
| `accel` | [0, 1] | Thresholded at 0.5: accelerate or not |
| `brake` | [0, 1] | Thresholded at 0.5: brake or not |

Policies that use a **discrete action set** (Q-table-based ones) pick from 25 combinations:

```
                | full left | half left | straight | half right | full right
----------------+-----------+-----------+----------+------------+-----------
full brake      |     ✓     |     ✓     |    ✓     |     ✓      |     ✓
half brake      |     ✓     |     ✓     |    ✓     |     ✓      |     ✓
coast           |     ✓     |     ✓     |    ✓     |     ✓      |     ✓
half accel      |     ✓     |     ✓     |    ✓     |     ✓      |     ✓
full accel      |     ✓     |     ✓     |    ✓     |     ✓      |     ✓
```

Half-steer (±0.5) maps to ±50% of the steering range; half-accel/brake (0.5) threshold to the same in-game boolean as full, but appear as distinct choices in the action space.

Policies that use **continuous actions** (linear, neural net) can produce any steering value in [−1, 1].

---

## Rewards

Configured in `games/tmnf/config/reward_config.yaml`.

A lap ends at the finish line, so `progress` is earned only up to the line. The line is at about 0.96 of the centreline on A05 (the rest of `progress_weight` is not paid) and at about 0.99 on A02.

| Parameter | Default | Description |
|---|---|---|
| `progress_weight` | 10000.0 | Multiplied by the track-progress delta each step. Dominates the reward — driving further is always beneficial, and the scale ensures it swamps the shaping terms. |
| `centerline_weight` | −0.083 | Coefficient of the centerline penalty applied as `centerline_weight × |lateral_offset_m|^centerline_exp × n_ticks`. Pre-divided by ~1.2 (average ticks/step at 10× game speed) so the effective magnitude stays comparable to the pre-scaling baseline value of −0.1. |
| `centerline_exp` | 2.0 | Exponent for the centerline penalty. 2.0 = quadratic — small offsets are tolerated, but drifting far off-centre is punished heavily. |
| `speed_weight` | 0.042 | Per-step bonus proportional to vehicle speed, scaled by n_ticks. Small enough to be a tie-breaker between otherwise equal trajectories rather than the driving objective. Pre-divided by ~1.2 for the same n_ticks reason as `centerline_weight`. |
| `step_penalty` | −0.05 | Flat per-step time cost. Discourages spinning in place or looping. |
| `finish_bonus` | 5000.0 | One-time reward when a lap is finished (see [Termination](#termination)). |
| `finish_time_weight` | −50.0 | Adds `finish_time_weight × (lap_time_s − par_time_s)` on each finished lap, where `lap_time_s` is the game's finish time for that lap (see [Termination](#termination)). −50 is 1% of the default `finish_bonus` per second, so 10 s faster is worth 10% of finishing at all (−5 was 0.1% per second and barely rewarded faster laps). The penalty is clipped at `−0.5 × finish_bonus` (when `finish_bonus > 0`), so a finishing step always pays at least half the bonus; at the defaults the clip starts 50 s over par, and laps slower than that all score the same. With a negative weight the fast-lap bonus is bounded by `|finish_time_weight| × par_time_s`. |
| `par_time_s` | `null` | Reference lap time in race seconds used by `finish_time_weight`. `null` (or an absent key) takes the track's `default_par_time_s` from `tracks/registry.yaml` (a01 30, a02 30, a03 30, a04 10, a05 25); a track without one gets 60 s and a warning. A number overrides the registry. The resolved number is written into the experiment's `reward_config.yaml`, so a run continued with `main.py` keeps the par it started with even if the registry changes; set it back to `null` to look it up again (for example after changing the experiment's track). Experiment directories created before this default carry `par_time_s: 60.0` and `finish_time_weight: -5.0`; continued with `main.py`, they keep 60 s and −5 on every track. Re-running or resuming a grid search (local or distributed) instead rewrites each experiment's reward config from the master plus the grid file, so it gets the new values (and the registry's current par) unless the grid file pins both `par_time_s` and `finish_time_weight`. |
| `accel_bonus` | 0.5 | Flat bonus per step when the throttle is pressed. Discourages coasting. |
| `airborne_penalty` | −0.83 | Applied every step when ≤1 wheel is in contact with the ground AND vertical offset ≤ 0 (airborne below the centreline level). Scaled by n_ticks. Pre-divided by ~1.2 for the same reason as `centerline_weight`. |
| `lidar_wall_weight` | −5.0 | Wall proximity penalty: `lidar_wall_weight × (1 − min_ray)²`. A ray value near 0 means a wall is very close. Set to 0.0 when LIDAR is disabled (`n_lidar_rays: 0`). |
| `crash_threshold_m` | 25.0 | Episode terminates when `|lateral_offset_m|`, or the distance past the last centreline point, exceeds this value. |
| `no_progress_patience_ticks` | 0 | Opt-in grace-period termination (issue #492): end the episode when its best `track_progress` hasn't been raised (by more than 0.77 m along the centerline) for this many consecutive game ticks, independent of `crash_threshold_m`. Before issue #613 any forward step reset the count. `0` disables the check (pre-#492 behaviour). Both tmrl (`FAILURE_COUNTDOWN=10` steps at 20 Hz) and Linesight tolerate brief off-line excursions rather than terminating instantly on a lateral-offset threshold — see [`docs/research/tmrl-linesight-reward-obs.md`](../../docs/research/tmrl-linesight-reward-obs.md). A patience of a few seconds' worth of ticks is a reasonable starting point. |
| `no_progress_min_ticks` | 0 | Minimum game ticks that must elapse in the episode before `no_progress_patience_ticks` can end it (mirrors tmrl's `MIN_STEPS=70`). Only relevant when `no_progress_patience_ticks > 0`. |
| `track_name` | `a03` | Track the run is on. Picks the par time from `tracks/registry.yaml` when `par_time_s` is `null`, and is stored as `track` in episode recordings. Do not set it by hand: each run writes the track here from `--track` or `training_params.yaml`'s `track` (e.g. `a03_centerline`). |
| `centerline_path` | `tracks/a03_centerline.npy` | Centerline file the env loads. Do not set it by hand: each run overwrites it with `games/tmnf/tracks/<track>.npy` (an `aNN_centerline` track loads the shipped `aNN.npy`). Choose the track with `training_params.yaml`'s `track` or `--track`. |

### Curiosity (intrinsic exploration)

Optional intrinsic reward added on top of the extrinsic signal above. **Off by default** (`curiosity_type: "none"`, issue #603): no network is built and the `curiosity` reward component stays 0. Set `curiosity_type: "icm"` or `"rnd"` to turn it on; `curiosity_weight: 0` also disables it. Both modules train online from experience — no replay buffer required.

It is off because the term is small next to the progress reward and drifts as its network trains, which adds noise when comparing best rewards between runs and policies, and no run so far shows that it helps (all runs before issue #575 fed it raw observations). Turn it on to experiment with exploration, for example if a policy stalls at one spot on the track, and compare against a `"none"` baseline (`config/gs_curiosity_v1.yaml` does this sweep). A grid file that sweeps `curiosity_weight` must also set `curiosity_type`, otherwise the weight has no effect.

Curiosity trains on observations divided by the `ObsSpec` scales (issue #575); on raw values its networks diverged to NaN. The former default (`icm`, weight 0.01) applied to every policy, so rewards, saved best scores and SAC/TD3 replay buffers from earlier runs with curiosity on are not comparable with new ones.

| Parameter | Default | Description |
|---|---|---|
| `curiosity_type` | `"none"` | Module: `"none"` (off), `"icm"` (Intrinsic Curiosity Module, Pathak 2017), or `"rnd"` (Random Network Distillation, Burda 2018). |
| `curiosity_weight` | 0.01 | Scale applied to the intrinsic reward before adding it to the extrinsic reward (unused while `curiosity_type` is `"none"`). Keep small (0.001–0.05) so exploration does not drown out the task signal. |
| `curiosity_feature_dim` | 8 | Dimensionality of the learned feature embedding shared by the ICM/RND networks. |
| `curiosity_hidden_size` | 32 | Hidden-layer width of the ICM/RND networks. |
| `curiosity_lr` | 0.001 | Online SGD learning rate for updating the curiosity networks each step. |
| `curiosity_beta` | 0.2 | ICM only: balance between forward-model loss and inverse-model loss. 0 = only inverse (action classification), 1 = only forward (state prediction). |
| `curiosity_seed` | 42 | RNG seed for curiosity module initialisation. |

**ICM** learns a feature encoder together with a forward model (predict next features from current features + action) and an inverse model (predict action from consecutive features). The forward prediction error in feature space is the intrinsic reward. The inverse model prevents the encoder collapsing onto action-irrelevant features.

**RND** trains a predictor network to match a frozen randomly-initialised target network. States the agent has visited frequently have low prediction error; novel states have high error, which is the intrinsic reward. Cheaper than ICM — no action input required.

---

## Episode Warmup

The first few steps of every episode force the car to accelerate straight, regardless of what the policy says. This covers the braking-start phase where the car is barely moving and most sensors are near-zero — updating policy weights during this phase would teach it nothing useful.

---

## Supported policies

Set `policy_type` in `games/tmnf/config/training_params.yaml`. `tests/test_readme_policies.py` checks that every row can be constructed.
Each framework policy is described under [Policies](#policies).

| `policy_type` | Algorithm |
|---|---|
| `hill_climbing` | Mutate-and-keep linear policy (probe and cold-start phases) |
| `neural_net` | MLP mutate-and-keep |
| `epsilon_greedy` | Tabular Q-learning, ε-greedy |
| `ucb_q` | UCB1 Q-learning (formerly `mcts`) |
| `genetic` | Population of linear policies, evolutionary |
| `cmaes` | CMA-ES over the linear policy's weights |
| `neural_dqn` | Deep Q-network, experience replay |
| `reinforce` | Monte Carlo policy gradient |
| `lstm` | LSTM + isotropic Gaussian ES |
| `ppo`, `a2c`, `sac`, `td3`, `qr_dqn`, `recurrent_ppo` | Stable-Baselines3; need `--with deep_rl` |

---

## Policies

### 1. `hill_climbing` — WeightedLinearPolicy

**The simplest algorithm. A great starting point.**

#### How it works

The policy computes each control output as a weighted sum of all observation features:

```
steer  = w_steer[0]  * speed   + w_steer[1]  * lateral_offset + ...
accel  = w_accel[0]  * speed   + w_accel[1]  * lateral_offset + ...
brake  = w_brake[0]  * speed   + w_brake[1]  * lateral_offset + ...
```

There are three independent sets of weights — one for steering, one for acceleration, one for braking — giving roughly 63 numbers in total (21 features × 3 heads).

Training works like this:

1. Run one episode with the current weights. Record the total reward.
2. Create a **mutant**: copy the weights and add a small random perturbation to some of them.
3. Run an episode with the mutant. If it scored higher, keep the mutant. Otherwise, discard it and go back to step 2.

Repeat. The weights slowly drift toward combinations that make the car drive better.

**Analogy:** Imagine tuning a guitar by ear. You randomly tighten or loosen a peg a tiny amount and check whether it sounds closer to in-tune. If yes, keep the adjustment. If no, undo it and try again. Simple, reliable, but slow.

#### Training phases

`hill_climbing` is the only policy that runs the probe and cold-start phases:

- **Probe**: before training starts, the car drives 6 fixed-action episodes (brake/accel in each of left/straight/right). This establishes a "floor" — any random policy should at least beat this.
- **Cold-start search**: up to `cold_restarts` rounds of random weight initialisation + short hill-climbing. Finds a decent starting point so the main training run doesn't waste time in a bad local minimum.

#### Key hyperparameters

| Parameter | Default | Effect |
|---|---|---|
| `mutation_scale` | `0.05` | Standard deviation of the random perturbation. Higher = bigger steps. If training stalls, try increasing; if it's erratic, try decreasing. |
| `mutation_share` | `1.0` | Fraction of weights perturbed each mutation. `1.0` = all weights; `0.3` = 30% chosen at random each step. Lower values give finer control. |
| `n_sims` | `100` | Number of mutation+evaluate cycles to run. |

#### When to use it

- First experiment on a new track.
- When you want interpretable weights (you can open `policy_weights.yaml` and see which features drive each output).
- When compute is limited — it's the lightest algorithm here.

---

### 2. `neural_net` — NeuralNetPolicy

**Like hill climbing, but with a richer model.**

#### How it works

Instead of a single weighted sum, this policy uses a **multi-layer perceptron** (MLP) — a stack of linear transformations with non-linear activations (ReLU) between them. A typical network with `hidden_sizes: [64, 64]` looks like:

```
obs (21) → Linear(64) → ReLU → Linear(64) → ReLU → Linear(3)
              ↑ hidden layer 1              ↑ hidden layer 2     ↑ outputs
```

The extra hidden layers let the policy learn non-linear relationships. For example, a linear policy can't easily represent "steer harder when I'm both fast AND far from the centreline" — the neural net can.

Training is identical to hill climbing: mutate the network weights, run an episode, keep if better.

#### Key hyperparameters

| Parameter | Location | Effect |
|---|---|---|
| `hidden_sizes` | `policy_params` | List of hidden layer widths. `[64, 64]` is a good default. Wider/deeper = more expressive but harder to train by mutation. |
| `mutation_scale` | `training_params` | Same as hill climbing. |

#### When to use it

- When hill climbing plateaus and you suspect the optimal policy is non-linear.
- Note: because network weights are high-dimensional, mutation-based training is inefficient for large networks. Consider `cmaes` or `neural_dqn` for serious neural net training.

---

### 3. `epsilon_greedy` — EpsilonGreedyPolicy

**Tabular Q-learning. The classical RL workhorse.**

#### How it works

Instead of learning weights that compute actions directly, this policy maintains a **Q-table**: a lookup table that stores the estimated total future reward for every (state, action) pair.

```
Q[state, "accel+right"] = 142.7
Q[state, "coast+left"]  = -3.4
Q[state, "accel+left"]  = 98.2
...
```

To pick an action, the policy either:
- **Explores** (with probability ε): picks a random action from the 25 options.
- **Exploits** (with probability 1−ε): picks the action with the highest Q-value for the current state.

After each step, the Q-table is updated using the **Bellman equation**:

```
Q[s, a] += alpha * (reward + gamma * max(Q[s']) - Q[s, a])
```

This says: "the value of taking action `a` in state `s` should equal the reward I just got, plus a discounted estimate of how good the next state is, minus what I originally thought it would be."

Over many episodes, Q-values converge to accurately reflect how much total reward each (state, action) pair leads to.

**The exploration-exploitation trade-off:** early in training, ε is high (lots of random exploration to discover what actions lead where). Over episodes, ε decays so the policy increasingly exploits what it has learned. Eventually it becomes nearly greedy.

#### Why discretise the observation?

A Q-table can't have an entry for every possible floating-point observation — there are infinitely many. Instead, each continuous observation feature is **binned** into `n_bins` buckets that cover -scale..+scale of the feature ([How states are formed](../../docs/policies/hyperparameters.md#how-states-are-formed)). With 21 features and 4 bins each, there are 4²¹ ≈ 4 trillion possible states — far too many to populate. In practice, the car only visits a small fraction of them, so the table stays manageable.

More bins = finer resolution but sparser coverage. Start with `n_bins: 2` or `4`.

#### Key hyperparameters

| Parameter | Default | Effect |
|---|---|---|
| `n_bins` | `4` | How many buckets per observation dimension. More = finer but table grows exponentially. Even values keep each feature's sign. |
| `epsilon` | `1.0` | Starting exploration rate. 1.0 = fully random at first. |
| `epsilon_decay` | `0.995` | Multiply ε by this after each episode. 0.995 reaches ~0.05 in ~600 episodes. |
| `epsilon_min` | `0.05` | Minimum ε — always explores at least 5% of the time. |
| `alpha` | `0.1` | Learning rate. How much each new experience updates the Q-value. |
| `gamma` | `0.99` | Discount factor. 0.99 = future rewards are nearly as valuable as immediate ones. |

#### When to use it

- When you want a proven, theoretically grounded algorithm.
- Smaller observation spaces or lower `n_bins` settings work best.
- Good for understanding which state features actually matter (Q-values are inspectable).

---

### 4. `ucb_q` — UCBQPolicy

**Tabular Q-learning with curiosity-driven exploration.**

#### How it works

`ucb_q` (formerly `mcts`) is an **online UCB1 Q-learner**, not tree search: it is tabular Q-learning with a smarter exploration bonus.

Instead of ε-greedy (explore randomly), this policy uses **Upper Confidence Bound for Trees (UCB1)**:

```
score(s, a) = Q[s, a] + c * sqrt(log(visits(s)) / visits(s, a))
```

Pick the action with the highest score. The second term is an **exploration bonus**: it grows for actions that haven't been tried much relative to how often the state has been visited. Actions get "cheaper to explore" as the state is visited more.

After each step, Q-values are updated the same way as epsilon-greedy (Bellman equation). The difference is purely in how exploration is driven: UCB1 is more systematic than random ε-greedy — it ensures every action in a visited state gets tried eventually, without fully random thrashing.

#### Key hyperparameters

| Parameter | Default | Effect |
|---|---|---|
| `c` | `1.41` | Exploration constant (≈√2). Higher = explore more aggressively. Lower = exploit sooner. |
| `alpha` | `0.1` | Q-learning rate. |
| `gamma` | `0.99` | Discount factor. |
| `n_bins` | `4` | Observation discretisation bins (same as epsilon_greedy). |

#### When to use it

- When epsilon_greedy's random exploration feels wasteful.
- When you want more consistent coverage of the state space.
- Note: UCB1 keeps visiting less-certain actions even late in training, which can slow convergence compared to epsilon_greedy's decaying ε.

---

### 5. `genetic` — GeneticPolicy

**A population of agents that breed and compete.**

#### How it works

Instead of training a single policy, the genetic algorithm maintains a **population** of `population_size` independent `WeightedLinearPolicy` individuals, each with their own weights.

Each **generation**:

1. **Evaluate**: run one episode per individual, record each one's reward.
2. **Select elites**: keep the top `elite_k` individuals unchanged (elitism — the best always survive).
3. **Breed the rest**: for each non-elite slot in the next generation:
   a. Randomly pick two parents from the elite group.
   b. **Crossover**: for each weight position, randomly inherit from parent A or parent B (uniform crossover).
   c. **Mutate**: add small Gaussian noise to some weights.
4. Replace the non-elite individuals with the new offspring.
5. Record the best individual ever seen (**champion**) across all generations.

**Why populations?** A single agent exploring by mutation can get stuck in a local optimum — a weight configuration that's decent but not great, where every mutation makes it worse. A population maintains diversity: different individuals explore different regions of the weight space simultaneously, and crossover lets good traits from different lineages combine.

#### Key hyperparameters

| Parameter | Default | Effect |
|---|---|---|
| `population_size` | `10` | Number of individuals. More = more diversity but more episodes per generation. |
| `elite_k` | `3` | Number of top individuals that survive unchanged. Higher = more stability but less diversity. |
| `mutation_scale` | `0.1` | Noise added during mutation. |
| `mutation_share` | `1.0` | Fraction of weights mutated per offspring. |

#### When to use it

- When hill climbing gets stuck and you want more exploratory power.
- When you have parallel compute (each individual can be evaluated concurrently).
- The champion policy is saved in the same YAML format as hill climbing, so analytics work identically.

---

### 6. `cmaes` — CMAESPolicy

**The most mathematically sophisticated linear-policy trainer.**

#### How it works

CMA-ES (Covariance Matrix Adaptation Evolution Strategy) is like the genetic algorithm, but instead of simple crossover + mutation, it maintains a **multivariate Gaussian distribution** over the full weight space and adapts both the **step size** (how big the random perturbations are) and the **shape** of the search (which directions tend to be promising).

Each generation:

1. **Sample**: draw `population_size` offspring from the current Gaussian `N(mean, σ² · C)`, where `mean` is the current best estimate of good weights, `σ` is the step size, and `C` is the covariance matrix capturing correlations between weight dimensions.
2. **Evaluate**: run each offspring for one episode.
3. **Update**:
   - **New mean**: shift toward the weighted average of the top half of offspring (better ones count more).
   - **Step size adaptation (CSA)**: if the search is making steady progress in one direction, increase σ (take bigger steps); if direction keeps reversing, decrease σ.
   - **Covariance update**: rotate and stretch the search distribution to align with the directions that have been productive (rank-1 + rank-μ update from the Hansen 2016 paper).

**Why is this powerful?** Imagine the weight landscape has a long, narrow valley. Hill climbing would bounce back and forth across the valley walls. CMA-ES learns that the valley is narrow in one dimension and wide in another, and adapts to search primarily along the valley floor — much more efficient.

The search space here is ~63 dimensions (21 observations × 3 heads). CMA-ES is well-suited to 10–200 dimensional problems.

#### Key hyperparameters

| Parameter | Default | Effect |
|---|---|---|
| `population_size` | `20` | λ — offspring per generation. Larger populations cover more ground but need more episodes. |
| `initial_sigma` | `0.3` | Starting step size. CMA-ES adapts this automatically, but a poor initial value can slow early progress. |

There is no `mutation_scale` — σ adapts automatically throughout training.

Total episodes = `n_sims × population_size`.

#### When to use it

- Best general-purpose algorithm for the linear policy (WeightedLinearPolicy weights).
- When hill climbing or genetic plateau early.
- When you have enough compute for larger populations.

---

### 7. `neural_dqn` — NeuralDQNPolicy

**Deep Q-learning with all the stability tricks.**

#### How it works

`neural_dqn` replaces the Q-table (which only works with discretised states) with a neural network that learns to approximate Q-values directly from continuous observations:

```
obs (21) → Linear(64) → ReLU → Linear(64) → ReLU → Linear(9)
                                                         ↑ one Q-value per action
```

The output is a vector of 9 numbers — one predicted "how much reward will I eventually get?" score for each of the 9 discrete actions. The agent picks the action with the highest score (or explores randomly with probability ε).

The key innovations over naive neural Q-learning are:

**Experience replay buffer**: every transition (observation, action, reward, next observation, done) is stored in a circular buffer. Instead of learning from each experience immediately (which is unstable), the network is trained on random mini-batches sampled from the buffer. This breaks the temporal correlation between successive experiences and makes training much more stable.

**Target network**: there are actually two copies of the network — an **online** network (updated every step) and a **target** network (a snapshot, frozen and only updated every `target_update_freq` gradient steps). The target network is used to compute the "what should the Q-value be" side of the Bellman equation. Without it, you'd be chasing a moving target, which causes training to diverge.

**Adam optimizer**: gradient updates use the Adam algorithm, which adapts the learning rate per-parameter based on running estimates of gradient mean and variance. This makes training more robust to poorly-scaled observations.

**Epsilon decay (linear)**: ε starts at 1.0 (fully random), and decreases by a fixed amount per step until it reaches `epsilon_end`. Unlike tabular methods, this decays per *step* rather than per episode.

#### Key hyperparameters

| Parameter | Default | Effect |
|---|---|---|
| `hidden_sizes` | `[64, 64]` | Architecture. Wider/deeper = more expressive but slower to train. |
| `learning_rate` | `0.001` | Adam step size. Too high = unstable; too low = slow. |
| `batch_size` | `64` | Mini-batch size for each gradient step. |
| `replay_buffer_size` | `10000` | How many past transitions to remember. |
| `min_replay_size` | `500` | Don't start training until this many transitions are in the buffer. |
| `target_update_freq` | `200` | Sync target network every N gradient steps. |
| `epsilon_decay_steps` | `5000` | Number of steps to linearly decay ε from start to end. |
| `epsilon_end` | `0.05` | Minimum exploration rate. |
| `gamma` | `0.99` | Discount factor. |

#### When to use it

- When you want gradient-based training for a neural policy (more sample-efficient than mutation-based `neural_net`).
- When the observation space is too large for a Q-table.
- Requires more tuning than evolutionary methods but can be significantly more powerful with the right hyperparameters.

---

### 8. `reinforce` — REINFORCEPolicy

**Teaching by reflection: update after the whole episode plays out.**

#### How it works

REINFORCE is a **policy gradient** algorithm. Instead of learning Q-values and picking the highest, it directly learns a policy that outputs probabilities over the 9 actions:

```
obs (21) → Linear(64) → ReLU → Linear(64) → ReLU → Linear(9) → softmax → probabilities
```

At each step the policy samples an action according to these probabilities (rather than always picking the highest). This built-in randomness provides exploration.

The clever part happens at the **end of each episode**. For each step t, compute the **discounted return**:

```
G_t = reward_t + γ·reward_{t+1} + γ²·reward_{t+2} + ...
```

This is "how much total reward did I actually collect starting from step t?" Then update the network weights to:
- **Increase** the probability of actions that had high G_t (they led to good outcomes).
- **Decrease** the probability of actions that had low G_t (they led to poor outcomes).

This is equivalent to gradient ascent on the expected return.

**Baseline subtraction**: raw returns G_t are noisy (the same action can lead to high returns on a lucky episode and low returns on an unlucky one). Subtracting a baseline — here, a running mean of past episode totals — gives advantages (G_t − baseline) that are centred near zero. This dramatically reduces variance and makes learning more stable.

**Entropy regularisation**: a bonus term in the gradient update rewards the policy for being more uncertain (higher entropy over its action distribution). Without this, the policy can collapse to always picking the same action early in training and never escape. The coefficient `entropy_coeff` controls how strong this push toward diversity is.

#### Key hyperparameters

| Parameter | Default | Effect |
|---|---|---|
| `hidden_sizes` | `[64, 64]` | Network architecture. |
| `learning_rate` | `0.001` | Gradient ascent step size. |
| `gamma` | `0.99` | Discount factor for return computation. |
| `entropy_coeff` | `0.01` | Strength of exploration bonus. Increase if the policy collapses to one action; decrease if it won't commit. |
| `baseline` | `"running_mean"` | `"running_mean"` (EMA of episode totals) or `"none"` (no baseline, higher variance). |

#### Compared to DQN

| | REINFORCE | DQN |
|---|---|---|
| When it learns | End of episode | After every step (batch) |
| Exploration | Stochastic policy | ε-greedy |
| Sample efficiency | Lower (whole-episode updates) | Higher (replay buffer) |
| Stability | Can be high variance | Stabilised by target network |
| Conceptual simplicity | Simple gradient ascent | More engineering overhead |

REINFORCE is elegant and theoretically clean. It can struggle with high-variance returns (long episodes where many steps contribute to the final score), but entropy regularisation and baseline subtraction mitigate this significantly.

#### When to use it

- When you want a stochastic policy (useful when the best strategy involves varied behaviour).
- As an alternative to DQN that requires less hyperparameter tuning for stability.
- Can converge more slowly than DQN but is simpler to reason about.

---

### 9. `lstm` — LSTMEvolutionPolicy

**A car with short-term memory, trained by evolution.**

#### How it works

All previous policies are **memoryless**: given the same observation, they always produce the same action (or the same probability distribution over actions). But driving well sometimes requires memory: "I've been drifting right for the last two seconds, I should correct harder." The raw observation features don't encode past history.

An LSTM (**Long Short-Term Memory**) network solves this by maintaining a hidden state (h, c) that persists across steps within an episode. At each step, the new observation is combined with the previous hidden state to produce an updated hidden state and outputs:

```
[h_t, c_t] = LSTM([h_{t-1}, c_{t-1}], obs_t)

steer  = tanh(W_steer · h_t)
accel  = sigmoid(W_accel · h_t) > 0.5
brake  = sigmoid(W_brake · h_t) > 0.5
```

The LSTM has four internal gates that control what information to remember, what to forget, and what to output. This makes it capable of "noticing" patterns that unfold over time, like the car gradually drifting off course over multiple steps.

At the start of each episode, h and c are reset to zero. So the memory is episode-scoped, not cross-episode.

#### Why evolutionary training?

REINFORCE and DQN train neural networks using gradient backpropagation through time (BPTT), which is complex and can be numerically unstable for LSTMs. Instead, this implementation uses an **isotropic Gaussian evolutionary strategy** — essentially a simplified CMA-ES without the full covariance matrix (which would be infeasible for the ~7,000-dimensional LSTM parameter space):

1. **Sample** λ candidate weight vectors from `N(mean, σ² · I)` — Gaussian noise around the current best.
2. **Evaluate** each candidate LSTM for one episode.
3. **Update mean**: shift toward the weighted average of the top-μ candidates.
4. **Adapt σ** using the **1/5 success rule**: if more than 20% of candidates improved on the current champion, increase σ (explore more); otherwise shrink it (focus closer to what's working).

This avoids backpropagation entirely — the LSTM is treated as a black box to be optimised by search.

#### Key hyperparameters

| Parameter | Default | Effect |
|---|---|---|
| `hidden_size` | `32` | Number of LSTM hidden units. More = more memory capacity but larger parameter space and slower evolution. |
| `population_size` | `20` | λ — candidates evaluated per generation. |
| `initial_sigma` | `0.05` | Initial perturbation scale. Much smaller than CMA-ES defaults because the LSTM parameter space is very high-dimensional. |

Total episodes = `n_sims × population_size`.

**Warning**: changing `hidden_size` between runs is incompatible with existing saved weights (the parameter vector changes shape). If you want to resume training, keep `hidden_size` consistent.

#### When to use it

- When you suspect the policy needs to react to temporal patterns (e.g., accumulated drift, remembering a previous corner).
- When memoryless policies (hill climbing, genetic) consistently fail on a particular section where context matters.
- The 7K+ dimensional parameter space means this needs more generations than CMA-ES to converge. Expect to run more `n_sims` or larger populations.

---

## Algorithm Comparison Summary

| `policy_type` | Model | Training method | Action space | Memory | Complexity |
|---|---|---|---|---|---|
| `hill_climbing` | Linear (3 heads) | Mutate-and-keep | Continuous | None | Very low |
| `neural_net` | MLP | Mutate-and-keep | Continuous | None | Low |
| `epsilon_greedy` | Q-table | TD learning | Discrete (9) | None | Low |
| `ucb_q` | Q-table | TD + UCB1 | Discrete (9) | None | Low |
| `genetic` | Linear population | Evolutionary crossover | Continuous | None | Medium |
| `cmaes` | Linear (flat vec) | CMA-ES | Continuous | None | Medium |
| `neural_dqn` | MLP | DQN + replay + target net | Discrete (9) | None | High |
| `reinforce` | MLP | Policy gradient (MC) | Discrete (9) | None | Medium |
| `lstm` | LSTM | Isotropic Gaussian ES | Continuous | Yes (episode) | High |

---

## Choosing an Algorithm

**Start here:** `hill_climbing`. It's the simplest, fastest, and most interpretable. The saved weights are human-readable YAML. If it plateaus, move to `cmaes` — it's a strict upgrade for the same linear model.

**Want more model capacity?** Try `neural_dqn` or `reinforce`. Both use gradient-based training and can learn non-linear policies. `neural_dqn` is generally more sample-efficient; `reinforce` is simpler to debug.

**Stuck in local optima?** `genetic` adds population diversity to the linear model. `cmaes` adds adaptive search direction — usually the better choice.

**Believe memory matters?** `lstm` is the only option here. Expect it to need more compute than the others.

**For exploration/research:** `epsilon_greedy` and `ucb_q` are great for understanding what the car is learning, since Q-table entries can be inspected directly.

---

## Config Quick-Reference

Set `policy_type` in `training_params.yaml`. Additional hyperparameters go in `policy_params`:

```yaml
policy_type: cmaes
policy_params:
  population_size: 20
  initial_sigma: 0.3
```

```yaml
policy_type: epsilon_greedy
policy_params:
  n_bins: 4
  epsilon_decay: 0.995
  alpha: 0.1
```

```yaml
policy_type: neural_dqn
policy_params:
  hidden_sizes: [64, 64]
  learning_rate: 0.001
  batch_size: 64
  target_update_freq: 200
  epsilon_decay_steps: 5000
```

```yaml
policy_type: reinforce
policy_params:
  hidden_sizes: [64, 64]
  learning_rate: 0.001
  entropy_coeff: 0.01
  baseline: running_mean
```

```yaml
policy_type: lstm
policy_params:
  hidden_size: 32
  population_size: 20
  initial_sigma: 0.05
```

---

## Mega-replay: all training runs in one replay

Merge many per-episode ghost replays of one map into a single TMNF replay, cars coloured from
red (start of training) to green (end of training):

```bash
python -m games.tmnf.tools.mega_replay <replay_or_experiment_dir> --output mega_out --cars 100
```

Copy `mega_out/Tracks` and `mega_out/Skins` into `Documents\TmForever`. Producing the
per-episode replays (`games.tmnf.tools.ghost_batch`, TMInterface 2.2+), options, the in-game
check and what is still unverified:
[`docs/research/tmnf-mega-replay.md`](../../docs/research/tmnf-mega-replay.md).

---

## Framework reference (moved from CLAUDE.md)

TMNF-specific configuration, observation/action space, LIDAR and threading notes moved from `CLAUDE.md` (#539).

## Configuration (TMNF masters)

Each game keeps its own master configs under `games/<game>/config/`. The
tables below describe the **TMNF** masters
(`games/tmnf/config/training_params.yaml` and `reward_config.yaml`); other
games define their own keys — see the per-game `README.md`. The SC2 keys
are documented in the StarCraft 2 section below.

### `games/tmnf/config/training_params.yaml`

| Parameter | Default | Description |
|---|---|---|
| `track` | `a03_centerline` | Stem of `.npy` file in `tracks/` |
| `speed` | `10.0` | Game speed multiplier (TMInterface max 10×) |
| `in_game_episode_s` | `30.0` | Race-clock seconds per episode, summed over respawned laps (start countdown excluded); independent of `speed` |
| `n_sims` | `100` | Greedy simulations / generations |
| `mutation_scale` | `0.05` | Std-dev of Gaussian noise per mutation |
| `mutation_share` | `1.0` | Fraction of weights perturbed per mutation (1.0 = all) |
| `probe_s` | `15.0` | In-game seconds per probe action run |
| `cold_restarts` | `20` | Max random restarts in cold-start search |
| `cold_sims` | `5` | Hill-climb sims per cold-start restart |
| `n_lidar_rays` | `8` | LIDAR rays appended to observation (0 = disabled) |
| `policy_type` | `genetic` | Algorithm (see Policies table above) |
| `policy_params` | `{}` | Type-specific hyperparams |

### `games/tmnf/config/reward_config.yaml`

| Parameter | Default | Description |
|---|---|---|
| `progress_weight` | `10000.0` | Primary signal — proportional to track progress delta |
| `centerline_weight` | `-0.1` | Lateral offset penalty coefficient |
| `centerline_exp` | `2.0` | Exponent for centerline penalty (2 = quadratic) |
| `speed_weight` | `0.05` | Bonus per m/s (tie-breaker) |
| `step_penalty` | `-0.05` | Per-tick time cost |
| `finish_bonus` | `5000.0` | One-time bonus when a lap is finished |
| `finish_time_weight` | `-50.0` | Penalty/bonus relative to `par_time_s`; penalty clipped at half of `finish_bonus` |
| `par_time_s` | `null` | Reference lap time in race seconds; `null` = the track registry's par |
| `accel_bonus` | `0.5` | Flat reward per step when throttle pressed |
| `airborne_penalty` | `-1.0` | Applied when ≤1 wheel contact AND `vertical_offset <= 0` |
| `lidar_wall_weight` | `-5.0` | Wall proximity: `weight * (1 - min_ray)^2` |
| `crash_threshold_m` | `25.0` | Terminates episode when `|lateral_offset|`, or the distance past the centreline's end, exceeds it |
| `no_progress_patience_ticks` | `0` | Opt-in grace-period termination (issue #492): ends episode after this many consecutive game ticks with no new best `track_progress` (`0` = disabled) |
| `no_progress_min_ticks` | `0` | Minimum game ticks before `no_progress_patience_ticks` can fire |

## RL Environment (`games/tmnf/env.py`)

The game-agnostic `BaseGameEnv` contract (`reset`/`step`, `terminated` vs
`truncated`, the `info` dict, the optional episode-time-limit hooks, and
threading expectations) is documented in
[`docs/framework/base_env.md`](../../docs/framework/base_env.md); the
reward-side contract is in
[`docs/framework/reward.md`](../../docs/framework/reward.md). The TMNF-specific
spaces below are one concrete instance of that contract.

### Observation (15 base + 2×lookahead-points + n_lidar_rays floats, float32; 21 total by default)

Defined in `games/tmnf/obs_spec.py` — single source of truth for feature names, scales, descriptions. The generic `ObsSpec` / `ObsDim` contract (naming, normalisation, auto-migration) is documented in [`docs/framework/obs_spec.md`](../../docs/framework/obs_spec.md).

| Index | Name | Scale | Description |
|-------|------|-------|-------------|
| 0 | `speed_ms` | 50.0 | Vehicle speed in m/s |
| 1 | `lateral_offset_m` | 5.0 | Metres from centreline (neg=left, pos=right) |
| 2 | `vertical_offset_m` | 2.0 | Metres above (+) / below (-) centreline |
| 3 | `yaw_error_rad` | π | Track heading minus car heading, [−π, π]; positive = car points right of the track |
| 4 | `pitch_rad` | 0.3 | Nose-up/down rotation |
| 5 | `roll_rad` | 0.3 | Tilt left/right |
| 6 | `track_progress` | 1.0 | Fraction of track completed, [0, 1] |
| 7 | `turning_rate` | 1.0 | Game's current steering angle, [−1, 1] (not the ±65536 steer input) |
| 8–11 | `wheel_N_contact` | 1.0 | Ground contact per wheel (0 or 1) |
| 12–14 | `angular_vel_N` | 5.0 | Angular velocity x/y/z (rad/s) |
| 15+ | `lookahead_{step}_lat` / `lookahead_{step}_yaw` | max(5, step − 5) / 3.14 | Lateral offset / heading change at each lookahead waypoint. Default: 3 points at centerline-index steps `[10, 25, 50]` (6 floats), with lateral scales 5, 20 and 45 m. Configurable via `training_params.yaml`'s `n_lookahead_points` / `lookahead_step_spacing` (issue #493) — see `games/tmnf/obs_spec.py::build_lookahead_steps()`. |
| after lookahead | `lidar_i` | 1.0 | Wall distance rays ~[0, 1] (if `n_lidar_rays > 0`) |

**Signs** (measured on the game, issue #601). A positive steer action turns the car right, a negative one left (as the game's left key does). `lateral_offset_m` and `lookahead_{step}_lat` are positive to the right. `yaw_error_rad` is positive when the car points right of the track, so correcting it needs negative (left) steer. `lookahead_{step}_yaw` is positive where the track turns left, the opposite side to the lateral features. `turning_rate` follows the steer action (positive = right).

Scales changed in issue #595: `turning_rate` from 65536 to 1 and the lateral lookahead offsets from a flat 5 m to the values above. Weight files trained before that still load but compute different actions, so retrain them. Q-table keys and SB3 replay buffers also depend on the scales: do not resume such runs: start under a new experiment name (`--re-initialize` keeps SB3 checkpoints). `code_version` in `experiment_data.json` tells which code produced a run. Experiments started after issue #602 record their scales and warn on load if these differ; older weights only get a notice.

### Action Space

`Box([-1, 0, 0], [1, 1, 1], shape=(3,), dtype=float32)`

| Index | Name | Range | Notes |
|-------|------|-------|-------|
| 0 | steer | [−1, 1] | Maps to [−65536, 65536] in-game |
| 1 | accel | [0, 1] | Thresholded at 0.5 → bool |
| 2 | brake | [0, 1] | Thresholded at 0.5 → bool; can fire simultaneously with accel |

Policies using the Discrete(25) abstraction ({full brake, half brake, coast, half accel, full accel} × {full left, half left, straight, half right, full right}) convert internally via `ACTIONS` in `games/tmnf/clients/rl_client.py`.

### Termination

- **Finished:** the game reports the last checkpoint (the finish line). The lap time is the game's finish time, read from that checkpoint (if it cannot be read, the race clock of the tick that crossed the line). `track_progress` never ends a lap: on A02 the line is past 0.98 of the centreline, and a car passing beside the finish gate (`crash_threshold_m` allows that) runs on to the end of the centreline without finishing. Such a lap gets no `finish_bonus`, no `finish_time` term and no lap time; the episode ends as a crash once the car is `crash_threshold_m` past the last centreline point (or earlier by another rule), keeping the per-step rewards and the progress reward it earned (issue #632)
- **Crashed:** `|lateral_offset| > crash_threshold_m`, or the car is more than `crash_threshold_m` past the last centreline point
- **Crashed (no progress):** the episode's best `track_progress` not raised by more than 0.77 m for `no_progress_patience_ticks` consecutive game ticks, after at least `no_progress_min_ticks` ticks have elapsed (opt-in, issue #492; `0` = disabled)
- **Truncated:** race time of the episode (summed over respawned laps) exceeds `in_game_episode_s`
- **Truncated (watchdog):** the race clock has not advanced for 60 wall-clock seconds (frozen game); a hang guard only, `termination_reason: watchdog`. It does not recover the game: the next `reset()` (or `step()` during an auto-respawn) then raises after 120 wall-clock seconds without a new episode (600 for the first one of a session), which ends the run

Times recorded before issue #599 were taken at 98% progress (late on A03 and A05, early on A02, and a lap restarted before the line could count), so they are not directly comparable.

All episode times are read from the game's race clock, so they do not depend on `speed` or on whether the machine reaches it.

### Episode Warmup

First 100 steps force full-throttle straight (`accel + straight, no brake`) regardless of policy. Covers braking-start phase so weights/Q-tables not updated during forced behaviour.

## LIDAR (`games/tmnf/lidar.py`)

Set `n_lidar_rays > 0` to append wall-distance observations. `LidarSensor`:
1. Captures game window via MSS
2. Converts to 128×32 binary edge image (grayscale → threshold → Canny → dilate → blur)
3. Raycasts `n_lidar_rays` evenly spaced angles from 0 to π, returning normalised distances ~[0, 1]

LIDAR rays appended to observation. All policies handle variable-length observations; `WeightedLinearPolicy` auto-migrates weight files to add new keys (initialised to 0.0).

Requires `mss`, `opencv-python`, `pywin32`. These are imported only when `n_lidar_rays > 0`.

## Threading Model

TMInterface callback-driven (`on_run_step`); RL loop step-driven (`env.step()`). `RLClient` bridges with:
- `_action` queue (RL thread → game thread)
- `_state_queue` (game thread → RL thread, maxsize=1; drain before put)
- With auto-respawn, the game thread calls `give_up()` only after the RL thread has read the finish state, so it cannot be overwritten
- `_episode_ready` event (signals env reset complete)
- `give_up()` can take effect some ticks after the call (up to 500 on headless TMNF): no episode starts until the race clock is back below its value on that tick (or equal to it, at zero or during the countdown). After 1500 ticks `give_up()` is called again, with a warning; if the clock never goes back, the reset raises after 120 s (600 s for the first), saying so
- while waiting, the client holds no throttle or steering and brakes only until the car stops or its speed rises, because a brake held on a standing car makes it reverse

`TMNFEnv.__init__` connects through `clients/connect.py`, which waits for `on_registered` (bounded, see [Headless Linux](#headless-linux-wine)); TMInterface's own thread delivers the callbacks.
