# Long runs on a throwaway machine

`scripts/long_run.py` trains in bounded chunks and keeps the run on a git branch, so a
multi-day run survives its container being reclaimed. Each invocation does

    restore from runs/<run-name> -> train until the budget is spent -> snapshot

Calling it again, from the same container or a fresh one, continues the run. It works for any
game that can run on the machine: in a headless Linux cloud session that should mean e.g.
`gym_classic`, `car_racing`, `gym_mujoco`, `atari` or `sc2`. TMNF runs there too, under
Wine: see [TMNF on headless Linux](#tmnf-on-headless-linux). The same command works
on a Windows box.

What a run's report must show, and the operating rules (how many runs, thread settings), are in
["Status board and long-run reports" in CLAUDE.md](../CLAUDE.md#status-board-and-long-run-reports).

## Not yet verified

The harness has been exercised in short chunks, mostly against local bare repositories, on
`gym_classic`, SC2 and headless TMNF (`genetic` and `sac`, a few minutes per chunk). Never tried so far:

- pushing or force-pushing `runs/*` to GitHub from a cloud session;
- multi-hour or multi-day runs;
- a scheduled relaunch;
- CarRacing, MuJoCo, Atari, Windows, and for TMNF any policy other than `genetic` and `sac`.

Do a short chunk of your own run first and check its `STATUS.md`.

## Start a run

1. Install the dependencies in the session, e.g. `poetry install --with deep_rl,car_racing`, or
   with pip: `pip install numpy gymnasium pyyaml matplotlib` (add `stable-baselines3 sb3-contrib`
   for the SB3 policies).
   For `sc2`, run `scripts/sc2_headless/install.sh --accept-eula`, `source
   scripts/sc2_headless/env.sh` and use `"$SC2_PYTHON"` as `python` below (see
   [the SC2 README](../games/sc2/README.md#headless-linux-one-script)).
2. Describe the run in a single-combination grid config with plain values, no one-value lists (this is how to pick a policy without
   editing the master config). A setting that is itself a list, such as `hidden_sizes`, goes under
   `policy_params`; `screen_layers` / `minimap_layers` stay at the top level as plain lists. `n_sims` (or `policy_params.total_timesteps` for SB3) is the
   **total** for the whole run, not per chunk, so set it high:

   ```yaml
   base_name: pendulum_sac
   game: gym_classic
   training_params:
     map_name: Pendulum-v1
     speed: 1.0
     use_env_episode_length: true
     in_game_episode_s: 10.0
     n_sims: 1
     policy_type: sac
     patience: 0
     policy_params:
       total_timesteps: 5000000
       checkpoint_freq: 10000
   reward_params: {}
   ```

3. Run one chunk. Keep the file somewhere the next session will find it (commit it).

   ```bash
   python scripts/long_run.py --grid-config my_run.yaml --game gym_classic \
       --run-name pendulum-sac --max-minutes 50
   ```

   `python scripts/long_run.py <experiment> --game <game> ...` works too: a name or a directory,
   looked up as `main.py` does it.

To keep a run going unattended, schedule the same command (a scheduled cloud-session task, or
cron), e.g. hourly with `--max-minutes 50`. A run that has reached its target writes
`RUN_COMPLETE` and later calls do nothing, except that if the branch does not say `complete`
(the final push failed) they push the final snapshot. To extend it, raise the target in the grid config
(with the `<experiment>` form, edit the experiment's `training_params.yaml` before the next chunk
ends) and pass `--ignore-marker`.

**Budget overrun.** The budget is checked only between iterations, so one long generation can
finish after `--max-minutes`, and TMNF's probe and cold-start phases do not check it at all.
`--grace-minutes` (default 15) later the trainer is killed; an SB3 run then loses the steps since
its last checkpoint. So `--max-minutes 50` can occupy 65 minutes, and a call scheduled an hour
after the previous one would exit 3 because that runner is still alive. Leave room between the
schedule and `--max-minutes` + `--grace-minutes`, or lower the grace.

Start long commands in the background: the session's foreground command limit is shorter than
a useful chunk. A session that sits idle can be reclaimed, so prefer chunks that fit inside one
scheduled session.

## TMNF on headless Linux

The harness stays in the host Python (it needs `git`) and `--runner` starts the trainer through
[`scripts/tmnf_headless/run.sh`](../games/tmnf/README.md#headless-linux-wine), which launches
the game and runs `main.py` / `grid_search.py` in the Windows Python under Wine.

Once per machine: run `scripts/tmnf_headless/install.sh` as root, and `pip install numpy
gymnasium pyyaml matplotlib` for the host. Then describe the run in a grid config inside the
repository, with `n_lidar_rays: 0` and `speed: 5.0` or less:

```yaml
base_name: a03_long
game: tmnf
training_params:
  track: a03_centerline
  speed: 5.0
  in_game_episode_s: 30.0
  n_sims: 100000          # total generations over all chunks
  mutation_scale: 0.05
  probe_s: 15.0
  cold_restarts: 20
  cold_sims: 5
  n_lidar_rays: 0
  patience: 0
  policy_type: genetic
  policy_params:
    population_size: 20
    elite_k: 3
reward_params: {}
```

```bash
TMNF_MAP=A03-Race python scripts/long_run.py --grid-config my_tmnf.yaml --game tmnf \
    --run-name tmnf-a03 --runner scripts/tmnf_headless/run.sh --max-minutes 50
```

`TMNF_MAP` must be the map that `track` belongs to. Run as root. Use a grid config rather than
`<experiment>`: the latter starts from the master config, which has LIDAR on and `speed: 10`.

- **The chunk budget includes the game launch**, normally 1 to 2 minutes. A launch sometimes
  hangs on "Please wait..."; each hang costs about 3 minutes, and `run.sh` tries up to five times.
  A budget under 10 minutes can be spent without training anything.
- **A frozen game** is detected about 3 minutes after it stops answering. `run.sh` then exits
  non-zero and the harness relaunches it within the same chunk, at most `--max-restarts` times
  (default 3) and at most three attempts in a row shorter than 10 minutes. After that the chunk
  is `failed`, with a snapshot; the next call tries again. Once `--max-minutes` has passed there
  is no relaunch. `STATUS.md` counts the relaunches of each chunk.
- **Stopping the harness** (Ctrl+C, SIGTERM, budget overrun) sends `run.sh` SIGTERM. It
  interrupts the Windows Python as Ctrl+C would, gives it `--stop-wait` seconds (default 90, no upper limit;
  `TMNF_STOP_WAIT` is ignored under the harness) to finish, and shuts the game down. The harness
  kills `run.sh` only 60 s after that, then pushes the final snapshot. Further Ctrl+C or SIGTERM
  while stopping is ignored.
- **What an interrupt saves.** The greedy loops of `genetic`, `cmaes`, `q_learning` and
  `hill_climbing` (and `neural_net`) catch it and save, and so does SB3 (see
  [Stopping an SB3 run](#stopping-an-sb3-run)). `hill_climbing`'s probe and cold-start do not either, and do not look at
  the budget, so there `--max-minutes` plus `--grace-minutes` should cover the whole cold start.
- A chunk stopped for overrunning that finished no iteration is `failed`, with an alert.
- **After `kill -9` of the harness** the trainer keeps running. The next call with `--takeover`
  stops it the same way first.
- One run at a time per `TMNF_ROOT`.
- The experiment directory must be inside the repository, which is all the chroot sees.
- `code_version` in the chunk data recorded under Wine lacks the commit (no `git` there);
  `STATUS.md` has it.

The commands for the long SAC run on A03, including a loop that runs chunks unattended,
are under [Long SAC run, headless](../games/tmnf/README.md#long-sac-run-headless).

### Another runner

`--runner` takes any command (split like a shell would). It replaces the Python interpreter:
it gets `main.py ...` or `grid_search.py ...` as arguments, is started in the repository root,
and gets paths relative to it. It must pass the run-budget variables
(`GAMER_AI_PROGRESS_FILE`, `GAMER_AI_DEADLINE`, `GAMER_AI_STOP_AT`, `GAMER_AI_FLUSH_S`) to the
trainer, stop it gracefully on SIGTERM within `GAMER_AI_STOP_WAIT_S` seconds, and exit with the
trainer's status (non-zero to be relaunched).

**Recording laps with the trained model.** After (or between) chunks, with no trainer using the
install, drive the saved model with recording on. The experiment needs its model files, so run this
in a checkout that holds them (e.g. of the `runs/<name>` branch):

```bash
TMNF_MAP=A03-Race OMP_NUM_THREADS=1 scripts/tmnf_headless/run.sh \
    main.py <experiment directory> --game tmnf --eval --num-episodes 3
```

It changes nothing of the run and writes `<experiment>/eval_laps/<UTC time>/`; see
[Laps from a saved model](../games/tmnf/README.md#laps-from-a-saved-model).

## Monitor

Open `STATUS.md` on the `runs/<run-name>` branch on GitHub, or run
`python scripts/long_run.py <experiment> --game <game> --run-name <run-name> --status`. It shows
the state (`running`, `paused`, `complete`, `failed`), progress against the target, best reward,
last checkpoint time, code version, recent chunks and any file that was not stored.
`--alert-webhook` (or `GAMER_AI_ALERT_WEBHOOK`) posts a message on completion or failure.

## Continue on another machine

This also covers a lost container. The snapshot records the game, the experiment folder
(`experiments/<game>/<policy_type>/<track>/<name>`) and the `--track` override, and the run is
restored to exactly that folder, whatever the new machine's master config says.

**Same code version.** For a run started by name (`<experiment>`, not `--grid-config`), put every
machine that shares its run branch on the same code version. Alternating old and new harness code
on one branch has only been tested for `--grid-config` runs.

1. Check out the repository and install the dependencies (step 1 of [Start a run](#start-a-run)).
2. If you use a grid config, have the same file there (commit it, or copy it over).
3. Check where the run stands. This reads the branch only and writes nothing:

   ```bash
   python scripts/long_run.py myrun --game gym_classic --status
   ```

4. Run a chunk with the same command as before:

   ```bash
   python scripts/long_run.py myrun --game gym_classic --max-minutes 50
   ```

   With a grid config: `python scripts/long_run.py --grid-config my_run.yaml --game gym_classic
   --run-name pendulum-sac --max-minutes 50`.

**What to pass.** The branch is `runs/<run-name>`, and the default run name is
`<game>-<experiment>` (`<game>-<config file stem>` for a grid config). So pass `--game` as
before, or `--run-name` / `--branch`; without either, the call looks for a `tmnf` run and, finding
no branch, starts a new one. `--track` may be left out: the recorded one is used.

**Refused, with exit code 2, before anything is restored or written:**

- a `--game` or `--track` that differs from the recorded one;
- a grid config, directory or name that means another folder than the recorded one;
- a folder at that path which was never restored from or pushed to this branch (for example made
  by `main.py` on the new machine), or, for a name, another folder of the same name that the
  lookup would pick. Move the folder away to restore the snapshot. To train the local folder
  instead, pass another `--run-name`. (Do not delete the branch for this: it may hold the only
  copy of the other run.)

**Snapshots made before the folder and `--track` were recorded** restore from what their last
finished chunk recorded, and `--track` may still be left out. With no finished chunk there is no
record of the track, so a call without `--track` is refused (exit code 2, nothing written or
pushed), also on the machine that made the snapshot. Pass the track the run was started with, or,
if it was started without one, the track or map its settings name (for `torcs`, `beamng`,
`car_racing` and `rocket_league`: the track folder in the experiment path). The value is taken on
trust: nothing in such a snapshot can check it. The next snapshot records it. A run started with
current code records both in its first snapshot, before it trains.

If the old machine disappeared mid-chunk, the status still says `running`; a new call refuses for
about two snapshot intervals (default 22 minutes) in case the old runner is alive. Pass
`--takeover` to skip the wait. If two runners do overlap, only one can push: the other stops with
exit code 3.

What a loss costs: whatever happened since the last snapshot (`--snapshot-interval-min`,
default 10), plus for SB3 the steps since the last `checkpoint_freq` checkpoint.

A push that fails for good (exit code 4), or that reached the branch without this machine
hearing back, is noted beside the experiment, so the next call on the same machine is not refused
because of the `running` status it left behind, as long as nobody else has pushed to the branch
since. After a failed final push of a completed run, run the same command again: it pushes the
snapshot if the branch lacks it, and sends the completion alert. The chunk table then shows that
chunk's relaunch count as `unknown` if the snapshot had to be pushed again.

On the same machine, a lock file beside the experiment directory refuses a second harness
(exit 3, `--takeover` included). If the harness died and left its trainer running, the next call
stops that trainer and its workers first. Processes are identified by pid and start time; if
that cannot be read, nothing is killed and the call exits 3 naming the pid and lock file (delete
the file if the process is unrelated). A push whose outcome was never learnt (dropped
connection) is recognised as this run's own. Local resume files that no longer read back are
replaced by the snapshot's (the old directory is kept as `*.pre-restore-*`).

## Stopping an SB3 run

On Linux and macOS, and through a `--runner` script, every graceful stop (`--max-minutes`,
`--max-iterations`, SIGINT or SIGTERM to the harness, a `--grace-minutes` overrun) saves model, optimiser state, replay buffer and
timestep count, and the harness waits for the trainer before the final snapshot: 120 s, or
`--stop-wait` + 60 s with `--runner`. The time includes writing the chunk's results. The log
line `[sb3] saved ... at N timesteps` gives the step. If the saved state is more than 1,000 steps
behind the last finished episode, because the trainer was killed, the harness warns and puts it
in the status note. A warm-started run ([warm start](policies/README.md#warm-start)) needs its
source experiment on the machine when it first starts.

**Where a chunk counts from.** `--max-iterations` is measured from the step the trainer starts at.
For SB3 that is the timestep count of the checkpoint, else of the best model, and 0 when the folder
has neither, even if a leftover `run_progress.json` says otherwise (the trainer moves that file to
`discarded/`). The other policies count on from `run_progress.json` as long as the folder holds some
learner state (weights, `_mean`, `_qtable`, `trainer_state.npz`, `es_theta.npy` or `resume/`).
Without any, the record is an earlier run's: it is moved to `discarded/` and the run starts at 0.

**Native Windows** (no `--runner`): only the budget stops (`--max-minutes`, `--max-iterations`)
save. Stopping the harness, and a grace overrun, end the trainer with `proc.terminate()`, which
runs no Python handler, so everything since the last checkpoint is lost. Rely on the budget, keep
`--grace-minutes` generous, and keep `checkpoint_freq` as small as what you can afford to lose.
A proper fix would start the trainer in its own process group, send it `CTRL_BREAK_EVENT` and
handle `SIGBREAK` like SIGINT.

## What each policy family keeps

| Policy family | Restored on resume | Lost at a chunk boundary |
|---|---|---|
| SB3 (`sac`, `td3`, `ppo`, `a2c`, `qr_dqn`, `recurrent_ppo`) | model, optimiser, timestep count (as of the stop; after a kill, of the last checkpoint) | replay buffer (see below); the unfinished episode; for `ppo`, `a2c` and `recurrent_ppo` also the unfinished rollout, whose steps are counted but never trained on (up to `n_steps`, 2,048 by default for PPO) |
| Q-learning family and `reinforce` (`epsilon_greedy`, `ucb_q`, `neural_dqn`, ...) | latest table or network and trainer state (under `resume/`), saved on a timer, on a new best and at the end of a chunk; `policy_weights.yaml` stays the best-scoring one | nothing significant after a clean stop |
| `cmaes`, `lstm`, CNN evolution | champion, search distribution, best score | the unfinished generation |
| `genetic` | champion, best score, mutation scale | population diversity: it is re-seeded from the champion |
| `hill_climbing` | champion, ES search centre (`es_theta.npy`), best score, mutation scale | nothing significant |
| `neural_net` | champion, best score, mutation scale | nothing significant |

All families: the adaptive-mutation success window and the `patience` counter restart each
chunk (use `patience: 0` for long runs). The episode-length ramp follows the absolute iteration
number, so it does not restart. `alphazero_mcts` is not supported.

## What is stored, and what is not

The branch is an orphan branch (no shared history with the code) holding `STATUS.md`,
`status.json`, `manifest.json` and `experiment/`. The working tree and current branch are not
touched, and snapshot objects go to a temporary directory rather than the repository's `.git`.
Only the newest `--keep` commits (default 5) remain; the branch is force-pushed with a
lease to drop older ones, which is why the name must be under `runs/`. Never `main`.

- **SB3 replay buffer: excluded by default.** It is large and changes completely between
  snapshots. (In the same container the local buffer is reused.) `--include-replay-buffer`
  stores it, gzipped, if it fits under the caps; lower `policy_params.buffer_size` to make it
  fit.
- When an off-policy run resumes with an empty buffer (with or without this harness), it first
  collects `learning_starts` steps (configured value or SB3's default) before updating again,
  instead of fitting the critics to one or two transitions. SB3 takes random actions during
  that window. Set `policy_params.learning_starts` to a few thousand for long runs. A fresh
  container every hour means the buffer never holds more than one chunk of experience.
- Size caps, measured after gzip: `--max-file-mb` per file (default 45; GitHub rejects 100 MB)
  and `--max-total-mb` for everything together (default 150). Over them, non-essential files are
  left out and listed in the status (over the total cap: replay buffer first, then `replays/`,
  `recordings/`, other files, `results/`, `chunks/`). Checkpoint, weights, trainer state,
  progress and configs are never left out: if they do not fit, the snapshot fails with an error
  (at the start of a chunk, nothing is trained).
- `chunks/chunk_NNNNN.json.gz` holds each finished chunk's `ExperimentData` (per-iteration
  rewards and, where the policy records them, traces), because `results/` only describes the
  latest chunk. Over `--max-history-mb` (default 40) every other middle chunk is dropped. A
  chunk lost mid-way has no record, though its weights survive.
- Snapshots of large models add up: GitHub only reclaims dropped commits eventually. Watch the
  repository size on very long runs, and delete the branch when you have collected the results
  (`git push origin --delete runs/<run-name>`).
- SB3 checkpoints and replay buffers are pickle-based: only resume from a branch you trust.

## Push permissions

The harness pushes before it trains, so a refused push fails at once (exit code 4). Some cloud
sessions only allow pushes to certain branch names; if `runs/...` is refused, try
`--branch claude/runs/<run-name>`, or point `--remote` at another repository you can write to.

## Exit codes

`0` chunk finished or nothing to do, `1` training failed, `2` nothing was started: the snapshot
branch is unreadable (so a network error never restarts a run from scratch), or the arguments or
the local folder [conflict with it](#continue-on-another-machine), `3` another runner
owns the run, `4` push failed.

See also `scripts/run_supervised.py` for a persistent VM with a durable disk; `long_run.py`
reuses its restart loop and alerts.
