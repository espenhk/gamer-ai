# Long runs on a throwaway machine

`scripts/long_run.py` trains in bounded chunks and keeps the run on a git branch, so a
multi-day run survives its container being reclaimed. Each invocation does

    restore from runs/<run-name> -> train until the budget is spent -> snapshot

Calling it again, from the same container or a fresh one, continues the run. It works for any
game that can run on the machine: in a headless Linux cloud session that should mean e.g.
`gym_classic`, `car_racing`, `gym_mujoco`, `atari` or `sc2`. TMNF also runs in a
Linux container through `scripts/tmnf_headless/`
([research note](research/tmnf-headless-linux.md)), but `long_run.py` has not been
run that way: the Windows Python under Wine has no `git`. The same command works
on a Windows box.

## Not yet verified

The harness has been exercised on `gym_classic` only, in short chunks, against local bare
repositories. Never tried so far:

- pushing or force-pushing `runs/*` to GitHub from a cloud session;
- multi-hour or multi-day runs;
- a scheduled relaunch;
- any game other than `gym_classic` (CarRacing, MuJoCo, Atari, SC2, TMNF) and Windows.

Do a short chunk of your own run first and check its `STATUS.md`.

## Start a run

1. Install the dependencies in the session, e.g. `poetry install --with deep_rl,car_racing`, or
   with pip: `pip install numpy gymnasium pyyaml matplotlib` (add `stable-baselines3 sb3-contrib`
   for the SB3 policies).
2. Describe the run in a single-combination grid config (this is how to pick a policy without
   editing the master config). `n_sims` (or `policy_params.total_timesteps` for SB3) is the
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

   With the master config's policy, `python scripts/long_run.py <experiment> --game <game> ...`
   works too.

To keep a run going unattended, schedule the same command (a scheduled cloud-session task, or
cron), e.g. hourly with `--max-minutes 50`. A run that has reached its target writes
`RUN_COMPLETE` and later calls do nothing. To extend it, raise the target in the grid config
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

## Monitor

Open `STATUS.md` on the `runs/<run-name>` branch on GitHub, or run
`python scripts/long_run.py <experiment> --game <game> --run-name <run-name> --status`. It shows
the state (`running`, `paused`, `complete`, `failed`), progress against the target, best reward,
last checkpoint time, code version, recent chunks and any file that was not stored.
`--alert-webhook` (or `GAMER_AI_ALERT_WEBHOOK`) posts a message on completion or failure.

## Resume after a lost container

Check out the repository, install the dependencies and run the same command. The experiment
directory is restored before training. If the machine disappeared mid-chunk, the status still
says `running`; a new call refuses for about two snapshot intervals (default 22 minutes) in case
the old runner is alive. Pass `--takeover` to skip the wait. If two runners do overlap, only one
can push: the other stops with exit code 3.

What a loss costs: whatever happened since the last snapshot (`--snapshot-interval-min`,
default 10), plus for SB3 the steps since the last `checkpoint_freq` checkpoint.

On the same machine, a lock file beside the experiment directory refuses a second harness
(exit 3, `--takeover` included). If the harness died and left its trainer running, the next call
stops that trainer and its workers first. Processes are identified by pid and start time; if
that cannot be read, nothing is killed and the call exits 3 naming the pid and lock file (delete
the file if the process is unrelated). A push whose outcome was never learnt (dropped
connection) is recognised as this run's own. Local resume files that no longer read back are
replaced by the snapshot's (the old directory is kept as `*.pre-restore-*`).

## What each policy family keeps

| Policy family | Restored on resume | Lost at a chunk boundary |
|---|---|---|
| SB3 (`sac`, `td3`, `ppo`, `a2c`, `qr_dqn`, `recurrent_ppo`) | model, optimiser, timestep count | replay buffer (see below); the unfinished episode |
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

`0` chunk finished or nothing to do, `1` training failed, `2` snapshot branch unreadable
(nothing was started, so a network error never restarts a run from scratch), `3` another runner
owns the run, `4` push failed.

See also `scripts/run_supervised.py` for a persistent VM with a durable disk; `long_run.py`
reuses its restart loop and alerts.
