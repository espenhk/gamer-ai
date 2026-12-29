# Long runs on a throwaway machine

`scripts/long_run.py` trains in bounded chunks and keeps the run on a git branch, so a
multi-day run survives its container being reclaimed. Each invocation does

    restore from runs/<run-name> -> train until the budget is spent -> snapshot

Calling it again, from the same container or a fresh one, continues the run. It works for any
game that can run on the machine: in a headless Linux cloud session that means e.g.
`gym_classic`, `car_racing`, `gym_mujoco`, `atari` or `sc2`. TMNF is Windows-only; the same
command works on a Windows box, but not in a Linux container.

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

## What each policy family keeps

| Policy family | Restored on resume | Lost at a chunk boundary |
|---|---|---|
| SB3 (`sac`, `td3`, `ppo`, `a2c`, `qr_dqn`, `recurrent_ppo`) | model, optimiser, timestep count | replay buffer (see below); the unfinished episode |
| Q-learning family and `reinforce` (`epsilon_greedy`, `ucb_q`, `neural_dqn`, ...) | table or network and trainer state, saved on a timer and at the end of a chunk | nothing significant after a clean stop |
| `cmaes`, `lstm`, CNN evolution | champion, search distribution, best score | the unfinished generation |
| `genetic` | champion, best score, mutation scale | population diversity: it is re-seeded from the champion |
| `hill_climbing`, `neural_net` | champion, best score, mutation scale | nothing significant |

All families: the adaptive-mutation success window and the `patience` counter restart each
chunk (use `patience: 0` for long runs). The episode-length ramp follows the absolute iteration
number, so it does not restart. `alphazero_mcts` is not supported.

## What is stored, and what is not

The branch is an orphan branch (no shared history with the code) holding `STATUS.md`,
`status.json`, `manifest.json` and `experiment/`. The working tree and current branch are not
touched. Only the newest `--keep` commits (default 5) remain; the branch is force-pushed with a
lease to drop older ones, which is why the name must be under `runs/`. Never `main`.

- **SB3 replay buffer: excluded by default.** It is large and changes completely between
  snapshots. A resumed off-policy run then starts with an empty buffer and trains on very
  little data until it refills, which can make reward dip after each restore onto a fresh
  machine. (In the same container the local buffer is reused.) `--include-replay-buffer`
  stores it, gzipped, if it fits under `--max-file-mb`; lower `policy_params.buffer_size` to
  make it fit.
- Files over `--max-file-mb` (default 45, after gzip; GitHub rejects 100 MB) are left out and
  listed in the status.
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
