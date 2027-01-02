# Changelog

All notable user- and developer-visible changes to `gamer-ai` are recorded
here. The format is loosely based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The project does
not cut numbered releases yet, so entries are grouped by date.

**Updating this file is part of every PR.** See the
[PR template](.github/PULL_REQUEST_TEMPLATE.md) checklist and the
"Changelog" section in [CLAUDE.md](CLAUDE.md). Add an `## [Unreleased]`
bullet whenever a change is user- or developer-meaningful (new feature,
new config key, breaking change, bug fix, dependency change, doc-only
change to a public-facing file). Trivial commits — experiment dumps,
formatting, internal refactors with no behaviour change — can be skipped.

---

## [Unreleased]

### Fixed — SC2 behaviour cloning learns from what the live agent sees, and writes what the run can load (issues #635, #643, #645)

- Replays are observed with fog of war as in training (it was off), each action is paired with the
  observation before it (it was the one after), and on `MoveToBeacon` and `CollectMineralShards` the
  neutral targets are in the `*_enemy_*` inputs of every preset, as live.
- **Older clones are not equivalent.** `bc_summary.json` now records `replay_extraction: 2`; a run or
  grid warm start from a clone without it warns. Run `--bc` on the replays again.
- `bc_target` is now empty in the SC2 master config and means the experiment's `policy_type`. `--bc`
  refuses a target the `policy_type` cannot load, before writing anything. Experiments copied from the
  old master config hold `bc_target: sc2_reinforce`: empty that key.
- `--bc --track` fits on that map's observation.
- **Changed default:** `bc_step_mul` is now empty in the SC2 master config and means `step_mul` (it was
  1). Existing experiment copies keep their explicit `bc_step_mul: 1`.
- Replay windows with several actions keep the first one in the action set (an unmapped one, such as
  `select_control_group`, no longer drops the step). A screen action after a camera move is still skipped.
- An inline grid `bc:` section takes the target from listed `policy_type` values and refuses, before
  cloning, a grid that one clone cannot serve.
- Moving a saved policy into `discarded/` now takes `bc_summary.json` with it.
- SC2 policies raise on a saved weights file of another format instead of loading all-zero weights
  or starting a random policy over it.

### Changed — TMNF finishes and lap times come from the game (issues #599, #632, #745)

- A TMNF lap now ends when the game reports the finish line, and is timed with the game's own
  finish time. Before, it ended when centreline progress reached 0.98: 0.36 to 1.3 s late on A03
  and A05, and 0.2 to 0.4 s early on A02, where a lap restarted before the line could count.
- The 0.98 progress fallback is gone (issue #632): track progress never ends a lap. A car passing
  beside the finish gate gets no `finish_bonus`, no `finish_time` term and no lap time. Its episode
  ends as a crash once the car is `crash_threshold_m` past the last centreline point (the end of the
  line now counts like its sides), or earlier by another rule. Before, such a lap was paid
  as a finish (45 of 976 threshold laps in one A03 run's log had no finish report).
- Behaviour change: `finish_time_s`, recorded `finish_time_ms`, the best-lap trace, `--eval` lap
  times and the `finish_time` reward term use the game's time. Progress is earned up to the line, so
  on A05 (line at 0.96) a finished lap's total reward is **lower**, by about 285 with the master
  weights and 57 with the headless long-horizon weights (estimated from recorded ticks).
- Do not compare times or rewards directly with earlier runs, and do not update an off-policy
  run (such as SAC) that is in progress: its replay buffer keeps the old rewards.
- The lap-time notes on the finish-time plots, in the best-lap and `--eval` files and in the docs
  say this.
- Finished episodes are stored with `finish_time_source: "game"`; a run in which every one has it gets
  the note without the old rule. The race-trace plot counts an episode's last race as a lap only if
  the episode ended in a finish.

### Added — SC2 per-unit control: `obs_spec_preset: per_unit` (issues #766, #649)

- One small policy (147 weights) looks at each own unit's own view and gives that unit its own order, all units in
  one game step, through PySC2's raw unit commands. `sc2_cmaes` and `sc2_genetic` train it; the new
  `policy_params.initial_weights` starts a run from a hand-written reference. Built for
  `DefeatZerglingsAndBanelings`, where hand-written per-unit play scores far above the best whole-army play
  (table in `games/sc2/README.md`). Long-run config: `games/sc2/config/long_cmaes_dzb_per_unit.yaml`.
- Other presets, their actions and saved runs are unchanged.
- `fn_subset` or per-unit control with a policy type that cannot use them is now refused with a message naming the
  types that can (before: "unknown `policy_params` key").
- The SC2 README records the in-game findings on the slot selections (misses when units stand 2 px or closer) and
  that a move onto an enemy follows it.

### Fixed — `long_run.py`: a chunk is measured from where the trainer really starts (issue #748)

- The chunk's stop step (`--max-iterations`) and the "did it advance" check took their starting
  count from `run_progress.json`, even when an SB3 run was about to start elsewhere. With a
  leftover record at step 2,000 and no model, `--max-iterations 500` trained 2,500 steps, and a
  chunk that overran or exited late after real progress could be reported `failed`. An SB3 run now
  counts from its checkpoint's (else best model's) timesteps, 0 without either, by the same rule
  the trainer uses. This also covers a record that is ahead of or behind the saved model.
- A record the chunk never touched no longer counts as progress or as `complete` when the chunk
  did not start from it.
- The same for the other policies: under a run budget, a run whose record counts something but that
  has no learner state (weights, `_mean`, `_qtable`, `trainer_state.npz`, `es_theta.npy`, `resume/`)
  now starts from 0 and moves the record into `discarded/<timestamp>-leftovers/`. Before, it took
  over the old best score and could run for ever without saving a champion. A run with any learner
  state counts on as before.

### Added — StarCraft II episode recorder and replay viewer (issue #725)

- `python -m games.sc2.tools.record_episodes <experiment | weights.yaml> --out x.json.gz` plays a saved policy on fixed
  episode seeds and records unit positions, health, the order at each step and the score. It loads and plays as
  `games.sc2.benchmark score --seeds` does; `--check` fails unless score, steps and action hash match a scored file.
- `python -m games.sc2.tools.build_viewer a.json.gz [b.json.gz] --out viewer.html [--fragment]` builds one HTML file with
  no network access: two policies side by side on the same seeds, a scrubber, play / pause, light and dark, phone width.

### Fixed (TORCS observations, #689)
- The TORCS env now reads the raw SCR sensors, so each feature is scaled once by the `ObsSpec`.
  Before, `speed_ms` reached the policy 21.6 times too large, the track edges 200 times too small,
  and `lateral_offset_m`, `yaw_error_rad` and `track_position` were always 0 with upstream
  `gym_torcs` (so a lateral-offset crash never fired). The speed reward now uses true m/s.
- `python main.py ... --game torcs` no longer exits at the first reset: `gym_torcs` read the
  command line and rejected `main.py`'s arguments.
- The brake now brakes: it was sent as negative throttle, which `gym_torcs` clips to 0.
- Labels only: steering +1 is left, `lateral_offset_m` / `track_position` are positive to the
  left, and the wheels are front right, front left, rear right, rear left.
- **Breaking: saved TORCS models from before this are refused** (`ValueError`): use a new experiment name or
  `--re-initialize`. Their inputs cannot be reproduced by changing scales.
- The README's install steps and track-sensor angles now follow the `gym_torcs` source. Not run
  against TORCS.

### Fixed (Rocket League against RLGym 1.2.0, #690)
- The supported version is `rlgym==1.2.0` (2.x has no `rlgym.make`); the README has new install steps.
- **Breaking: saved Rocket League models from before this are refused** (`ValueError`), because the
  observation changed: use a new experiment name or `--re-initialize`.
- One car and no opponents (`team_size=1`); the env returned three observations before, which most
  policies raised on (`neural_dqn` took them as a batch of rows and trained). The teammate and
  opponent features are now always 0.
- A new observation builder gives the spec's 142 features raw and in order, instead of RLGym's
  normalised `DefaultObs`; an observation of another shape raises.
- Goals and ball touches are read from the game state (they were never detected), the episode no
  longer ends after RLGym's 225-step default, and `in_game_episode_s` counts game time.
- Not run against the game: see the README's "Not verified against the game".

### Fixed (SC2 client: selection, attack ranges, self-play state, #633, #634, #644, #654)
- With no army, a move, attack, stop or hold order could first select a unit that cannot move (a
  building, larva, egg, cocoon or burrowed unit) and then run as `no_op`. The selection now takes a
  unit that can move, and with none on screen the order is not offered. This changes behaviour, for
  saved policies too, only in a step with no army and nothing selected: early ladder play, and the
  `BuildMarines` and `CollectMineralsAndGas` minigames, which start with a CommandCenter and SCVs.
  The other minigames are unchanged.
- Reward shaping (`idle_bonus`, `passive_under_fire_penalty`) saw no attack range for a Lurker
  (burrowed or not) or a Thor in High Impact Mode: the table used names PySC2 does not have. A screen
  whose longest-ranged own unit is one of these now gets its range instead of a shorter one or the
  screen-size fallback. No observation input changes.
- The tag column constant is 29, PySC2's, not 27 (the first order id). Nothing reads it.
- Self-play only: the opponent's turn overwrote the primary player's state (`last_fn_idx` and so
  `action_fn_idx` and the `rich` preset's `last_fn_*`), its order was checked against the primary's
  `available_actions`, and the two shared the buildings seen, the explored map and the previous score.
  Each player now has its own. Self-play runs saved before this trained on the mixed values.
- Docs: `docs/research/competing-projects.md` gave 103 inputs for the `rich` preset; it has 323.

### Changed (Atari action choice for linear and evolutionary policies, #699) — **breaking**
- `hill_climbing`, `genetic`, `cmaes`, `neural_net` and `lstm` on Atari now have one output per
  legal action of the game and send the highest one, instead of cutting one value into bins; the
  weighted sums mostly sat at -1 or 1, so they used only the first and last action. They also
  observe each RAM byte relative to its value at reset.
- **Saved Atari runs of these five policy types are refused** (resume, `--eval`,
  `warm_start_from`): use a new experiment name, or `--re-initialize`. `ppo` and the other SB3
  policies, and the table-row policies, load as before.
- The weights are 128 per action (`action_<i>_weights`), so `cmaes` is slower on games with many
  actions.
- New: `framework.action_head.ScoredActions`, with which a game asks for this output. Other games
  are unchanged.
- A grid search over folders whose saved model has an older encoding (here, and for any game that
  sets `GameSpec.io_encoding`) is now refused before it rewrites their `training_params.yaml` or
  `reward_config.yaml`.

### Changed (CarRacing lookahead scale, #716)
- `lookahead_{step}_lat` is now scaled by the distance ahead along the road, `3.5 * step`
  (17.5, 52.5 and 105 for the default steps), instead of 5.0. The features reached about 20 times
  their scale, so the Q-table policies clipped them into the outer bins and other policies got
  inputs far larger than the rest. The raw values are unchanged.
- **Saved CarRacing policies keep working.** Resume and `--eval` load a policy with the scales
  recorded beside it (5.0 for one saved without a record); new and `--re-initialize` runs use and
  record the new ones. `warm_start_from` a run on the old scales is refused, as is a saved policy
  whose scale record is unreadable.
- Docs (#623): `--re-initialize` moves the observation-scale record with the policy and deletes none
  of the policy's files.
- A grid re-run over a folder whose saved policy is refused for its observation/action encoding
  (MineRL, Rocket League, Atari) no longer rewrites the folder's config files first.
- New `GameSpec.former_obs_scales`, for a game that changes a feature's scale
  (`docs/framework/obs_spec.md`).

### Fixed — distributed grid search no longer waits forever (issues #737, #747)

- The coordinator stops when every local worker has exited, combinations are left, nothing is
  running and no other worker has been connected for 30 s, with each local worker's exit code and
  last lines of stderr (local workers' stderr now passes through the coordinator). What had finished
  is saved; `grid_search.py` exits non-zero. Without local workers it waits as before, and logs that
  it is waiting. New `--worker-idle-timeout` (`distribute.worker_idle_timeout`, off by default).
- A worker that cannot reach the coordinator gives up after `--max-failed-polls` polls (default 60,
  about 5 minutes; `0` retries forever) and exits non-zero. Give workers started at boot
  `--max-failed-polls 0` (the Azure examples now do).
- A finished grid's coordinator goes on answering for up to 7 s, until the workers that are not
  local have seen it complete, so that they exit 0.
- A worker's refusal for missing or different BC warm-start files no longer uses one of the
  combination's `max_attempts`. If no worker runs anything for `--refusal-timeout`
  (`distribute.refusal_timeout`, default 600 s) after a refusal, the queued combinations fail,
  naming the workers and their reasons. Workers of an earlier version get the same treatment.

### Changed — CI keeps the MineRL wheel cache warm; two small display fixes (issues #650, #664)

- `integration-tests.yml` now also runs `minerl-smoke` on `main` on Mondays and Thursdays, so GitHub does not evict
  the cached minerl wheel. The run on the first Monday of a month, or a manual run with `rebuild_minerl_wheel`,
  builds the wheel from scratch. Editing `build_minerl_wheel.sh` (a comment fix) rebuilds the cache once.
- CarRacing `standard_score.png` draws estimated scores (episodes cut off off-track) as crosses with a legend entry.
- TMNF `finish_progression.png` and the long-run dashboard place the personal-best label clear of the median curve
  as well as the medal lines, where there is room.

### Fixed — memory no longer grows with traces in long unbudgeted runs (issue #729)

- A run keeps each episode's trace, weight snapshot and large `game_extras` (`obs_averages`,
  `xy_hist`, build order and series) for at most about 400 sampled episodes, plus the best reward,
  the latest improvement and the first and fastest finish. Scalar fields are kept for every
  episode, and `experiment_data.json` is unchanged.
- Runs longer than that draw their trace, path, weight and `obs_averages` plots from the sample,
  and sum heat maps over it; `results.md` says how many of the run's episodes they cover. Report
  numbers and the improvement markers of the weight-evolution plots still cover every episode.
  The scalar fields kept per episode are about 2.8 KB on SC2-sized records.
- A budgeted chunk (`scripts/long_run.py`) keeps and writes everything, as before.
- The TMNF and TORCS weight-evolution plots no longer call `plt.cm.get_cmap`, which matplotlib 3.11
  removed.

### Fixed (settings of a behaviour-cloned warm start, #722)
- A run that starts from a `--bc` clone now uses its own settings, not the ones stored with the
  clone: `initial_sigma` (`sc2_cmaes`, `sc2_lstm`, `sc2_cnn`), `epsilon` (`epsilon_greedy`),
  `agent_race` (`sc2_neural_net`) and `reset_on_episode` (`sc2_lstm`). Grid sweeps of these now have
  an effect. A run that has saved resumes its own values, as before. Clones made earlier get this in
  a grid search, except a clone in the run's own folder (`--bc-warmstart-dir` naming it): there,
  and for `main.py`, run `--bc` again (a warning says so when the clone's `sigma` or
  `epsilon` is used instead of the configured one). See `docs/framework/bc_adapter.md`.
- A BC grid whose combinations differ in the number of observation features (such as a sweep of
  `enable_belief`) is now refused before anything is written, instead of crashing with a shape error
  after the clone was built. Combinations that load a linear clone's weights by feature name are
  not refused: any of an `sc2_genetic` clone, and of an `sc2_cmaes` clone those with
  `policy_type: sc2_genetic`, or `sc2_cmaes` with the default `fn_subset`. `enable_belief: [false]` no longer builds the inline clone with the belief features.

### Fixed — distributed grid search: workers resolve the track/map as a local grid does (issue #728)

- The coordinator sent each worker the track *label* in place of the track override. An SC2 worker
  took `sc2_MoveToBeacon` for the map name (wrong map, ladder observation preset unless
  `obs_spec_preset` was set, weights under `experiments/sc2/<policy_type>/sc2_<Map>/`), and an Atari
  map id with a `/` arrived with a `_`. Workers now get the override itself, usually none. The
  coordinator alone needs updating; restart it.
- A grid search whose `--bc-warmstart-dir` is a combination's own folder no longer marks the model in
  it as a clone and warm-starts it again (which restarted DQN epsilon): the folder is resumed, and
  with `--re-initialize` the grid is refused before any folder is written.
- `docs/distributed.md` lists `bc_summary.json` among the files to copy to another machine.

### Fixed — SB3 best-model records: leftover files and a kill window (issue #717)

- An SB3 run that starts without a model (no checkpoint, no `*_sb3_model.zip`; also a
  `warm_start_from` run) no longer inherits a leftover `run_progress.json`, `*_sb3_best.json`,
  replay buffer or TMNF best lap: they are moved, untouched, into
  `discarded/<timestamp>-leftovers/`. Only the newest such set is kept, counted apart from the
  policy sets. Before, a leftover score could stop a better model from being saved, and a run
  killed before its first checkpoint resumed with the leftover buffer. A budgeted such run counts
  its episodes from 0.
- The score of a new best SB3 model is now written after the model is serialised and just before it
  is renamed into place. Under a run budget a kill could let a worse episode replace the new best.

### Fixed (long_run.py old snapshots without a recorded track, #738)
- A snapshot made before `long_run.py` recorded the folder and `--track`, holding no finished chunk, is now
  refused (exit 2, nothing written or pushed) unless `--track` is given, instead of training the config's
  default track after a warning. This includes calls on the machine that made it, so add `--track` to a
  scheduled command that hits this. Snapshots with a finished chunk, and runs started now, are not affected.
- `docs/long_runs.md`: machines sharing the branch of a run started by name should be on the same code version.

### Fixed (SC2 headless install disk check, #736)
- `scripts/sc2_headless/install.sh` stops with a message if `du` or `df` does not print a number.
  Before, a non-numeric `du` got the full credit for a partly unpacked game, and a `df` printing `-`
  got past the disk check.

### Fixed (TMNF top-down plots, #739)
- `probe_paths.png`, `cold_start_best_run.png`, `greedy_best_run.png`, `comparison_paths.png`,
  `trajectory_overlay.png`, `speed_map.png` and the dashboard's path panel were mirror images of the
  track (left turns drawn as right turns). World x now increases to the left, as seen from above.
  **Figures saved before this are mirrored**; `redo_analytics.py` redraws the per-experiment ones.

### Added (TMNF medal times, #726)
- `games/tmnf/tracks/registry.yaml` holds each shipped track's medal times (`medal_times_s`, read from
  the replays by `python -m games.tmnf.tools.medal_times`), and the finish-time plots draw them, with
  a note on how laps are timed.
- The registry's `source_replay` paths for a01, a02, a04 and a05 now name the files that exist.

### Fixed (docs, #726)
- The CarRacing README names `reinforce`, `lstm`, `neural_dqn` and the Q-table policies as not
  supported by `--eval`.

### Added (TMNF run reports, #723)
- TMNF training keeps the fastest finished lap so far, with position, speed, steering, throttle and
  brake at every game tick, in `<experiment>/best_lap_trace.json.gz` (new `training_params.yaml` key
  `track_best_lap`, default `true`; independent of `record_episodes`). It survives resumes and run
  snapshots and moves to `discarded/` with the policy.
- `main.py <experiment> --game tmnf --eval` drives the saved policy (SB3, `hill_climbing`, `genetic`,
  `neural_net`, `cmaes`) with episode recording on and writes recordings, lap times and a race trace
  figure into a new `<experiment>/eval_laps/<UTC time>/`; no existing file of the experiment is changed.
- SB3 runs now fill `throttle_counts` and record in each trace the throttle, brake and steering the
  game applied. TMNF traces of all loops carry the race time of each sample (`RunTrace.time_ms`), and
  SB3 runs keep the traces of the first finished and the fastest lap. About 4 KB more per traced
  1,500-step episode in the gzipped chunk data.
- `best_lap_trace.png` in TMNF results: the fastest finished lap against the centre line, coloured by
  speed, with sideways distance, speed and controls along the lap.

### Fixed — a long run restored on another machine goes to its own folder and track (issue #707)

- `scripts/long_run.py` records the experiment folder and the `--track` override in the snapshot's
  `status.json` (also shown in `STATUS.md`) and restores to exactly that folder. Before, a fresh
  machine used the master config's `policy_type` for a name, and lost `--track` for a name or a
  `--grid-config`, then trained the wrong track. Older `runs/*` snapshots are read from their
  chunk data.
- A `--game`, `--track`, grid config, directory or name that disagrees with the snapshot is refused
  (exit code 2) before anything is written, and so is a local folder that holds another run (before,
  it was renamed to `*.pre-restore-*` and replaced). `--track` may be left out, and `--game` too
  when `--run-name` or `--branch` names the run.

### Fixed — headless StarCraft II install: re-runs on a small disk, bare containers (issue #715)

- After an interrupted unpack, `scripts/sc2_headless/install.sh` counts the partly unpacked game as
  already on disk, so a re-run that fits is no longer refused.
- It runs `apt-get update` once before installing a missing `curl` or `unzip`.
- The messages for a refused host name every host: GitHub downloads redirect to
  `release-assets.githubusercontent.com`, and `uv` fetches Python from `releases.astral.sh` first.

### Fixed — seeded StarCraft II episodes scored lower than unseeded ones (issue #734)

- Where units overlap, SC2's feature layers draw only one of them on top, depending on the game's unit slots, and
  the quickload behind `SC2Env.set_episode_seed` put the slots back: the `MoveToBeacon` marine was hidden under the
  beacon in episode 0 of every seed (seeded 13.76 against unseeded 16.06 for one `sc2_cmaes` search mean). Each seed
  now adds 0 to 15 restarts of its own. Measured after: 16.79.
- **Breaking for comparisons:** a seed means a different episode than before, in `benchmark score --seeds` and in
  training with `common_episode_seeds`. The `--seeds` files record `episode_seeding: 2` in `settings`, and
  `framework.compare_eval` refuses to pair them with older files (of any SC2 map). Score those again.

### Added — seeded StarCraft II evaluation and paired comparison (issue #724)

- `python -m games.sc2.benchmark score <dir> --seeds N --out <file>` plays the fixed episode seeds from
  `--seed-start` (default 100000) and writes one JSON line per episode; `--verify K` replays the first K and fails
  on any difference. Without `--seeds` it scores fresh unseeded episodes as before.
- `score --eval-model mean` scores the search mean (`policy_weights_mean.yaml`).
- `python -m framework.compare_eval <a> <b>` compares two per-episode files (these, or `--eval` results) on the
  same seeds: means, standard deviations, paired difference, standard error and higher / same / lower counts.
- `--eval` results now record `settings` (the track or map, and the episode step cap).

### Added — long-run config for `sc2_neural_dqn` on MoveToBeacon (issue #712)

- `games/sc2/config/long_dqn_mtb.yaml`: one `sc2_neural_dqn` run for `scripts/long_run.py` (`hidden_sizes: [32, 32]`,
  20,000 episodes, `epsilon_decay_steps: 300000`), with the map, observation and reward of `long_cmaes_mtb.yaml`.
  Described under "Long single runs" in `games/sc2/README.md`.

### Fixed — memory and resume time of long runs with large networks (issue #714)

- `GreedySimResult.weights` is kept only for a weight snapshot of at most 2,000 numbers
  (`framework.training.MAX_SIM_WEIGHT_VALUES`), in every training loop; above that it is `null`.
  Before, each episode held a full copy of the network: about 8 MB per episode and a 50 MB
  per-chunk data file after 24 episodes for `sc2_neural_dqn` on MoveToBeacon (`sc2_reinforce`:
  0.2 MB and 55 KB per episode). Linear policies
  below the limit, and the TMNF / TORCS weight-evolution plots, are unchanged; a run without the
  snapshots logs that the plot is skipped. Default-size `neural_dqn` networks, and `sc2_reinforce`
  and `sc2_neural_dqn` on MoveToBeacon, are above the limit.
  Old `experiment_data.json` files load as before.
- Loading DQN trainer state (`neural_dqn`, `sc2_neural_dqn`) read each whole replay array once per
  stored transition, so resume time grew with the square of the buffer (78 s at 5,760
  transitions). Each array is now read once.

### Fixed — StarCraft II `--play` and behaviour-cloning gaps (issue #694)

- `--play` now gives the champion each step's available functions. Before, action sets without
  slot or target actions were limited to what was available at the start of the game.
- The inline `bc:` clone of `grid_search.py` is built with the grid's `hidden_sizes`, `n_bins`,
  `hidden_size`, `covariance`, `agent_race` and spatial layer count. A grid that varies one of
  these, or a saved clone of another size (also with `--bc-warmstart-dir`), is refused.
  `gs_neural_dqn_bc_template.yaml` swept `hidden_sizes` and now uses one size.
- A BC warm start of `sc2_reinforce` or `sc2_neural_dqn` takes only the network from the clone.
  Before, the clone's file supplied every hyperparameter, so swept or configured values
  (`learning_rate`, `epsilon_*`, `gamma`, `replay_buffer_size`, ...) had no effect. The DQN clone
  honours `replay_buffer_size` and `dueling`.
- A saved CMA-ES clone of another `covariance` mode, and a grid-search folder whose `sc2_cnn`
  champion does not fit the combination's layers, are refused before any file is written.
- `--bc --bc-target sc2_cnn` builds one input channel per spatial layer, not always one. An
  `sc2_cnn` champion that does not fit the run is now refused; before, the run warned, started
  from random weights and saved over it.
- `--bc` champions of `sc2_reinforce`, `sc2_neural_net` and `sc2_neural_dqn` record `agent_race`,
  and a resumed `sc2_lstm` champion keeps the race mask.
- `sc2_cnn`: the spatial head has one output per screen point (65) instead of one per action row
  (3,455), 871,230 weights fewer. Saved champions keep their own head and load unchanged.

### Fixed — SC2 genetic grid template and quoted weight / memory sizes (issue #692)

- `gs_genetic_template.yaml` is now a run that can be made: `DefeatZerglingsAndBanelings` with
  `move_attack_spread` / `minigame_spread` (480 weights), 6 combinations of 3,000 episodes
  (was `Simple64` with 400,610 weights, 18 combinations and up to 20,000 episodes each).
- The SC2 README's weight counts and memory figures are corrected (the `rich` index table, the
  `sc2_cnn` totals, the diagonal CMA-ES figure: under 0.4 GiB, not 0.3), gained a table for the
  other policies, and are checked against the code. Out-of-date figures are gone from the SC2
  config comments.

### Added — what a long run's report must show (issue #718)

- `CLAUDE.md` has a "Status board and long-run reports" section: requirements for every report, per-game
  specifics (TMNF, CarRacing, StarCraft II) and operating rules for long runs. `docs/long_runs.md` links to it.
- The TMNF README lists the medal times of A01 to A05.

### Changed — `patience` on a resumed SB3 run, and grid BC warm starts (issues #703, #704)

- A resumed SB3 run without a run budget now counts `patience` against the best score of the earlier
  runs, as a budgeted one does. Such a run can stop earlier than before.
- A grid search with a BC warm start no longer copies the BC weights over a combination that has
  training progress of its own: it resumes it, and says so in the log. `--re-initialize` starts it
  again from the BC weights.
- A distributed worker of a grid with a BC warm start needs `--bc-warmstart-dir` (local workers are
  given it) with the same files as the coordinator's directory, and refuses the combination otherwise.

### Fixed — saved policies that were overwritten or mishandled (issues #704, #703, #705)

- `--bc` wrote over a saved policy. It is now moved into `discarded/<timestamp>/` first, with a
  warning naming the set.
- A grid search with a BC warm start wrote over a saved policy, on every relaunch and every chunk of a
  budgeted run. It resumes it now.
- A grid search with a BC warm start and `--re-initialize` ignored the BC weights and started from
  scratch. It now moves the old policy into `discarded/`, once nothing can refuse the run, and starts
  from the BC weights.
- A resumed SB3 run without a run budget overwrote `*_sb3_model.zip`, the best-reward model, with its
  first episode. Only a better episode replaces it now. Such runs record its score in
  `*_sb3_best.json`. A resume takes the highest score that this record, the checkpoint's history
  and `run_progress.json` give; for a folder where none says, the model is left unchanged until you move it away. Moving it
  away voids the recorded score, also under a run budget.
- `--re-initialize`, `--bc` and `--restore-discarded` refuse, before anything moves, to move a symbolic
  link or files out of a linked `resume/` folder. They exit with the message, without a traceback.
- Removing the oldest `discarded/` set is logged as a warning.
- Naming a folder that has no `training_params.yaml` now says that the file is missing, not that
  there is no such directory.

### Added — one-script headless StarCraft II install for Linux (issue #711)

- `scripts/sc2_headless/install.sh --accept-eula` installs SC2 4.10, the minigame maps and a
  Python 3.11 environment with pinned packages, ends with a short MoveToBeacon smoke test and
  writes an `env.sh` to source. Re-running it skips finished steps.

### Changed — Q-table policies bin over the `ObsSpec` range; old Q-tables are refused (issue #679)

- `epsilon_greedy` and `ucb_q` binned every feature over a fixed -3..3, while scaled observations
  lie in about -1..1. At `n_bins: 3` only the sign was left, and features that are never negative
  were constant: Atari RAM was one state, MountainCar two. Bins now cover -scale..+scale, and the
  default `n_bins` is 4 (was 3), which keeps each feature's sign.
- **Breaking:** a saved Q-table now records its state encoding and `n_bins`. Resuming, `--eval`,
  `--play` or a BC warm start with a table from an older version (or a legacy `.pkl`), or with
  another `n_bins`, is refused before anything is written. Train under a new experiment name, or
  pass `--re-initialize` (the old policy is moved to `discarded/`). For a BC warm-start directory,
  delete it so BC runs again.
- `n_bins` below 2 is rejected. Inline grid BC takes `n_bins` from the grid's own value when
  `bc.n_bins` is not set.
- The tables can now hold many states where they held one, so the default cap follows the size of a
  state: `max_states` is derived to keep the table, saving included, around 1 GB (at most 500,000;
  about 340,000 on Atari, 146,000 on SC2's `rich` preset, 18,000 with belief; measured peaks
  while saving 0.9 GB, files 0.3-0.4 GB). An explicit `max_states` is refused when its estimated
  peak exceeds the memory the process may use; for `rich` that is about 6.7 KB per state while
  saving (3.5 KB held), and about 55 KB per state with belief. Saving and loading now take less
  memory: bin numbers are stored in two bytes and the three tables share their keys.
- A Q-table built with other observation features or scales is refused too, and a re-run grid
  refuses an old table before it rewrites the folder's config files. Inline BC refuses, before it
  starts, a grid that sweeps `n_bins` with a tabular target, or whose combinations do not all have
  the observation BC builds the table for (for example a swept `enable_belief`). A BC warm-start
  table is checked against every combination before any folder is written, with `--re-initialize`
  too. A distributed grid in which every combination fails now ends with their reasons.
- An odd `n_bins` logs a warning (small values lose their sign). The Rocket League, SC2 and TMNF
  Q-table grid templates now use even values.

### Fixed — `main.py` ignored a grid folder's settings, and did not find it (issues #697, #701)

- A policy setting written at the top level of a grid config (`population_size`, `eval_episodes`,
  `elite_k`, `alpha`, `n_bins`, `hidden_size`, ...) was used by `grid_search.py` but not when the
  folder was continued with `main.py`, which used the defaults. Saved `training_params.yaml` files
  now hold the value under `policy_params` as well and are marked `settings_format: 2`. For folders
  written before, a copy of the master config (by its comments) is read as `main.py` read it, else
  the value comes from the run's own record; the file is not rewritten. A `cmaes` or `lstm` run that was already continued with the defaults is read
  with the folder's own settings again.
- `main.py <name>` (training, `--eval`, `--play`, `--bc`, `--restore-discarded`), Atari's and
  SC2's modes, `scripts/long_run.py` and `scripts/run_supervised.py` find the folder of that name
  under any `policy_type` and track, and take a directory. Before, training a name that existed
  under another `policy_type` silently started a new run of the default one.
- A folder made with `main.py --track` is resumed and evaluated on that track.

**Changed**

- A name with folders under several policy types or tracks is refused and listed, instead of
  meaning the master config's.
- After changing the master config's `policy_type`, reusing a name (for example `smoke`) continues
  the old run of the old type, with a warning, where it used to start one of the new type. For a
  new run use another name; `--re-initialize` starts the folder over with its own type.
- `--track X` is refused when the name exists only on another track under another `policy_type`.
- An older folder whose trained settings cannot be established is refused, with the keys, both
  values and the lines that settle it. This includes a grid folder without a record (interrupted
  first run, or a distributed worker's folder).
- `main.py` writes the game's keys (TMNF: `centerline_path`, ...) into an experiment's
  `reward_config.yaml` only once the run is sure to start, and only when they change it; a config
  with nothing to add is no longer rewritten, so its comments stay.
- A directory of another game's experiment is refused; `--bc` refuses to overwrite another policy
  type's champion with a format it cannot read; a champion without `training_params.yaml` outside
  the master config's path is refused.

### Fixed — data loss: `--re-initialize` deleted the old champion (issue #700)

- `python main.py <name> --re-initialize` removed `policy_weights.yaml` and `trainer_state.npz`
  before anything could keep them, although error messages promised they were moved to `discarded/`.
  The whole saved policy (weights, CMA-ES mean, trainer state, ES centre, `resume/`, SB3 zips,
  replay buffer, progress record, observation-scale record) is now moved to
  `<experiment>/discarded/<UTC timestamp>/` by `train_rl`, for every entry point. The newest 5 sets
  are kept. If a file cannot be moved, the run stops and everything stays. See
  "Starting over" in the README.
- Champions already deleted this way cannot be recovered by this fix.
- Nothing is moved until the run is about to write: a refused run (bad config, missing dependency,
  env that will not start, CMA-ES memory refusal, bad `--bc` input or a failed BC fit) leaves the
  old policy in place.
- New `python main.py <name or experiment directory> --restore-discarded <set>`: swaps a discarded
  set back, moving the current policy into a new set. Without `<set>` it lists the sets. It never
  deletes a set.
- `grid_search.py --re-initialize` with a BC warm-start no longer copies the BC weights (a
  re-initialized run never loads them) over the champion. `main.py --bc --re-initialize` moves
  the saved policy aside once the BC policy is fitted.
- An SB3 folder refused for its encoding (Atari, MineRL, Rocket League) is now started over by
  `--re-initialize`, checkpoint included. Any other SB3 folder with a crash checkpoint still
  resumes it.

### Fixed — Atari: a saturated policy output was sent as the wrong action (issue #688)

- Continuous-head policies on Atari (`hill_climbing`, `neural_net`, `genetic`, `cmaes`, `lstm`,
  `ppo`, `a2c`, `sac`, `td3`, `recurrent_ppo`) now split their [-1, 1] output into one equal bin per
  legal action of the game. Before, exactly 1.0 was sent as action 1 and 0.0 as action 0, so most
  steps of the linear policies were action 0 or 1.
- **Breaking:** saved Atari runs of those policies are refused with a `ValueError` (resume,
  `--eval`, `warm_start_from`). Train under a new experiment name or pass `--re-initialize`.
- **Scores of linear and LSTM policies (and the other policies above) on Atari from before this
  change are not comparable with scores from after it.**
- `epsilon_greedy`, `ucb_q`, `neural_dqn`, `reinforce` and `qr_dqn` behave as before and their saved
  runs still load.

### Added — CMA-ES: diagonal covariance, and a refusal that counts the real memory (issue #695)

- New `policy_params.covariance` for `cmaes` and `sc2_cmaes`: `diagonal` keeps one variance per
  weight (sep-CMA-ES, Ros and Hansen 2008), so memory and time per update are linear in the weight
  count. The default `full` is unchanged, including its saved state. A `trainer_state.npz` of one
  mode is refused by the other.
- The full mode's refusal now counts its peak memory (9 × 8 × weights² bytes, not the three
  matrices) and compares it with the lower of installed RAM and the process's cgroup limit (v1 and
  v2). Runs above about 14,000 weights on a 16 GB machine that used to start now fail at
  construction, with a message naming the diagonal mode.
- The SC2 README lists weight count and CMA-ES memory per observation preset and action set, and no
  longer says that belief adds about 192 inputs (3,072 with the shipped 32×32 grid).

### Added — SC2 `spread_line` action (issue #691)

- One action that sends the own units to a line in front of the enemy, one order
  per use (select, move, wait while units have orders, reselect the army). It
  plans again for every new wave. Orders that move nothing (units blocking each
  other) stop being waited for after 5 observations.
- New action set `minigame_spread` (`Move_screen`, `attack_target_0`,
  `spread_line`), new observation preset `move_attack_spread` (96 inputs) and new
  key `training_params.spread_line_params` (`standoff_px`, `gap_px`, `hold`).
- New grid config `games/sc2/config/long_cmaes_dzb_spread.yaml`.
- Opt-in: existing action sets, presets and saved policies are unchanged.
- In the game (SC2 4.10, `DefeatZerglingsAndBanelings`), "`spread_line` when
  offered, else `attack_target_0`" scored 129.2 ± 49.3 over 20 episodes, the
  same as the spread script; with `hold: false` 81.0 ± 19.7 over 10 episodes
  (138.9 with `hold` on the same seeds).

### Fixed — SC2: one champion loader for `--eval`, `--play` and the benchmark (issue #684)

- All three now build the champion from the experiment's `training_params.yaml`
  (`agent_race`, `obs_spec_preset`, `enable_belief`, and `policy_params` keys
  the weights file does not record). Before, the reloaded policy could lack the
  race mask (`--eval` and `--play`; the benchmark for `sc2_hierarchical`,
  `sc2_lstm` and belief champions).
- **Existing scores stand**: in a game `SC2Client` masks the same functions for
  the configured `agent_race` and passes that to the policy, so the champion
  played the same. The difference showed only when the policy was called without
  that information. Training is unchanged.
- `--eval` and `--play` take `fn_subset` from the experiment's
  `training_params.yaml`, as the benchmark and training do, and refuse a weights
  file that does not match it (before, they followed the file).
- `--play` refuses a champion trained with `enable_belief: true`: the play
  session has no belief observations.

### Fixed — SC2: `--bc` ignored settings under `policy_params` (issue #677)

- `--bc` reads `hidden_sizes`, `n_bins` and (for `sc2_lstm`) `hidden_size` from
  `policy_params`, which wins over the top level of `training_params`. Before,
  they were read from the top level only, so the clone could have another
  network shape than the training run that follows.
- Docs: corrected the `sc2_cnn` parameter counts (about 1.28M with the
  template's `rich` preset, not 290K), the `rich` preset's size (323
  observations, not 103) and moved a paragraph in `docs/grid_search.md`.
- `--bc` now uses `hidden_sizes` for the `sc2_neural_dqn` target too.

### Fixed — MineRL and Rocket League: policies could not use the controls (issue #682)

- **MineRL:** the linear, MLP and LSTM policies could only reach "noop" and
  "forward". Their value in [-1, 1] is now split into nine equal bins, one per
  action. The env also divided observations by the spec's scales before the
  policies divided by them again, which left every input near zero; it now
  returns raw values. The master config sets `bias_term: true`.
- **Rocket League:** the linear and MLP policies could not steer left (or pitch,
  yaw or roll negatively). They now have 12 heads, a positive and a negative one
  per signed control. The discrete table gained six rows for pitch, yaw and roll
  (`neural_dqn`, `reinforce`, `epsilon_greedy`, `ucb_q` could not use those). The
  master config and linear grid templates set `proportional_pedals: true`.
- **Breaking:** every MineRL and Rocket League model saved before this change is
  refused with a `ValueError` on the next training run, because it would not
  behave as trained and its best reward could no longer be reproduced. Use a new
  experiment name or `--re-initialize`. Such a run is also refused as a
  `warm_start_from` source. Other games are unaffected. New optional
  `GameSpec.io_encoding` field.
- Rocket League's `lstm` rejection now gives the real reason (three outputs).
- Doc fixes: SC2 master-config policy comment, Assetto Corsa action docstring,
  `framework/README.md` SC2 paragraph, class names in `docs/policies/README.md`.

### Fixed — shipped grid configs that could not build their policy (issue #683)

- `grid_search.py` (and distributed workers) no longer copy a top-level
  `mutation_scale` into `policy_params` for a hill-climbing policy without that
  parameter (`neural_net`, `sc2_neural_net`): the training loop reads it. TMNF
  `gs_neural_net.yaml` and Rocket League `gs_neural_net_template.yaml` stopped
  with "keys that have no effect"; the latter also loses its unread
  `mutation_share`. TMNF `gs_epsilon_greedy.yaml` loses its unread
  `mutation_scale`, `cold_restarts` and `cold_sims`. A key that nothing reads
  is still refused.
- SC2 `gs_cmaes_template.yaml` needed a 400,610-weight covariance matrix
  (over 1 TiB). It now uses the SC2 README's recommendation for its map,
  `move_attack_spread` with `fn_subset: minigame_spread` and the spread
  starting prior (480 weights), and its `base_name` is `gs_sc2_cmaes_v3`.
- `cmaes` and `sc2_cmaes` now refuse at construction, with the weight count and
  the size needed, a search space whose covariance matrices exceed the
  machine's memory (not checked on Windows).
- `sc2_cmaes` now refuses games other than `sc2`, like the other SC2 policies.
- New `tests/test_grid_configs.py` builds the policy for every combination of
  every shipped grid config, without starting a game.

### Fixed — two settings shared one experiment-name abbreviation (issue #672)

- `centerline_path` is now abbreviated `cpath`; `concede_penalty` keeps `cp`.
  **Run folder names change for a grid that sweeps `centerline_path`**, and a
  rerun of such a grid does not find the old `cp...` folders. No shipped grid
  sweeps it, and TMNF overwrites the value from the track.

### Fixed — saved champions were scored while still exploring (issue #666)

- `--eval`, `--play` and the SC2 benchmark now play DQN (`neural_dqn`,
  `sc2_neural_dqn`) and Q-table (`epsilon_greedy`, `ucb_q`) champions greedily:
  epsilon 0, no UCB bonus, nothing learned. Before, a champion saved at a high
  `epsilon` was scored as mostly random play. SB3 policies were already
  deterministic. `reinforce`, `sc2_reinforce` (function) and `sc2_lstm` are
  stochastic by design and still sample. The output states the action choice;
  `benchmark_score.json` and the SB3 `eval_*.json` record it as
  `action_selection`. Atari `--eval` also prints the share of steps in states
  a Q-table never visited.
- SC2 `--eval`, `--play` and the benchmark now load `epsilon_greedy`, `ucb_q`
  and `sc2_hierarchical` champions. Before, the first two were played as a
  linear policy with all-zero weights, and the third without its meta head. A
  champion file the loader cannot read is now refused.
- **Scores are not comparable across this change**: re-score SC2 benchmark runs
  of `sc2_neural_dqn`, `epsilon_greedy`, `ucb_q` (the report marks old score
  files) and `sc2_hierarchical` (it does not). Training is unchanged.
- New `BasePolicy.set_evaluation()` (default: does nothing) for policies that
  explore.

### Fixed — SC2: attack orders stranded the marines, and a zero policy idled (issue #667)

- **Behaviour change.** On `CollectMineralShards`, `Attack_screen`,
  `Attack_minimap` and `attack_target_j` are masked for every policy and sent as
  `no_op` if one arrives. Weight files load unchanged, but a saved policy that
  attack-ordered there now takes its next-best function; re-score it before
  comparing with old runs. Other maps, `MoveToBeacon` included, are unaffected.
- **Behaviour change.** `SC2MultiHeadLinearPolicy` (`sc2_genetic`, `sc2_cmaes`)
  no longer picks `no_op` on an exact tie, so CMA-ES's all-zero mean issues
  orders. This holds on every map: a `--bc` policy whose never-demonstrated
  (all-zero) rows tie `no_op` for the top score now orders instead of idling.
- New `policy_params.initial_fn_bias` for `sc2_genetic` / `sc2_cmaes`: start a
  new run from a preference for some functions (off by default). New grid config
  `gs_cmaes_shard_targets.yaml` uses it.
- Startup warns about masked actions listed in `fn_subset`, and about
  `CollectMineralShards` without `move_target_*`. A recommended action set per
  minigame is in `games/sc2/README.md`.

### Changed: game-agnostic policies moved to `framework/` (issue #671)

- `cmaes`, `neural_dqn`, `reinforce` and `lstm` are now registered by `framework/` for every game. Before, only TMNF,
  Atari (not `cmaes`), CarRacing, `gym_classic` and `gym_mujoco` had them, so TORCS, BeamNG, Assetto Corsa, iRacing,
  Rocket League and MineRL stopped with "Unknown policy_type". Algorithms, defaults and file formats are unchanged.
- The old names in `games/tmnf/policies.py` and `games/atari/policies.py` still import.
  `games/car_racing/policies.py` and `games/gym_classic/policies.py` are removed.
- Rocket League rejects `lstm`, whose three fixed outputs do not fit its eight-value action.
- Every game README's "Supported policies" table now lists only policies that can be constructed (`mcts` is `ucb_q`;
  the bare `cmaes` / `neural_dqn` / `reinforce` / `lstm` rows are gone from SC2); TMNF and Rocket League gained one.
- `gs_mcts.yaml` (TMNF) and `gs_mcts_template.yaml` (Rocket League) use `policy_type: ucb_q`; `mcts` no longer exists.

### Grid configs: list-valued settings (#673)

- In a grid config, a plain list for `screen_layers` / `minimap_layers` is now one set of layers;
  it used to sweep over the single names, and each run got an all-zero input. A list of lists still
  sweeps. This also lets `long_run.py` / `run_supervised.py` accept `sc2_cnn` grid configs.
- `gs_sc2_cnn_template.yaml` expands to 6 runs (was 108), and four layer names that PySC2 does not
  have are corrected (`unit_hit_points`, `unit_shields`, `unit_energy`, `visibility_map`).
- `gs_reinforce_template.yaml` has `hidden_sizes` under `policy_params`, so the long-run scripts
  accept it. **It now trains in `.../DefeatRoaches/v2/`**, not `v2/hs[16, 256, 256, 256, 16]/`.
  To continue an earlier run, move the files from that sub-folder up into `v2/`.
- The long-run scripts' refusal message now says where a list-valued setting goes.

### Added — start an SB3 experiment from another's saved model (issue #657)

- `policy_params.warm_start_from` (an experiment directory or model `.zip`),
  `warm_start_model` (`final` / `best`) and, for off-policy algorithms,
  `warm_start_replay_buffer`. Networks and SAC's entropy coefficient are copied;
  optimisers, replay buffer and step counter start fresh, and the loaded policy
  (not random actions) fills the warm-up. Mismatched observations, actions or
  networks are refused; the source is only read. See `docs/policies/README.md`.

### Fixed — stopping an SB3 run lost the steps since the last checkpoint (issue #662)

- SIGINT and SIGTERM now stop SB3 training between env steps and save model,
  replay buffer and optimiser state. Before, the signal unwound `learn()` without
  saving; and under a `long_run.py` started as a background job the trainer
  ignored SIGINT and was killed after 120 s.
- `long_run.py` warns, also in the status note, when the saved state is more than
  1,000 steps behind the last logged one; `run_progress.json` gains `last_step`.

### Fixed — CarRacing: `cmaes` and other listed policies were not registered (issue #661)

- `cmaes`, `neural_dqn`, `reinforce` and `lstm` now work with `--game car_racing`; the README's `mcts` row is now
  `ucb_q`. `tests/test_readme_policies.py` checks the CarRacing and `gym_classic` README policy tables.

### Added — proportional pedals, bias term and shared track seeds for CarRacing (issue #661)

- `policy_params.bias_term` and `proportional_pedals` for `hill_climbing`, `genetic` and `cmaes` (off by default,
  other games unchanged). CarRacing's master config and grid configs turn them on for **new** experiments.
- `cmaes` also takes `initial_accel_bias` / `initial_brake_bias`.
- CarRacing supports `common_episode_seeds` and `n_workers > 1`, and `--eval` accepts `cmaes`; `--eval-model mean`
  scores its search mean.
- The CarRacing `genetic` and `hill_climbing` grids have new `_v2` names, so reruns do not land in old folders. A grid
  rerun whose saved linear weights do not fit the new options now stops before overwriting that folder's configs.
- `games/car_racing/config/gs_cmaes.yaml` is now a single long-run config (was a 4-combo sweep).
- `scripts/long_run.py` and `scripts/run_supervised.py` refuse a grid config with a one-value list (map / track lists
  excepted): `grid_search.py` trains such a run in a sub-folder they did not watch, losing per-chunk history.

### Fixed — `sc2_reinforce` did not learn at the default `gamma` (issue #658)

- New default `baseline: value` for `sc2_reinforce`: a linear value head on the trunk with
  generalised advantage estimation (new key `gae_lambda`, default `0.95`). With the old
  per-episode normalised returns the click did not learn at `gamma` `0.995` on a toy task. The
  evidence is from toy tasks only; not yet checked in a running game.
- New runs, including ones started from `--bc`, use it. An existing run keeps the `baseline`
  saved in its `policy_weights.yaml` (a warning says so); edit that file to switch. Old weight files
  load unchanged.
- An episode that ends with no own units left, or in a won or lost game, counts as finished for
  good; other ends are treated as time limits.

### Fixed — SC2 evaluation no longer trains the policy (issue #658)

- `--eval` and the minigame benchmark applied learning updates in memory (never saved) to
  `sc2_reinforce` and `sc2_neural_dqn` champions while playing. Champions loaded for play or
  evaluation are now frozen.

### Fixed — `sc2_reinforce` grid template learning rate too high (issue #658)

- `gs_reinforce_template.yaml` now sets `learning_rate: 0.003` (was `0.1`). **If you have your own
  `sc2_reinforce` config at `0.01` or higher, lower it to `0.003`:** since the #652 fix, noise alone
  can push the mean click to the screen edge, where it recovers very slowly. An existing run keeps
  the `learning_rate` saved in its `policy_weights.yaml`; edit it there before resuming. Lowering
  the rate does not rescue a run whose clicks are already stuck at the edge (the update there is
  already tiny); restart such a run with `--re-initialize`.

### Changed — CarRacing no longer draws the image nobody reads (issue #656)

- `CarRacing-v3` draws a 96x96 image on every step, which this project's vector observation
  discards. It is now skipped by default, with identical physics, rewards, termination and
  observations. A step is about 26-30x cheaper in CPU time and an evolutionary episode
  33-46x; a SAC training step only 1.2-1.6x, since the learner dominates it (measured on a
  loaded 4-core machine).
- New training param `skip_state_render` (default `true`). Set it to `false` to draw as before.
  `CarRacingEnv.renders_observation_image` tells a pixel consumer whether the image is real.
- The skip applies only to Gymnasium source it was checked against (1.0.0, 1.1.1, 1.2.3,
  1.3.0, 1.4.0); any other renders as before and logs a warning.

### Fixed — `sc2_reinforce` could not learn where to click (issue #652)

- The spatial head's update did not depend on the click: it pushed both outputs up or down with
  the sign of the advantage. The click is now sampled from a Gaussian around the head's output,
  with the new `policy_params` key `spatial_std` (default `0.1`), and updated with the matching
  policy gradient. Only steps whose function takes a point update it.
- Training now clicks with noise; `--play` and `--eval` click at the mean, as before.
- Saved weights, including `--bc` output, still load. Spatial weights trained before this fix
  learned nothing useful; retrain with `--re-initialize`. Not yet checked in a running game.

### Added — CarRacing standard score and held-out evaluation (issue #655)

- CarRacing episodes now record `native_return`, `standard_score`, `tiles_visited`,
  `tiles_total`, `lap_completed` (in `GreedySimResult.game_extras`) and the lap time
  (`finish_time_s`), and show them on the training log line and in `results.md`.
  In training, a score from an episode the off-track cut-off ended is an estimate
  (`standard_score_estimated`); `--eval` plays without the cut-off, so its scores are exact.
  Games can report such scalars through `info["episode_metrics"]`.
- `python main.py <experiment> --game car_racing --eval` (also `gym_classic`,
  `gym_mujoco`) plays a saved policy on fixed held-out seeds with deterministic
  actions and writes a JSON summary. New flags `--eval-model {final,best}` (SB3;
  default `final`) and `--eval-output`. `<experiment>` may be a directory.
- Seeds `1_000_000_000`-`1_000_009_999` are reserved: training with
  `policy_params.seed` in that range now fails on these three games.

### Fixed — CarRacing shaped reward was compared with the standard 900 line (issue #655)

- `results.md` no longer marks the shaped training reward as "solved"; the line now
  applies to the standard score only. Runs recorded before this change have no
  standard score, and the report says so.
- For games reporting `episode_metrics` (CarRacing), a `genetic` run's per-generation
  record (telemetry and trace) now describes the best individual, not the last one.

### Added — SC2 actions that order the selected units onto a target (issue #649)

- New opt-in `fn_subset: minigame_targets` for `sc2_genetic` / `sc2_cmaes`: `minigame_split`
  plus `move_target_0..4` and `attack_target_0..4`, which send `Move_screen` / `Attack_screen`
  to the j-th nearest target to the selected units. After `select_slot_i` this lets two units
  be sent to different targets.
- It needs the new observation preset `move_attack_targets` (94 dims): `move_attack_split`
  with the target inputs ranked from the selected units, plus one "has an order" input per
  own-unit slot.
- Existing function subsets, presets and saved weights are unchanged. Not yet checked in a
  running game, and not yet trained.

### Fixed — `minerl-smoke` CI no longer needs the Minecraft maven hosts on every run (issue #647)

- The built `minerl` 0.4.4 wheel is cached with `actions/cache`, keyed on the runner image,
  Python 3.11 and a hash of the new `.github/scripts/build_minerl_wheel.sh`; Gradle and its
  downloads run only on a cache miss. A build that fails on a download is retried twice (after
  60 s and 180 s) and then reported as an outside-download failure, not a test failure. The job
  timeout is now 75 minutes. The smoke test itself is unchanged.

### Added — SC2 actions that select one own-unit slot (issue #641)

- New opt-in `fn_subset: minigame_split` for `sc2_genetic` / `sc2_cmaes`: `select_slot_0..9`
  select the unit (`select_point`) or cluster (`select_rect`) in that slot, so the next order
  moves only those units. Empty slots are masked out. Use it with the new observation preset
  `move_attack_split` (84 dims): `move_attack` plus one "selected" input per slot. Plain
  `move_attack` also works, but the policy cannot see which slots are selected.
- Existing function subsets, `all`, the other presets and saved weights are unchanged. Not yet
  checked in a running game, and not yet trained.

### Added — SC2 `move_attack` observation preset (issue #637)

- New opt-in `obs_spec_preset: move_attack` (74 dims) for the move-and-attack minigames: 10
  own-unit slots (one per unit, or closeness clusters above 10) that keep their unit from step
  to step, the 5 nearest targets with health and a Baneling flag, and a few scalars. No map
  defaults to it and the other presets are unchanged. Actions cannot yet select one slot (#641).

### Fixed — SC2 `--play` ignored `obs_spec_preset`

- `--play` loaded the champion and built observations with the map's default preset. It now uses
  the experiment's `obs_spec_preset`, as `--eval` does.

### Fixed — SC2 replay behaviour cloning crashed with the real PySC2 (issue #592)

- `--bc --replay-dir` failed before reading a step: `Size2DI` was looked up in `sc2api_pb2`
  instead of `common_pb2`, `feature_dimensions` was passed twice to `features_from_game_info`,
  the interface did not ask for the raw and score data, and `transform_obs` got the
  observation instead of the whole response.
- The replay's map data is now sent along when PySC2 finds the map, a relative `--replay-dir`
  is no longer resolved against SC2's own replay folder, and an action PySC2 cannot reverse
  is skipped instead of dropping the whole replay. Skipped actions are warned about per replay
  and counted in `bc_summary.json` as `n_actions_unreversible`.
- Verified on SC2 4.10 (Base75689) from one `Simple64` replay, cloning player 1: 832
  state-action pairs and saved weights, 28 `move_camera` steps skipped (not in the action
  set), no unreversible actions.

### Fixed — SC2 map-access gate test and clock (issue #610)

- The multi-process gate test timed each worker after the gate had returned, so a preempted
  worker made the next gap look short. It now checks the gate's own grant timestamps, and that
  no worker returns before its slot.
- `acquire_map_access_slot` now spaces grants with `time.monotonic()` instead of `time.time()`,
  so a forward wall-clock step can no longer shorten the gap between SC2 boots. Old and new
  gates share one lock file by default but use different clocks, so an old-code worker booting
  after a new-code one does not wait: do not boot SC2 from checkouts on both sides of this change
  at once, or set different `GAMER_AI_SC2_MAP_LOCK_PATH` values.

### Added — confirm a challenger before it replaces the champion (issue #612)

- `training_params.champion_confirm_episodes` (default `0` = off, unchanged behaviour): in the genetic and CMA-ES
  training loops a new champion must also beat the old one on that many further episodes before it is saved.
- CMA-ES runs (`cmaes`, `sc2_cmaes`) now also write the distribution mean to `policy_weights_mean.yaml` after every
  generation, in the champion's format.

### Fixed — CarRacing convergence smoke test is now seeded (issue #619)

- `tests/integration/test_convergence_smoke.py` seeds the policy's actions and the track
  sequence. Before, every run drew new ones, and one CI run failed by chance (best reward -7.5
  against a threshold of 0.0). The threshold and episode count are unchanged.

### Fixed — TMNF `--bc` never finished collecting demonstrations (issue #608)

- Laps that end with an automatic respawn are now counted. Before, no lap was, so `--bc` ran
  until killed while the demonstration lists kept growing.
- Collection is now bounded by two new `training_params.yaml` keys, `bc_max_demo_steps`
  (default 100000) and `bc_max_demo_time_s` (default 1800). Reaching either before
  `bc_n_demo_laps` laps are done ends `--bc` with an error and writes no weights.

### Changed — TMNF no-progress cut counts only a new best progress (issue #613)

- With `no_progress_patience_ticks` above 0, the count is now reset only when the car gets more
  than 0.77 m further along the centerline than the episode's best, on every track, not by any
  forward step, so a car rocking against a wall no longer runs to the time limit. It also
  resets when an auto-respawn starts a new lap. More episodes end on `no_progress`. A recovery
  that backs away from a wall must pass the episode's best within the patience window or the
  episode ends. A run in progress picks the rule up at its next chunk or crash restart once its
  checkout is updated. The default (`0`, off) is unaffected.

### Added — warning when weights were trained with other observation scales (issue #602)

- A run now writes `policy_weights_obs_scales.json` (feature names and scales) next to the weights
  when it starts without saved weights, and BC pre-training writes it too. Loading weights or an SB3
  model under different names or scales logs a warning that lists the changes. This covers
  training and resume in every game, SC2 `--play` / `--eval` / benchmark, and Atari `--eval`.
- Changed: `--re-initialize` now moves the weights and trainer state it ignores into
  `<experiment>/discarded/` (one generation) before training, instead of leaving them in place. A
  run that stops before its first save therefore leaves no weights to resume. An SB3 crash
  checkpoint and its files stay, as before. `main.py` still deletes `policy_weights.yaml` and
  `trainer_state.npz` itself.
- Experiments saved before this change have no record: they load as before with a one-line notice.
  This includes TMNF weights trained before the scale change of issue #595, which still need
  retraining.

### Added — headless long-horizon SAC config for TMNF (issue #489)

- `games/tmnf/config/gs_sac_long_horizon_headless.yaml`: 3M-step SAC on A03 for TMNF under
  Wine (no LIDAR, `speed: 5.0`, `learning_starts: 5000`, `checkpoint_freq: 15000`), with the
  chunk and unattended-loop commands in the TMNF README. An episode with no progress for 600
  game ticks ends (not before tick 1000). By the owner's choice of 2026-12-30 the run uses
  `centerline_weight: -0.005` and scales every reward weight by 0.2 (so the file holds -0.001),
  which makes its rewards not directly comparable with other TMNF runs.
- Fixed: `gs_sac_long_horizon.yaml` stopped with `KeyError: 'n_sims'` before training.

### Fixed

- **`long_run.py` push edge cases (#617).** A push that reached the branch without a reply no longer
  locks the same machine out (exit 3). A completion alert is no longer lost when the final push
  landed but reported an error. A final snapshot pushed again keeps the last chunk in the history
  table (its relaunch count reads `unknown`).
- **`TMNFEnv()` without arguments no longer points at missing files (#605).** The default reward
  config and centerline now resolve inside `games/tmnf/`, from any working directory. Removed the
  unused `games/tmnf/entry.py` (TMNF runs through `main.py`), and documented `track_name` and
  `centerline_path` in the TMNF README `## Rewards` table.
- **`long_run.py` recovers from a failed final push (#614).** A completed run whose final snapshot
  could not be pushed now pushes it (and sends the completion alert) on the next call, instead of
  returning 0 and leaving the branch short of `complete`. After any such failure, the next call on
  the same machine is no longer refused (exit 3) as "another runner is active".
- **TMNF hand-written steering had the heading term the wrong way round (#601).** `SimplePolicy`
  (the `--bc` demonstrator) and the unused `PDHeadingController` added `yaw_error_rad` to the steer
  value; a positive yaw error means the car points right of the track, so they now subtract it.
  Checked on the headless game. No observation is computed differently, so saved weights are not
  affected. The `lookahead_{step}_yaw` docstring now says positive = left turn, which is what the
  code has always returned.

### Changed

- TMNF `SimplePolicy` (the `--bc` demonstrator): heading gain 5 → 350, a 25 m/s speed cap (it lifts, and brakes above 30 m/s), and constructor arguments for the gains and the cap. Lap completion in the real game is not verified. `--bc` also needs the lap-counting fix (#608, PR #622), and an `in_game_episode_s` of at least 120 (more on A01) so that a lap fits. `games/tmnf/tools/estimate_curvature.py` reproduces the estimate behind the gain (#609).
- **Behaviour change (TMNF, #603):** curiosity is off by default (`curiosity_type: "none"` in
  `games/tmnf/config/reward_config.yaml`, was `icm`), so new TMNF runs on the default config get no
  intrinsic reward and build no curiosity network. Experiment directories continued with `main.py`
  keep their own `reward_config.yaml`. Re-running or resuming a grid search rewrites each
  experiment's reward config from the master plus the grid file, so it picks up the new default
  unless the grid pins `curiosity_type`; best rewards and SB3 replay buffers saved with curiosity on
  are then not comparable with new ones. `icm` and `rnd` still work when set explicitly.
- **Behaviour change (TMNF observation scales, #595):** existing TMNF champions and SB3 checkpoints
  were trained with the steering-rate input scaled to near zero; they will act differently and should
  be retrained. The `turning_rate` scale goes from 65536 to 1 (the game reports it in [-1, 1]), and
  the lateral lookahead offsets from a flat 5 m to `max(5, step - 5)` m (5, 20 and 45 m for the
  default points; on the shipped tracks the old scale gave values up to 17). Feature names, order and
  dimension are unchanged, so weight files still load without any error or warning. Q-table keys, SB3
  replay buffers, saved optimiser state and the curiosity reward also depend on the scales, so do not resume an older TMNF
  run: start under a new experiment name (`--re-initialize` keeps SB3 checkpoints). To tell runs apart, check `code_version` in `experiment_data.json`.
  For the tabular policies more than the keys change: `_discretize_obs` clips at 3x the scale, so
  with the default 3 bins the far-lookahead offsets (25 and 50 points) fall only in the two sign
  bins on recorded data, and a Q-table no longer sees how sharp a curve is at those distances
  (acceptable for these baseline policies).
- **Behaviour change (TMNF):** faster laps are now worth noticeably more (#576). The master
  `finish_time_weight` goes from -5.0 to -50.0 (1% of `finish_bonus` per second), and `par_time_s`
  now defaults to `null`, which takes the track's `default_par_time_s` from `tracks/registry.yaml`
  instead of 60 s everywhere. The registry par of `a03` drops from 60 s to 30 s, which at weight
  -50 lowers the reward of an `a03` finish by 1500 (for laps up to 80 s; less above that, and
  nothing from 110 s, where both pars hit the clip). The finish-time penalty is clipped at half of `finish_bonus`. The
  TMNF grid-search configs use the new weight and no longer pin `par_time_s`. Rewards of finished
  laps are not comparable with earlier runs. The resolved par is written into the experiment's
  `reward_config.yaml`. Existing experiment directories continued with `main.py` keep their copied
  60.0 / -5.0; re-running or resuming a grid search (local or distributed) rewrites their reward
  config with the new values unless the grid file pins both keys.

### Added

- SC2 reward key `beacon_distance_weight` (default 0): training-only, potential-based reward for closing
  in on the `MoveToBeacon` beacon. The benchmark score stays the native minigame score (#583).
- `training_params.common_episode_seeds` / `episode_seed_base` (default off): genetic and CMA-ES loops play
  every candidate of a generation, and the champion, on the same episodes, new each generation; works with
  `n_workers > 1`. SC2 minigames only (`SC2Env.set_episode_seed`). `long_cmaes_mtb.yaml` and
  `long_genetic_mtb.yaml` enable both, so a run of the earlier configs continued with these changes its
  fitness function (#583). With it on, `sc2_genetic` turns `adaptive_mutation` off.
- Headless TMNF can train the SB3 policies (#575): `scripts/tmnf_headless/install.sh --sb3` adds CPU
  `torch` 2.13.0 and Stable-Baselines3 to the Wine Python. Only `sac` has been tried, at 20 to 30
  env steps per second on 4 shared cores. Headless commands now run with `OMP_NUM_THREADS=1` unless set.
- `scripts/long_run.py --runner <command>` starts the trainer through another command, so long
  headless TMNF runs work: `--runner scripts/tmnf_headless/run.sh`. `run.sh` now passes the
  run-budget variables into Wine, lets the trainer save on SIGINT/SIGTERM
  (`long_run.py --stop-wait`, or `TMNF_STOP_WAIT` on its own), and refuses a `TMNF_ROOT` that is
  in use. No training is restarted once `--max-minutes` has passed, a second Ctrl+C/SIGTERM no
  longer cuts a stop short, `STATUS.md` counts relaunches, and a chunk that overran without
  finishing an iteration is `failed`. Runbook: `docs/long_runs.md`. (#574)
- SC2 `sc2_genetic` / `sc2_cmaes`: `policy_params.fn_subset` (preset `minigame_move` or a list)
  restricts the function-id head, cutting a minigame policy from 1,770 to 90 parameters (#578).
  Default unchanged. Weights or CMA-ES state that do not match the configured subset fail to load.
  `long_cmaes_mtb.yaml` and `long_genetic_mtb.yaml` use it (CMA-ES: population 32, 625 generations,
  σ₀ 1.0), so a run started from the old `long_*_mtb` configs cannot be resumed with the new ones.
- SC2 minigame benchmark tooling (#486): `python -m games.sc2.benchmark score|report` scores saved
  champions headless and tabulates them against published scores
  (`games/sc2/config/benchmark_references.yaml`), and `gs_minigame_benchmark_cmaes.yaml` adds a
  `sc2_cmaes` sweep next to the `sc2_genetic` one, plus four single-run `long_*.yaml` configs.
  Full-length results are still to be run.

### Fixed

- TMNF: after `give_up()`, a race clock equal to the one on the restart tick only counts as the new
  race when it is zero or negative, so a clock standing still no longer starts an episode on the old
  race (#594).
- TMNF: the wait for a restart is now 1500 game ticks instead of 300, because `give_up()` was seen
  to take effect up to 500 ticks late on the headless game (#598). When it runs out, the client calls
  `give_up()` again instead of starting the episode on the old race.
- TMNF: while waiting for a restart the client releases throttle and steering, and releases the brake
  once the car has stopped, so the car no longer rolls backwards (#600).
- **Behaviour change (TMNF):** curiosity now trains on observations divided by the `ObsSpec` scales
  (#575). On raw values the default ICM module diverged to NaN, which crashed `sac`; the cause is
  the metre offsets (lateral, vertical, lookahead: up to about 40 m in recorded A03 driving).
  `curiosity_type: icm` with weight 0.01 was the shipped default at the time (off since #603), so this
  changed the reward of every TMNF policy on the default config, on Windows too. Replaying 2,000 recorded steps (seed 42), the
  weighted ICM reward before `n_ticks` went from non-finite at step 1143 (about 1e40 by then) to a
  total of about 19; RND went from 281 to 11. Rewards, saved best scores and SAC/TD3 replay buffers
  from earlier runs with curiosity on are not comparable with new ones. `curiosity_type: "none"`
  removes the term.
- TMNF: after a lap auto-respawn the car is projected from the start of the centreline again (#586).
  The search hint stayed at the end of the track, so lap 2 reported wrong progress and offset (hard
  crash on a01 and a03, false finishes on a05). The same applies to a `give_up()` that takes effect
  late.
- TMNF: a `give_up()` that takes effect late no longer starts the new episode on states of the old
  race, which counted a finish (with its bonus) at the start when the car had stopped past the line
  (#587). The game client now waits for the race clock to go back.
- TMNF: with auto-respawn, a lap's finish (bonus, finish-time reward, lap time, lap count) is no
  longer lost when the training loop reads it two or more game ticks late (#577). The game client
  now holds the respawn back until the finish state has been read.
- TMNF: the default track `a03_centerline` (and the other `aNN_centerline` names) finds the shipped `tracks/aNN.npy` again.
- TMNF: `games/tmnf/env.py` imports the LIDAR dependencies only when `n_lidar_rays > 0`.
- `setup_and_run.ps1`: download TMInterface 1.4.3 from donadigo.com (the GitHub URL is a 404), verify its SHA-256, and pass NSIS silent-install flags.
- TMNF, on Windows too: waiting for a new episode is no longer unlimited (#559). A race must be running within 10 minutes of the start; after that, a game that is frozen or left paused ends the run after about 3 minutes.
- PySC2 4.0 now imports on Python 3.11+ (`games/sc2/pysc2_compat.py`); before, every SC2 run on
  the project's supported Python failed at the first `reset()`.
- SC2 `MoveToBeacon` / `CollectMineralShards` observations now include the beacon and mineral
  shards. They are neutral units and only enemy pixels were counted, so policies could not see the
  target. Champions trained on these two maps before this change still load, but their weights on
  those dims were never trained: retrain them.
- `sc2_cmaes` with `n_workers > 1` no longer crashes with "Cannot select template policy".
- SC2: the PySC2 `available_actions` filter is now applied on real installs (#581). Four unknown
  function names (`Train_Viking_quick`, `Train_Ravager_quick`, `Train_BroodLord_quick`,
  `Train_Lurker_quick`) left the whole id map empty; unknown names are now logged once and masked out
  (those four are mapped, see the next entry).
  Behaviour change for real-SC2 runs, mainly with the full 116-function head: policies and the
  random-exploration phase are no longer offered actions the current selection cannot run (actions
  that still need a `select_*` stay offered and are queued as before, unless any unit would do and
  there is none to select). The `rich` preset's `available_fn_*` inputs, always 0 until now, are
  filled in: existing `rich` champions still load but may behave differently, so retrain them.
  `function_call_to_action` no longer returns `None` for every call; SC2 replay behaviour cloning
  still does not run on a real install (#592).
- SC2 action-filter follow-ups (#593):
  - With a warm-up, `on_episode_start` now gets the info of the last warm-up step instead of the
    `reset()` info, so after a minigame restart the first action is no longer limited to
    `no_op` / `select_*`.
  - fn_idx 38, 100, 106 and 109 now run `Train_VikingFighter_quick`, `Morph_Ravager_quick`,
    `Morph_BroodLord_quick` (same as 115) and `Morph_Lurker_quick`. Indices are unchanged.
  - The tech tree calls the Lurker Den `LurkerDen`, as PySC2 does (was `LurkerDenMP`), so it is
    recognised when owned and fn_idx 109 is offered.
  - Actions that need a `select_*` the resolver cannot make (mostly `Train_*` with no producer on
    screen) are no longer offered; they could only run as `no_op`. Existing champions still load
    but may behave differently on full games.
- TMNF: `games.tmnf.tools.build_centerline` no longer crashes when it adds the track to the registry
  (#588). It now writes `games/tmnf/tracks/registry.yaml` from any directory, and rebuilding a
  registered track keeps its `default_par_time_s`.

### Changed

- CMA-ES `trainer_state.npz` is much smaller: only the upper triangle of the covariance matrix is
  stored, compressed, and the eigendecomposition is recomputed on load. For `sc2_cmaes` on a
  minigame it fits under the long-run harness's default per-file cap, so `--max-file-mb` is no
  longer needed there. Old files still load; code from before this change cannot load new ones.
  (#571)
- **Behaviour change for existing TMNF configs:** the episode limit and the reward's finish-time
  term now use the game's race clock instead of wall-clock time, so they no longer depend on
  `speed` or on the machine reaching it. Rewards are not comparable with earlier runs. The
  finish-time term now sees the lap's real time (at `speed: 10` it saw about a tenth of it), so
  with `par_time_s: 60` and `finish_time_weight: -5.0` the bonus for a fast lap is much smaller
  and a lap slower than par is now penalised. The start countdown no longer counts towards
  `in_game_episode_s`. A frozen game ends the episode after 60 s (`termination_reason:
  watchdog`). (#567)

### Added
- TMNF runs headless on Linux under Wine (#559): `scripts/tmnf_headless/install.sh` and `run.sh`; findings in `docs/research/tmnf-headless-linux.md`.

- `scripts/long_run.py`: run a long training run in bounded chunks on a throwaway machine. It
  restores the experiment from a `runs/<run-name>` git branch, trains for a wall-clock or
  iteration budget, snapshots with a `STATUS.md`, and resumes on the next call. Runbook:
  `docs/long_runs.md`. (#558)
- Policy weight and trainer-state files are now written atomically (temp file, then rename), and
  an off-policy SB3 run resumed with an empty replay buffer collects `learning_starts` steps
  before updating again. (#558)
- TMNF mega-replay tools: `games.tmnf.tools.mega_replay` merges many single-ghost replays of one
  map into one `.Replay.Gbx` with cars coloured red (early training) to green (late), plus the
  skin pack; `games.tmnf.tools.ghost_batch` prepares TMInterface 2.2+ files to save those ghost
  replays (untested against the game). Loading in TMNF is unverified. See
  `docs/research/tmnf-mega-replay.md`. (#562)
- TMNF episode recording for ghost replays, off by default (`record_episodes` in
  `training_params.yaml`): TMInterface input scripts, episode metadata and an optional
  position/orientation trace, with sampling and a disk cap. Format and reader API in
  `docs/tmnf_recording_format.md`. (#561)
- TMNF long-run analytics (#560): summary dashboard, windowed learning curves (vs episodes and
  env steps), track-progress heatmap, termination-reason share, finish rate and personal bests,
  red-to-green trajectory overlay, early vs late speed map and a `summary.md`, all aggregated so
  image size does not grow with run length; works through `redo_analytics.py`.
- SB3 runs now record progress, finish time, lap count, lateral offset, reward components,
  canonical score and a bounded sample (about 400) of trajectories; TMNF step info carries
  `speed_ms`. (#560)
- TMNF records lap times in race-clock seconds (`finish_time_s`), including laps driven before an
  auto-respawn, and counts lapped episodes as finished in the canonical score; the TMNF report
  converts older wall-clock finish times using `speed`. (#560)

### Changed

- TMNF runs with more than 1000 greedy sims write only the aggregated plots: the per-sim plots
  and per-sim table in `results.md` are omitted. (#560)
- The version now comes from git tags instead of `pyproject.toml` / `framework/version.py`
  (`PACKAGE_VERSION` is replaced by `package_version()` plus a static `FALLBACK_VERSION` for
  checkouts without a readable `vX.Y.Z` tag). `code_version()` keeps its format. (#538)
- `auto-version-bump.yml` pushes an annotated tag on each merge to `main` instead of a
  release commit, so `main` can be branch-protected. It does nothing until a first `vX.Y.Z`
  tag exists. A PR that promotes `[Unreleased]` to a newer versioned heading is tagged with that
  version.
- `scripts/release.py` now only prepares the release PR (changelog promotion and
  `FALLBACK_VERSION`); it no longer commits, tags, or edits `pyproject.toml` (placeholder `0.0.0`).
- `update-graph.yml` opens a PR with the regenerated knowledge graph (weekly and on dispatch,
  locked `graphifyy`) instead of pushing to `main`; the graph is no longer refreshed on every
  minor/major merge.


---

## [0.10.12] - 2026-12-19

### Changed

- Lint and types (#540): ruff now also selects the `B`, `UP`, `SIM` and `RUF` families (safe autofixes applied; rules that need per-site review are listed with a reason under `ignore` in `pyproject.toml`), and a `mypy` pre-commit hook (basic mode, pinned, `framework/` and `distributed/` only) runs in the existing pre-commit CI job. The 49 errors present at introduction are baselined per module and error code in `[[tool.mypy.overrides]]`; new kinds of error fail.

---

## [0.10.11] - 2026-12-19

---

## [0.10.10] - 2026-12-18

### Fixed
- Tabular policies (`epsilon_greedy`, `ucb_q`) now bound their Q-table at insert
  time: new `policy_params.max_states` (default 500000) evicts the least-recently-used state
  (from `_q_table`, `_n_sa` and `_n_s`) and logs a WARNING once when the cap is
  first hit. The table is always saved; the old "warn and skip the save" path is
  gone (SC2 behaviour-cloning seeding uses the same capped insert), and a loaded table larger than the cap is trimmed with a warning (#536).

---

## [0.10.9] - 2026-12-18

### Changed

- CI (#540): jobs install from `poetry.lock` (new composite action `.github/actions/setup-poetry`, Poetry cache keyed on the lockfile) instead of unpinned `pip install`; the SB3 jobs still install CPU torch and SB3 with pip, pinned to the versions the lock resolves on Python 3.11 (torch 2.11.0, SB3 2.8.0), to avoid the CUDA wheels. Actions are pinned to commit SHAs, `tests.yml` and `integration-tests.yml` get top-level `permissions: contents: read`, per-job `timeout-minutes`, and PR-only cancel-in-progress concurrency (runs on `main` are never cancelled). Added `.github/dependabot.yml` (`github-actions` and `pip`) and bumped the pre-commit ruff to v0.17.8 (Python files only). SC2 and MineRL integration jobs keep their pip installs (Python 3.10 / legacy gym chain).

---

## [0.10.8] - 2026-12-18

---

## [0.10.7] - 2026-12-18

### Fixed

- Distributed grid search robustness (issue #535): workers now report a failed `train_rl()` with a new `POST /fail`, and the coordinator gives up on a combo after `--max-attempts` dispatches (default 3, also `distribute.max_attempts`; counts heartbeat time-outs too) so `wait_for_all()` can return instead of re-queueing forever. Failed combos are logged and shown as `failed` in `/status` and the monitor. `POST /result` is retried with exponential backoff (`--post-retries`, default 5); an undeliverable result is kept in `experiments/_distributed_pending/` and re-posted instead of being retrained. A `401` or `403` now makes the worker exit non-zero instead of retrying forever. A result arriving for a combo that was re-queued removes the queued copy.

---

## [0.10.6] - 2026-12-18

### Changed

- Dependencies (#537): `pyproject.toml` is renamed from the stale `espenhk/tmnf-ai` to `gamer-ai` with an updated description. The `tmnf` Poetry group is now optional (`poetry install --with tmnf`, as `setup_and_run.ps1` already does) and `mss`, `pywin32` and `tminterface` carry `sys_platform == 'win32'` markers, so a plain `poetry install` works on Linux. `graphifyy` moved from the core dependencies to a new optional `docs` group (CI installs it with pip), and the duplicate `stable-baselines3` was dropped from `tmnf` (use `--with deep_rl` for SB3 policies). `poetry.lock` regenerated with Poetry 2.3.3; only group/marker metadata and the content hash changed.
- CI (#533): `tests.yml` also runs on push to `main` (every job forced on), and the generic `framework` job is now a real catch-all: it runs for every PR change except `graphify-out/`, `infrastructure/`, `plans/` and `LICENSE` (markdown is not ignored; tests read it), so an unmapped path runs everything. Stale path-filter entries (`policies.py`, root `analytics.py`, `rl/**`, `config/**`, `clients/**`, `tracks/**`) were removed, `test-gym-classic` installs `gymnasium[box2d]` so the LunarLander tests run, and `test_ci_coverage.py` now guards job gating, per-game coverage and dead filter entries.

---

## [0.10.5] - 2026-12-18

### Changed

- `CLAUDE.md` cut from about 1,430 to about 400 lines and corrected (#539): the repository structure block no longer lists nonexistent root paths (`policies.py`, `clients/`, `tracks/`, `replays/`, `runs/`; the last three live under `games/tmnf/`), CarRacing is `CarRacing-v3` (also fixed in `README.md` and `games/car_racing/README.md`), and `experiments/` is described as git-ignored runtime output. Moved verbatim, with pointers left in `CLAUDE.md`: policy tables, selection/sizing guides and per-policy hyperparameters to `docs/policies/` (`README.md`, `hyperparameters.md`); the StarCraft 2 section and the TMNF config / RL environment / LIDAR / threading sections to a "Framework reference" section at the end of `games/sc2/README.md` and `games/tmnf/README.md`; grid search, distributed training + infrastructure, analytics and versioning/releases to `docs/grid_search.md`, `docs/distributed.md`, `docs/analytics.md` and `docs/releases.md`. `tests/test_policy_docs.py` now reads the policy docs instead of `CLAUDE.md`. Removed the backward-compat shims `rl/` (`rl.env`, `rl.reward`, `rl.main`) and root `analytics.py`; import from `games.tmnf.env` / `games.tmnf.reward` / `framework.analytics`, and use `python main.py` instead of `python -m rl.main`. `tests/test_reward.py` imports `games.tmnf.reward`.

---

## [0.10.4] - 2026-12-18

### Security
- Tabular policies (`epsilon_greedy`, `ucb_q`) now persist their Q-table as
  `*_qtable.npz` (loaded with `allow_pickle=False`) instead of `*_qtable.pkl`;
  no `pickle.load` remains on the framework policy resume path (#532).
  **Breaking:** legacy `.pkl` Q-tables are no longer read. Convert trusted
  ones once with `python scripts/migrate_qtable_pkl.py <file>.pkl`.
  `*.pkl` is now git-ignored. SB3 `*_sb3_replay_buffer.pkl` / checkpoints are
  SB3's own format: only resume from checkpoints you trust.

---

## [0.10.3] - 2026-12-18

### Security

- `infrastructure/auth`: federated credential now targets `espenhk/gamer-ai` (main branch only); the `pull_request` and feature-branch credentials, the client-secret password and the Graph `Application.ReadWrite.All` permission are removed; `Contributor` is scoped to the project resource group (now created by this stage, looked up by `environment/`) instead of the subscription. Tag values moved to a `common_tags` variable supplied from an untracked tfvars; `repo_url` default fixed. Existing deployments need a state move, see `infrastructure/README.md`. Not applied.

---

## [0.10.2] - 2026-12-18

### Changed

- Untracked the ~1.7 GB of experiment artefacts that were committed under `experiments/` despite being git-ignored. Files stay on disk for anyone with a local copy; existing history is unchanged (reclaiming its space needs a history rewrite, tracked separately).

---

## [0.10.1] - 2026-12-18

### Added

- CI: new `test-sb3` job in `tests.yml` installs CPU-only torch plus
  `stable-baselines3` / `sb3-contrib` (versions from `poetry.lock`) and runs
  `tests/test_sb3_policies.py` and `tests/test_game_analytics_wiring.py`, so
  the SB3-backed policies are exercised in CI for the first time (previously
  skipped by `importorskip`). Gated by an `sb3` path filter in
  `detect-changes` (`framework/**`, the two test files, `pyproject.toml`,
  `poetry.lock`, the workflow); `tests/test_ci_coverage.py` now registers the file under
  `DEP_INSTALLED_BY` (`ALWAYS_SKIPPED` is empty).

### Changed

- Docs: `README.md`, `CONTRIBUTING.md` and `CLAUDE.md` no longer state a
  number of supported games (the counts disagreed and went stale with every
  new game); they list the games instead.

- Docs: the `README.md` and `CONTRIBUTING.md` introductions now list Gymnasium
  MuJoCo (`gym_mujoco`), which was missing from both game lists.

- **Behaviour change (CarRacing training):** episodes now end early, as a
  crash, when the car is farther than `crash_threshold_m` (default `25.0`)
  from the nearest centreline point for `off_track_patience_steps` (new key,
  default `25`) consecutive steps. Previously `crash_threshold_m` only fed the
  off-track analytics and a car that left the road kept driving on grass
  until the step cap. `info["termination_reason"]` is `"crash"`. The terminal
  step is charged `remaining_steps x (native_reward_scale * -0.1 +
  step_penalty)` (what idling on the grass to the step cap would cost), so
  crashing early is never the better-scoring choice. Set
  `crash_threshold_m: 0` to switch the feature off entirely (no termination
  and the off-track analytics count nothing; previously a non-positive value
  counted every step as off-track).
  The off-track fraction in the CarRacing report is now bounded by the
  patience window, and its termination row is labelled "Crash (off track /
  left playfield)". New grid-search abbreviation `otps`.

### Fixed

- CI: the Auto Version Bump workflow runs again. It now triggers on the
  `push` a PR merge makes to `main` and looks up the merged PR for that
  commit to read the bump-type checkboxes. It previously used
  `pull_request_target`, which GitHub now blocks by default on public
  repositories, so every run ended in `startup_failure` and no version was
  bumped. Direct pushes with no merged PR are skipped.

- Cold-start probe floor: `_run_probes` measured the probe floor at `probe_s`
  while `_cold_start_search` ran at the full episode length, so the
  "beats the probe floor" early stop compared rewards from different lengths.
  The best probe action is now re-measured once at full length (one extra
  episode, only for `hill_climbing` runs on envs with an adjustable episode
  limit) and that value is the floor (`ExperimentData.probe_floor`, plots).
  The probe-rewards plot now draws its line at the best probe-length bar
  (labelled as the best probe action); the cold-start plot and table label the
  full-length value as the cold-start floor. Runs saved before this change keep a
  probe-length `probe_floor`. Per-action probe results are unchanged; envs without an adjustable limit are
  unaffected.

---

## [0.10.0] - 2026-12-18

### Fixed

- CarRacing no longer claims an adjustable episode length. `CarRacingEnv`
  returned a number from `get_episode_time_limit()` while its setter never
  touched the real step cap (the `TimeLimit` wrapper from `gym.make`), so the
  training loops "ramped" a length that never changed. Since the ramp fix
  re-baselines the best reward at every length change, CarRacing runs were
  throwing away their best reward three times per run for nothing, which made
  `tests/integration/test_convergence_smoke.py` fail about 2 runs in 5. The
  env now inherits the `BaseGameEnv` default (`None`): every episode runs the
  configured length, as it always did in practice, and no re-baselining
  happens.

- `tests/test_beamng_env.py` no longer breaks under pytest 9.2: the stubbed
  `beamng_gym` is now swapped in as a plain namespace instead of patching
  `make` on a `MagicMock` (whose `delattr` on teardown poisoned later tests).
  Unblocks the `test-framework` CI job.

- CI: the `framework` path filter in `.github/workflows/tests.yml` now also
  covers `games/{beamng,car_racing,minerl,_template}/**` and their test files
  (`test_beamng_*`, `test_car_racing_*`, `test_minerl_*`, `test_iracing_*`,
  `test_template_skeleton`), which only run inside `test-framework` and
  previously triggered no test job when changed.

- CI: `tests/test_grid_search.py` and `tests/test_env_termination.py` were run
  by no job (the framework job ignored them as "needs tminterface"). Both now
  run in `test-framework`; `test_env_termination.py` stubs `tminterface`,
  `cv2`, `win32` and `mss` when absent. The `framework` path filter now also
  triggers on `scripts/**`, `games/**`, `tests/**` and the workflow file, so
  script tests (e.g. the supervisor tests in #511) run and any test edit
  triggers a job. `infrastructure/**` (Terraform) stays uncovered.

- New guard `tests/test_ci_coverage.py` fails when a `tests/**/test_*.py` file
  is run by no CI job; see "Registering a new test file" in `tests/README.md`.

- **Grid summary links (#449):** `save_grid_summary` now guards every per-experiment image link (`greedy_best_run`, `weight_evolution`, `reward_trajectory`, `task_metrics`) on file existence, and locates each experiment's `results/` from its recorded `weights_file` directory (`<base>/<suffix>/`, what `grid_search.py` writes) instead of the nonexistent `../<base>__<suffix>/`. `plot_gs_comparison_task_metrics` accepts a `fmt` for custom headline metrics.

- **CarRacing: `lateral_offset_m` and the `lookahead_*_lat` features now measure across-track distance (behaviour-changing).** Since #508 they were projected onto the along-track axis, so `lateral_offset_m` was ~0 anywhere on the road regardless of sideways position and the lookahead `lat` values were forward distances. They are now projected onto the across-track axis `(cos b, sin b)` (positive = right, as documented). The observation layout is unchanged, but its meaning is not: **CarRacing weights, checkpoints and experiments trained since #508 learned from the wrong feature and should be retrained** (no compatibility switch). `yaw_error` and the other features were already correct.

- Greedy training loops no longer compare rewards measured at different
  episode lengths. The 25%/50%/75%/100% episode-length ramp used to leave an
  early short-episode best reward (or champion) as the bar for later, longer
  episodes, so the best-reward bookkeeping, saved weights and patience counters
  could be wrong for any reward shape that scales with length. Hill-climbing /
  neural-net loops now re-score the incumbent for one episode whenever the
  length changes (one extra episode per ramp step, plus one at sim 1 when a
  cold-start baseline exists); genetic, CMA-ES and LSTM / CNN loops re-score
  the champion (`eval_episodes` episodes, one evaluator call on the parallel
  path) at each ramp step, so a worse offspring cannot replace it; Q-learning
  loops reset their best-reward baseline (no extra episodes). Probe /
  cold-start phases still compare mixed lengths (known follow-up).
  No change when the env has no adjustable episode limit.

- `main.py --game minerl` was rejected by argparse (`minerl` was missing from the
  `--game` choices) even though the adapter is registered. `--game` choices are now
  derived from `GAME_ADAPTERS` so they cannot drift.

- `MineRLEnv` now falls back to the legacy `gym` registry (and normalises its
  `reset()` / 4-tuple `step()`), because `minerl` 0.4.x registers its
  environments there rather than in Gymnasium.

- **`policy_type: cnn` was only registered after `games.sc2` had been imported**, so it could not be resolved for any non-SC2 game even though `CNNEvolutionPolicy.compatible_with` allows them. `framework.policies` now imports `framework.cnn_policy` at load time (like `alphazero` / `sb3_policies`).

### Changed

- **Breaking (Python API, #444):** the eight game-specific fields on
  `GreedySimResult` (`action_counts`, `obs_averages`, `xy_hist`,
  `skipped_frames`, `supply_capped_fraction`, `build_order`,
  `army_count_series`, `resource_series`) moved into a single
  `GreedySimResult.game_extras` dict (read with `result.extra("<key>")`).
  `slim()` still drops the bulky entries. Saved `experiment_data.json` files
  that carry the old top-level fields still load — they are folded into
  `game_extras` on read; newly written files use the nested shape.

- **Single-run report no longer hardcodes racing columns (#443):** new
  `framework.analytics.GameAnalytics` declaration (greedy-table columns +
  headline task metric/label/formatter) passed to `_greedy_table_md`,
  `_task_metrics_table_md` and `save_grid_summary(analytics=...)`. Games that
  declare nothing render exactly the previous racing report (Progress /
  Finish Time / Mean abs lat). SC2 (win rate), Atari (episode return) and
  MineRL now show a `Steps` column (Atari also gets a `save_grid_summary` ranked by episode return) instead of the always-empty racing ones.

- **Per-game analytics capability flags (#445):** `GameAnalytics` gained
  `supports_throttle`, `supports_path` and `supports_finish_time` (all default
  `True`; games that declare nothing and `analytics=None` callers produce
  byte-identical output). Gated outputs: `save_grid_summary` drops the Finish
  Rate / Best Finish Time columns and rows (finish time) and the Accel %
  column and row (throttle) from `summary.md`; `plot_task_metrics` and the
  racing rows of `_task_metrics_table_md` honour finish time; the TMNF
  probe-path / best-run path panel honour path; the TMNF/TORCS throttle trace
  and accel/brake distribution plots honour throttle (helpers take an optional
  `analytics` argument). SC2, Atari and MineRL declare all three `False`, so
  their grid `summary.md` no longer shows racing finish/accel columns;
  MineRL gained a `save_grid_summary` wrapper to forward its declaration.
  `supports_path` is only consumed by TMNF helpers for now. The unused
  `games.sc2.analytics.SUPPORTS_THROTTLE` / `SUPPORTS_PATH` constants were
  removed in favour of `SC2_ANALYTICS.supports_*` (a minor API removal; no
  change to configs, weight files or experiment data).

- **CarRacing analytics (#461):** `games/car_racing/analytics.py` defines `CAR_RACING_ANALYTICS` (episode-return headline, `supports_path`/`supports_finish_time` off), passed to the shared helpers, plus a `save_grid_summary` wrapper. `CarRacingEnv` now counts steps whose Euclidean distance to the nearest centreline point exceeds `crash_threshold_m` and reports `off_track_step_fraction` / `ever_off_track` (new `GreedySimResult.game_extras` keys; analytics only, episodes are not terminated). The report gains an off-track table and an honestly labelled termination breakdown. The framework grid summary links `greedy_weight_evolution.png` only when that file exists.

- **Analytics declarations for beamng, iracing, assetto_corsa, atari, rocket_league (#449):** each game defines a module-level `*_ANALYTICS` (`GameAnalytics`) passed to every shared table/plot helper, has a `save_grid_summary` wrapper forwarding it, and guards `results.md` image links on file existence. iRacing ranks by best lap time (improvement is a secondary row), Rocket League by win rate over recorded results (sims without a `termination_reason` are "not recorded", not draws) (throttle/path/finish-time off) with a goals table and a new `rl_position_heatmap.png`; BeamNG/iRacing turn path panels off (no world position), Assetto Corsa keeps all. Atari episode returns now use the un-clipped native score (scalar `game_extras["native_return"]` via `episode_native_return`, kept by `slim()`; falls back to shaped reward when absent). The SB3 loop now records `game_extras` and `termination_reason` per episode. Rocket League env reports a fixed 10x8 `episode_xy_hist` grid on terminal steps (reset each episode).

- The SB3 training loop (`framework/sb3_support.py`) now copies
  `info["termination_reason"]` from each episode's terminal step into
  `GreedySimResult.termination_reason` (previously always `None`), so games
  that classify terminal steps (gym_mujoco: crash = fell / timeout) get
  outcome plots under SB3 policies. No effect on games that do not set it.

- `infrastructure/environment/run_supervised.ps1` is now a thin wrapper over
  `scripts/run_supervised.py` (supervises the SAC grid config by default) and
  gains `-AlertWebhookUrl` and `-DeallocateOnComplete`.

### Added

- **New game: `gym_classic`** (issue #216, PR 1 of 2) — Gymnasium classic
  control: `CartPole-v1`, `MountainCar-v0`, `Acrobot-v1`, `Pendulum-v1` and
  `LunarLander-v3`, selected with `map_name` in
  `games/gym_classic/config/training_params.yaml`. Pure Python, no game
  binary (LunarLander additionally needs `gymnasium[box2d]`). Smoke test:
  `python main.py smoke --game gym_classic --no-interrupt`. New reward keys
  `native_reward_scale`, `step_penalty`, `finish_bonus`, `crash_penalty`;
  new training keys `map_name`, `max_episode_steps`, `discrete_levels`,
  `render_mode`; grid templates `gs_genetic.yaml`, `gs_cmaes.yaml`,
  `gs_neural_dqn.yaml`. Registered in `GAME_ADAPTERS`, the `--game` choices
  of `main.py`, CI (`tests.yml` change filter + job, `integration-tests.yml`
  `gym-classic` job) and the new optional Poetry group `gym_classic`
  (`gymnasium[classic-control]`, render-only). `alphazero_mcts` is gated off
  (no `clone()` on the wrapper).

- Fixed `redo_analytics.py`: `--game` choices now come from the adapter
  registry (so `gym_classic`, `atari`, `minerl`, `iracing`, `rocket_league`
  are accepted), and game auto-detection now uses the `experiments/<game>/`
  path component (or the recorded weights path) before key sniffing; a
  `map_name` key alone no longer routes an experiment to the SC2 report.
  `distributed/worker.py --game` choices likewise follow the registry.

- `framework/gym_support.py` — shared plumbing for Gymnasium-backed games
  (`obs_spec_from_box_space`, `GymActionCodec`, `GymRewardConfig` /
  `GymRewardCalculator`, `GymnasiumEnv`), documented in
  `docs/framework/gym_support.md`, so a second Gymnasium family (the planned
  `gym_mujoco`) can reuse it instead of copying `games/gym_classic/`.

- **New game: `gym_mujoco`** (issue #216, PR 2 of 2; stacked on the `gym_classic`
  PR) — Gymnasium MuJoCo locomotion: `Hopper-v5`, `HalfCheetah-v5`,
  `Walker2d-v5`, `Ant-v5` and `Humanoid-v5`, selected with `map_name` in
  `games/gym_mujoco/config/training_params.yaml`. Needs `gymnasium[mujoco]`
  (new optional Poetry group `gym_mujoco`; the `mujoco` wheel is on PyPI, no
  licence) and, for the policies, `deep_rl`. Per-env observation tables with
  documented dimension names and hand-chosen scales for the unbounded
  features. Only the SB3 continuous-control policies (`sac`, `td3`, `ppo`,
  `a2c`, `recurrent_ppo`) can drive the 3-17 continuous action dims; the
  policies that threshold every head after the first to {0, 1}
  (`hill_climbing`, `neural_net`, `genetic`, `cmaes`, `lstm`) are gated off
  with a clear error, and `alphazero_mcts` is gated off (no `clone()`). The
  table-based policies (`neural_dqn`, `reinforce`, `qr_dqn`, `epsilon_greedy`,
  `ucb_q`) are not gated but run on a coarse `discrete_actions` table and are
  not recommended. `register_continuous_action_incompatible` gained an
  optional `only=` set so a game can gate just some policy types. The master
  config bounds the off-policy `buffer_size` (100 000), and MuJoCo's C-level
  warnings are routed to `logging` instead of `MUJOCO_LOG.TXT`. Smoke test:
  `python main.py smoke --game gym_mujoco --no-interrupt`. Reward keys
  `native_reward_scale`, `step_penalty`, `finish_bonus`, `crash_penalty`
  (`crash_penalty` fires when the robot falls); grid templates `gs_sac.yaml`,
  `gs_ppo.yaml`. Registered in `GAME_ADAPTERS`, the `--game` choices of
  `main.py`, CI (`tests.yml` change filter + job, `integration-tests.yml`
  `gym-mujoco` job).

- `scripts/run_supervised.py` (#489): cross-platform crash-restart supervisor
  for long single runs (`--grid-config <single-combo yaml>` or a `main.py`
  experiment name) — runs locally with no VM, optional webhook/log alert on
  completion, give-up and deallocate failure, crash-loop guard (gives up after
  consecutive fast failures, exponential backoff), `RUN_COMPLETE` marker, opt-in
  `--stall-timeout-s` stale-checkpoint alert, and
  optional `--deallocate-azure-vm` self-stop to end cloud billing. Env var
  `GAMER_AI_ALERT_WEBHOOK` sets the default webhook.

- Terraform: opt-in `enable_self_deallocate` variable (default `false`) with one
  resource-group custom role (read + deallocate only) assigned per VM so a
  worker VM can deallocate itself. Nothing is provisioned
  by this change.

- `games/sc2/config/gs_minigame_benchmark.yaml` (issue #486): ready-to-run `sc2_genetic` grid search over `MoveToBeacon` and `CollectMineralShards` (16 combos per map, 144,000 episodes total) with a raw-PySC2-score reward (`score_weight: 1.0`, all shaping zeroed) for comparison against the published DeepMind / Reaver minigame scores. Documented in `games/sc2/README.md` ("Minigame benchmark"); `tests/test_sc2_minigame_benchmark_config.py` checks the expansion. Not yet run — needs the SC2 binary; the results table in the README is left unfilled.

- `.claude/agents/issue-coder.md` and `.claude/agents/pr-reviewer.md`: Claude Code subagent definitions for the issue-to-PR workflow (one coder per issue that audits the issue against `main`, implements the gaps, opens a draft PR and addresses review threads; one reviewer per PR that posts an explicit APPROVED / CHANGES REQUESTED verdict with inline threads). `.gitignore` now tracks `.claude/agents/` while still ignoring the rest of `.claude/`.

- CI: `minerl-smoke` job in `integration-tests.yml` (Java 8 via `actions/setup-java`,
  `MINERL_HEADLESS=1`, Linux only, path-filtered on `games/minerl/**`, `framework/**`, `main.py` and the workflow file, so the ~5 minute job runs on most framework PRs; it also runs on pushes to `main` with the same filter, the other jobs do not). Runs a 5 s
  smoke episode green. The minerl 0.4.4 sdist is pinned by sha256 and patched to
  resolve MixinGradle from `repo.spongepowered.org` (an unpinnable `-SNAPSHOT`;
  the job has read-only permissions and no persisted credentials). Needs
  `xvfb` and `x11-xserver-utils` (xrandr).

- **ViZDoom pixel-observation game** (`--game vizdoom`, issue #454): new `games/vizdoom/` package wrapping the headless MIT-licensed `vizdoom` engine (bundled freedoom-based scenarios such as `basic`; `poetry install --with vizdoom`). Observation is a `{"flat", "spatial"}` dict — a bounded stack (`frame_stack`, default 4) of downsampled grayscale frames plus the scenario's game variables; actions are a `Discrete(N)` table of button combinations (`action_mode: combinations | single`); reward knobs `native_reward_scale`, `clip_sign`, `step_penalty`, `terminal_bonus`, `death_penalty`. Includes README (`## Rewards` table), master configs, a `cnn_discrete` grid-search template, analytics, unit tests (mocked engine), a real-engine integration test + `vizdoom` job in `integration-tests.yml`, and a `test-vizdoom` job in `tests.yml`.

- **`cnn_discrete` policy** (`framework/cnn_policy.py`): the framework CNN/ES policy with an argmax head over the game's `discrete_actions`, for `Discrete(N)` games with pixel observations. The existing Box-action `cnn` policy emits `tanh` outputs and cannot drive a Discrete game.

---

## [0.9.15] - 2026-07-29

### Added

- CarRacing observation vector now includes track-relative perception
  features (`lateral_offset_m`, `yaw_error_rad`, `track_progress`, and a
  configurable lookahead schedule of upcoming curvature), mirroring TMNF's
  `obs_spec.py` pattern. Previously the compact feature vector only
  described the car's own physics state, with no signal about where the
  track goes — this builds on the `CarRacingEnv._build_obs()` all-zero fix
  from `v0.9.14` below, extending the now-real physics observation with
  actual track perception so the agent can anticipate turns, not just react.
  New config keys `n_lookahead_points` / `lookahead_step_spacing` in
  `games/car_racing/config/training_params.yaml` (both optional).

---

## [0.9.14] - 2026-07-29

- Fixed `games/car_racing/config/gs_sac.yaml` (issue #482 SAC validation
  run): the shipped grid config was missing `n_sims` / `in_game_episode_s`,
  so `grid_search.py` failed with `KeyError: 'n_sims'` before training could
  start. Added the same defaults used by the other `gs_*.yaml` templates.
- **Fixed a severe bug in `CarRacingEnv`: `reset()`/`step()` always returned
  a constant all-zero observation vector.** `_build_obs()` was an unwired
  stub — the documented 9-feature observation (speed, angular velocity, 4
  wheel angular velocities, steer/gas/brake) was never actually computed, so
  every CarRacing policy (including the #482 SAC validation run) was
  training completely blind to the car's state. This explains why a 500K-
  timestep SAC run showed no learning trend at all (mean reward flat at
  ~-124 across the entire run). Now reads real per-step values off the
  Box2D `car` object. Added
  `test_obs_reflects_car_state_not_constant_zero` (integration) to guard
  against this regressing silently again — the existing convergence-smoke
  test didn't catch it because tabular Q-learning over a constant,
  binned observation degrades to a stateless bandit and can still clear the
  reward threshold.
- **Fixed SB3 policies (`ppo`, `sac`, `td3`, `a2c`, `qr_dqn`,
  `recurrent_ppo`) training on raw, unnormalised observations.** The
  numpy-native policies (`WeightedLinearPolicy` and friends) each divide by
  `ObsSpec.scales` before using an observation; the SB3 loop
  (`framework/sb3_support.py::run_sb3_loop`) never applied that same
  convention, so SB3 policies saw features spanning wildly different raw
  magnitudes (e.g. CarRacing's wheel angular velocity growing into the
  hundreds alongside a steer/gas/brake triplet in [-1, 1]) — a classic cause
  of unstable, noisy, non-converging learning that looks like a training bug
  rather than a scaling one. Added `NormalizeObsWrapper`, applied generically
  via the `obs_spec` already threaded through `run_sb3_loop`, so this fixes
  every game/SB3-policy combination, not just CarRacing — including the
  TMNF long-horizon SAC run (issue #489) that shares the same code path.
- **Fixed `--re-initialize` silently discarding an SB3 crash-safe checkpoint
  on resume.** A `*_sb3_checkpoint.zip` exists specifically to be resumed
  after an interruption; `_construct_or_resume()` previously honored
  `--re-initialize` even when one existed, wiping it — a logical
  contradiction, since re-running the same launch command after a
  crash/restart (which may still carry `--re-initialize` from the original
  fresh launch) would silently restart training from zero instead of
  resuming. `--re-initialize` is now ignored (with a logged warning) when a
  checkpoint exists; delete the checkpoint/replay-buffer files directly to
  genuinely discard one. Added
  `test_re_initialize_is_ignored_when_a_checkpoint_exists`.
- Fixed CarRacing's wheel angular-velocity observation scale
  (`games/car_racing/obs_spec.py`, `wheel_N_ang`): `100.0` badly
  undershoots the real range — empirically, full-throttle driving reaches
  wheel angular velocity ~300, so the "normalised" feature was actually
  landing around 3x its intended unit scale rather than the ~1x every other
  feature gets, working against gradient-based policies (SAC) that assume
  roughly comparable feature magnitudes. Raised to `300.0`. Contributed to
  (but was not the primary cause of) the #482 SAC validation run's weak
  learning trend, alongside the too-short 500K-step budget — see the
  updated `games/car_racing/config/gs_sac.yaml` (now `total_timesteps:
  5_000_000`, `buffer_size: 1_000_000` to match).
- Added a `car_racing` Poetry group (`gymnasium[box2d]` — `box2d`, `swig`,
  `pygame`) so the CarRacing extras are installed the same way as every
  other game's deps, instead of the bare `pip install "gymnasium[box2d]"` /
  `poetry add "gymnasium[box2d]"` previously documented outside any group.
  `poetry install --with car_racing` (add `deep_rl` too for SAC/PPO/etc.).
  Updated `pyproject.toml`, `poetry.lock`, `games/car_racing/README.md`,
  `CLAUDE.md`, and `tests/README.md` accordingly.

---

## [0.9.13] - 2026-07-16

---

## [0.9.12] - 2026-07-16

---

## [0.9.11] - 2026-07-16

---

## [0.9.10] - 2026-07-16

### Added
- `no_progress_patience_ticks` / `no_progress_min_ticks` reward-config keys (`games/tmnf/reward.py`, `games/tmnf/env.py`, issue #492): opt-in grace-period crash termination — end the episode after this many consecutive game ticks with no `track_progress` advance, gated by a minimum-ticks floor, alongside (not instead of) the existing instantaneous `crash_threshold_m` check. Disabled by default (`0`); mirrors tmrl's `FAILURE_COUNTDOWN`/`MIN_STEPS`.
- Configurable TMNF lookahead observation (`games/tmnf/obs_spec.py`, issue #493): `training_params.yaml`'s `n_lookahead_points` / `lookahead_step_spacing` now control the number and spacing of lookahead waypoints fed to the policy, instead of the hardcoded 3-point `[10, 25, 50]` schedule. Threaded through `StateData`, `RLClient`, `TMNFEnv`, and `TMNFAdapter.build_game_spec()`; existing weight files auto-migrate via the standard "missing key → 0.0" rule. Leaving both keys unset reproduces the legacy schedule exactly.
- `games/tmnf/config/gs_sac_long_horizon.yaml` (issues #489, #494): ready-to-run single-combo grid-search template for the TMNF long-horizon SAC run — `n_lidar_rays: 16`, `policy_type: sac` with a starting `policy_params` budget, `action_window_ticks: 5` (~20 Hz control rate, matching tmrl/Linesight), and a multi-day-sized `checkpoint_freq`.
- `games/tmnf/config/gs_ablation_centerline.yaml` (issue #491): A/B grid-search template sweeping `centerline_weight` over `[-0.083, 0.0]` (current default vs. progress-only shaping) with everything else held fixed. Not yet run — no TMNF-capable machine available in this repo's automation; see the file header for the comparison this is meant to answer before finalizing #489's config.
- `infrastructure/environment/run_supervised.ps1` + a new "Single-VM unattended long-horizon run" section in `infrastructure/README.md` (issue #489): a crash-restart supervisor script for a single non-distributed Azure VM, looping `main.py --no-interrupt` and resuming from the SB3 checkpoint (issue #488) on every crash. Documentation only in this change — no VM was provisioned and no training was run.

---

## [0.9.9] - 2026-07-16

### Added
- Game-parity completeness check (issue #452): `tests/test_game_parity.py`
  asserts every registered game ships a README with a `## Rewards` table,
  both config masters, ≥1 grid-search template, a non-stub `analytics.py`,
  and the CONTRIBUTING.md minimum test files. Known gaps live in explicit,
  issue-linked exemption sets that fail when they go stale.

---

## [0.9.8] - 2026-07-16

### Added
- Rocket League game-appropriate analytics (issue #466):
  `games/rocket_league/analytics.py` now produces match-result breakdown
  (win/loss/draw from `termination_reason`), ball-touch counts per episode,
  mean boost usage, and ball-pursuit (mean distance / velocity-towards-ball)
  plots instead of the generic racing stubs. The env now reports
  `episode_obs_averages` (boost, dist_to_ball, vel_towards_ball means plus a
  `ball_touches` step count) in terminal-step info to feed the new plots.

---

## [0.9.7] - 2026-07-16

---

## [0.9.6] - 2026-07-16

### Added
- BeamNG game-appropriate analytics (issue #462):
  `games/beamng/analytics.py` now produces airborne-fraction / per-wheel
  ground-contact, mean-speed, centerline-offset distribution, and
  lap-time-vs-`par_time_s` plots, plus the shared racing plots (track
  progress, best-run throttle trace, action distribution, termination
  reasons) reused from `games/torcs/analytics.py`. The BeamNG env now
  reports `episode_obs_averages` (speed, |lateral offset|, wheel contacts,
  airborne indicator) in terminal-step info to feed the new plots.
- Assetto Corsa game-appropriate analytics (issue #464):
  `games/assetto_corsa/analytics.py` now produces wheel-slip (traction), RPM /
  gear usage, centerline-offset distribution, and lap-time-vs-`par_time_s`
  plots, plus the shared racing plots (track progress, best-run throttle
  trace, action distribution, termination reasons) reused from
  `games/torcs/analytics.py`. The AC env now reports `episode_obs_averages`
  (speed, |lateral offset|, RPM, gear, per-wheel slip) in terminal-step info
  to feed the new plots.

---

## [0.9.5] - 2026-07-16

### Added
- Ready-made grid-search templates (`gs_genetic.yaml`, `gs_cmaes.yaml`,
  `gs_hill_climbing.yaml`) for car_racing, beamng and iracing, plus
  `gs_cmaes.yaml` / `gs_hill_climbing.yaml` for assetto_corsa (issue #446).
  All templates are covered by parse/expansion/reward-key-validity tests in
  `tests/test_grid_search.py`.

---

## [0.9.4] - 2026-07-16

### Fixed
- Failing test on `main`: `test_grid_search.py` no longer pins the
  `gs_sc2_neural_net_template.yaml` tuning values (the template had
  intentionally disabled `early_random_action_bonus`); it now validates that
  every `reward_params` key in the template is a real `SC2RewardConfig` field.

---

## [0.9.3] - 2026-07-15

### Added
- CarRacing-appropriate analytics (`games/car_racing/analytics.py`, issue #461): reuses the game-agnostic action-distribution / best-run / termination-reason plots from `games/torcs/analytics.py` (`plot_greedy_action_dist`, `plot_greedy_best_run`, `plot_cold_start_action_dist`, `plot_cold_start_best_run`, `plot_termination_reasons`) and adds two new CarRacing-specific plots: `plot_action_histograms` (gas/brake/steering value histograms over the best greedy run) and `plot_speed_trace` (speed-over-time of the best greedy run). Both new plots are gated on the best sim having a populated `trace` and are silently omitted (no crash, no file) when that data is absent — e.g. for gradient (SB3) policies that don't currently populate a per-episode trace.
- `RunTrace.throttle_state` entries grew from `(accel, brake)` to `(accel, brake, steer)` (`framework/training.py` / `framework/analytics.py`): steer was already computed per-step for the turning-rate counter, just not persisted. Existing consumers (`games/torcs/analytics.py`, `games/tmnf/analytics.py`) only index `[0]`/`[1]` and are unaffected.
- `RunTrace.speed_trace` (`framework/analytics.py`): speed_ms sampled at the same cadence as `pos_x`/`pos_z`, populated only for games whose `info` dict reports `speed_ms` (stays empty otherwise, mirroring the existing `track_progress` gating pattern).
- `games/car_racing/env.py`: populates `info["speed_ms"]` each step from the car's Box2D hull linear-velocity magnitude, feeding the new speed-trace plot.

### Fixed
- `games/car_racing/env.py`: CarRacing-v3 sets `terminated=True` both on finishing the lap and on driving out of the playfield, distinguished only by its own `info["lap_finished"]`. The env previously reported every `terminated` episode as `termination_reason="finish"` and granted the reward config's `finish_bonus` even on an out-of-bounds crash. Now correctly reports `termination_reason="crash"` and withholds `finish_bonus` in that case, enabling a meaningful crash/off-track-rate plot (`termination_reasons.png`) and fixing a latent reward-shaping bug that rewarded crashing.
- `games/car_racing/README.md`: corrected the `crash_threshold_m` row, which claimed the episode terminates when `|lateral_offset_m|` exceeds the threshold — CarRacing-v3 exposes no lateral-offset signal, so this was never true. Documented as reserved/unused, with off-track termination now detected via the env's own out-of-bounds check instead.

---

## [0.9.2] - 2026-07-09

---

## [0.9.1] - 2026-07-09

---

## [0.9.0] - 2026-07-09

### Added
- `docs/research/tmrl-linesight-reward-obs.md` (issue #485): a source-level comparison of `trackmania-rl/tmrl` and Linesight (`pb4git/trackmania_rl_public`)'s reward-function constants, LIDAR/observation encoding, and action-repeat/frame-skip timing against our TMNF `reward_config.yaml` / `obs_spec.py` / `lidar.py` / `action_window_ticks`, linked from `docs/research/competing-projects.md`. Filed four scoped follow-up issues (#491-#494) for the concrete deltas it surfaced.
- `CLAUDE.md`'s Pull requests section: a rule that addressed review-comment threads must get a reply (stating what changed, e.g. the commit SHA) before being marked resolved, instead of being left resolved-and-uncommented or resolved-by-being-outdated. Comments that are *not* acted on must never be marked resolved — explain why in a top-level PR comment and leave the thread unresolved for a human to decide.
- `compute_canonical_score()` (`framework/analytics.py`, issue #481): a
  fixed-weight, `reward_config.yaml`-independent score
  (`1000 * track_progress + 500 * finished - 2 * mean_lateral_offset_m ** 2`)
  so TMNF experiments can be compared on a common ruler regardless of reward
  weights. `RunTrace` gains `track_progress` / `finished` /
  `mean_lateral_offset_m` / `canonical_score` fields (all optional, default
  `None`); `GreedySimResult` gains `canonical_score`. Populated automatically
  in `framework/training._run_episode()` for any game whose env reports
  `track_progress` in its `info` dict. `games/tmnf/analytics.py` adds
  `plot_greedy_canonical()` (per-experiment, wired into `save_tmnf_plots()`)
  and `plot_gs_comparison_canonical_progress()` (cross-experiment, wired into
  the grid summary); `framework/analytics.py` adds
  `plot_gs_comparison_canonical()`, a "Best Canonical" column in
  `save_grid_summary()`, and embeds the canonical comparison chart in
  `summary.md`'s Rankings by Reward section whenever any run has a canonical
  score. `mean_lateral_offset_m` is accumulated generically from per-step
  `info["lateral_offset"]` in `_run_episode()`, so non-TMNF racing envs
  (TORCS, BeamNG, iRacing, Assetto Corsa) get a real offset penalty instead of
  an implicit 0.0; falls back to a pre-aggregated `info["mean_abs_lateral_offset"]`
  when no per-step samples were seen. `distributed/protocol.py` (de)serializes
  the new fields; old `experiment_data.json` files without them still load,
  with the new fields defaulting to `None`.
- `tests/integration/test_convergence_smoke.py` (issue #484): an automated CI regression test that runs a short (~40 s) `epsilon_greedy` training session against the real CarRacing-v3 Box2D env and asserts the best episode reward crosses a conservative, empirically-margined threshold — closing the gap where no test exercised `train_rl()` actually converging on a real env (the kind of regression CHANGELOG issue #157 showed can ship unnoticed). Wired into the `car-racing` job of `.github/workflows/integration-tests.yml`.

---

## [0.8.1] - 2026-07-09

### Added
- `games/car_racing/config/gs_sac.yaml`: a checked-in `sac` grid-search config for CarRacing-v2 (issue #482), giving the game a reproducible SAC preset for validating that the shared training loop converges against CarRacing's published "solved" benchmark (average reward >= 900 over 100 consecutive episodes) before investing more compute in TMNF/SC2 (issue #483).
- `framework.analytics.plot_reward_moving_average` / `_reward_moving_average_md` (issue #482 follow-up): a rolling-mean-reward plot + markdown summary, with an optional "solved threshold" reference line/verdict, so a Gym-style "average reward over N consecutive episodes" benchmark can be read directly off `results.md` instead of eyeballed from the raw per-episode scatter. Wired into `games/car_racing/analytics.py` against CarRacing-v2's published benchmark (900 reward / 100 episodes).

### Fixed
- `framework.analytics._rolling_mean` (PR #487 review): a zero or negative `window` argument previously either raised `ZeroDivisionError` (in `_reward_moving_average_md`) or silently ignored the clamp (in `_rolling_mean`/`plot_reward_moving_average`, since only `0` — not negative values — is falsy in Python). Added a shared `_clamp_window` helper (clamps to `[1, n]`) used consistently by all three, and rewrote `_rolling_mean` from an O(n²) slice-and-sum per element to an O(n) running-sum computation.
- `.github/workflows/integration-tests.yml`'s `sc2` job: the PySC2 mini-game map downloads pointed at `github.com/deepmind/pysc2`, which was renamed to `google-deepmind/pysc2`; `wget` doesn't follow the org rename on the `/raw/` content path, so every map download 404'd (`exit code 8`). This broke the `sc2` integration job for any PR touching `framework/**` (unrelated to this PR's CarRacing content — surfaced here because `framework/analytics.py` changed). Updated the URL to the current org.

---

## [0.8.0] - 2026-07-09

### Added
- **Crash-safe resume for SB3-backed policies** (issue #483, step 1 of the TMNF
  long-horizon SAC run): `framework/sb3_support.py` now periodically saves a
  `*_sb3_checkpoint.zip` (latest training state — model + cumulative timestep
  counter) distinct from the existing best-reward `*_sb3_model.zip` snapshot,
  cadence controlled by the new `checkpoint_freq` policy param (default
  `10000` env steps, `0` disables periodic saves; a final checkpoint is
  always written when training ends). Off-policy algorithms (`sac`, `td3`,
  `qr_dqn`) additionally persist their replay buffer to
  `*_sb3_replay_buffer.pkl` at the same cadence. On resume,
  `_SB3Policy.build_model()` loads the checkpoint (or the best-reward
  snapshot if no checkpoint exists yet) plus the replay buffer, and
  `run_sb3_loop` trains only the remaining steps needed to reach the
  configured `total_timesteps` target rather than restarting the budget
  from zero. `--re-initialize` still starts fresh. Checkpoint, replay-buffer,
  and best-model writes go through a temp-file + `os.replace` atomic-save
  helper so a crash mid-write can't corrupt the file a subsequent resume
  depends on; a resume that completes zero new episodes no longer overwrites
  the best-reward snapshot with the (possibly worse) checkpoint state it
  resumed from. The Azure VM provisioning, hyperparameter tuning, and the
  actual long-duration TMNF run described in the rest of #483 are tracked
  separately in #489, gated on #481 and #482 landing first.

---

## [0.7.11] - 2026-06-18

### Added
- `games/atari/config/gs_minimal_pong_dqn.yaml`: a minimal "smallest, simplest reliably-trainable RL case" grid-search template — Atari `Pong-v5` (128-byte RAM observation) with the `neural_dqn` policy, sweeping only `learning_rate` (3 combos) at DQN-paper-aligned defaults. Documents the success criterion (climb away from Pong's -21 floor) and how to scale a winning LR to a full champion. Chosen because Atari needs no external game binary and Pong is the canonical fastest-converging Atari game for value-based RL.

---

## [0.7.10] - 2026-06-18

- **Bug fix** (iRacing tyre-load telemetry, PR #479 review): `IRacingEnv._read_telemetry`
  was populating the four `tire_load_*` observation slots from the carcass-temp
  channels (`*tempCL`), the same channels feeding `tire_temp_*` — so the load
  features duplicated the temp features. iRacing exposes no direct per-corner
  tyre-load channel, so the load slots now read per-corner shock deflection
  (`*shockDefl`, metres) as a load proxy; the `tire_load_*` obs-spec scale
  (0.1) and descriptions are updated to match.
- **Tests** (newer-game unit coverage, issue #460): added cross-platform unit
  tests for parsing/mapping logic in the three thinnest-covered games, all
  against mocked clients so they run without game binaries.
  - iRacing: new `tests/test_iracing_obs_spec.py` (21-dim telemetry spec) and
    `tests/test_iracing_env.py` (mocked `pyirsdk`) exercise the previously
    untested `IRacingEnv._read_telemetry` channel→obs-slot mapping, plus the
    reset/step/close lifecycle, action clipping, and finish/crash/timeout
    termination logic.
  - Atari: `tests/test_atari_env.py` now covers the `_build_obs` RAM-extraction
    edge cases (exact-128, oversized truncation, undersized zero-pad, batched
    `(1, 128)` flatten).
  - Rocket League: `tests/test_rocket_league_env.py` now covers raw-obs parsing
    (`_parse_obs` / `_parse_obs_row` truncate/pad/stack) and the
    `_compute_vel_towards_ball` derived-feature math.

---

## [0.7.9] - 2026-06-09

- **Bug fix + enhancement** (SC2 deferred-action SCV selector, issues #477): `_FU` now exposes all 28 PySC2 `FeatureUnit` columns (adds `energy`, `transport_slots_taken`, `build_progress`, `health_ratio`, `shield_ratio`, `energy_ratio`, `display_type`, `owner`, `facing`, `radius`, `cloak`, `is_selected`, `is_blip`, `is_powered`, `mineral_contents`, `vespene_contents`, `cargo_space_max`, `assigned_harvesters`, `ideal_harvesters`, `order_length`, `tag`). `_update_unit_screen_positions` now picks the worker with the **lowest `order_length`** (fewest queued orders) for the deferred-action cache instead of first-seen-wins — this ensures `_pick_typed_selector` falls back to the least-busy available worker rather than an arbitrary first-seen one when `select_idle_worker` is unavailable.

---

## [0.7.8] - 2026-06-09

### Added
- `framework/cnn_policy.py`: game-agnostic CNN feature extractor (`CNNBackbone`), generic model (`CNNModel`), shared isotropic-ES outer loop (`_CNNESBase`), and a registered `cnn` policy (`CNNEvolutionPolicy`, `policy_type: cnn`) for pixel-observation games with Box actions (closes #458).
- `games/sc2/cnn_policy.SC2CNNModel` now uses `CNNBackbone` internally; `SC2CNNEvolutionPolicy` inherits `_CNNESBase`, removing ~120 lines of ES boilerplate duplication.  Behaviour is unchanged.

---

## [0.7.7] - 2026-06-09

### Added
- **iRacing analytics** (`games/iracing/analytics.py`): replaces the 62-line stub with game-appropriate plots — lap-time improvement curve (headline metric, inverted y-axis, best-so-far and DNF markers), per-sim accel/brake distribution, termination-reason bar chart, and obs-average panels for tyre temperatures, tyre loads, fuel level, RPM, and brake bias (panels only emit when `episode_obs_averages` is populated by the env). Adds `## iRacing Metrics` section to `results.md` with finish rate, best/mean lap time, and mean accel %. Closes #463.
- `tests/test_iracing_analytics.py`: 10 unit tests covering all new analytics functions (plot written / skipped cases, summary-table content, end-to-end report output).

---

## [0.7.6] - 2026-06-09

---

## [0.7.5] - 2026-06-09

- **Bug fix** (SC2 action-frequency log, issue #467): `SC2Client` now exposes `last_was_deferred` and `last_was_extreme_random` flags after each `step()`. `SC2Env` uses these to record the correct fn_idx in the per-episode action-count map: deferred replays are not double-counted, and extreme-random overrides are tallied under the *executed* fn_idx rather than the policy's no_op request. Fixes the logical impossibility where `train_bonus`/`build_bonus` rewards appeared alongside `no_op = 100%` in the action-frequency chart.

---

## [0.7.4] - 2026-06-09

### Fixed

- **`SC2NeuralNetPolicy` hill-climbing practicality guard** — `__init__` now emits a
  `WARNING` when any weight matrix exceeds 1 MiB, flagging hidden_sizes that are
  algorithmically impractical for mutate-and-keep search (the OOM itself was closed by
  the flat-buffer fix in 0.7.3). Template header comment updated to say "BuildMarines minigame".
- **Stale CLAUDE.md god-node note** — `SC2Client` row clarified: no runtime imports from
  `framework/` or other `games/` packages (closes #459).

---

## [0.7.3] - 2026-06-09

- **Bug fix** (`sc2_neural_net` OOM on Windows, issue #456): `SC2NeuralNetPolicy` now packs all weights and biases into a single contiguous `_flat` float32 buffer; `_weights`/`_biases` are views into it.  `mutated()` does a single `_flat.copy()` and adds noise in-place — one allocation of known size per mutation instead of N separate per-layer alloc/free cycles.  A single large numpy allocation uses `VirtualAlloc` on Windows (page-aligned, outside the CRT heap) and is always findable regardless of heap state; N separate mid-to-large allocations fragment the heap until even an 8 MiB contiguous request fails after 100+ long SC2 episodes.  Noise is generated directly in float32 via `rng.standard_normal(dtype=np.float32, out=buf)` into a class-level pre-grown buffer, eliminating the float64 intermediate.  Large `hidden_sizes` like `[1024,2048,2048,1024]` now run stably for the full 500-sim budget.

---

## [0.7.2] - 2026-06-09

### Fixed

- SC2 `_update_unit_screen_positions` was reading columns 8 and 9 from
  `feature_units` as screen (x, y), but those are `shield_ratio` and
  `energy_ratio`. The correct columns are 12 (`x`) and 13 (`y`). SCVs and
  buildings — which have zero shields/energy — were all cached at position
  (0, 0), causing every injected `select_point` to land in the corner and
  deferred actions to fail as unavailable in the PySC2 mask. Adds `class _FU`
  with named column constants so all `feature_units` accesses are
  self-documenting.

---

## [0.7.1] - 2026-06-09

### Fixed

- **`_NON_CLONEABLE_GAMES` missing `atari` and `minerl`** — `alphazero_mcts` is now
  correctly gated off all ten registered games (closes #450).

### Added

- **`games/minerl/README.md`** — per-game README with install, headless-Linux, running,
  obs/action/reward tables, supported envs/policies, and known limitations (closes #440).
- **`tests/test_minerl_env.py`** — 15 unit tests for `MineRLEnv` via a mocked `minerl`
  import (reset shape/values/step-count reset, step obs/truncation/action-range,
  close delegation, time-limit get/set, ImportError guard); closes #439.
- **Grid-search template in `games/_template/config/gs_genetic.yaml`** — new games that
  `cp -r games/_template` now come with a ready-made genetic grid sweep; CONTRIBUTING.md
  new-game table and "what done looks like" section updated to include it (closes #447).

### Changed

- **Docs: game count updated to ten** — CONTRIBUTING.md opening paragraph now lists
  all ten games; `--game` choices in CLAUDE.md running and grid-search sections are
  complete (closes #453).
- **Issue template: removed non-existent `triage` default label** — the `triage`
  label does not exist in the repo; removed from the template default so new issues
  are no longer tagged with a phantom label.
- **CONTRIBUTING.md label table** — removed `framework` (non-existent) and `triage`
  (non-existent) from the canonical label set; `analytics`, `infrastructure`, and
  `tooling` are the actual area labels.

---

## [0.7.0] - 2026-06-09

### Added

- **MineRL game integration scaffold** (`games/minerl/`) — Phase 1 of issue #215.
  Adds the `MineRLAdapter`, `MineRLEnv`, obs spec (3-dim vector: compass angle +
  dirt/log inventory), 9 discrete actions, reward config, and analytics.  Registers
  `minerl` in `GAME_ADAPTERS`.  Requires `pip install minerl` (Java 8 also needed);
  all other game integrations are unaffected.  New config keys:
  `native_reward_scale`, `step_penalty`, `finish_bonus` in
  `games/minerl/config/reward_config.yaml`.

---

## [0.6.8] - 2026-06-08

### Changed

- Training logs: the periodic stats block (`log_stats_every_n_sims`) now pads
  action labels to a common width so the count / percentage columns line up
  under each category heading, and the `NEW BEST` action-frequency breakdown
  now reuses the same category-grouped, column-aligned layout instead of a flat
  list (`framework/training.py`).

---

## [0.6.7] - 2026-06-08

- `grid_search.py` now supports multiple maps / tracks as the outermost search
  axis. Set `map_name` (SC2) or `track` (TMNF/TORCS) to a list in
  `training_params` to run all inner-param combos for each map in sequence,
  with a separate analytics summary per map:
  ```yaml
  training_params:
    map_name: [BuildMarines, Simple64]
    mutation_scale: [0.05, 0.1]   # → 2 combos per map, 2 summaries total
  ```
  Ambiguous or degenerate multi-map configs now fail fast with a clear
  message: setting both `map_name` and `track` to lists, an empty map-axis
  list, or combining multi-map mode with a fixed `--track` / config `track:`
  override are all rejected up front.
  Closes #387.

---

## [0.6.6] - 2026-06-08

- `grid_search.py` now accepts `--log-stats-every N`, overriding
  `training_params.log_stats_every_n_sims` for every combo in the grid
  (matching the existing `main.py` flag). `1` = every episode, `0` =
  disable. Overrides any value set in the grid config YAML.

---

## [0.6.5] - 2026-06-08

### Changed

- `--log-file` now always writes full `DEBUG`-level output to the file
  regardless of `--log-level`; `--log-level` continues to control only the
  terminal verbosity (`main.py`, `grid_search.py`).

---

## [0.6.4] - 2026-06-08

---

## [0.6.3] - 2026-06-08

---

## [0.6.2] - 2026-06-08

- **Atari `--render` flag** (#427): pass `--render` to `main.py` to open a human-visible SDL game window while training. Slows Atari to real-time (~60 fps); ignored for all non-Atari games. Not available in grid search.
- **Atari `--eval` mode**: load a trained champion and watch it play rendered, with no weight updates. Mirrors the SC2 `--eval` pattern. Usage: `python main.py <name> --game atari --eval [--num-episodes N]`. Reports per-episode and aggregate score/steps statistics.

---

## [0.6.1] - 2026-06-08

- **Bug fix**: `grid_search.py --game assetto` now works. `assetto` was missing from the `--game` choices list in `grid_search.py` despite being fully supported (closes #430).
- Added `games/assetto_corsa/config/gs_genetic.yaml` — a baseline 6-combo grid-search template for Assetto Corsa with `GeneticPolicy`.

---

## [0.6.0] - 2026-06-07

### Changed

- **SC2 reward — `build_train_bonus` split into `build_bonus` and `train_bonus`** (breaking config change). The single `build_train_bonus` key is replaced by `build_bonus` (structure placement) and `train_bonus` (unit production). `train_bonus` is intended to be `4 × build_bonus` to reflect the higher immediate impact of producing units. Each has a matching repeat-spam penalty: `build_repeat_penalty` (unchanged semantics) and the new `train_repeat_penalty`. Shipped ladder defaults: `build_bonus: 0.5`, `build_repeat_penalty: -0.5`, `train_bonus: 2.0`, `train_repeat_penalty: -2.0`. Existing configs that set `build_train_bonus` must rename the key and add `train_bonus` / `train_repeat_penalty`.

---

## [0.5.9] - 2026-06-07

---

## [0.5.8] - 2026-06-07

### Fixed
- SC2: `new_action_unlock_bonus` and `new_action_usage_bonus` now fire for
  basic unit-train actions (`Train_Marine_quick`, `Train_Hellion_quick`,
  `Train_Zealot_quick`, etc.) that are tech-gated via their `selection_target`
  production building (e.g. Marine→Barracks, Hellion→Factory, Zealot→Gateway).
  Previously `_TECH_GATED_FN_IDS` only matched actions with an explicit
  `required_buildings` precondition, causing basic trains to earn zero unlock
  and usage bonuses while build actions (Barracks, Factory…) earned both.  The
  fix extends the filter: if `selection_target` contains any building whose
  `BUILDING_PREREQS` is non-empty (i.e. the building itself must be
  constructed), the action is treated as tech-gated.  Basic-worker trains
  (`Train_SCV_quick`, `Train_Drone_quick`, `Train_Probe_quick`) remain excluded
  because their producers (CommandCenter, Hatchery, Nexus) have no building
  prerequisites.

---

## [0.5.7] - 2026-06-07

---

## [0.5.6] - 2026-06-07

### Added
- SC2: `build_repeat_penalty` reward parameter. Per-step penalty when the
  agent issues the same build fn_idx on two consecutive env steps. Breaks
  "Can't find placement location" spam loops where a failed placement earns
  no consequence from the reward function. Setting `build_repeat_penalty:
  -build_train_bonus` (e.g. `-0.5`) makes repeated build spam net-zero
  reward while leaving the first issuance fully rewarded. Default `0.0`
  (opt-in); shipped ladder config enables it at `-0.5`. Appears as
  `build_repeat_penalty` in the reward components dict.

---

## [0.5.3] - 2026-06-06

### Fixed
- SC2 training loop no longer slows down progressively over long runs (issue #378).
  Three root causes removed:
  - Army and resource time-series were appended every env step; they now sample
    every 10 steps (`_SERIES_SAMPLE_RATE`), bounding each episode's series to
    ~1 340 points at `step_mul=1` for a 10-minute game instead of ~13 400.
  - Six expensive per-step info fields (`episode_action_counts`,
    `episode_action_name_map`, `episode_xy_hist`, `episode_obs_averages`,
    `episode_army_series`, `episode_resource_series`) were rebuilt from scratch
    on every step; they are now computed only at episode end.
  - `greedy_sims` in the training loop held full series data for every
    simulation; non-improving sims now store `None` for series fields, so
    memory use no longer grows with the number of simulations.
- Action frequency bar chart in the live GUI now groups SC2 `Move_screen` /
  `Attack_screen` actions by action type instead of showing every distinct
  `(x, y)` coordinate as a separate bar, giving a readable frequency summary
  across the 64-cell grid.

---

## [0.5.2] - 2026-06-06

### Added
- SC2: `build_train_bonus` reward parameter (issue #416). Per-step bonus
  when the agent issues any "build" or "train" category action (supply
  depots, barracks, workers, marines, etc.). Encourages production over
  idle movement in the early game. Default `0.0` (opt-in); shipped ladder
  preset enables it at `0.5`. Normalised in analytics via the
  `build_train` component key.
- SC2: `new_action_unlock_bonus` reward parameter (issue #360). One-shot
  bonus the first time a tech-tree-gated fn_idx becomes fully executable
  in an episode. Paired with `new_action_usage_bonus` which rewards
  actually issuing those newly-available actions.
- SC2: `damage_taken_penalty` reward parameter (issue #401). Per-step
  penalty proportional to HP+shield lost across visible friendly units.
  Default `0.0` (opt-in); shipped ladder preset enables it at `-0.01`.

---

## [0.5.1] - 2026-06-05

### Changed
- Live GUI (`--live_gui`) now updates every 50 steps instead of every env
  step, eliminating the per-step Tkinter redraw that was blocking the SC2
  training loop and making the game chug (issue #378). The interval is
  configurable via `live_gui_update_interval` in `training_params.yaml`
  (default `50`). Rolling reward statistics are still accumulated every
  step so the displayed means remain accurate.
- The "Last 10 actions" list in the live GUI has been replaced with an
  action-frequency bar chart showing the count and percentage of each
  distinct action taken in the most recent batch of steps. No-op actions
  are still hidden.

---

## [0.5.0] - 2026-06-04

### Added
- Framework-level behaviour-cloning seam (issue #393, parent #392). New
  modules `framework/bc.py` (`BCAdapter` Protocol + `run()` orchestrator)
  and `framework/bc_io.py` (`load_dataset`, `save_summary`) lift the
  game-agnostic parts of the SC2 BC pipeline into the framework. The
  `demos.npz` schema is byte-compatible with what `games/sc2/replay_bc.py`
  has been writing since #351, so existing datasets load unchanged. The
  `GameAdapter` Protocol gains an optional `bc: BCAdapter | None`
  attribute.
- SC2 BC ported onto the framework seam (issue #394, parent #392). New
  `games/sc2/bc_adapter.py` implements `BCAdapter` for SC2 and is wired
  on `SC2Adapter.bc`. `--bc` is now game-agnostic at the CLI level
  (`_run_bc(adapter, args)` in `main.py`); games without a wired
  `BCAdapter` exit with a clear error. `games/sc2/replay_bc.py` still
  owns the replay parser and per-target fitters, and its `run()` remains
  as a backward-compat shim with the legacy summary shape — external
  scripts and `tests/test_sc2_replay_bc.py` keep working unchanged.
- TMNF BC adapter (issue #395, parent #392). New
  `games/tmnf/bc_adapter.py` implements `BCAdapter` for TMNF using the
  in-game `SimplePolicy` as the demonstration source — drives N laps
  (default 3, override via `bc_n_demo_laps`) and least-squares-fits a
  `WeightedLinearPolicy` on the resulting (obs, action) pairs.  Wired
  on `TMNFAdapter.bc`, so `python main.py <experiment> --game tmnf
  --bc` is the supported way to reproduce the legacy `do_pretrain`
  warm-start.  `.Replay.Gbx` ingest is tracked separately in #396.
- BC refactor — Phase 4: docs, polish, and dead-code cleanup (issue #397,
  parent #392).  New `docs/framework/bc_adapter.md` documents the
  `BCAdapter` Protocol, `demos.npz` dataset schema, `bc_summary.json`
  schema, and a worked example of adding BC to a new game.
  `docs/framework/README.md` updated to list the new page.  `CLAUDE.md`
  gains a game-agnostic `--bc` section under **Running** (alongside
  `--play` / `--eval`); the SC2 `--bc` paragraph now cross-links to the
  framework doc.  `games/tmnf/README.md` updated: `.Replay.Gbx` note
  changed from "tracked in #396" to "not currently supported".
  `games/sc2/README.md` BC intro cross-links framework doc.  Stale
  `#396` / phase-3 references removed from `games/tmnf/bc_adapter.py`
  and `main.py`.

### Fixed
- BC review polish (#413): `main.py --bc` help text no longer claims
  TMNF is unimplemented; `_run_bc` now catches `ImportError` and emits
  the same install-hint message style as `--play` / `--eval`;
  `framework/bc_io.load_dataset` opens the NPZ via a context manager so
  the file descriptor is released before its `TemporaryDirectory` is
  cleaned up (fixes a Windows file-lock edge case);
  `framework/bc.py` module docstring corrected to point at
  `games/<game>/bc_adapter.py` (matches actual convention).

### Breaking
- **Migration: `do_pretrain: true` → `--bc`.**  The `do_pretrain: true`
  training-params key and its `rl/pretrain.py` landing pad were removed
  in issue #395 (parent #392).  To reproduce the old warm-start
  behaviour, run a one-off BC step before the regular training run:
  ```bash
  python main.py <experiment> --game tmnf --bc   # produces policy_weights.yaml
  python main.py <experiment> --game tmnf        # fine-tunes from BC weights
  ```
  The BC output is byte-compatible with what `do_pretrain` produced.
  Stale `do_pretrain: true` keys in existing `training_params.yaml`
  files are silently ignored by `RunConfig.from_training_params`, so
  legacy configs continue to load without error.

---

## [0.4.6] - 2026-06-04

---

## [0.4.5] - 2026-06-04

### Changed
- **SC2 ladder default reward enables `damage_taken_penalty`** (issue #401).
  The bundled `games/sc2/config/reward_config.yaml` now sets
  `damage_taken_penalty: -0.01` (was `0.0`), so the agent now pays a small
  per-HP cost when friendly units take damage on screen.  A 40-HP Marine
  loss costs ~0.4 — comparable to a single `unit_loss_penalty` hit — while
  staying small enough to tolerate the feature_units off-screen noise.
  No code changes; set the key back to `0.0` to recover the previous behaviour.

### Added
- **SC2 Refinery target snap** (issue #402).  `SC2Client` now tracks visible
  neutral vespene geysers from `feature_units` each step and rewrites the
  target coordinates of `Build_Refinery_screen`, `Build_Assimilator_screen`,
  and `Build_Extractor_screen` actions onto the nearest cached geyser
  before issuing the PySC2 call.  Geysers occupied by an existing
  Refinery/Assimilator/Extractor drop out of the neutral list naturally
  (the friendly building takes their place), so the snap won't pick an
  already-occupied geyser.  When no geyser is visible the action passes
  through unchanged (PySC2 then no-ops it, identical to the previous
  behaviour).  New `GEYSER_NAMES` frozenset in `games/sc2/tech_tree.py`.

---

## [0.4.4] - 2026-06-04

---

## [0.4.3] - 2026-06-04

### Fixed
- **Atari: `neural_dqn` (and `reinforce`, `lstm`) policy registration** (issue #399).
  `games/atari/adapter.py` never imported `games.atari.policies`, so Atari-specific
  policy types were never registered in `POLICY_REGISTRY`, causing
  `ValueError: Unknown policy_type: 'neural_dqn'` when running any Atari grid search.
  Fixed by adding `import games.atari.policies` as a side-effect import in
  `build_game_spec()`, matching the pattern already used by the TMNF and SC2 adapters.

### Added
- **Atari: `reinforce` and `lstm` policy thin wrappers** (issue #399).
  `games/atari/policies.py` now also registers `REINFORCEPolicy` (Monte Carlo
  policy gradient, softmax over 18 actions) and `LSTMEvolutionPolicy` (LSTM +
  isotropic ES), both gated with the same duplicate-registration guards as
  `NeuralDQNPolicy`.
- **Atari grid search templates** (issue #399): `gs_genetic_template.yaml` and
  `gs_reinforce_template.yaml` under `games/atari/config/`, joining the existing
  `gs_neural_dqn_template.yaml`.  All three templates include budget notes,
  sweep-axis rationale, and second-pass ablation suggestions.

---

## [0.4.2] - 2026-06-03

### Added
- **SC2 `new_action_usage_bonus` reward component** (issue #400).  New opt-in
  reward that fires each time the agent *issues* a tech-gated fn_idx that has
  already been unlocked this episode, up to a configurable cap
  (`new_action_usage_max_uses`, default 50 uses per fn_idx per episode).
  Complements the existing `new_action_unlock_bonus` (issue #360): unlocking
  a tech earns one large reward; using it consistently earns additional shaping.
  Both bonuses are independent and can be enabled together or separately.
  New `reward_config.yaml` keys: `new_action_usage_bonus` (default `0.0`) and
  `new_action_usage_max_uses` (default `50`).  Emitted as
  `components["new_action_usage"]` in the reward breakdown.

---

## [0.3.23] - 2026-06-02

### Fixed
- `_fit_bc_tabular()` Q-normalization bug (issue #354): Q-values are now
  divided by the total state-visit count `_n_s[state]` to produce a proper
  action-frequency distribution summing to 1.0 per state, rather than dividing
  each `q[s,a]` by its own `_n_sa[s,a]` (which always yielded 1.0).
- `_fit_bc_dqn()` terminal transition bug (issue #354): transitions at episode
  boundaries now store a zero-vector as `next_obs` instead of leaking the first
  observation of the following episode, which would corrupt the Bellman target.
- `fit_bc(target="sc2_lstm")` now raises a descriptive `ValueError` listing the
  missing keys when `episode_starts` / `episode_lengths` are absent from the
  dataset, rather than propagating a bare `KeyError` from `_iter_episodes_from_dataset`.
- `_copy_bc_weights()` in `grid_search.py` now also copies `policy_weights.npz`
  (the `sc2_cnn` weight format) alongside `policy_weights.yaml`, fixing the
  CNN warm-start path that previously silently left the experiment without weights.
- `_fit_bc_cnn()` spatial-head OOM (issue #354): replaced the dense
  `(N × _N_SPATIAL_CELLS)` distance and one-hot matrices with batched distance
  computation (4096-row chunks) and scatter-add normal equations
  `(H^T H) W = H^T Y`, reducing peak memory from O(N × S) to O(N × FC_DIM)
  plus O(FC_DIM × S).

### Added
- SC2 replay BC documentation pass (issue #355, [6/6]): `games/sc2/README.md`
  — removed stub text, added full `bc_*` config-key table, per-policy warm-start
  support table (`sc2_reinforce` / `sc2_genetic` / `sc2_cmaes` / `sc2_neural_net`
  / `sc2_neural_dqn` / `sc2_lstm` / `sc2_cnn` / tabular families), and
  coordinate/resolution caveats; `CLAUDE.md` — noted `--bc` mode in the Running
  section and all `bc_*` keys in the Config knobs table.
- BC warm-start integration with `grid_search.py` (issue #354, [6/6]): two ways
  to warm-start every combo in a grid search from a behaviour-cloning checkpoint.
  (1) **Post-hoc warm-start** — pass `--bc-warmstart-dir <path>` pointing to an
  existing BC experiment directory (one that contains `policy_weights.yaml` +
  `bc_summary.json`).  Before any combo runs, a policy-compatibility check reads
  `bc_target` from `bc_summary.json` and validates it against every combo's
  `policy_type` via `_BC_COMPATIBLE_POLICY_TYPES` (cross-compatibility:
  `sc2_genetic` ↔ `sc2_cmaes`; all others self-only).  Weight files
  (`policy_weights.yaml`, `trainer_state.npz`, `policy_weights_qtable.pkl`) are
  copied into each combo's experiment directory before `train_rl` is called.
  (2) **Inline BC** — add a `bc:` section to the grid config YAML with at
  minimum `replay_dir` and optionally `bc_target`, `player_id`, `race`,
  `bc_epochs`, `bc_learning_rate`, and all other BC knobs.  `grid_search.py`
  runs BC once into a shared `<base_name>__bc_warmstart/` directory, skips re-run
  if `policy_weights.yaml` + `bc_summary.json` already exist, then validates
  compatibility and copies weights into every combo directory.  If both
  `--bc-warmstart-dir` and an inline `bc:` section are present,
  `--bc-warmstart-dir` takes precedence with a warning.
  `_load_grid_config` now returns a 7-tuple including `bc_cfg`.
  New abbreviated entries added to `_ABBREV` for all `bc_*` config keys.
- SC2 BC warm-start for all policy families (issue #354, [5/6]): `fit_bc` now
  accepts seven additional targets beyond the original `sc2_reinforce` /
  `sc2_genetic` pair.  `sc2_cmaes` — linear least-squares fit into
  `SC2MultiHeadLinearPolicy`, then seeds `SC2CMAESPolicy.initialize_from_champion`
  so the CMA-ES distribution mean starts at the fitted weights.  `sc2_neural_net`
  — mini-batch MSE regression (logit-transformed fn_idx / x / y targets) into
  `SC2NeuralNetPolicy`.  `sc2_neural_dqn` — pre-fills the `MaskedReplayBuffer`
  with demo transitions matched to the nearest `DISCRETE_ACTIONS` row by L1
  distance; BC "loss" is reported as fill fraction.  `sc2_lstm` — collects LSTM
  hidden states via a full episode-sequence forward pass (with proper h/c resets
  at episode boundaries), then trains only the output head (`W_out`/`b_out`) via
  cross-entropy SGD, and seeds `SC2LSTMEvolutionPolicy.initialize_from_champion`.
  `sc2_cnn` — zeroes the two conv layers and fits a random projection from
  obs → FC_DIM, then solves for the fn and spatial output heads via closed-form
  least squares, seeding `SC2CNNEvolutionPolicy._champion` and `_mean`.
  `epsilon_greedy` / `ucb_q` — seeds `_q_table`, `_n_sa`, and `_n_s` from
  binned demo (state, action_idx) visits; Q-values are normalised by visit count.
  SB3 targets raise `ValueError` with an explicit "SB3" message.  New `fit_bc`
  params: `n_channels` (CNN), `n_bins` (tabular), `bc_lstm_hidden_size` (LSTM).
  `run()` forwards all new params through to `fit_bc`.
- SC2 behaviour-cloning core fit + `--bc` entry point (issue #353, [4/6]):
  `fit_bc(dataset, obs_spec, *, target, ...)` in `games/sc2/replay_bc.py`
  pre-trains a policy from a demonstration NPZ: `target="sc2_reinforce"`
  trains a two-head REINFORCE MLP via mini-batch gradient descent (cross-entropy
  on fn_idx, MSE on spatial coords); `target="sc2_genetic"` fits a
  `SC2MultiHeadLinearPolicy` via closed-form least squares.  `run(replay_dir,
  experiment_dir, obs_spec, **opts)` wires the full pipeline
  (replay → dataset → fit → save `policy_weights.yaml` + trainer state +
  `bc_summary.json`).  New `main.py --bc` mode (SC2-only, mutually exclusive
  with `--play`/`--eval`) and matching config keys in
  `games/sc2/config/training_params.yaml` (`bc_player_id`, `bc_race`,
  `bc_target`, `bc_epochs`, `bc_learning_rate`, `bc_batch_size`,
  `bc_ignore_noop`, `bc_step_mul`, `bc_max_replays`).
- SC2 replay BC dataset builder at `games/sc2/replay_bc.py` (issue #351,
  [2/6]): reads `.SC2Replay` files via the PySC2 replay API and produces
  sequence-aware NPZ demonstration datasets (`obs`, `actions`,
  `episode_starts`, `episode_lengths`, `episode_id`, `meta`).  Public API:
  `iter_replays(folder)`, `replay_observations(path, ...)` (generator),
  `build_dataset(folder, save_path, ...)`, and `load_dataset(path, ...)`.
  Supports race filtering, winner/explicit player selection, configurable
  `step_mul`, and a `multi_action_strategy` knob (`"first"` /
  `"first_non_noop"`) for steps with multiple simultaneous actions.  All
  PySC2 imports are lazy (inside function bodies) so the module is
  importable without PySC2 installed.
- SC2 behaviour-cloning primitives (issue #350, part 1 of #349): a new
  `function_call_to_action()` in `games/sc2/actions.py` inverts
  `action_to_function_call`, converting a PySC2 `FunctionCall` back into the
  framework's `[fn_idx, x, y, queue]` vector (spatial coords renormalised to
  `[0, 1]`, non-spatial actions report centre coords `0.5, 0.5`, unknown
  function ids return `None` as a skip sentinel). A module-level
  `extract_flat_obs()` in `games/sc2/client.py` is now the single source of
  truth for PySC2-TimeStep → flat-observation projection, so the live client
  and the upcoming offline replay reader share one code path with no drift.

### Changed
- `SC2Client._timestep_to_obs_info` and its per-block feature extractors are
  refactored into thin wrappers over the new shared module-level functions.
  No runtime behaviour change — flat observations and info dicts are
  identical (existing SC2 tests unchanged and passing).

---

## [0.3.22] - 2026-06-02

### Fixed
- **SC2 analytics: no_op excluded from action-frequency plot** (issue #382).
  `plot_action_frequency()` now strips `fn_idx=0` (no_op) from all three panels — per-sim
  stacked bars, aggregate counts, and entropy — so the remaining actions are legible.  When
  every recorded action is no_op the function returns early and writes no file.
- **SC2 select_idle_worker spam suppressed** (issue #383).
  `SC2Client._compute_available_fn_ids()` now removes `select_idle_worker` (fn_idx 4) from the
  available set when a worker (SCV / Probe / Drone) is already in the current selection,
  preventing the policy from issuing a redundant re-selection.  `SC2Env` also switches
  `action_counts` tracking from the executed fn_idx to the policy-requested fn_idx so the
  analytics chart reflects policy intent rather than auto-injected intermediate selects.

---

## [0.3.21] - 2026-06-02

### Added
- **SC2 hierarchical action space** (issue #388): actions are now grouped into
  five meta-categories (`move`, `attack`, `build`, `train`, `upgrade`).
  `ACTION_CATEGORIES`, `CATEGORY_NAMES`, `N_CATEGORIES`, and
  `FN_IDX_TO_CATEGORY` exported from `games.sc2.actions`.
- `SC2HierarchicalLinearPolicy`: two-stage linear policy that first selects a
  meta-category via one weight head, then selects a specific action within that
  category via a second head.  Also adds a learned `queue` head so orders can
  be queued or issued immediately.
- `SC2HierarchicalGeneticPolicy` (`policy_type: sc2_hierarchical`): evolutionary
  search over `SC2HierarchicalLinearPolicy` individuals; drop-in replacement for
  `sc2_genetic` with the narrowed action-selection structure.

---

## [0.3.20] - 2026-06-01

### Added
- **Atari: DQN grid-search template** (`games/atari/config/gs_neural_dqn_template.yaml`, issue #385).
  Sweeps `learning_rate × epsilon_decay_steps` (6 combos) on `Pong-v5` using DQN-paper
  conventions: reward clipping (`clip_sign: true`), Double-DQN targets, Huber loss,
  `replay_buffer_size: 100 000`, and `hidden_sizes: [256, 256]` for the 128-dim RAM
  observation.  `games/atari/README.md` updated to reference the template.

---

## [0.3.19] - 2026-06-01

### Changed
- **SC2 training log: action shares now show function names instead of raw indices** (issue #375).
  `>> NEW BEST` and `[stats @ sim N]` blocks now display e.g. `Attack_screen=3.0%` instead
  of `3=3.0%`.  The mapping is supplied by `SC2Env` via the new `episode_action_name_map`
  info key; other games without a name map continue to show raw keys unchanged.
- **Per-episode non-improvement log lines demoted to DEBUG** (issue #377).
  `ep end`, `>> no improvement`, and `[stats @ sim N]` blocks are now `logger.debug` so they
  are hidden at the default `INFO` log level.  `>> NEW BEST` and its reward breakdown remain
  at `INFO`.
- **SC2 feature extraction skips unused preset groups** (issue #379).
  `SC2Client._timestep_to_obs_info` now gates expensive ladder- and rich-only feature extractors
  behind `_use_ladder_obs` / `_use_rich_obs` flags computed once at init.  Minigame runs skip
  score, screen-HP, top-K enemy, and alert extractors; ladder runs additionally skip all
  rich-only extractors (quadrant counts, per-unit-type enemies, shield/energy, creep, weapon
  cooldown, etc.), reducing per-step Python overhead for the two most common presets.

---

## [0.3.18] - 2026-06-01

---

## [0.3.17] - 2026-06-01

### Added
- SC2: new `resource_banking_penalty`, `mineral_banking_threshold`, and
  `gas_banking_threshold` reward config keys (issue #372).  Per-step penalty
  proportional to minerals above 300 or vespene above 200, nudging the agent
  to invest banked resources rather than hoard them.  Opt-in (default `0.0`);
  recommended range for ladder maps: `-0.0001` to `-0.001`.

---

## [0.3.16] - 2026-06-01

### Added
- SC2: `new_action_unlock_bonus` reward config key (issue #360). Fires a
  one-shot bonus per episode the first time a tech-tree-gated action appears
  in `available_fn_ids` (i.e. becomes fully executable — prerequisite building
  exists, correct unit selected, and affordable). Only actions with at least
  one `required_buildings` precondition are eligible; selection-only and
  always-available actions are excluded. Default `0.0` — opt-in. Set in
  `reward_config.yaml`.

---

## [0.3.15] - 2026-05-31

### Added
- SC2: new `idle_worker_penalty` reward config key (issue #358).  Per-step
  penalty scaled by `idle_worker_count` from PySC2 — each idle worker
  subtracts `idle_worker_penalty` per step per idle worker.  Default `0.0`
  (opt-in); recommended range for economy/ladder maps: `-0.05` to `-0.5`.
  The count is now forwarded in the env `info` dict so downstream reward
  shaping can always read it.

---

## [0.3.14] - 2026-05-31

### Changed
- **SC2: removed the Patrol commands from the action space (issue #359).**
  `Patrol_screen` and `Patrol_minimap` (the rarely-useful follow/patrol-unit
  orders) are dropped from `FUNCTION_IDS`, the race fn-id sets, and the
  tech-tree `PRECONDITIONS` / `RESOURCE_COSTS` tables.  All following fn_ids
  shift down by 2 to keep the table contiguous (`FUNCTION_IDS` now has 116
  entries, `0–115`).  Existing SC2 champion weight files migrate via the
  standard "missing key → 0.0" path; the fn_idx head is now 2 rows smaller.

---

## [0.3.13] - 2026-05-31

### Fixed
- SC2 agent no longer freezes on ladder maps (issue #356).  Three bugs
  introduced by PR #348 (tech-tree preconditions + deferred-action queue)
  are fixed:
  - **H1 — infinite select_army oscillation**: `step()` now bypasses
    `_resolve_action()` when consuming a deferred action.  Previously,
    re-running the resolver on the replayed action would emit another
    `select_army` (always "available" in PySC2 even with an empty army)
    and re-defer indefinitely, stalling the agent for the entire episode.
  - **H2 — buildings disappear on camera move**: `_owned_buildings` is now
    accumulated across steps via `_owned_buildings_seen` so structures that
    scroll off-screen no longer vanish from the tech-tree mask and block
    build/train actions mid-episode.
  - **H3 — per-step tech-tree CPU overhead**: `_compute_available_fn_ids()`
    caches its result and skips the 118-call `fn_idx_satisfied()` loop when
    `owned_buildings`, `completed_upgrades`, `selected_unit_types`, and the
    PySC2 candidate set are all unchanged since the previous step.

---

## [0.3.12] - 2026-05-31

### Fixed
- SC2: build and train actions are now excluded from `available_fn_ids` when
  the agent cannot afford them (issue #357). The action mask now filters by
  mineral and vespene cost in addition to the existing tech-tree, building
  prerequisite, and selection checks. `fn_idx_satisfied()` in
  `games/sc2/tech_tree.py` accepts optional `minerals` and `vespene`
  arguments (defaulting to `inf` for backwards compatibility); the client
  tracks current resource counts each step and passes them to the filter.
  Costs for every build/train fn_idx with a non-zero mineral or vespene
  cost across Terran, Protoss, and Zerg are recorded in the new
  `RESOURCE_COSTS` table in `tech_tree.py`; zero-cost actions (movement,
  selection, energy abilities, mode-change morphs) have no entry.

---

## [0.3.11] - 2026-05-30

### Added
- SC2 self-play now supports three opponent-selection modes (issue #345).
  Set `self_play_mode` in `training_params.yaml` (default `"exact"`):
  - `"exact"` — opponent is a fresh snapshot of the current champion,
    refreshed every generation (previously the opponent was set only once
    at run start and never updated).
  - `"mutated"` — opponent is a slightly mutated copy of the champion;
    mutation strength controlled by `self_play_mutation_scale` (default
    inherits `mutation_scale`).
  - `"top_n"` — opponent is drawn uniformly at random from a pool of the
    top-N champions seen so far (pool capacity set by `self_play_top_n`,
    default 5); weakest pool entry is replaced when a stronger champion
    arrives.
  Implemented in `framework/self_play.py` (`SelfPlayManager`); the
  opponent is refreshed at the end of each generation in all four greedy
  loops (`hill_climbing`, `q_learning`, `cmaes`, `genetic`).

---

## [0.3.10] - 2026-05-30

---

## [0.3.9] - 2026-05-29

### Added
- SC2 hardcoded tech tree at `games/sc2/tech_tree.py` and a
  deferred-action queue in `games/sc2/client.py` (issue #346). Every
  action in the new `PRECONDITIONS` table records its building/upgrade
  prerequisites and required selection type; `info["available_fn_ids"]`
  is now race ∩ PySC2 ∩ tech-tree ∩ selection-filtered, so
  `Build_FusionCore_screen` is no longer reachable in the extreme-random
  phase before a Starport exists. When the policy emits an action whose
  selection requirement is unmet, the client emits the right `select_*`
  this tick (preferring `select_idle_worker`, falling back to
  `select_point` on a mining/busy worker — issue #346 explicitly
  required workers that aren't idle to still be selectable) and queues
  the original action for the next tick. All unit and building morphs
  (Baneling, Ravager, Lurker, BroodLord, Archon, Lair, Hive, Overseer,
  GreaterSpire) route through `UNIT_PRODUCERS` via the same `_train()`
  helper as regular units; Archon morph now accepts HighTemplar *or*
  DarkTemplar selection (previously HT-only).
- `SC2Client._compute_selected_unit_types` (renamed from
  `_compute_selected_unit_type`) now returns a ``frozenset[str]`` of
  every distinct unit type in the current selection rather than collapsing
  multi-type selections to ``None``. ``fn_idx_satisfied`` consumes the
  set so that ``ANY_UNIT`` actions (Move/Attack/Stop/Patrol/HoldPosition)
  stay satisfied after ``select_army`` on a mixed army, and ``OF_TYPE``
  actions match whenever any selected type is in the target set (PySC2
  applies the command to compatible units in the selection).
- `SC2Client._compute_owned_buildings` now filters scanned
  ``feature_units`` rows against the new `games.sc2.tech_tree.STRUCTURE_NAMES`
  set, so SCVs / Marines / Probes no longer leak into the "buildings"
  side of the tech-tree mask or the periodic state dump.
- DEBUG-level periodic state dump in `SC2Client` (issue #346 follow-up).
  Every ~10 s of wall-clock time, the client logs a readable snapshot of
  current units, owned buildings, completed upgrades, currently-selected
  unit type, and the available action set with the unit/building each
  action would need selected.
- Grid-search abbreviations for `initial_extreme_random_fraction` (`ierf`)
  and `initial_extreme_random_runs` (`ierr`) so PR #339's config keys
  appear in generated experiment directory names.

### Changed
- **Breaking (internals):** `info["available_fn_ids"]` is now always a
  set (never `None`). Policies that already mask on this field are
  unaffected.
- **Breaking (internals):** removed the proactive `select_army` /
  `select_point` substitution guard from `SC2Client.step()` and the
  reactive substitution branch from `SC2Client._action_to_call()` (both
  added in PR #322). Selection injection is now handled by the
  deferred-action queue in `_resolve_action`. The
  `_blocked_unit_targeted_steps` counter and
  `_SELECT_ARMY_RETRY_BLOCKED_STEPS` constant were dropped along with
  this.
- `SC2Client._build_unit_type_lookup()` now covers the full PySC2 unit
  enum (not just the rich-preset combat-unit subset) so the tech-tree
  filter can recognise structures and morph parents. The
  `_RICH_UNIT_TYPES`-driven per-unit-type observation features are
  unaffected (they filter at the feature-dict layer).

---

## [0.3.8] - 2026-05-28

---

## [0.3.7] - 2026-05-28

---

## [0.3.6] - 2026-05-28

### Added
- Atari 2600 integration via `ale-py` + Gymnasium (`--game atari`,
  issue #217). New `games/atari/` package with adapter, env, obs spec,
  reward, and analytics; 128-byte RAM observation that is compatible with
  every flat-observation framework policy. Configurable `map_name` (any
  ALE-registered title; default `Pong-v5`), `clip_sign` DQN-style reward
  clipping, and a `--track` override. New optional Poetry group
  `atari` (`poetry install --with atari`).

---

## [0.3.5] - 2026-05-28

### Changed
- Assetto Corsa now conforms to the `GameAdapter` protocol and is registered
  in `GAME_ADAPTERS` like the other seven games (#326). The bespoke
  `_run_assetto()` entry point in `main.py` and the old `games/assetto_corsa/entry.py`
  runner are removed; `--game assetto` now flows through the same unified
  `_run_one()` path as every other game. The experiment directory layout
  changes from `experiments/assetto_corsa/<track>/<name>/` to
  `experiments/assetto_corsa/<policy>/<track>/<name>/` (matching the
  convention used by all other games).

---

## [0.3.4] - 2026-05-28

### Documentation

- Expanded `CLAUDE.md` with a policy-selection guide, run-sizing formulas, and
  audited per-policy hyperparameter defaults / tuning notes. Added a regression
  test so the documented `policy_params` tables stay aligned with the registered
  policy implementations.

---

## [0.3.3] - 2026-05-28

---

## [0.3.2] - 2026-05-28

---

## [0.3.1] - 2026-05-28

### Added

- **Gradient deep-RL policies (Stable-Baselines3-backed):** `a2c`, `sac`, `td3`,
  `qr_dqn` (distributional value, SB3-Contrib), and `recurrent_ppo`
  (gradient-trained LSTM, SB3-Contrib), plus an SB3-backed `ppo` that **replaces
  the pure-numpy `ppo` introduced in 0.3.0** (same `policy_type`, now backed by
  SB3). They share a new `LOOP_TYPE = "sb3"` driven by `framework/sb3_support.py`
  (SB3 owns its own training loop); budget is set via
  `policy_params.total_timesteps` (default `n_sims × steps_per_sim`). Models are
  saved next to `policy_weights.yaml` as `*_sb3_model.zip`. `sac`/`td3` are
  continuous-only; `qr_dqn` wraps the env's `Box` into a `Discrete` index over
  `discrete_actions`. All are gated off SC2's multi-head action encoding.
- **New optional Poetry group `deep_rl`** (`stable-baselines3`, `sb3-contrib`;
  pulls `torch`): `poetry install --with deep_rl`. Cross-platform.
- **`alphazero_mcts`** — a *real* model-based Monte-Carlo Tree Search policy
  (pure numpy): PUCT search expanded by cloning + stepping the env, guided by a
  policy/value network trained from self-play (`LOOP_TYPE = "alphazero"`,
  `framework/alphazero.py`). Requires a deterministic cloneable simulator, so
  it is gated off all current games (their envs bind to live processes) until a
  game's env gains a `clone()` / `deepcopy` capability.

### Changed

- **`neural_dqn` / `sc2_neural_dqn` DQN upgrades extended.** On top of 0.3.0's
  `double_dqn` + `dueling` options, added Huber (smooth-L1) loss and global-norm
  gradient clipping. The SB3-aligned knobs are now **on by default**: new
  `policy_params` `huber_loss` (`true`), `huber_kappa` (`1.0`),
  `max_grad_norm` (`10.0`), and `double_dqn` now defaults `true` (was `false` in
  0.3.0); `dueling` stays opt-in (`false`). Set `double_dqn: false`,
  `huber_loss: false`, `max_grad_norm: null` to recover vanilla behaviour.
  **Behaviour change** for existing DQN configs.
- **BREAKING: `mcts` policy_type renamed to `ucb_q`** (class
  `MCTSPolicy` → `UCBQPolicy`). The policy was never tree search — it is a
  tabular UCB1 online Q-learner — so the name was misleading. Update any config
  with `policy_type: mcts` to `policy_type: ucb_q`; the bare name `mcts` is no
  longer registered (the accurate, model-based MCTS is `alphazero_mcts`).

### Documentation

- Added an "implementation fidelity vs the field" subsection to
  `docs/research/competing-projects.md` comparing our shared-name algorithms
  (CMA-ES, DQN, REINFORCE, LSTM, MCTS) against their canonical/field versions.
- Updated `CLAUDE.md`, `README.md`, `framework/README.md`, and
  `tests/README.md` for the new policies, the DQN knobs, and the rename.

---

## [0.3.0] - 2026-05-27

### Added
- New `ppo` policy: a pure-numpy on-policy actor-critic (`framework/ppo.py`,
  `PPOPolicy`) with a clipped surrogate objective, Generalised Advantage
  Estimation, an entropy bonus, and multi-epoch minibatch updates. It reuses the
  existing `q_learning` greedy loop (buffers transitions in `update`, learns in
  `on_episode_end`) and is registered framework-wide, so it is available on every
  game with a discrete action set (TMNF, CarRacing, TORCS, BeamNG, …). It declares
  itself incompatible with SC2 (use `sc2_reinforce`). New `policy_params`:
  `hidden_sizes`, `learning_rate`, `gamma`, `gae_lambda`, `clip_range`,
  `n_epochs`, `entropy_coeff`, `value_coeff`, `minibatch_size` (#328).
- `neural_dqn` (and `sc2_neural_dqn`) gain two opt-in upgrades over vanilla DQN:
  `double_dqn` (online-net action selection, target-net evaluation — curbs
  Q-value overestimation) and `dueling` (separate value + advantage streams,
  aggregated as `Q = V + (A − mean A)`). Both default `false`; existing weight
  files load unchanged (#328).

### Removed
- Deleted the orphaned Stable-Baselines3 PPO script `rl/train.py`. PPO is now a
  first-class, registry-integrated, pure-numpy policy (see above); SB3/torch were
  never core dependencies (#328).

---

## [0.2.19] - 2026-05-27

### Changed (framework genericity — issue #325)

- **`framework/policies.py`**: Replaced the hardcoded `SC2_GAME_NAME = "sc2"` gate in `WeightedLinearPolicy`, `NeuralNetPolicy`, and `GeneticPolicy` with a capability registry (`register_continuous_action_incompatible`) that any game adapter can call at import time to declare itself incompatible with steer/accel/brake policies. `_sc2_incompatible()` removed; new public helpers `register_continuous_action_incompatible()` and `check_continuous_action_compatible()` added.
- **`games/sc2/adapter.py`**: Registers `"sc2"` via `register_continuous_action_incompatible` at module level, providing per-policy-type replacement hints (`cmaes`→`sc2_cmaes`, etc.).
- **`games/tmnf/policies.py`**: Added `compatible_with()` to `NeuralDQNPolicy`, `CMAESPolicy`, `REINFORCEPolicy`, and `LSTMEvolutionPolicy` (the four TMNF-specific policy wrappers) using the same registry, so they are rejected on SC2 via `_assert_policy_compatible` without the old `_SC2_REMOVED_BARE_POLICY_TYPES` gate.
- **`framework/training.py`**: Removed `_SC2_REMOVED_BARE_POLICY_TYPES` constant and the `if game_name == "sc2"` gate in `_make_policy`. Replay numbering now counts files matching `{experiment}_best-*` (any extension) instead of `*.SC2Replay`; `_finalize_candidate_replay` derives the extension from the candidate file path. Removed direct `from games.sc2.actions import FUNCTION_IDS` import; action counts are now logged by raw key. Updated section comments to be game-agnostic. `_log_new_best_details` section 5 now iterates all keys in `episode_obs_averages` instead of a hardcoded SC2 list.
- **`framework/obs_spec.py`**: Added generic `ObsSpec.with_extra_dims(dims)` extension method. `with_lidar()` now delegates to `with_extra_dims()` (kept for backward compatibility).
- **`framework/live_monitor.py`**: `_REWARD_ORDER` reduced to `["total_reward"]`; all other reward keys are now sorted alphabetically. New games no longer need to edit this file to get sensible live-monitor display ordering.
- **`framework/analytics.py`**: `save_grid_summary` default `task_metric_label` changed from `"Best Track Progress"` to `"Best Task Metric"`. Callers that want TMNF-style labelling should pass `task_metric_label="Best Track Progress"` explicitly.

---

## [0.2.18] - 2026-05-26

---

## [0.2.17] - 2026-05-26

### Documentation

- Add `docs/research/competing-projects.md` — a verified survey of competing
  open-source RL-for-games projects, prioritising racing (Trackmania: `tmrl`,
  Linesight, `TrackMania_AI`, TMAI, ShubhamGajjar's IQN agent, MOSEAC,
  TMInterface; Gran Turismo: GT Sophy) and SC2 (AlphaStar, PySC2/SC2LE,
  `reaver`, `pysc2-examples`, plus an OpenAI Five / Dota 2 contrast), plus a
  lighter pass over general libraries
  (Stable-Baselines3, CleanRL, RLlib, Gymnasium, ALE, MineRL/BASALT, RLGym).
  Includes a master comparison table and a "takeaways for gamer-ai" section
  cross-referenced to #327/#328 (#329).

---

## [0.2.16] - 2026-05-25

### Documentation
- Top-level docs reframed from "TMNF-only" to the multi-game framework they
  describe, and the game roster corrected from six to **eight** (#323):
  - `README.md` retitled to *gamer-ai — multi-game RL agent framework*; intro
    now lists all eight games and states per-game platform support; the false
    "this project only runs on Windows" prerequisite is scoped to TMNF; the
    `--game` quick-start examples gain `sc2`, `rocket_league`, and `iracing`.
  - `CLAUDE.md` "six games" → "eight games", with `rocket_league` and
    `iracing` added to the runtime table, the repository-structure tree, and
    the grid-search `--game` choices.
  - `CONTRIBUTING.md` roster and project-layout tree updated to all eight
    games.
  - New `test_game_adapter.py` check asserts every `GAME_ADAPTERS` key (plus
    the special-cased `assetto` choice) appears in `CLAUDE.md`, so the roster
    can't silently drift again.
- Removed stale/duplicate docs (#324): deleted the obsolete `CLAUDE.original.md`
  and the empty `scratch.txt`; replaced the duplicate `docs/README_TORCS.md`
  and `docs/README_ASSETTO.md` with one-line pointers to the canonical
  `games/<name>/README.md`. `CONTRIBUTING.md` now states the convention
  explicitly: per-game docs live in `games/<name>/README.md`; `docs/framework/`
  holds cross-game protocol docs.
- `CLAUDE.md` and `CONTRIBUTING.md` now record a hard labelling rule:
  `documentation` issues must never carry the `good first issue` label.

---

## [0.2.15] - 2026-05-22

---

## [0.2.14] - 2026-05-22

---

## [0.2.13] - 2026-05-22

---

## [0.2.12] - 2026-05-22

---

## [0.2.11] - 2026-05-22

---

## [0.2.10] - 2026-05-21

---

## [0.2.9] - 2026-05-21

---

## [0.2.8] - 2026-05-21

---

## [0.2.7] - 2026-05-21

---

## [0.2.6] - 2026-05-21

---

## [0.2.5] - 2026-05-21

---

## [0.2.4] - 2026-05-21

---

## [0.2.3] - 2026-05-21

### Added
- **Rocket League integration** (`--game rocket_league`): single-agent RL via
  [RLGym](https://rlgym.org/).  142-dim observation (car/ball + 2 teammate
  cars + 3 opponent cars + relative features + boost pad availability),
  8-dim continuous action space
  (throttle/steer/pitch/yaw/roll/jump/boost/handbrake), and a dense+sparse
  reward calculator (velocity-to-ball, ball touch, goal scored/conceded).
  Requires Rocket League (commercial, Windows) + Bakkesmod + `pip install rlgym`.
  See `games/rocket_league/README.md` for install instructions.
  New reward config keys: `vel_to_ball_weight`, `boost_weight`, `touch_bonus`,
  `goal_weight`, `concede_penalty`.  New training param: `tick_skip`.
- **Rocket League grid-search templates**: added one tuned template per currently
  supported policy type (`hill_climbing`, `neural_net`, `epsilon_greedy`,
  `mcts`, `genetic`) under `games/rocket_league/config/`.

### Fixed
- **Rocket League tick-skip wiring**: `tick_skip` now propagates from
  `training_params.yaml` through `RocketLeagueAdapter` into
  `rlgym.make(tick_skip=...)`, so grid-search/template values affect simulator
  stepping as intended.
- **Rocket League reward scaling**: `vel_towards_ball` no longer re-scales
  observation entries in `RocketLeagueEnv._compute_vel_towards_ball()`, avoiding
  inflated dense reward from double-scaling.
- **Rocket League team support**: env now uses `team_size=3` and observation
  slots for 3 opponents + 2 friendlies, enabling 3v3-state training inputs.
- **iRacing live action injection** (`games/iracing/controller.py`):
  Phase 2 action injection via vJoy virtual joystick.  New
  `action_mode` training param (`"telemetry_only"` default,
  `"live"` for vJoy injection).  `VJoyController` maps
  steer/throttle/brake to vJoy axes; `NullController` preserves
  existing telemetry-only behaviour.  `pyvjoy` is an optional
  dependency (only required for `action_mode: live`).

---

## [0.2.2] - 2026-05-21

- **TMNF bug fix:** Finish-detection threshold raised from 0.95 → 0.98 so that
  near-end track sections (e.g. the drop at the end of A03) no longer trigger a
  false finish before the physical finish line is reached.

---

## [0.2.1] - 2026-05-21

### Added
- **iRacing telemetry integration** (`games/iracing/`): Phase 1 read-only
  telemetry via `pyirsdk`.  21-dim observation (speed, RPM, gear, fuel,
  tire loads/temps, brake bias, lap times, …), standard steer/accel/brake
  action space, progress + centerline + off-track reward.  Registered as
  `--game iracing` in `main.py` and `grid_search.py`.

### Fixed
- **SC2 action names**: Renamed `select_point_screen` → `select_point`
  and `select_rect_screen` → `select_rect` in `FUNCTION_IDS` to match
  actual PySC2 function names.  Fixes `KeyError` in integration tests
  when epsilon-greedy or other policies select these actions.

---

## [0.2.0] - 2026-05-21

---

## [0.1.9] - 2026-05-21

### Fixed
- **TMNF accel bonus**: `accel_bonus` is now only awarded when the throttle
  is pressed AND the car's speed actually increased that step (`curr speed >
  prev speed`).  Previously the bonus was given whenever the gas pedal was
  pressed, allowing a stuck or wall-spinning car to accumulate unlimited reward.

---

## [0.1.8] - 2026-05-21

---

## [0.1.7] - 2026-05-21

### Added
- Distributed coordinator: new mobile-friendly `/monitor` web app with
  username/password login, a run selector, and per-run queued / active /
  completed state so users can watch multi-machine runs from a phone. By
  default the monitor username is `monitor` and the password reuses the
  coordinator token; both can be overridden with
  `distribute.monitor_username` / `distribute.monitor_password` or the
  matching CLI flags.

---

## [0.1.6] - 2026-05-21

### Fixed
- **Live GUI** (`framework/live_monitor.py`): the "Last 10 actions" panel now renders 3-axis driving actions in a legible control-oriented format, treating tiny pedal values (`<= 0.01`) as effectively zero so it cleanly shows `accel % | steer ...` or `brake % | steer ...` instead of raw vectors.

---

## [0.1.5] - 2026-05-21

### Changed
- **Live GUI** (`framework/live_monitor.py`): window shrunk from 1200×850 to 960×720; reward and observation panels are now independently scrollable (mousewheel supported); reward components are displayed in a fixed logical order (no more jumping); scalar observations are shown in stable obs-spec order rather than sorted by magnitude; subtle vertical grid lines added to all bar charts; a new "Last 10 actions" panel shows the most recent actions in a fixed sidebar.
- `framework/training.py`: `live_monitor.on_step()` now receives the current `action` so the actions panel can display it.

---

## [0.1.4] - 2026-05-21

### Documentation

- Add `docs/framework/` — one Markdown page per framework-side protocol
  (`GameAdapter`, the `GameSpec`/`RunConfig`/`ProbeSpec`/`WarmupSpec`/
  `PolicyExtras` config bundles, `BaseGameEnv`, `RewardCalculatorBase`,
  `BasePolicy`, `ObsSpec`), each with method contracts and a worked
  example. Linked bidirectionally from `CONTRIBUTING.md` ("Adding a new
  game") and `CLAUDE.md` (#220).

---

## [0.1.3] - 2026-05-20

### Fixed
- SC2: agents on BuildMarines, Simple64, and every other non-movement map were
  unable to train units, construct buildings, or issue any race-specific command
  because `FUNCTION_IDS` only contained 6 entries (movement + harvest).
  `FUNCTION_IDS` now covers all 118 Terran, Protoss, and Zerg build / train /
  morph / ability commands used in standard PySC2 play (fn_idx 0–117).
  `SPATIAL_FN_IDS` is auto-derived as the frozenset of fn_ids whose names end in
  `_screen` or `_minimap` (55 entries); every spatial function now gets a full
  `N×N` (`SCREEN_GRID_RESOLUTION²`, default 8×8 = 64 rows) block in
  `DISCRETE_ACTIONS`, giving a uniform `[command × location]` layout (3 583 rows
  total).  Race gating (`RACE_FUNCTION_IDS`, `fn_ids_for_race()`, private
  `_TERRAN_FN_IDS` / `_PROTOSS_FN_IDS` / `_ZERG_FN_IDS` sets) ensures that
  agents only ever see the actions valid for their race — this permanent mask is
  applied in every SC2 policy's `__call__` before the per-step
  `available_fn_ids` mask.  All four multi-head SC2 policies
  (`SC2GeneticPolicy`, `SC2CMAESPolicy`, `SC2LSTMEvolutionPolicy`, and the
  `SC2MultiHeadLinearPolicy` base) accept and propagate a `race` parameter.
  `N_FUNCTION_IDS` grows from 6 to 118 automatically; existing weight files
  migrate cleanly via the zero-default path.  (Closes #276)

---

## [0.1.2] - 2026-05-20

---

## [0.1.1] - 2026-05-20

### Documentation
- `README.md` now links directly to the
  `good first issue` filter, `CONTRIBUTING.md` documents the canonical
  issue-label taxonomy, and the shared issue template now applies the
  default `triage` label on newly opened issues.
- PR template (`.github/PULL_REQUEST_TEMPLATE.md`) now carries a
  `Closes #<issue>` line near the top so PRs auto-close their issue on
  merge.  `CLAUDE.md` gains a **Pull requests** section requiring every
  PR description to be filled in from the template with that
  `Closes #<issue>` link.
- `CLAUDE.md` brought back in sync with the codebase:
  - Documents all six supported games (adds CarRacing, BeamNG, Assetto
    Corsa alongside TMNF / TORCS / SC2) in the intro, repository-structure
    tree, and run examples.
  - Corrects the master-config location — configs are per-game under
    `games/<game>/config/`, not a top-level `config/` directory.
  - Refreshes the **Dependencies** section for the current Poetry group
    layout (core vs `tmnf` / `tmnf-test` / `torcs` / optional `sc2` /
    `assetto_corsa`, plus CarRacing/BeamNG out-of-group deps).
  - Adds the `sc2_neural_net` policy, the `log_stats_every_n_sims`
    training param, the SC2 `--eval` mode, the `attack_friendly_penalty`
    and `small_selection_bonus` SC2 reward keys, the
    `grid_search --local-workers` / `--local-worker-stagger` flags, the
    SC2 map-access-gate env vars, and the `main.py` `--track` / `--workers`
    / `--log-level` override flags.
  - Updates the `move_exploration_bonus` / `move_repeat_penalty`
    descriptions to match the issue #253 unit-position tracking fix.

### Added
- `POLICY_REGISTRY` and `register_policy` decorator in `framework/policies.py`; the five built-in policies (`hill_climbing`, `neural_net`, `epsilon_greedy`, `mcts`, `genetic`) are now self-describing with `POLICY_TYPE`, `LOOP_TYPE`, `VALID_POLICY_PARAMS`, and `_construct_or_resume`. `framework/training.py:_make_policy` is now a single `POLICY_REGISTRY` lookup plus a game-compatibility check (Phases B–D of #224).
- Phase C of #224: all game-specific policies migrated to thin registered subclasses. `games/tmnf/policies.py` now registers `neural_dqn`, `cmaes`, `reinforce`, and `lstm` as `@register_policy` subclasses of the framework algorithm classes; `games/sc2/sc2_policies.py` registers `sc2_genetic`, `sc2_reinforce`, `sc2_cmaes`, and `sc2_lstm`. Factory closures and loop-dispatch entries in both adapters removed for the migrated types; `build_extras` in TMNF adapter now returns `None`. Net: ~2 500 lines of duplicated algorithm code deleted.
- `BasePolicy.compatible_with(game_name)` class hook returning `(ok, migration_hint)`; the continuous-action framework policies (`hill_climbing`, `neural_net`, `genetic`) override it to reject SC2, replacing the SC2 adapter's free-function check. `GameSpec` gains a `game_name` field so the check has the game identity (Phase D of #224, #231).
- `_GradEntry` namedtuple exported from `framework/reinforce.py` and used by `TwoHeadREINFORCEPolicy` for per-step trajectory storage; re-exported from `games/sc2/sc2_policies.py` for backward compatibility.
- `framework/README.md`: developer guide documenting the policy registry, all five algorithm modules, per-algorithm adaptation hooks, and a worked example showing how to create a new game's policies from scratch.
- New post-merge workflow `.github/workflows/auto-version-bump.yml` that
  automatically runs after a PR is merged into `main`, infers release bump
  type from PR-template checkboxes (`Patch` default, `Minor`, `Major`),
  computes the next SemVer, and runs `scripts/release.py --no-tag` to bump
  `pyproject.toml` + `framework/version.py` and roll `## [Unreleased]` into
  a dated version section.
- Analytics reports now surface code version tags more prominently:
  single-run `results.md` includes a dedicated **Code Version** block, and
  grid-search `summary.md` includes a **Code Versions** section plus a
  per-experiment `Code version` stat row.
- Optional live training GUI (`--live-gui`) for both `main.py` and
  `grid_search.py`. The window updates during training (not post-run only):
  - reward-component bar chart per step with a 5-step rolling average, plus
    total step reward;
  - live observation visualizations using feature-aware layouts (scalar bars,
    x/y pair vectors, indexed strips, and quadrant grids when detected).
- **SC2 `attack_bonus` reward component** (issue #251).  New opt-in reward
  config key `attack_bonus` (default `0.0`) awards a flat bonus whenever the
  agent issues `Attack_screen` (fn_idx 3), regardless of whether the target
  is a visible enemy unit (click-to-attack) or on open ground (A-move).  Acts as
  a simpler alternative to enabling both `attack_move_bonus` and
  `click_attack_bonus` separately; all three can be active simultaneously.
  The contribution is tracked as a separate `"attack_bonus"` entry in
  `reward_components` and is normalised in cross-experiment grid-search
  summaries alongside the existing attack bonus components.
- **Analytics: reward component breakdown charts** (issue #252).
  - `framework.analytics.plot_reward_component_breakdown` — diverging stacked
    bar chart (one bar per greedy sim, positive components above zero, negative
    below) written to `reward_component_breakdown.png` alongside the existing
    per-component line chart.
  - `games.sc2.analytics.plot_gs_reward_component_breakdown` — cross-experiment
    diverging horizontal bar chart (one row per experiment, showing mean per-sim
    component contributions) written to `comparison_reward_breakdown.png` in the
    grid-search summary directory and linked from `summary.md`.
- **SC2 periodic stats logging** (issue #240).  Training now logs reward
  component totals and action-frequency ratios every `log_stats_every_n_sims`
  sims (default `10`, set to `0` to disable).  Covers all four SC2 greedy
  loops (`_greedy_loop`, `_greedy_loop_cmaes`, `_greedy_loop_genetic`,
  `_greedy_loop_q_learning`).  New training param: `log_stats_every_n_sims`
  (integer, default `10`, stored in `training_params.yaml`).
- **SC2 intra-run parallel evaluation** (issue #229).
  Population-based SC2 policies (`sc2_genetic`, `sc2_cmaes`, `sc2_lstm`,
  `sc2_cnn`) can now evaluate individuals concurrently across multiple
  local SC2 binaries.  Set `n_workers > 1` in `training_params.yaml`
  to spawn a persistent worker pool (one SC2 env per worker, spawn
  start method) — each generation's offspring are scored in parallel
  while the distribution update remains generation-synchronous (genetic
  and cmaes loop dispatch).
  New config keys: `n_workers` (default `1`),
  `worker_start_stagger_s` (default `5.0`),
  `worker_warmup_timeout_s` (default `90.0`),
  `worker_base_seed` (default `0`).  See the *Intra-run parallel
  evaluation* subsection in `CLAUDE.md` for sizing guidance.
- `framework.parallel_eval.ParallelEvaluator` — game-agnostic worker
  pool used internally by `train_rl` when `n_workers > 1`.

### Changed
- Phase D of #224 (#231): removed the `PolicyExtras` infrastructure. `framework/training.py:_make_policy` is now a single `POLICY_REGISTRY` lookup plus a compatibility check; `train_rl` no longer takes an `extras=` parameter and reads the greedy-loop type directly from `policy.LOOP_TYPE`. `GameAdapter.build_extras` and all per-game implementations are deleted; each adapter now registers its policy types via a side-effect import inside `build_game_spec`. The remaining SC2 policies (`sc2_cnn`, `sc2_neural_net`, `sc2_neural_dqn`) are now `@register_policy` classes. Misconfigured/unknown `policy_type` values fail fast before the game is launched.
- `SC2REINFORCEPolicy` is now a thin subclass of `framework.reinforce.TwoHeadREINFORCEPolicy`; all gradient math is inherited from the framework class, eliminating ~430 lines of duplicated REINFORCE code from `games/sc2/sc2_policies.py`. YAML champion format and test compatibility are preserved.
- `SC2LSTMEvolutionPolicy` is now a thin subclass of `framework.lstm.LSTMEvolutionPolicy` (which gained an optional `_template` keyword argument); all isotropic-ES mechanics are inherited, eliminating ~200 lines of duplicated ES code. The inner `SC2LSTMPolicy` individual is injected via `_template`.
- `framework.lstm.LSTMEvolutionPolicy.__init__` accepts a new keyword-only `_template` parameter: when supplied, it is used as the inner individual instead of constructing a `LSTMCore`. Existing call sites are unaffected (default `None`).
- Fixed `TwoHeadREINFORCEPolicy` handling of `hidden_sizes=[]`: the constructor now uses `list(hidden_sizes) if hidden_sizes is not None else [128, 64]` instead of `list(hidden_sizes or [128, 64])`, which incorrectly treated an empty list as falsy.
- Experiment output directories now use nested folders instead of encoding
  policy/grid params into one long experiment folder name:
  `experiments/<game>/<policy>/<map>/<experiment_name>/<param_1>__<param_2>...`.
  Single runs now live at `experiments/<game>/<policy>/<map>/<experiment_name>/`,
  and grid-search runs place the varied-parameter suffix in the final folder.
- Distributed grid-search coordinator now supports LAN-focused multi-machine
  home setups out of the box:
  - New `--bind-host` / `distribute.bind_host` to select the interface/IP the
    coordinator listens on.
  - New LAN-only default request filter (loopback/private/link-local source
    IPs only); override with `--allow-non-lan` /
    `distribute.allow_non_lan` when explicitly required.
  - Distributed runs now default to `local_workers=1`, so the driver/coordinator
    machine contributes one local worker by default while remote workers can
    join over the LAN.
- **SC2 `move_exploration_bonus` now decays explored cells** (issue #262).
  The grid-cell visit tracking added in #253 marked a cell explored *once per
  episode*, which (a) paid the agent to blanket-roam the whole screen to
  collect every per-cell bonus and (b) went permanently silent once the screen
  was covered, making *freezing in place* optimal — observed in training as
  units spamming moves everywhere and then hyperfixating in a small area. A
  cell now **expires** `move_exploration_decay_steps` env steps after the
  friendly-unit centroid last left it, so returning to a stale area is
  rewarded again and the bonus never goes silent. A stationary centroid keeps
  refreshing its own cell every step, so the anti-command-spam guarantee from
  #253 is preserved. Two new reward-config keys (both with sensible defaults,
  so existing configs keep working):
  - `move_exploration_grid_size` (int, default `8`) — cells per axis of the
    screen grid, replacing the previously hard-coded 8×8.
  - `move_exploration_decay_steps` (int, default `50`) — env steps before an
    explored cell may be rewarded again; `0` restores the previous permanent
    once-per-episode behaviour. Because the default is non-zero, the bonus can
    now pay more than `grid_size²` times per episode, increasing its effective
    magnitude versus pre-#262 runs — retune `move_exploration_bonus` if needed.

  The bundled `games/sc2/config/reward_config.yaml` is retuned to match: the
  `move_exploration_bonus` is lowered (`1.0` → `0.15`) and
  `move_exploration_decay_steps` raised (`50` → `120`) so the term re-rewards
  only genuine relocation and stays a minority contributor, and `score_weight`
  is raised (`10.0` → `100.0`) so task score dominates the shaping terms.

### Removed
- **Breaking (SC2 only):** the legacy bare-name SC2 policy types `cmaes`, `reinforce`, `lstm`, and `neural_dqn` are no longer constructible on the `sc2` game — they were only reachable through the now-deleted `build_extras` factories and cannot share the registry names used by their TMNF counterparts. Selecting one now fails with the standard "Unknown policy_type" error; use the `sc2_`-prefixed equivalents (`sc2_cmaes`, `sc2_reinforce`, `sc2_lstm`, `sc2_neural_dqn`). This pulls forward the breaking change originally scheduled for Phase E of #224.

### Fixed
- SC2 `.SC2Map` file race when multiple PySC2 binaries boot on the same
  host (issue #254). `games.sc2.client.SC2Client._make_sc2_env` now
  routes every `SC2Env` construction through a cross-process
  *map-access gate* (`games.sc2.map_access_gate.acquire_map_access_slot`)
  that enforces a minimum 5 s gap between consecutive grants. This
  covers not only the initial worker launches but every subsequent
  SC2 reboot — distributed local workers picking up successive
  experiments, intra-run parallel-eval workers (`n_workers > 1`), and
  any future SC2 multi-instance scenarios. The gate uses an
  `fcntl.flock`-serialised timestamp file under the system temp dir
  and is tunable via two env vars:
  - `GAMER_AI_SC2_MAP_GAP_S` — gap in seconds (default `5.0`; set to
    `0` to disable, e.g. for single-process runs).
  - `GAMER_AI_SC2_MAP_LOCK_PATH` — custom timestamp-file path (mainly
    useful for tests).

  As a complementary defence-in-depth, `grid_search.py --distribute
  --local-workers N` also launches the local worker subprocesses with a
  cascading 5 s delay (first immediate, second waits 5 s, third waits
  another 5 s, …). Tunable via the new `--local-worker-stagger` CLI
  flag or `distribute.local_worker_stagger` config key (default `5.0`;
  set to `0` to disable).
- `move_exploration_bonus` exploit: bonus now tracks actual unit centroid
  positions on an 8×8 screen grid rather than move command targets, so
  spamming `Move_screen` to many locations without moving units yields no
  repeated reward. Grid cells are marked visited whenever friendly units are
  visible, and the bonus fires at most once per grid cell per episode.
- Versioning + release system. `framework/version.py` resolves a
  runtime `code_version` string of the form
  `<PACKAGE_VERSION>+g<sha7>[.dirty]`; the value is persisted in every
  run's `experiment_data.json`, surfaced in the analytics summary
  table, and logged at startup by `main.py` and `grid_search.py`.
- `python main.py --version` prints the current code version without
  starting a run.
- `scripts/release.py` cuts a release: bumps `pyproject.toml` +
  `framework/version.py`, promotes `## [Unreleased]` in `CHANGELOG.md`
  to a dated `## [X.Y.Z]` section, commits, and tags `vX.Y.Z`.

---

## 2026-05-18

### Added
- Contribution guide (`CONTRIBUTING.md`), PR template, and issue
  templates (bug report / feature request / new game integration)
  (#223).
- SC2 reward shaping: `unit_loss_penalty`, `damage_taken_penalty`, and
  `passive_under_fire_penalty` — penalise army loss, friendly HP/shield
  damage, and standing idle while under fire (#230).
- SC2 reward shaping for small-unit selection micro (#243).

### Changed
- SC2 attack reward shaping persists across `no_op` chains until the
  agent issues a different action (#242).
- `CLAUDE.md` now documents the wall-clock interaction between
  `step_mul` and `max_apm` (#213).

---

## 2026-05-17

### Added
- SC2 `--eval` mode with configurable playback speed and per-step action
  logging (#211).
- Planning spec for the SC2 win-rate chart that will replace
  track-progress in analytics (#212).

---

## 2026-05-08

### Added
- `batch_run.sh` helper and matching grid-search configs for running
  multiple experiments back-to-back.
- Cross-run reward trajectory chart and per-experiment skipped-frame
  tracking in SC2 analytics (#193, #199).
- `sc2_neural_net` policy (TMNF-style MLP) and a massive grid-search
  template covering it (#203).
- Recursive cross-grid analytics report comparing whole grid-search
  families (#205).
- Full cross-game parameter abbreviation coverage in grid-search
  experiment naming (#204).

### Changed
- `idle_bonus` (SC2) is now unit-range aware — only granted when a
  friendly unit is inside combat range of a visible enemy (#202).
- `redo_analytics.py` now uses the shared analytics summary strategy and
  is robust to differing per-experiment reward configs (#200).
- Reward normalisation in analytics no longer amplifies small reward
  differences across runs with different reward configs (#193).

### Fixed
- Post-win SC2 rounds no longer stall: blocked-action streaks now
  trigger an army re-selection retry (#207).

---

## 2026-05-07

### Added
- `attack_move_bonus` and `click_attack_bonus` rewards for SC2
  `Attack_screen` actions (#163).
- `alert_count` observation; player and score-cumulative field names are
  now sourced from PySC2 directly rather than hard-coded by position
  (#158, #177).
- Hard-coded burst APM budget protection on top of the rolling
  token-bucket limiter (#162).
- Fail-fast validation for incompatible SC2 `policy_type` values and
  unknown `policy_params` keys (#179).
- SC2-specific cross-run charts in the grid-search summary (#181).
- CarRacing + SC2 integration / end-to-end tests, gated as a
  post-approval merge gate (#154) and scoped to relevant changed paths
  only (#174).
- `NEW BEST` SC2 log line now includes the full reward breakdown plus
  scalar outcome / reward / score (#189).
- SC2 reward shaping that discourages move-target hyperfixation; SC2
  grid-search templates re-aligned (#164).

### Changed
- Full SC2 documentation audit — `CLAUDE.md` and `games/sc2/README.md`
  synced to the current implementation (#176).
- SC2 analytics: reward-based run comparisons are now normalised across
  differing reward configs (#175).
- Movement exploration reward only fires when the target is at least
  the minimum-meaningful distance from the previous move target (#185).
- SC2 client caches action-mask `fn_id` lookups on the hot path (#178).
- `tests/README.md` no longer lists per-file test counts (they go stale
  immediately) (#191).

### Fixed
- Four root causes of poor SC2 genetic policy improvement (#157).
- SC2 genetic policy idle / `select_army` spam via available-actions
  masking (#161).
- `enemy_count_*` in SC2 observations now excludes neutral and ally
  units (#187).
- `Attack_screen` commands targeting friendly units are penalised
  (#186).

---

## 2026-05-06

### Added
- SC2-specific analytics plots: build order, supply cap, resource and
  army time-series; non-racing games now skip racing-only plots (#141,
  #147).
- `SC2CMAESPolicy` (`sc2_cmaes`, issue #108) and `SC2LSTMPolicy`
  (`sc2_lstm`, issue #109) (#143).
- `redo_analytics.py` — regenerate experiment analytics from saved data
  without re-running the training loop (#144).
- SC2 grid-search template and README for the CNN policy (#150).
- Rolling token-bucket APM limiting for SC2 (#148), measured in
  in-game seconds so caps are training-speed independent.
- Info-log split: compact per-episode lines, expanded reward breakdown
  on `NEW BEST` (#149).
- Rich SC2 observation preset filled out: selected-unit shields/energy,
  screen visibility fraction, anti-air density, mean weapon cooldown
  (#151).
- Azure infrastructure: VM cloud-init installs the selected game on
  boot; coordinator/worker scripts gained a `-Game` flag and route
  workers by game (#152).

### Fixed
- Post-beacon `select_army` spam in SC2 minigames; minimap beacon
  locator added to the minigame observation (#140).

---

## 2026-05-05

### Added
- Fog-of-war belief system wired into `SC2Env` (issue #111, #136).
- Rich SC2 observation preset extended with 15 missing PySC2 features
  (#135, #137).
- Two-head REINFORCE policy with available-actions masking (#131).
- `tests/README.md` with per-test rundown and runtime analysis (#134).

### Changed
- SC2 spatial action head: the 9-cell argmax is replaced with a
  continuous `(x, y) ∈ [0, 1]²` sigmoid head; `DISCRETE_ACTIONS` reshaped
  around an 8×8 grid; `no_op` is now a first-class action (issues
  #122, #126, #127; #132).

---

## 2026-05-03 – 2026-05-04

### Added
- `SC2NeuralDQNPolicy` (`sc2_neural_dqn`) with available-actions
  masking (#120, #130).
- Human-vs-AI interactive `--play` mode for SC2 (#117).
- Planning spec for the SC2 action and observation redesign (#129,
  feeds #122 / #126 / #127).

### Fixed
- Episode-length curriculum scaling is now also applied to
  `NeuralNetPolicy` in the greedy loop (#119).

---

## 2026-05-02

### Added
- `SC2GeneticPolicy` (`sc2_genetic`) with a multi-head individual
  representation — separate fn_idx and spatial heads (#113).
- Full 1v1 RL training loop against the built-in SC2 bot (#112).
- SC2 CNN policy (`sc2_cnn`) trained by isotropic evolutionary strategy
  on feature-layer pixel observations (#116).

### Changed
- `main.py` / `grid_search.py` are now game-agnostic via an adapter
  pattern; the same scripts drive every game under `games/<name>/`
  (#115).

---

## 2026-05-01

### Added
- Framework support for partial observability — belief decay and a
  scouting urge signal (#98).
- Per-game `README.md` files under `games/<name>/` documenting
  installation, setup, and policy reference, plus root README tables of
  contents (#102).

### Fixed
- Test dependency wiring and a batch of failing tests (#100).

---
