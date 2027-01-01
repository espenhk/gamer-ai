# Analytics

Moved from `CLAUDE.md` (#539).

## Analytics (`framework/analytics.py`)

Called automatically at end of each experiment/grid-search run. Writes plots and summary JSON to `experiments/<track>/<name>/results/`. Skipped phases produce no output files.

**TMNF long-run report (#560).** `games/tmnf/long_run_plots.py` writes aggregated plots and a
short `summary.md` next to `results.md` for any run with greedy sims. Everything is windowed,
binned or sampled, so cost and image size do not grow with run length. Above 1000 greedy sims
(`LONG_RUN_SIMS`) the per-sim plots and the per-sim table are omitted (PNGs left over from an
earlier report are not deleted). "Episode" means one greedy sim (a generation for CMA-ES and
genetic).

| File | Shows |
|---|---|
| `long_run_dashboard.png` | Reward, progress heatmap, termination share, finish rate, finish times, paths |
| `learning_curves.png` | Median, mean, 10-90 and 25-75 percentile bands, best so far; vs episode and env steps |
| `progress_heatmap.png` | Where episodes ended, per training bin |
| `termination_share.png` | Termination reasons over training |
| `finish_progression.png` | Finish rate, finish times, personal bests (only once something finishes) |
| `trajectory_overlay.png` | Sampled paths coloured red (early) to green (late), plus one panel per quarter |
| `speed_map.png` | Speed along the centerline, first vs last fifth of training, and the difference |
| `reward_components_trend.png`, `action_mix_trend.png` | Reward components; accel / brake share |

Finish times are race-clock seconds. TMNF keeps driving after a finish (auto-respawn), so the env
reports the episode's best lap as `finish_time_s`; an episode with any completed lap counts as
finished, and paths are broken at the respawn. Runs saved before this hold wall-clock
`elapsed_s` (and no time at all for lapped episodes); the TMNF report scales those by
`training_params["speed"]`, which is an estimate.

Env steps count the greedy phase (this invocation only for a resumed SB3 run). No per-episode
timestamps are stored, so the wall-clock axis is greedy time apportioned by steps.

Which episodes carry a trajectory (`GreedySimResult.trace`):

| Training loop | Traces |
|---|---|
| hill climbing, Q-learning family | every episode |
| CMA-ES, genetic | one per generation |
| SB3 (PPO, SAC, ...) | an evenly thinned sample of at most about 400, plus recent new bests; TMNF also keeps the first finished and the fastest lap |
| AlphaZero | none |

TMNF traces also hold the race time of each sample (`time_ms`). Their `throttle_state` has one
entry per `throttle_every` env steps: every step in the framework loops; in SB3 runs one per
position sample, as applied to the game (accel and brake 0/1, steer -1 to 1). SB3 runs saved
before #723 have no controls.

`best_lap_trace.png` (TMNF) shows the lap of `best_lap_trace.json.gz` when the run has one (every
tick, real controls), else the fastest traced finished lap, cut at its finish: the path
against the centre line coloured by speed (seen from above; `trajectory_overlay.png` plots world
x/z unflipped, so it is mirrored), sideways distance and speed next to the first finished lap, and
throttle, brake and steering where recorded. Lap times are taken at 98% centre-line progress, not
at the line (#599, #632).

The speed map also needs `RunTrace.speed_trace`: TMNF runs saved before #560, and SB3 runs saved
before it, have none (nor, for SB3, progress or finish times), so those plots are skipped.

**Per-episode weights (#714).** `GreedySimResult.weights` is kept only when the snapshot holds
at most `framework.training.MAX_SIM_WEIGHT_VALUES` (2,000) numbers, because every episode's
record stays in memory and in `experiment_data.json`. The TMNF and TORCS weight-evolution plots
read it and are skipped, with a log line, when it is absent. The champion itself is always saved
in the weights file.

**Per-game report declaration (#443).** A game's `analytics.py` may define a
`framework.analytics.GameAnalytics` (greedy-table columns from `GREEDY_COLUMNS`
or custom `GreedyColumn`s, plus a headline metric fn/label/formatter) and pass
it to `_greedy_table_md(data, analytics)`, `_task_metrics_table_md(data,
analytics)` and `save_grid_summary(..., analytics=)`. Omitting it renders the
racing report (Progress / Finish Time / Mean abs lat).

**Capability flags (#445).** `GameAnalytics` also carries `supports_throttle`,
`supports_path` and `supports_finish_time` (default `True`). A game lacking a
capability declares it `False` once in its `analytics.py`; shared helpers
(`plot_task_metrics`, `_task_metrics_table_md`, and the TMNF/TORCS
`plot_*_best_run` / `plot_*_action_dist` / `plot_probe_paths`, via their
optional `analytics` argument) then skip the matching plots/tables. Games
still own their `save_experiment_results`; pass your `*_ANALYTICS` instance
to the shared helpers you call.
