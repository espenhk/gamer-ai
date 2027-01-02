# Analytics

Moved from `CLAUDE.md` (#539).

## Paired comparison (`framework.compare_eval`)

Compares two policies on the same evaluation episodes.

```bash
python -m framework.compare_eval a.jsonl b.jsonl [--out comparison.json] [--threshold-se 2]
```

A file is either the JSON lines of [`games.sc2.benchmark score --seeds`](../games/sc2/README.md#seeded-evaluation-and-paired-comparison)
or the `results/eval_*.json` of `main.py <experiment> --eval` (CarRacing, Atari and the other seeded-eval games). The score
compared is `score`, else `standard_score`; never the shaped `reward` unless `--score-key reward` asks for it.

Episodes are matched by seed. The JSON (printed, and written with `--out`, never overwriting) holds both means and
sample standard deviations, `difference_b_minus_a` (mean of the per-seed differences), `standard_error`
(their sample standard deviation / √n), `difference_in_se` (`null` when the standard error is 0), and the counts of
seeds B scored `higher`, the `same` and `lower`.

It refuses, naming the difference, when the seed sets or the score-affecting settings differ. To compare on purpose
across a setting (two action sets on the same map), name it: `--allow-different fn_subset`; the output lists it.
`--eval` records the track or map and the episode step cap as `settings`. Files written before that are checked on
the game and CarRacing's episode-length note only, with a warning: their episode length may differ unnoticed.

There is no verdict by default. `--threshold-se X` adds `verdict`: `PASS` when B − A is more than X standard errors,
else `FAIL` with exit code 1. Exit code 2 means the files could not be compared. One training run per policy says
nothing about run-to-run spread, whatever the standard error.

## StarCraft II replay viewer (`games.sc2.tools`)

`python -m games.sc2.tools.record_episodes` records a saved policy on fixed episode seeds, and
`python -m games.sc2.tools.build_viewer` turns one or two recordings into a self-contained HTML viewer. See
[Recording episodes and the replay viewer](../games/sc2/README.md#recording-episodes-and-the-replay-viewer).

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

Every top-down TMNF plot (`probe_paths`, `cold_start_best_run`, `greedy_best_run`,
`comparison_paths`, `trajectory_overlay`, `speed_map`, the dashboard's paths and `best_lap_trace`)
is seen from above: world z up the page and x increasing to the **left** (`games/tmnf/topdown.py`),
so a left turn looks like a left turn. Figures saved before issue #739 (all but `best_lap_trace`)
plot x to the right and are mirror images; `redo_analytics.py` redraws them.

The finish-time panels draw the track's medal times from `tracks/registry.yaml` when it has them,
and say that lap times are the game's finish times.

Finish times are race-clock seconds (TMNF: the game's own finish time; see the
[TMNF README](../games/tmnf/README.md#termination)). TMNF keeps driving after a finish (auto-respawn), so the env
reports the episode's best lap as `finish_time_s`; an episode with any completed lap counts as
finished, and paths are broken at the respawn. Runs saved before this hold wall-clock
`elapsed_s` (and no time at all for lapped episodes); the TMNF report scales those by
`training_params["speed"]`, which is an estimate.

Env steps count the greedy phase (this invocation only for a resumed SB3 run). No per-episode
timestamps are stored, so the wall-clock axis is greedy time apportioned by steps.

Which episodes carry a trajectory (`GreedySimResult.trace`):

| Training loop | Traces |
|---|---|
| hill climbing, Q-learning family | every episode, thinned beyond about 400 (see below) |
| CMA-ES, genetic | one per generation, thinned likewise |
| SB3 (PPO, SAC, ...) | an evenly thinned sample of at most about 400, plus recent new bests |
| AlphaZero | none |

TMNF traces also hold the race time of each sample (`time_ms`). Their `throttle_state` has one
entry per `throttle_every` env steps: every step in the framework loops; in SB3 runs one per
position sample, as applied to the game (accel and brake 0/1, steer -1 to 1). SB3 runs saved
before #723 have no controls.

`best_lap_trace.png` (TMNF) shows the lap of `best_lap_trace.json.gz` when the run has one (every
tick, real controls), else the fastest traced finished lap, cut at its finish: the path
against the centre line coloured by speed, sideways distance and speed next to the first finished lap, and
throttle, brake and steering where recorded. Lap times are the game's finish times (runs from before
#599: 98% centre-line progress).

The speed map also needs `RunTrace.speed_trace`: TMNF runs saved before #560, and SB3 runs saved
before it, have none (nor, for SB3, progress or finish times), so those plots are skipped.

**Bulk data in long runs (#729).** Beyond about 400 episodes an unbudgeted run keeps a record's
bulk fields (what `GreedySimResult.slim()` strips: `trace`, `weights`, `obs_averages`, `xy_hist`,
build order and series) for an evenly thinned sample plus recent new bests, the best reward, the
latest improvement and the first and fastest finish (`framework/sim_retention.py`). Plots that
read them are drawn from that sample, and heat maps are sums over it; `results.md` then says
"cover N of M episodes" (`framework.analytics.sample_note_md`). Table numbers and improvement
markers come from the scalar fields, which every record keeps, so they and `experiment_data.json`
are complete. Those fields still grow, by about 2.8 KB per episode on SC2-sized records. A budgeted chunk keeps everything and writes it to
`chunk_data.json` (SB3 thins its traces there too).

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
