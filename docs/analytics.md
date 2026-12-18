# Analytics

Moved from `CLAUDE.md` (#539).

## Analytics (`framework/analytics.py`)

Called automatically at end of each experiment/grid-search run. Writes plots and summary JSON to `experiments/<track>/<name>/results/`. Skipped phases produce no output files.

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
