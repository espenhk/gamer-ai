# Grid search

Moved from `CLAUDE.md` (#539).

```bash
python grid_search.py games/<game>/config/my_grid.yaml
```

Ready-made templates ship per game (e.g.
`games/sc2/config/grid_search_template.yaml`,
`games/torcs/config/gs_genetic.yaml`). Pick the target game with `--game`
(choices: `tmnf`, `beamng`, `car_racing`, `torcs`, `sc2`, `rocket_league`,
`iracing`, `atari`, `gym_classic`, `gym_mujoco`, `vizdoom`, `assetto`, `minerl`).

Set any param to list to sweep it:

```yaml
base_name: "gs_v1"
training_params:
  mutation_scale: [0.05, 0.1, 0.2]   # 3-way sweep
  n_sims: 50
reward_params:
  centerline_weight: [-0.1, -0.5]    # 2-way sweep
```

Creates one experiment per Cartesian-product combination (3 × 2 = 6 here). Names encode only varied params: `gs_v1__ms0.05__cw_n0.1`.

Two settings are lists themselves: for `screen_layers` / `minimap_layers` (`sc2_cnn`) a plain
list is the value, and only a list of lists is a sweep. Other list settings, such as
`hidden_sizes`, go as a plain list under `training_params.policy_params`; at the top level
they are a sweep (`hidden_sizes: [[64, 64], [128, 128]]` compares two networks).

## Policy settings at the top level

Policy settings may be written at the top level of `training_params` (`population_size`,
`initial_sigma`, `learning_rate`, ... : `POLICY_PARAM_MAP` in `framework/experiment.py`), which is
how they are swept. Each experiment's saved `training_params.yaml` keeps the top-level key, holds
the same value under `policy_params` and is marked `settings_format: 2`, meaning the policy reads
`policy_params` only. So `main.py` (resume, `--eval`, `--play`, `--bc`) builds what
`grid_search.py` trained. When a key is in both places in the grid config, the top-level value is
the one trained and saved.

The key is copied, not moved, because the training loop reads `mutation_scale` / `mutation_share`
at the top level and reports read the swept keys there. A setting the policy does not take is not
copied, and a file with none is written as before, without the marker. To change a value in a
saved experiment, edit it under `policy_params`; in a file without the marker, also add the line
`settings_format: 2`, or a recorded value may win (a warning says so).

### Folders written before the marker

A top-level setting the policy takes has two possible meanings in such a folder: `grid_search.py`
passed it to the policy, `main.py` passed only `policy_params`. It is settled in this order, and
the file is not changed:

1. Comment lines of the game's master config in the file: a `main.py` copy, so `policy_params` is
   what the policy got.
2. The parameters a finished run recorded (`results/experiment_data.json`, or the chunk files of
   `scripts/long_run.py`): the recorded value; a setting with none recorded was not passed.
3. Nothing is needed if both meanings give the policy the same settings.

Otherwise the run is refused before anything is built or written, and the message gives the lines
to add for either meaning. That a file has no comments is no evidence that a grid search wrote it.

A grid folder has a record unless its first run was interrupted before it finished, or it is the
folder on a **distributed worker**: a worker writes no `experiment_data.json` (the coordinator's
folder of the same combination has one). Such folders, written by an earlier version, are refused
until settled; running `grid_search.py` on them again also rewrites them with the marker.

`python main.py <base_name>/<params> --game <game>` (or the folder's directory) continues one
combination; see "Naming an experiment" in the [README](../README.md#naming-an-experiment).
