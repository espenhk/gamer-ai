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
saved experiment, edit it under `policy_params`.

### Folders written before the marker

When such a folder has a top-level setting the policy takes, what it was trained with is
established in this order, and the file is not changed:

1. The parameters a finished run recorded (`results/experiment_data.json`, or the chunk files of
   `scripts/long_run.py`): the recorded value; a setting with none recorded was not passed.
2. Who wrote the file: `main.py` copied the master config, comments and all, and passed nothing
   from the top level; `grid_search.py` wrote a plain YAML dump and passed everything.

If neither decides, or the file holds two different values that no record settles and `main.py`
did not write it, the run is refused before anything is built or written. Put the trained value
under `policy_params` (leave it out if the policy's default was used) and add the line
`settings_format: 2`.

`python main.py <base_name>/<params> --game <game>` (or the folder's directory) continues one
combination; see "Naming an experiment" in the [README](../README.md#naming-an-experiment).
