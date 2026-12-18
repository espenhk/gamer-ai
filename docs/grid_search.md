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
