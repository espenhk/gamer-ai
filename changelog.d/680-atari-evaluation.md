section: Fixed

- `--game atari --eval` of an SB3 policy (`ppo`, `a2c`, `qr_dqn`, ...) failed with `no model`; it now
  loads the saved model as the other games do, with `--eval-model final` (default) or `best`.
- Atari `--eval` plays the held-out seeds, writes `results/eval_<model>.json` with `settings`
  (`--eval-output` overrides; `framework.compare_eval` reads it), and honours `--eval-model mean` for
  `cmaes`. The printed score is now the native game score, not the shaped reward. `reinforce` still
  samples its actions, from a generator `--eval` seeds, so a second evaluation repeats the first.
- **Breaking for Atari runs with such a seed:** a `policy_params.seed` from 1,000,000,000 to
  1,000,009,999 (the held-out seeds) is now refused, when training, when resuming an existing run and
  by `--eval`. The experiment's files are left untouched.
