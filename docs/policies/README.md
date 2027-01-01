# Policies

Moved from `CLAUDE.md` (#539). Per-policy hyperparameter tables and reasonable-choice notes are in
[`hyperparameters.md`](hyperparameters.md); the `BasePolicy` method contract is in
[`../framework/policies.md`](../framework/policies.md).

Framework policies live in `framework/policies.py`, with additional game-specific policies under `games/<name>/`. All inherit `BasePolicy`. Active policy set via `policy_type` in `training_params.yaml`. The `BasePolicy` method contract (`__call__` / `update` / `save` / trainer-state, the weight-file format, and the "missing key → 0.0" migration rule) is documented in [`docs/framework/policies.md`](../framework/policies.md).

| `policy_type` | Class | Algorithm |
|---|---|---|
| `hill_climbing` | `WeightedLinearPolicy` | Mutate-and-keep. Includes probe + cold-start phases. |
| `neural_net` | `NeuralNetPolicy` | MLP (pure numpy). Mutate-and-keep on network weights. |
| `epsilon_greedy` | `EpsilonGreedyPolicy` | Tabular Q-learning, ε-greedy exploration, ε decays per episode. |
| `ucb_q` | `UCBQPolicy` | Tabular UCB1 online Q-learner (renamed from `mcts`; **not** tree search — no env cloning, builds Q/count tables over real episodes). |
| `genetic` | `GeneticPolicy` | Population of `WeightedLinearPolicy` instances. Evolutionary selection + crossover + mutation. |
| `cmaes` | `LinearCMAESPolicy` | `(μ/μ_w, λ)-CMA-ES` (Hansen 2016) over flat `WeightedLinearPolicy` weights. Automatic step-size + covariance adaptation; `covariance: diagonal` for large weight counts. |
| `neural_dqn` | `NeuralDQNPolicy` | Deep Q-learning with replay buffer + target network. Double-DQN target, Huber loss, and gradient clipping on by default; optional Dueling architecture (see DQN knobs below). |
| `reinforce` | `DiscreteREINFORCEPolicy` | Monte Carlo policy gradient (optional running-mean baseline). |
| `lstm` | `LSTMCoreEvolutionPolicy` | Recurrent (LSTM) policy, trained by evolutionary search over network weights. |
| `alphazero_mcts` | `AlphaZeroMCTSPolicy` | **Real** model-based MCTS (pure numpy): PUCT tree search expanded by cloning + stepping the env, guided by a policy/value net trained from self-play. Needs a cloneable simulator — see below. |
| `cnn` | `CNNEvolutionPolicy` | Pure-numpy CNN (2 conv layers + adaptive pool + FC trunk) with a `tanh` Box-action head, evolved by isotropic ES (`LOOP_TYPE = "cmaes"`). Needs dict observations `{"flat", "spatial"}`; `framework/cnn_policy.py`, shared with `sc2_cnn`. Rejected on SC2. |
| `cnn_discrete` | `CNNDiscreteEvolutionPolicy` | Same CNN/ES as `cnn` but with an argmax head over the game's `discrete_actions` (emits the chosen row), for `Discrete(N)` pixel games such as ViZDoom. `policy_params`: `population_size`, `initial_sigma`, `eval_episodes`, `conv1_out`, `conv2_out`, `pool_h`, `pool_w`, `kernel`, `fc_dim`; the game adapter injects `_n_channels`. |

**Discrete action sets.** On Atari, `hill_climbing`, `neural_net`, `genetic`, `cmaes` and `lstm`
have one output per action and send the highest one
([score head](../framework/policies.md#score-head-one-output-per-action)); elsewhere they emit the
values described in each game's README.

**Gradient deep-RL policies (Stable-Baselines3-backed).** These wrap SB3 /
SB3-Contrib algorithms behind `BasePolicy` and share `LOOP_TYPE = "sb3"` (SB3
owns its own training loop, driven by `framework/sb3_support.py`).  They live in
`framework/sb3_policies.py`, register at framework load, and import the heavy
SB3 / torch stack lazily.  Install with `poetry install --with deep_rl`.

| `policy_type` | Class | Algorithm |
|---|---|---|
| `ppo` | `PPOPolicy` | Proximal Policy Optimization (on-policy, clipped surrogate + GAE). |
| `a2c` | `A2CPolicy` | Advantage Actor-Critic (synchronous on-policy). |
| `sac` | `SACPolicy` | Soft Actor-Critic (off-policy, max-entropy; **continuous action only**). |
| `td3` | `TD3Policy` | Twin Delayed DDPG (off-policy deterministic; **continuous action only**). |
| `qr_dqn` | `QRDQNPolicy` | Quantile-Regression DQN (distributional value; SB3-Contrib). Wraps the env's `Box` into a `Discrete` index over `discrete_actions`. |
| `recurrent_ppo` | `RecurrentPPOPolicy` | PPO with an LSTM policy (gradient-trained recurrence; SB3-Contrib). The gradient counterpart to the ES-trained `lstm`. |

SB3 policy budget is governed by `policy_params.total_timesteps` (default
`n_sims × steps_per_sim`, `steps_per_sim` default `1000`); one
`GreedySimResult` is recorded per completed episode, and the trained model is
saved next to `policy_weights.yaml` as `*_sb3_model.zip`.  All SB3 policies are
gated off SC2 (its multi-head `[fn_idx, x, y, queue]` action encoding is not a
plain `Box`/`Discrete`) — use the `sc2_`-prefixed policies there.

**Machines that disappear.** To keep a run alive across containers, see
[`docs/long_runs.md`](../long_runs.md), which also covers resume for non-SB3 policies.

**Crash-safe resume.** Every `total_timesteps` seen by `total_timesteps()` is
an absolute target, not a per-invocation budget: re-running
`python main.py <name> --game <game>` against an experiment that already has a
saved SB3 checkpoint resumes training toward that same target instead of
restarting from zero. Every `checkpoint_freq` env steps (default `10_000`,
tunable via `policy_params.checkpoint_freq`, `0` disables periodic saves —
a final checkpoint is still written when `learn()` returns or the run is stopped), the SB3 loop
(`framework/sb3_support.py`) writes `*_sb3_checkpoint.zip` — the latest
training state (model weights + optimizer + cumulative timestep counter) —
distinct from the best-reward `*_sb3_model.zip` snapshot used for inference.
A resume, under a run budget or not, replaces that snapshot only with an episode that beats its score,
and `patience` counts from that score too: episodes below it do not count as improvements. The score
is the highest of what `*_sb3_best.json` (written by runs without a budget), the checkpoint's episode
history and `run_progress.json` give: each can be out of date, and too high a score only delays saving a
new best. If none of them can say (say, the run resumes from the snapshot itself, or the history no
longer reaches back to it), the snapshot is left unchanged on this and later resumes, and the log says so.
To have a new one saved, or
to start the comparison afresh after a reward change, move `*_sb3_model.zip` elsewhere: the recorded
best is then void and the next finished episode becomes the best.

A run that starts **without a model** (neither checkpoint nor best-reward snapshot; a
[warm start](#warm-start) is one) inherits nothing from the folder: a leftover `run_progress.json`,
`*_sb3_best.json` or `*_sb3_replay_buffer.pkl` is moved, untouched, into
`discarded/<timestamp>-leftovers/`, with a warning; so is a TMNF best lap (`best_lap_trace.json.gz`,
`best_lap_state.json`). Such a set holds no policy: only the newest one is kept, counted apart from
the policy sets, and `--restore-discarded` of it would leave the folder without a model (rename it to
keep it). The score of a new best is written after the model is serialised and just before it is
renamed into place, so a run killed in between asks too much of the next episode instead of letting a
worse one replace the new best.
Off-policy algorithms (`sac`, `td3`, `qr_dqn`) additionally persist their
replay buffer to `*_sb3_replay_buffer.pkl` at the same cadence, since losing
the buffer on a multi-day run would mean re-warming it from scratch. On
resume, `_SB3Policy.build_model()` loads the checkpoint (falling back to the
best-reward snapshot if no checkpoint exists yet) and the replay buffer if
present (with an empty buffer it collects `learning_starts` new steps before updating again), and
`run_sb3_loop` computes `remaining = target_total_timesteps -
model.num_timesteps` so training stops at the same absolute target regardless
of how many times the process crashed and resumed. SB3 checkpoints and replay buffers use SB3's own (pickle-based) format: only resume from a trusted source. **`--re-initialize` is
ignored when a `*_sb3_checkpoint.zip` exists** (unless the folder is refused for its
observation/action encoding, which cannot be resumed) — a checkpoint exists
specifically to be resumed after an interruption, so honoring the flag there
would set aside in-progress training on the routine relaunch that
follows any crash/restart (a logical contradiction between "resume this
checkpoint" and "start fresh"). A warning is logged when this happens. With
no checkpoint present, `--re-initialize` moves the saved policy (with the best-reward
`*_sb3_model.zip`) into `discarded/` and starts fresh, as with any other policy. To genuinely
start over from an existing checkpoint (e.g. after a code change invalidates it),
move `*_sb3_checkpoint.zip` / `*_sb3_replay_buffer.pkl` out of the experiment directory
first; `--re-initialize` then moves the rest into `discarded/<timestamp>/` (see
[Starting over](../../README.md#starting-over---re-initialize)).

`alphazero_mcts` is gated off every current game (`compatible_with` returns
`False` for TMNF/SC2/TORCS/CarRacing/BeamNG/Assetto/Rocket League/iRacing/Atari/gym_classic/gym_mujoco/MineRL)
because their envs bind to live processes/sockets and cannot be cloned for tree
expansion.  To enable it on a game, give that game's env a `clone()` method (or
make it `copy.deepcopy`-able) and drop it from
`framework.alphazero._NON_CLONEABLE_GAMES`.

`SimplePolicy` = non-trainable hand-coded PD baseline (see `steering.py`).

**Stopping a run.** While an SB3 policy trains, SIGINT (Ctrl+C) and SIGTERM stop it
after the current env step and save model, optimiser state and (off-policy) replay
buffer; the log says at which step. Without a run budget the process then ends
with `KeyboardInterrupt`, as before, and a second signal gives up on saving. Under
`scripts/long_run.py` the chunk's results are written first, and further signals are
ignored until the state is saved (a container stop signals the harness and the
trainer alike); the harness kills the trainer only after its stop wait. For CarRacing
(18 features) a 1,000,000-transition buffer is 168 MB on disk and was written in
about 0.2 s (extrapolated from 200,000); saving replaces the old file atomically,
so it needs that much free space twice. A kill that cannot be caught (SIGKILL, a
lost machine) still loses everything since the last checkpoint; if it lands
between the model and the buffer of one save, the resume says so and continues
from the model's step with the older buffer.

### Warm start

`policy_params.warm_start_from` starts a **new** experiment from another run's
networks, for example to continue training under a different reward config. It is a
path (relative to the repository root, where `main.py` and `grid_search.py` run) to
an experiment directory, or to one of its model zips. In a directory,
`warm_start_model` picks `final` (default, `*_sb3_checkpoint.zip`, the state at the
last save) or `best` (`*_sb3_model.zip`), as `--eval-model` does.

```yaml
policy_type: sac
policy_params:
  total_timesteps: 500000
  warm_start_from: experiments/car_racing/sac/car_racing/sac_validation
```

| What | In the new experiment |
|---|---|
| Actor, critics and target networks (PPO/A2C: including the action noise) | copied |
| Optimiser state | reset: its statistics describe gradients of the old reward |
| SAC entropy coefficient | copied (learned or fixed, as the source had it) unless `ent_coef` is set; reset to 1.0 it would push a trained policy back towards random |
| Replay buffer | empty; `warm_start_replay_buffer: true` copies it, old rewards included (and with it the source's `buffer_size`) |
| Off-policy warm-up (`learning_starts`) | filled by the loaded policy, not random actions; no updates until it is over |
| QR-DQN exploration | starts at `exploration_final_eps` instead of 1.0 |
| Step counter, schedules, best reward | start from 0, toward this run's `total_timesteps` |
| Other hyperparameters | this experiment's `policy_params` |

**The score can fall far below the source once updates begin** (after
`learning_starts`), and the drop can come tens of thousands of steps later, not
at once. A likely cause, not isolated, is that the critics still predict returns of
the old reward while fresh optimisers make full-size updates from a small buffer of
one policy's own driving. Try a longer `learning_starts` and a lower
`learning_rate` first, and judge the run against its source with held-out
evaluation (`main.py --eval`), not by the first episodes.

The source is only read. It must have the same observation and action spaces, the
same algorithm family (PPO and A2C share one) and network shapes, and, where it has
a `*_obs_scales.json` record, the same feature names and scales; otherwise the run
stops with a message. A source without that record (saved by an older version) is
accepted with a warning. Once the new experiment has a saved model of its own, a
rerun resumes that and ignores `warm_start_from`. A `warm_start_replay_buffer`
needs the source's `*_sb3_replay_buffer.pkl`, which long-run snapshots leave out by
default. Under `scripts/long_run.py` the source directory must be present on the
machine when the new run first starts.

### Exploration is off in evaluation

`--eval`, `--play` and the SC2 benchmark switch exploration off on the champion
they load: the saved `epsilon` and the UCB bonus are not used, and nothing is
learned. Policies that are stochastic by design have no such setting and keep
sampling. The output says which. Training is unaffected.

| `policy_type` | In evaluation |
|---|---|
| `neural_dqn`, `sc2_neural_dqn` | Highest Q value (epsilon 0); unavailable SC2 functions stay masked. |
| `epsilon_greedy` | Highest Q value (epsilon 0); action row 0 for a state not in the table. |
| `ucb_q` | Highest Q value, without the UCB bonus; action row 0 for a state not in the table. |
| `qr_dqn` and the other SB3 policies | `predict(deterministic=True)`. |
| `reinforce` | **Sampled** from the policy. |
| `sc2_reinforce` | Function **sampled** from the policy, click at the mean. |
| `sc2_lstm` | Function and click cell **sampled** from the policy. |

The other policies act deterministically once loaded and print nothing.

What a Q-table champion does depends on how observations are binned into states
([How states are formed](hyperparameters.md#how-states-are-formed)). A state
that training never visited plays action row 0, and how often that happens
depends on the game, `n_bins` and the amount of training. Atari `--eval` prints
the share of such steps.

Which command supports which policy is in the game READMEs: the held-out
`--eval` of CarRacing and the Gymnasium games does not load DQN or Q-table
policies.

### Choosing a policy

| Situation | Start with | Why / constraints |
|---|---|---|
| Fastest sanity check on a continuous `[steer, accel, brake]` game | `hill_climbing` | No `policy_params`, tiny weight files, and one real episode per greedy sim. Great for validating observations and rewards before spending more compute. |
| Linear control underfits but you still want a cheap evolutionary baseline | `neural_net` | Same mutate-and-keep loop as `hill_climbing`, but with a small MLP for non-linear feature interactions. |
| Cheap simulator and noisy / non-smooth rewards | `genetic` or `cmaes` | Population methods parallelise well and tolerate noisy returns, but budget scales with `population_size` (and `eval_episodes` when present). |
| Best sample-efficiency on a discrete action library | `neural_dqn` or `qr_dqn` | Replay + target networks reuse data far better than evolutionary search; size these runs in env steps, not just episodes. |
| Simple episodic policy-gradient baseline on a discrete action set | `reinforce` | Fewer moving parts than DQN; useful when you want a small, easy-to-reason-about gradient baseline. |
| Partial observability / memory matters | `lstm` or `recurrent_ppo` | `lstm` if simulations are cheap and ES search is acceptable; `recurrent_ppo` if sample efficiency matters more. |
| Native continuous `Box` control with gradient RL | `sac` or `td3` | SB3-backed continuous-control baselines; `sac` is usually the safer first try, `td3` the deterministic alternative. |
| Discrete control with a mature on-policy SB3 baseline | `ppo` | Strong first choice when you want a standard library implementation instead of the pure-numpy policies. |
| Tiny discrete state space after coarse binning | `epsilon_greedy` or `ucb_q` | Tabular methods are only practical when `n_bins` stays small enough that the table is still visitable. |
| Cloneable deterministic simulator and you explicitly want planning | `alphazero_mcts` | Only appropriate when the env can be cloned cheaply; all currently supported games are gated off today. |
| Pixel observations (ViZDoom, or any game exposing `{"flat", "spatial"}` dict obs) | `cnn_discrete` (Discrete actions) or `cnn` (Box actions) | The only policies that consume the spatial observation. ViZDoom's adapter rejects every other `policy_type`. |
| Any SC2 run | `sc2_genetic`, `sc2_hierarchical`, `sc2_cmaes`, `sc2_reinforce`, `sc2_neural_dqn`, `sc2_lstm`, `sc2_cnn`, or `sc2_neural_net` | The generic continuous-action framework policies (`hill_climbing`, `neural_net`, `genetic`, `cmaes`, `neural_dqn`, `reinforce`, `lstm`) and all SB3 policies are structurally incompatible with SC2's `[fn_idx, x, y, queue]` action encoding. Only the SC2-native wrappers (plus tabular `epsilon_greedy` / `ucb_q`) should be considered there. |

### Confirming a new champion

The `genetic` and `cmaes` training loops (all `genetic`, `cmaes`, `lstm` and CNN-evolution policies, including the
SC2 ones) give the champion title, and `policy_weights.yaml`, to any candidate that beats the champion's stored
reward. With few `eval_episodes` a lucky weaker candidate can take it, and no earlier copy of the file is kept.

`training_params.champion_confirm_episodes: N` (default `0` = off) adds a second test. The challenger and the
champion it would replace each play `N` further episodes, and the challenger takes over only with a strictly higher
mean on those; the episodes that picked it do not count. A tie or a failed worker keeps the champion. Selection,
breeding and the distribution update still use the generation's episodes only. A fresh run has no saved champion
yet, so its first winner is saved without this test.

- With `common_episode_seeds`, both play the same `N` episodes, from a seed of their own. `champion_reward` stays
  the holder's score on the generation's episodes.
- Without it, `champion_reward` (the bar for later challengers) becomes the holder's mean on the `N` episodes, and
  so does the best reward in the training log and the long-run progress file. The per-generation record's `reward`
  stays the generation's best, confirmed or not, so the analytics reports, `grid_search.py` and
  `cross_grid_report.py`, which take its maximum, can still show a rejected score. For `lstm` and CNN evolution the
  step-size rule counts successes against the bar, so it changes too. For `genetic`, `adaptive_mutation` counts
  only confirmed replacements.
- It lowers the chance of a bad replacement and does not remove it: a weaker candidate can also be lucky twice.
  A larger `N` lowers the chance further.
- Cost: `2 × N` episodes in each generation that has a challenger. They are not part of the budgets below. With
  `n_workers > 1` the two sides run on one worker each.
- `common_episode_seeds` works on SC2 minigames and CarRacing. Extra cost with it on SC2: each process that plays a confirmation first creates another game
  (seconds), and episode `k` is reached by `30 × k` restarts, so the rewinding grows with `N²`: 1,350 restarts per
  side at `N = 10`, 5,700 at `N = 20`. Extrapolating from the rewind times in the
  [SC2 README](../../games/sc2/README.md#common-episode-seeds-minigames), that is about 18 s and 76 s per side on
  top of the episodes themselves (not measured).
- Suggested start: `N = 10` (untested). A `MoveToBeacon` champion's score has a standard deviation of about 9 per
  episode, so a 10-episode mean has a standard error of about 3, about the 3.4-point gap between champion and mean
  that prompted this key. That is a coarse test: if the two sides' scores were independent, a challenger 3.4 points
  weaker would still pass about 1 time in 5. Sharing episodes may lower that. `N = 20` is stricter but costs about
  four times as much rewinding under common seeds.

The `cmaes` loop also writes the distribution mean, for `cmaes` and `sc2_cmaes`, to `policy_weights_mean.yaml`
after every generation, in the champion's format. It can beat the champion on fresh episodes. To score or play
it, copy it over `policy_weights.yaml` in a **copy** of the experiment directory.

### Sizing a run

- **Mutate-and-keep (`hill_climbing`, `neural_net`)**: greedy cost is `n_sims`
  full episodes, plus one incumbent re-evaluation episode each time the ramped
  episode length changes (3 ramp steps, +1 at sim 1 when a cold-start baseline
  exists; the ES variant on linear policies spends the same). Q-learning
  loops reset their baseline instead and cost nothing extra. A
  fresh run can additionally spend up to `6 + cold_restarts × cold_sims`
  episodes in probe + cold-start, plus 1 episode to re-measure the best probe
  action at full length (envs with an adjustable limit).
- **Tabular + episodic gradient (`epsilon_greedy`, `ucb_q`, `reinforce`)**:
  roughly `n_sims` full episodes. The tuning knobs change how much signal you
  extract from each episode, not the raw episode count.
- **Population methods (`genetic`, `cmaes`)**:
  `total_episodes = n_sims × population_size × eval_episodes`, plus
  `eval_episodes` champion re-score episodes at each of the 3 episode-length
  ramp steps (none until a champion exists).
  With hundreds of weights CMA-ES's covariance learning rates are tiny (about
  1e-5 to 5e-5 at 444 weights), so over tens of generations the search is
  effectively isotropic: fewer weights (a smaller `fn_subset`) help more than
  more generations. Measure episode noise too: at 444 weights and sigma 0.3 on
  SC2 `CollectMineralShards` two episodes of one policy correlated only 0.13, so
  an early ranking on 4 episodes per candidate was mostly noise.
- **LSTM evolution (`lstm`)**:
  `total_episodes = n_sims × population_size`, plus `eval_episodes` (1) champion
  re-score episodes at each of the 3 ramp steps.
- **DQN-family (`neural_dqn`, `qr_dqn`)**: real episode count is still about
  `n_sims`, but the important budget is **environment steps**. Keep
  `epsilon_decay_steps`, `min_replay_size`, and `target_update_freq` in the same
  ballpark as `total_env_steps ≈ n_sims × average_episode_steps`.
- **SB3 policies (`ppo`, `a2c`, `sac`, `td3`, `qr_dqn`, `recurrent_ppo`)**:
  training budget is `total_timesteps` if set, else
  `n_sims × steps_per_sim` (`steps_per_sim` defaults to `1000`).
- **AlphaZero MCTS**: you play `n_sims` real self-play games, but each action
  also runs `n_simulations` clone-and-search rollouts, so wall-clock cost scales
  much more like `episode_steps × n_simulations`.
