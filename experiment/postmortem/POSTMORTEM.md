# Postmortem: sc2-dqn-mtb (issue #712)

`sc2_neural_dqn` on MoveToBeacon, `games/sc2/config/long_dqn_mtb.yaml`, started 2027-01-01 16:53 UTC,
stopped by the owner at 21:44 UTC after 5,462 of 20,000 episodes (1,305,580 steps).

## Result

| Seeds 100000 to 100099, greedy, seeding method after PR #746 | Mean | Std. dev. | Median |
|---|---|---|---|
| `sc2_cmaes` final search centre (the mark to beat) | 17.53 | 7.31 | 20 |
| This run at 5,000 episodes | 0.02 | 0.14 | 0 |

Paired difference -17.51 (standard error 0.73); higher on 0 seeds, same on 2, lower on 98.

## Where it went wrong

![timeline](timeline.png)

Game score of the training episodes (unseeded, with exploration), mean per 200 episodes (`timeline.json`):

| Episodes | Epsilon | Score |
|---|---|---|
| 375 to 574 | 0.64 | 0.72 |
| 575 to 774 | 0.49 | 1.81 |
| 775 to 974 | 0.34 | 2.76 |
| 1,175 to 1,774 | 0.05 | 2.82 to 2.89 |
| 1,775 to 1,974 | 0.05 | 2.19 |
| 1,975 to 2,374 | 0.05 | 1.31, 1.20 |
| 2,575 onward | 0.05 | 0.44 to 0.80 (random play is about 0.6) |

- The score rose while epsilon was still 0.5 to 0.3, and did not rise further when epsilon reached its floor of 0.05
  at step 300,000 (episode 1,255). The policy never got past about 2.9 a game.
- It fell between episodes 1,800 and 2,600. Nothing in the schedule changed there: epsilon had been at its floor for
  550 episodes, and the 50,000-step buffer (209 episodes) had held only epsilon-0.05 data since about episode 1,465.
- Learning rate, target-update period and buffer size were constant. Each resume continued step count, epsilon and a
  full buffer.

## What the collapsed network does

From the last saved network and its replay buffer (`returns_vs_q.json`):

| | Value |
|---|---|
| Mean discounted return actually earned in the buffer | 0.14 (99th percentile 1.5, maximum 2.9) |
| Mean Q of the action taken | 43.6 (range 5 to 216) |
| Correlation between Q and the return earned | -0.06 |
| Mean Q over the 388 available actions, per state | 39.5, with a spread of 0.76 inside a state |
| Gap between the best and second-best action | 0.09 |

- The Q-values are about 300 times too large, nearly the same for every action, and unrelated to what the action earns.
  No NaN; the largest weight is 16.8.
- The greedy action is a fixed click that ignores the beacon. On 20,000 recent states the last network picks 23
  distinct actions of 388, half of them `Move_minimap` (26% one cell). The 5,000-episode checkpoint prefers a
  different cell, and the best-episode file `select_rect`. Over any 50 episodes the six spatial functions each take
  13% to 21% of the actions: the favourite keeps changing as the flat Q-values drift.
- Where the greedy action is a screen move or attack, its target hardly follows the beacon (correlation 0.30 in x,
  0.51 in y; mean distance 0.42 of the screen).

## Cause

The bootstrapped target takes the best of 388 Q-values in the next state. The buffer holds one tried action per
state, so almost all of those 388 are untrained guesses, and the best of them is biased upward. With `gamma: 0.99`
each unit of bias in one step becomes about 100 in the fixed point: a level of 40 needs a per-step bias of only 0.4,
which is what the spread inside a state gives. The task's own signal is far smaller (mean reward 0.0026 a step, a
beacon every 500 steps at the end), so once the level had grown the differences between actions were noise.

Evidence that it is the update and its settings, not the game (`offline_*.json`, `offline_q_growth.png`): fresh
networks trained on the run's 50,000 saved transitions, through the policy's own `_gradient_step`, with the data
never changing. The mean return in that data is 0.14.

![offline](offline_q_growth.png)

| Settings | Mean Q after 100,000 steps | After 200,000 |
|---|---|---|
| As the run | 44.7 | 181 |
| `double_dqn: false` | 8,932 | 23,188 |
| `target_update_freq: 5000` | 4.0 | 89 |
| `learning_rate: 0.0001` | 7.9 | 4.5 |
| Target 5,000 and learning rate 0.0001 | 2.3 | 5.8 (still rising) |
| Four functions only (130 rows) | 19.3 | 312 |
| Four functions, target 5,000, learning rate 0.0001 | 2.5 | 7.4 (still rising) |
| `gamma: 0.9` | 1.8 | 4.6 |
| `gamma: 0.95`, target 2,000, learning rate 0.0001 | 1.9 | 2.7 |
| `gamma: 0.9`, target 2,000, learning rate 0.0001 | 0.7 | 2.0 (still rising) |

- Every setting ends above the return in the data; none is stable. A smaller learning rate and a smaller discount
  slow it most. A slower target update alone only delays it. Fewer actions alone does not help.
- Without double DQN it explodes at once, so double DQN is holding back most of the bias, not all of it.
- Limit of this test: fixed data never corrects an overrated action by trying it, which a live run does. The live
  network nevertheless ended in the same state.

## Ruled out

- **An arithmetic bug in the update** (`update_rule_checks.json`, the policy's own `_gradient_step`, 388 actions).
  Terminal-only transitions: Q matches the rewards to 0.03. One state, never terminal, 0.01 a step: Q settles at 0.99
  (true 1.0). Same with a single action in the buffer: 2.2 at 20,000 steps, back to 1.07 by 200,000.
- **The wrong action being credited.** The mix of functions stored in the buffer matches the mix the environment
  executed, block by block.
- **Seeding or the hidden marine.** The q-learning loop never calls `set_episode_seed` (only the genetic and CMA-ES
  loops do), so training episodes were ordinary unseeded games.
- **Exploding weights, NaN, a reset on resume.**

## Not settled

- Whether the greedy policy was ever good. No weights from before the collapse exist: the snapshot branch keeps five
  commits and the best-episode file was last rewritten at step 1,210,296.
- How Q grew during the run: the trainer logs no Q-value or loss.
- The episode's time limit is stored as a terminal state (no bootstrap). With 240-step episodes and `gamma: 0.99`
  this lowers values slightly; it cannot raise them.

## Smallest next step (not started)

1. Log mean and maximum Q and the loss every few thousand steps in the q-learning loop, and keep weights at a fixed
   episode interval. Without these the next run cannot be judged before it collapses.
2. Let `sc2_neural_dqn` take `fn_subset` as the other SC2 policies do, so MoveToBeacon uses about 130 rows instead
   of 388 of 3,455.
3. Settings: `gamma: 0.9`, `learning_rate: 0.0001`, `target_update_freq: 2000`.
4. A check of about 1,500 episodes (roughly 70 minutes): mean Q stays below about 3, the training score passes 2.9
   and is still there 500 episodes after epsilon reaches its floor, and a greedy seeded score of the last weights
   is clearly above random play. If Q still climbs, the update itself needs a bound on its targets before any long
   run.

Files here: `timeline.py`, `mc_returns.py`, `offline_fit.py`, `update_rule_checks.py`, `plots.py` and their outputs.
Scorer for the table at the top: main at 7cf99b2; the files are under `experiment/eval/` (`*_v2`).
