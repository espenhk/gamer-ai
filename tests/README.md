# Tests

- [Coverage at a glance](#coverage-at-a-glance)
- [Framework / shared](#framework--shared)
  - [test\_ci\_coverage.py — every test file is run by some CI job](#test_ci_coveragepy--every-test-file-is-run-by-some-ci-job)
  - [test\_build\_minerl\_wheel.py — failure classification of the MineRL wheel build script (issue #647)](#test_build_minerl_wheelpy--failure-classification-of-the-minerl-wheel-build-script-issue-647)
  - [test\_cmaes\_distribution.py — `CMAESDistribution` pure-math unit tests](#test_cmaes_distributionpy--cmaesdistribution-pure-math-unit-tests)
  - [test\_cmaes\_diagonal.py — diagonal (sep-CMA-ES) covariance mode (issue #695)](#test_cmaes_diagonalpy--diagonal-sep-cma-es-covariance-mode-issue-695)
  - [test\_sc2\_readme\_cmaes\_table.py — SC2 weight-count / CMA-ES memory table (issue #695)](#test_sc2_readme_cmaes_tablepy--sc2-weight-count--cma-es-memory-table-issue-695)
  - [test\_analytics\_no\_matplotlib.py — analytics importable when matplotlib missing](#test_analytics_no_matplotlibpy--analytics-importable-when-matplotlib-missing)
  - [test\_tmnf\_long\_run\_analytics.py — long-run TMNF analytics (issue #560)](#test_tmnf_long_run_analyticspy--long-run-tmnf-analytics-issue-560)
  - [test\_tmnf\_plot\_projection.py — top-down plots are seen from above (issue #739)](#test_tmnf_plot_projectionpy--top-down-plots-are-seen-from-above-issue-739)
  - [test\_tmnf\_medal\_times.py — medal times in the registry and on the finish-time plots (issue #726)](#test_tmnf_medal_timespy--medal-times-in-the-registry-and-on-the-finish-time-plots-issue-726)
  - [test\_analytics\_task\_metrics.py — `TaskMetrics` dataclass + summary table formatting](#test_analytics_task_metricspy--taskmetrics-dataclass--summary-table-formatting)
  - [test\_canonical\_score.py — `compute_canonical_score` + canonical-score plumbing (issue #481)](#test_canonical_scorepy--compute_canonical_score--canonical-score-plumbing-issue-481)
  - [test\_belief.py — fog-of-war belief encoder](#test_beliefpy--fog-of-war-belief-encoder)
  - [test\_build\_centerline.py — `tracks/registry.yaml` builder](#test_build_centerlinepy--tracksregistryyaml-builder)
  - [test\_tmnf\_mega\_replay.py — TMNF mega-replay merge (issue #562)](#test_tmnf_mega_replaypy--tmnf-mega-replay-merge-issue-562)
  - [test\_consolidate.py — grid-search result consolidation](#test_consolidatepy--grid-search-result-consolidation)
  - [test\_cross\_grid\_report.py — recursive cross-grid summary collation](#test_cross_grid_reportpy--recursive-cross-grid-summary-collation)
  - [test\_curiosity.py — ICM/RND curiosity bonuses](#test_curiositypy--icmrnd-curiosity-bonuses)
  - [test\_discretize\_obs.py — continuous→discrete obs binning](#test_discretize_obspy--continuousdiscrete-obs-binning)
  - [test\_distributed.py — coordinator/worker protocol + HTTP server](#test_distributedpy--coordinatorworker-protocol--http-server)
  - [test\_distributed\_map\_name.py — track/map of a distributed run (issue #728)](#test_distributed_map_namepy--trackmap-of-a-distributed-run-issue-728)
  - [test\_distributed\_waiting.py — when a distributed run stops waiting (issues #737, #747)](#test_distributed_waitingpy--when-a-distributed-run-stops-waiting-issues-737-747)
  - [test\_early\_stopping.py — early-stop logic in greedy + Q loops](#test_early_stoppingpy--early-stop-logic-in-greedy--q-loops)
  - [test\_env\_termination.py — `_classify_termination()`](#test_env_terminationpy--_classify_termination)
  - [test\_game\_adapter.py — TMNF/TORCS/SC2/BeamNG/iRacing adapter abstractions](#test_game_adapterpy--tmnftorcssc2beamngiracing-adapter-abstractions)
  - [test\_grid\_configs.py — shipped grid configs build (issue #683)](#test_grid_configspy--shipped-grid-configs-build-issue-683)
  - [test\_grid\_search.py — Cartesian-product expansion + naming](#test_grid_searchpy--cartesian-product-expansion--naming)
  - [test\_iracing\_analytics.py — iRacing-specific analytics plots and report](#test_iracing_analyticspy--iracing-specific-analytics-plots-and-report)
  - [test\_iracing\_controller.py — iRacing action injection controller](#test_iracing_controllerpy--iracing-action-injection-controller)
  - [test\_iracing\_obs\_spec.py — iRacing observation spec (21-dim telemetry)](#test_iracing_obs_specpy--iracing-observation-spec-21-dim-telemetry)
  - [test\_iracing\_env.py — iRacing env wrapper (mocked pyirsdk)](#test_iracing_envpy--iracing-env-wrapper-mocked-pyirsdk)
  - [test\_info\_gain.py — staleness-based intrinsic reward](#test_info_gainpy--staleness-based-intrinsic-reward)
  - [test\_live\_monitor.py — live GUI monitor helpers](#test_live_monitorpy--live-gui-monitor-helpers)
  - [test\_obs\_memory.py — frame-stacking observation wrapper](#test_obs_memorypy--frame-stacking-observation-wrapper)
  - [test\_parallel\_eval.py — intra-run parallel evaluator (issue #229)](#test_parallel_evalpy--intra-run-parallel-evaluator-issue-229)
  - [test\_reward.py — TMNF reward calculator + curiosity glue](#test_rewardpy--tmnf-reward-calculator--curiosity-glue)
  - [test\_train\_rl\_signature.py — public `train_rl()` API](#test_train_rl_signaturepy--public-train_rl-api)
  - [test\_tmnf\_canonical\_plots.py — TMNF canonical-score plots (issue #481)](#test_tmnf_canonical_plotspy--tmnf-canonical-score-plots-issue-481)
  - [test\_tmnf\_race\_time.py — TMNF timing on the race clock (issue #567)](#test_tmnf_race_timepy--tmnf-timing-on-the-race-clock-issue-567)
  - [test\_tmnf\_obs\_spec.py — configurable lookahead observation (issue #493)](#test_tmnf_obs_specpy--configurable-lookahead-observation-issue-493)
  - [test\_new\_best\_logging.py — `_log_new_best_details` + `_print_episode_summary`](#test_new_best_loggingpy--_log_new_best_details--_print_episode_summary)
  - [test\_run\_episode\_speed\_steer\_trace.py — RunTrace telemetry: steer in throttle\_state, speed\_trace (issue #461)](#test_run_episode_speed_steer_tracepy--runtrace-telemetry-steer-in-throttle_state-speed_trace-issue-461)
  - [test\_training\_warmup\_episode\_start.py — `on_episode_start` and warm-up (issue #593)](#test_training_warmup_episode_startpy--on_episode_start-and-warm-up-issue-593)
  - [test\_utils.py — math/state-extraction utils](#test_utilspy--mathstate-extraction-utils)
  - [test\_track.py — centreline geometry helpers](#test_trackpy--centreline-geometry-helpers)
  - [test\_tmnf\_steering\_sign.py — TMNF steering sign convention (issue #601)](#test_tmnf_steering_signpy--tmnf-steering-sign-convention-issue-601)
  - [test\_tmnf\_simple\_policy.py — TMNF `SimplePolicy` response and model-car laps (issue #609)](#test_tmnf_simple_policypy--tmnf-simplepolicy-response-and-model-car-laps-issue-609)
  - [test\_version.py — git-tag version + `code_version()` reporting](#test_versionpy--git-tag-version--code_version-reporting)
  - [test\_next\_version.py — release-tag selection](#test_next_versionpy--release-tag-selection-githubscriptsnext_versionpy)
  - [test\_release\_script.py — `scripts/release.py`](#test_release_scriptpy--scriptsreleasepy)
  - [test\_policy\_registry.py — `POLICY_REGISTRY` + `BasePolicy` registry machinery](#test_policy_registrypy--policy_registry--basepolicy-registry-machinery)
  - [test\_greedy\_evaluation.py — no exploration during evaluation (issue #666)](#test_greedy_evaluationpy--no-exploration-during-evaluation-issue-666)
  - [test\_dqn\_upgrades.py — Double-DQN / Huber / gradient clipping](#test_dqn_upgradespy--double-dqn--huber--gradient-clipping)
  - [test\_sb3\_policies.py — Stable-Baselines3-backed deep-RL policies](#test_sb3_policiespy--stable-baselines3-backed-deep-rl-policies)
  - [test\_alphazero\_mcts.py — AlphaZero-style model-based MCTS](#test_alphazero_mctspy--alphazero-style-model-based-mcts)
  - [test\_sc2\_legacy\_names\_rejected.py — SC2 bare legacy policy names rejected](#test_sc2_legacy_names_rejectedpy--sc2-bare-legacy-policy-names-rejected)
  - [test\_cnn\_discrete\_policy.py — `DiscreteCNNModel`, `CNNDiscreteEvolutionPolicy` (framework)](#test_cnn_discrete_policypy--discretecnnmodel-cnndiscreteevolutionpolicy-framework)
  - [test\_vizdoom\_obs\_spec.py — ViZDoom observation spec + action table](#test_vizdoom_obs_specpy--vizdoom-observation-spec--action-table)
  - [test\_vizdoom\_env.py — `VizDoomEnv` wrapper (fake `vizdoom` module)](#test_vizdoom_envpy--vizdoomenv-wrapper-fake-vizdoom-module)
  - [test\_vizdoom\_reward.py — ViZDoom reward calculator](#test_vizdoom_rewardpy--vizdoom-reward-calculator)
  - [test\_vizdoom\_adapter.py — ViZDoom game adapter](#test_vizdoom_adapterpy--vizdoom-game-adapter)
  - [test\_vizdoom\_analytics.py — ViZDoom analytics](#test_vizdoom_analyticspy--vizdoom-analytics)
  - [test\_cnn\_policy.py — `CNNBackbone`, `CNNModel`, `CNNEvolutionPolicy` (framework)](#test_cnn_policypy--cnnbackbone-cnnmodel-cnnevolutionpolicy-framework)
- [TMNF policies](#tmnf-policies)
  - [test\_weighted\_linear\_policy.py — linear `WeightedLinearPolicy`](#test_weighted_linear_policypy--linear-weightedlinearpolicy)
  - [test\_neural\_net\_policy.py — pure-numpy MLP policy](#test_neural_net_policypy--pure-numpy-mlp-policy)
  - [test\_genetic\_policy.py — population evolutionary loop](#test_genetic_policypy--population-evolutionary-loop)
  - [test\_cmaes\_policy.py — `CMAESPolicy` (framework) via TMNF factory](#test_cmaes_policypy--cmaespolicy-framework-via-tmnf-factory)
  - [test\_epsilon\_greedy\_policy.py — tabular Q-learning](#test_epsilon_greedy_policypy--tabular-q-learning)
  - [test\_ucb\_q\_policy.py — UCB1 online Q (formerly mcts)](#test_ucb_q_policypy--ucb1-online-q-formerly-mcts)
  - [test\_neural\_dqn\_policy.py — `DQNPolicy` (framework) + `ReplayBuffer`](#test_neural_dqn_policypy--dqnpolicy-framework--replaybuffer)
  - [test\_reinforce\_policy.py — `REINFORCEPolicy` (framework) Monte-Carlo PG](#test_reinforce_policypy--reinforcepolicy-framework-monte-carlo-pg)
  - [test\_lstm\_policy.py — `LSTMCore` + `LSTMEvolutionPolicy` (framework)](#test_lstm_policypy--lstmcore--lstmevolutionpolicy-framework)
- [TMNF I/O](#tmnf-io)
  - [test\_rl\_client.py — `RLClient` (game-thread bridge, action windowing)](#test_rl_clientpy--rlclient-game-thread-bridge-action-windowing)
  - [test\_tmnf\_recording.py — episode input recording (issue #561)](#test_tmnf_recordingpy--episode-input-recording-issue-561)
  - [test\_tmnf\_best\_lap.py — the tracked best lap (issue #723)](#test_tmnf_best_lappy--the-tracked-best-lap-issue-723)
  - [test\_tmnf\_lap\_trace.py — controls in traces and the best-lap race trace (issue #723)](#test_tmnf_lap_tracepy--controls-in-traces-and-the-best-lap-race-trace-issue-723)
  - [test\_tmnf\_eval\_laps.py — `main.py --eval` for TMNF (issue #723)](#test_tmnf_eval_lapspy--mainpy---eval-for-tmnf-issue-723)
  - [test\_tmnf\_missed\_finish.py — finishes around a restart (issues #577, #587)](#test_tmnf_missed_finishpy--finishes-around-a-restart-issues-577-587)
  - [test\_tmnf\_finish\_time.py — finish and lap time from the game (issue #599)](#test_tmnf_finish_timepy--finish-and-lap-time-from-the-game-issue-599)
  - [test\_tmnf\_headless\_launch.py — headless launch and TMInterface connect (issue #752)](#test_tmnf_headless_launchpy--headless-launch-and-tminterface-connect-issue-752)
  - [test\_tmnf\_respawn\_projection.py — track projection after a restart (issue #586)](#test_tmnf_respawn_projectionpy--track-projection-after-a-restart-issue-586)
- [TORCS](#torcs)
  - [test\_torcs\_obs\_spec.py — TORCS observation spec (19-dim)](#test_torcs_obs_specpy--torcs-observation-spec-19-dim)
  - [test\_torcs\_client.py — TORCS state→obs and action mapping](#test_torcs_clientpy--torcs-stateobs-and-action-mapping)
  - [test\_torcs\_env.py — Gym env wrapper](#test_torcs_envpy--gym-env-wrapper)
  - [test\_torcs\_reward.py — TORCS reward calc](#test_torcs_rewardpy--torcs-reward-calc)
  - [test\_torcs\_analytics.py — TORCS plots/report](#test_torcs_analyticspy--torcs-plotsreport)
- [CarRacing](#carracing)
  - [test\_car\_racing\_evaluate.py — CarRacing standard score and held-out evaluation (issue #655)](#test_car_racing_evaluatepy--carracing-standard-score-and-held-out-evaluation-issue-655)
  - [test\_car\_racing\_policies.py — CarRacing policies train on the real env (issue #661)](#test_car_racing_policiespy--carracing-policies-train-on-the-real-env-issue-661)
  - [test\_episode\_metrics\_records.py — evolutionary records with `episode_metrics` (issue #655)](#test_episode_metrics_recordspy--evolutionary-records-with-episode_metrics-issue-655)
  - [test\_car\_racing\_analytics.py — CarRacing-specific analytics plots and report (issues #482, #461)](#test_car_racing_analyticspy--carracing-specific-analytics-plots-and-report-issues-482-461)
- [SC2](#sc2)
  - [test\_sc2\_headless\_install.py — headless SC2 install script (issue #711)](#test_sc2_headless_installpy--headless-sc2-install-script-issue-711)
  - [test\_sc2\_obs\_spec.py — SC2 obs spec](#test_sc2_obs_specpy--sc2-obs-spec)
  - [test\_sc2\_unit\_slots.py — `move_attack` preset (issue #637)](#test_sc2_unit_slotspy--move_attack-preset-issue-637)
  - [test\_sc2\_own\_units.py — own units under another unit (issue #758)](#test_sc2_own_unitspy--own-units-under-another-unit-issue-758)
  - [test\_sc2\_slot\_select.py — `select_slot_*` actions (issue #641)](#test_sc2_slot_selectpy--select_slot_-actions-issue-641)
  - [test\_sc2\_per\_unit.py — per-unit control (issue #766)](#test_sc2_per_unitpy--per-unit-control-issue-766)
  - [test\_sc2\_target\_orders.py — `*_target_*` actions (issue #649)](#test_sc2_target_orderspy--move_target_--attack_target_-actions-issue-649)
  - [test\_sc2\_neutral\_attack\_mask.py — attack mask and the start of a search (issue #667)](#test_sc2_neutral_attack_maskpy--attack-mask-and-the-start-of-a-search-issue-667)
  - [test\_sc2\_spread\_line.py — `spread_line` action (issue #691)](#test_sc2_spread_linepy--spread_line-action-issue-691)
  - [test\_sc2\_actions.py — discrete action grid + race gating](#test_sc2_actionspy--discrete-action-grid--race-gating)
  - [test\_sc2\_tech\_tree.py — hardcoded tech-tree preconditions (issue #346)](#test_sc2_tech_treepy--hardcoded-tech-tree-preconditions-issue-346)
  - [test\_sc2\_reward.py — SC2 reward calc](#test_sc2_rewardpy--sc2-reward-calc)
  - [test\_sc2\_client.py — PySC2 client wrapper](#test_sc2_clientpy--pysc2-client-wrapper)
  - [test\_sc2\_env.py — SC2 env wrapper](#test_sc2_envpy--sc2-env-wrapper)
  - [test\_sc2\_replay.py — SC2 replay saving on new-best events (issue #210)](#test_sc2_replaypy--sc2-replay-saving-on-new-best-events-issue-210)
  - [test\_sc2\_apm\_limiter.py — token-bucket APM limiter + SC2Env integration](#test_sc2_apm_limiterpy--token-bucket-apm-limiter--sc2env-integration)
  - [test\_sc2\_belief\_integration.py — fog-of-war belief system wired into SC2Env (issue #111)](#test_sc2_belief_integrationpy--fog-of-war-belief-system-wired-into-sc2env-issue-111)
  - [test\_sc2\_fn\_subset.py — SC2 function subset for the linear policies (issue #578)](#test_sc2_fn_subsetpy--sc2-function-subset-for-the-linear-policies-issue-578)
  - [test\_sc2\_common\_seeds.py — common episode seeds (issue #583)](#test_sc2_common_seedspy--common-episode-seeds-issue-583)
  - [test\_champion\_confirm.py — confirming a new champion (issue #612)](#test_champion_confirmpy--confirming-a-new-champion-issue-612)
  - [test\_sc2\_cmaes\_policy.py — `SC2CMAESPolicy` (CMA-ES over multi-head linear policy)](#test_sc2_cmaes_policypy--sc2cmaespolicy-cma-es-over-multi-head-linear-policy)
  - [test\_sc2\_lstm\_policy.py — `SC2LSTMPolicy` + `SC2LSTMEvolutionPolicy` (thin framework subclass)](#test_sc2_lstm_policypy--sc2lstmpolicy--sc2lstmevolutionpolicy-thin-framework-subclass)
  - [test\_sc2\_genetic\_policy.py — `SC2MultiHeadLinearPolicy` + genetic trainer](#test_sc2_genetic_policypy--sc2multiheadlinearpolicy--genetic-trainer)
  - [test\_sc2\_hierarchical\_policy.py — `SC2HierarchicalLinearPolicy` + `SC2HierarchicalGeneticPolicy` (issue #388)](#test_sc2_hierarchical_policypy--sc2hierarchicallinearpolicy--sc2hierarchicalgeneticpolicy-issue-388)
  - [test\_sc2\_neural\_net\_policy.py — hill-climbing MLP policy for SC2](#test_sc2_neural_net_policypy--hill-climbing-mlp-policy-for-sc2)
  - [test\_sc2\_neural\_dqn\_policy.py — masked DQN for SC2](#test_sc2_neural_dqn_policypy--masked-dqn-for-sc2)
  - [test\_sc2\_cnn\_policy.py — CNN feature extractor + CMA-ES variant](#test_sc2_cnn_policypy--cnn-feature-extractor--cma-es-variant)
  - [test\_sc2\_reinforce\_policy.py — `SC2REINFORCEPolicy` (thin subclass of `TwoHeadREINFORCEPolicy`)](#test_sc2_reinforce_policypy--sc2reinforcepolicy-thin-subclass-of-twoheadreinforce)
  - [test\_sc2\_eval.py — `--eval` evaluation mode](#test_sc2_evalpy----eval-evaluation-mode)
  - [test\_sc2\_play.py — `play_sc2.py` script](#test_sc2_playpy--play_sc2py-script)
  - [test\_sc2\_loading\_gaps.py — SC2 `--play` and behaviour-cloning gaps (issue #694)](#test_sc2_loading_gapspy--sc2---play-and-behaviour-cloning-gaps-issue-694)
  - [test\_sc2\_champion\_reload.py — reloaded champions play as trained (issue #684)](#test_sc2_champion_reloadpy--reloaded-champions-play-as-trained-issue-684)
  - [test\_sc2\_simple64\_training.py — Simple64 ladder integration](#test_sc2_simple64_trainingpy--simple64-ladder-integration)
  - [test\_sc2\_self\_play.py — `SelfPlayManager` (three self-play opponent modes)](#test_sc2_self_playpy--selfplaymanager-three-self-play-opponent-modes)
  - [test\_sc2\_analytics.py — SC2-specific analytics plots and flags](#test_sc2_analyticspy--sc2-specific-analytics-plots-and-flags)
  - [test\_sc2\_client\_realmodules.py — `SC2Client` constants against the real PySC2 (issues #633, #634, #644)](#test_sc2_client_realmodulespy--sc2client-constants-against-the-real-pysc2-issues-633-634-644)
  - [test\_sc2\_replay\_bc\_realmodules.py — SC2 replay BC with the real PySC2 (issue #592)](#test_sc2_replay_bc_realmodulespy--sc2-replay-bc-with-the-real-pysc2-issue-592)
  - [test\_sc2\_replay\_bc.py — SC2 replay BC: dataset, fit, run, and `--bc` CLI (issues #351–#354)](#test_sc2_replay_bcpy--sc2-replay-bc-dataset-fit-run-and---bc-cli-issues-351354)
  - [test\_sc2\_bc\_adapter.py — SC2 BC adapter ↔ framework integration (issue #394)](#test_sc2_bc_adapterpy--sc2-bc-adapter--framework-integration-issue-394)
  - [test\_sc2\_replay\_live\_parity.py — replay and live observation vectors (issues #635, #643)](#test_sc2_replay_live_paritypy--replay-and-live-observation-vectors-issues-635-643)
  - [test\_sc2\_bc\_targets.py — `--bc` writes what the run can load (issue #645)](#test_sc2_bc_targetspy----bc-writes-what-the-run-can-load-issue-645)
- [Framework BC seam](#framework-bc-seam)
  - [test\_framework\_bc.py — `BCAdapter` Protocol + `framework.bc.run` orchestrator (issue #393)](#test_framework_bcpy--bcadapter-protocol--frameworkbcrun-orchestrator-issue-393)
- [TMNF BC](#tmnf-bc)
  - [test\_tmnf\_bc.py — TMNF BC adapter (SimplePolicy source) + `do_pretrain` removal (issue #395)](#test_tmnf_bcpy--tmnf-bc-adapter-simplepolicy-source--do_pretrain-removal-issue-395)
- [MineRL](#minerl)
  - [test\_minerl\_obs\_spec.py — MineRL observation spec (3-dim vector)](#test_minerl_obs_specpy--minerl-observation-spec-3-dim-vector)
  - [test\_minerl\_adapter.py — MineRL game adapter](#test_minerl_adapterpy--minerl-game-adapter)
  - [test\_minerl\_reward.py — MineRL reward config and calculator](#test_minerl_rewardpy--minerl-reward-config-and-calculator)
  - [test\_minerl\_env.py — MineRL env wrapper (mocked minerl)](#test_minerl_envpy--minerl-env-wrapper-mocked-minerl)
  - [test\_minerl\_actions.py — every MineRL policy reaches every action (issue #682)](#test_minerl_actionspy--every-minerl-policy-reaches-every-action-issue-682)
- [Gymnasium classic control](#gymnasium-classic-control)
  - [test\_gym\_support.py — shared Gymnasium helpers (`GymActionCodec`, `GymnasiumEnv`, …)](#test_gym_supportpy--shared-gymnasium-helpers-gymactioncodec-gymnasiumenv-)
  - [test\_gym\_classic\_obs\_spec.py — per-env observation specs + env-spec table](#test_gym_classic_obs_specpy--per-env-observation-specs--env-spec-table)
  - [test\_gym\_classic\_reward.py — reward config + calculator](#test_gym_classic_rewardpy--reward-config--calculator)
  - [test\_gym\_classic\_env.py — env factory (mocked `gymnasium.make` + real classic-control envs)](#test_gym_classic_envpy--env-factory-mocked-gymnasiummake--real-classic-control-envs)
  - [test\_gym\_classic\_adapter.py — game adapter](#test_gym_classic_adapterpy--game-adapter)
  - [test\_gym\_classic\_analytics.py — analytics plots and report](#test_gym_classic_analyticspy--analytics-plots-and-report)
- [Gymnasium MuJoCo](#gymnasium-mujoco)
  - [test\_gym\_mujoco\_obs\_spec.py — per-env observation specs + env-spec table](#test_gym_mujoco_obs_specpy--per-env-observation-specs--env-spec-table)
  - [test\_gym\_mujoco\_reward.py — reward config + calculator](#test_gym_mujoco_rewardpy--reward-config--calculator)
  - [test\_gym\_mujoco\_env.py — env factory (mocked `gymnasium.make` + real MuJoCo envs)](#test_gym_mujoco_envpy--env-factory-mocked-gymnasiummake--real-mujoco-envs)
  - [test\_gym\_mujoco\_adapter.py — game adapter + policy-compatibility gate](#test_gym_mujoco_adapterpy--game-adapter--policy-compatibility-gate)
  - [test\_gym\_mujoco\_analytics.py — analytics plots and report](#test_gym_mujoco_analyticspy--analytics-plots-and-report)
- [Rocket League](#rocket-league)
  - [test\_rocket\_league\_obs\_spec.py — Rocket League observation spec (142-dim)](#test_rocket_league_obs_specpy--rocket-league-observation-spec-142-dim)
  - [test\_rocket\_league\_reward.py — Rocket League reward calc](#test_rocket_league_rewardpy--rocket-league-reward-calc)
  - [test\_rocket\_league\_env.py — Rocket League env wrapper (mocked rlgym)](#test_rocket_league_envpy--rocket-league-env-wrapper-mocked-rlgym)
  - [test\_rocket\_league\_actions.py — every Rocket League policy uses the whole action space (issue #682)](#test_rocket_league_actionspy--every-rocket-league-policy-uses-the-whole-action-space-issue-682)
- [CLI / misc](#cli--misc)
  - [cli/test\_game\_flag.py — `--game` CLI flag in `main.py`](#clitest_game_flagpy----game-cli-flag-in-mainpy)
  - [assetto\_corsa/test\_smoke.py — Assetto Corsa smoke tests (against fake client)](#assetto_corsatest_smokepy--assetto-corsa-smoke-tests-against-fake-client)
- [Integration tests (`tests/integration/`)](#integration-tests-testsintegration)
  - [integration/test\_car\_racing.py — CarRacing real-env end-to-end tests](#integrationtest_car_racingpy--caracing-real-env-end-to-end-tests)
  - [integration/test\_gym\_classic.py — gym\_classic real-env end-to-end tests](#integrationtest_gym_classicpy--gym_classic-real-env-end-to-end-tests)
  - [integration/test\_gym\_mujoco.py — gym\_mujoco real-env end-to-end tests](#integrationtest_gym_mujocopy--gym_mujoco-real-env-end-to-end-tests)
  - [integration/test\_convergence\_smoke.py — convergence regression smoke test (issue #484)](#integrationtest_convergence_smokepy--convergence-regression-smoke-test-issue-484)
  - [integration/test\_sc2.py — SC2 real-binary end-to-end tests](#integrationtest_sc2py--sc2-real-binary-end-to-end-tests)
  - [integration/test\_vizdoom.py — ViZDoom real-engine end-to-end tests](#integrationtest_vizdoompy--vizdoom-real-engine-end-to-end-tests)

```bash
# CarRacing only (requires gymnasium[box2d] — poetry install --with car_racing)
poetry install --with car_racing
python -m pytest tests/integration/test_car_racing.py tests/integration/test_convergence_smoke.py -m integration -v

# SC2 only (requires pysc2 + Blizzard SC2 binary + maps)
export SC2PATH=~/StarCraftII
python -m pytest tests/integration/test_sc2.py -m integration -v
```

## Coverage at a glance

The suite is exhaustive on **pure logic** — config parsing, reward math, policy
math, save/load round-trips, CLI flag dispatch — and silent on **anything that
needs a running game or display**. Every game client is replaced by a fake or
a `MagicMock`; no Trackmania, TORCS, SC2, BeamNG or Assetto Corsa binary is
ever launched, no game window is grabbed, no matplotlib window is rendered, no
keyboard/joystick output is sent. End-to-end integration is covered separately
in `tests/integration/` for CarRacing (Box2D, no external binary), gym_classic
(pure-Python classic control) and SC2
(headless Blizzard binary + PySC2 minigame maps).

Per-area summary below; per-file details follow.

## Framework / shared

Game-agnostic plumbing under `framework/`, `distributed/`, `config/`,
`analytics.py`, `grid_search.py`, the train_rl entry point, and shared utility
modules.

**Tested.** Experiment lookup by name or directory and the promoted top-level
keys across entry points; `CMAESDistribution` pure-math (initialisation invariants,
sample/update mechanics, convergence on a quadratic, save/load .npz
round-trips, dimension mismatch guard); framework ↔ TMNF byte-identical
forward-pass verification for `DQNPolicy`, `REINFORCEPolicy`, and `LSTMCore`
(Q-values, softmax logits, hidden-state trajectory, seed-matched initial
weights). Reward calculator math (linear components, n_ticks scaling,
finish-bonus / progress invariants, curiosity glue); curiosity modules (ICM
and RND, factory dispatch); fog-of-war belief encoder; staleness-based
info-gain; `TaskMetrics` aggregation and summary-table formatting;
`compute_canonical_score` and the reward-config-independent canonical-score
plumbing threaded through `RunTrace`, `GreedySimResult`, grid-summary stats,
and the TMNF-specific canonical plots (issue #481);
`RunTrace.throttle_state` 3-tuples (`accel, brake, steer`) and the
`speed_trace` field sampled from `info["speed_ms"]`, gated absent when a
game never reports it (issue #461);
discretisation, frame-stacking and obs-memory wrappers; centreline geometry
and the `tracks/registry.json` builder; grid-search Cartesian expansion +
naming + nested `policy_params` promotion + local-worker process orchestration;
the early-stop streak logic in
both greedy and Q loops; the distributed coordinator/worker JSON protocol and
the in-process HTTP server (work queue, heartbeat re-queue, auth);
`train_rl()`'s public signature; the new-best log helpers
(`_log_new_best_details` per-component / action-frequency / TMNF / SC2 kill
groups, `_print_episode_summary` compact format); that `framework.analytics`
imports cleanly on a machine with no matplotlib; and the `redo_analytics.py`
script (game auto-detection, single-experiment regeneration,
multi-experiment summaries, `--no-individual`, inferred summary dir,
graceful skip of missing experiments), plus `cross_grid_report.py`
(recursive `<policy>/vX/` discovery, copied-summary link rewriting, and
cross-grid family comparison tables).

The intra-run parallel evaluator (`framework/parallel_eval.py`, issue #229)
is unit-tested end-to-end against a picklable dummy env / policy: worker
pool spawn (spawn context), per-individual ordering, crash isolation,
sentinel shutdown, determinism under fixed seed, per-candidate
episode-time-limit dispatch, and the `train_rl` guard
(`_maybe_build_evaluator`).  The underlying PySC2 binary spawn path is
opt-in via `RUN_SC2_TESTS=1`.

**Not tested.** Real distributed training across multiple machines (only the
in-process HTTP loopback is exercised); actual matplotlib rendering or PNG
diff'ing (analytics tests assert files appear, not their contents); the Azure
Terraform stack under `infrastructure/`; the Windows bootstrap script
`setup_and_run.ps1` (PowerShell-only; cannot run on Linux CI);
the actual PySC2 binary spawn path under `ParallelEvaluator` — only the
worker mechanics are unit-tested with a dummy env. (Convergence of the actual
`train_rl()` loop end-to-end on a real env is now covered by
`integration/test_convergence_smoke.py` — see the CarRacing section.)

### test_build_minerl_wheel.py — failure classification of the MineRL wheel build script (issue #647)
- runs `.github/scripts/build_minerl_wheel.sh` with stand-in `pip` / `sha256sum` commands (no download or Gradle build); Linux only, run by `test-framework` in CI
- download-failure lines copied from failed `minerl-smoke` jobs (and an unknown host): 3 attempts, then the outside-download error
- Gradle recipe errors (`Could not find method`, `Could not get unknown property`) and a javac error: 1 attempt, then the build-failed error
- a log with 400 unresolved dependencies still retries and reports (no SIGPIPE exit)
- not tested: the real Gradle build, the sdist patch, the fat-jar check

### test_ci_coverage.py — every test file is run by some CI job
- statically parses the `pytest` calls in `.github/workflows/*.yml` (positional paths/globs, `--ignore`, `--ignore-glob`) and fails if any `tests/**/test_*.py` is run by no job
- `tests.yml` jobs only: every file a job runs must match that job's `detect-changes` path filter (editing a test triggers the job that runs it)
- `scripts/**`, `tests/**` and `games/**` changes trigger the framework job
- `tests.yml` also triggers on push to `main`, and every `detect-changes` output is forced on for a push (full suite after each merge)
- every `tests.yml` job's `if` depends only on `needs.detect-changes.outputs.*`; outputs and filters correspond one to one
- catch-all: `framework` is true for every change except the `IGNORED` paths (no source/tests/markdown); each `games/<game>/` folder triggers it
- every `paths-filter` entry (tests.yml and integration-tests.yml) must match at least one tracked file
- ignore/glob expansion helper (`_expand`) honours `--ignore` / `--ignore-glob` (paths normalised, `./` ok), `--deselect`, bare `-m <marker>`; other `-m`/`-k` expressions raise
- module-level-skip files (AST-detected) must be registered exactly in `DEP_INSTALLED_BY` (job verified to run the file) or `ALWAYS_SKIPPED`; missing files ignored
- `--collect-only`, attached `-mname`/`-kname`, and commented-out marker mentions handled

#### Registering a new test file
`test-framework` runs `pytest tests/` minus an ignore list, so a new generic
`tests/test_*.py` (including one for `scripts/`) is picked up with no workflow
edit, and `tests/**` in the `framework` path filter triggers it. Only if the
file needs a game-specific job (extra deps, or it is already `--ignore`d
there) do you add it to that job's `pytest` command **and** its path filter in
`detect-changes`. `tests/integration/*` are run by `integration-tests.yml`
(which lists them by path). `test_ci_coverage.py` fails if a file ends up in
no job. `infrastructure/` (Terraform) has no tests and no CI job.

The guard is static: it reads the `pytest` command lines, so it cannot see
module-level skips (`pytest.importorskip(...)`, `pytest.skip(...,
allow_module_level=True)`, `raise unittest.SkipTest`, found via the AST). Every
file that skips itself at import time must be registered in **one** of two dicts
at the top of `test_ci_coverage.py` (`test_module_level_skips_are_registered_exactly`
fails otherwise):

- `DEP_INSTALLED_BY` - a job installs the optional dependency (Box2D, mujoco,
  ...): add one line `"tests/test_x.py": "<workflow file>:<job id>"`, e.g.
  `"tests/test_car_racing_lateral_offset.py": "integration-tests.yml:car-racing"`.
  The guard checks that job really runs the file.
- `ALWAYS_SKIPPED` - no job installs it, so CI never runs the file (currently
  empty). Prefer wiring the dependency into a job.

`tests/test_sb3_policies.py` is registered in `DEP_INSTALLED_BY` as
`tests.yml:test-sb3`: that job installs CPU-only torch + `stable-baselines3` +
`sb3-contrib` (pinned to the `poetry.lock` versions) and runs the file (with the
`car_racing` group, for the SB3 case of `test_car_racing_evaluate.py`, and the
`atari` group, for `test_atari_eval.py` and `test_atari_actions.py`). It is
gated by its own `sb3` path filter in `detect-changes` (`framework/**`, its test
files, `games/car_racing/**`, `games/gym_classic/**`, game READMEs and adapters, `main.py`, `tests/conftest.py`, `tests/helpers.py`, `pyproject.toml`,
`poetry.lock`, the workflow); `framework/**` rather than a narrow list because
the SB3 path imports `obs_spec`, `analytics`, `run_config`, etc. and the job
takes about two minutes. `test-framework` still collects the file and skips it; that is fine
because the guard only requires the registered job to really run it.

Entries for files that do not exist in the checkout are ignored, so a
registration can land before or after the branch that adds the file.

The guard treats `--deselect` as dropping the file, `--collect-only`/`--co` as
covering nothing, counts `-m <name>` (also `-mname`) only for files carrying
`pytest.mark.<name>` outside comments, and rejects any other `-m` / `-k`
expression as unsupported. Out of scope for a static guard, not handled:
a module-level `pytestmark = pytest.mark.skipif(...)` (skips a whole file, not detected), `PYTEST_ADDOPTS`, `|| true`, `if: false` on a job or step, and
`--ignore-glob='./...'`.

### test_readme_policies.py — README policy tables are real (issues #661, #671)
- every `policy_type` in every game's "Supported policies" table can be constructed for that game, and (except SB3 rows, which have no model until training) takes one action with at least one value per action head
- SB3 rows skip without SB3; `test-sb3` runs them
- no engine is started. The gym_mujoco package check and ViZDoom's scenario read are stubbed, so those two adapters' engine calls are not covered
- every game in `GAME_ADAPTERS` has a table
- the checked-in `gs_cmaes.yaml` builds a 57-weight, population-32 policy
- in a fresh interpreter, building the adapter alone registers every listed type, and the four shared policies register whichever `framework` module is imported first
- Rocket League rejects `lstm`
- not covered: training, stepping any env

### test_linear_output.py — `bias_term` / `proportional_pedals` of the linear policies (issue #661)
- defaults keep on/off pedals and the old file keys; proportional clipping and bias; round trip, pickle and mutation keep the options
- `hill_climbing` / `genetic` / `cmaes` save, resume and reject a weights file written with other options
- CMA-ES parameter count and initial pedal biases
- the probe / cold-start phase rejects the two options before the game starts

### test_cmaes_distribution.py — `CMAESDistribution` pure-math unit tests
- Init: n / λ / μ=λ/2 / recombination weights sum=1 and decreasing / σ stored / C=I / ps+pc=0 / gen=0 / μ_eff > 1
- initialize_random: mean set to zero
- sample: returns λ vectors of shape (n,) / distinct / fills pop_xs/pop_ys / reproducible with same seed
- update: returns (best_r, best_idx) tuple / correct best values / gen increments / mean shifts / σ positive / C symmetric / C positive-definite / multiple generations move mean / wrong reward count raises / no-sample raises
- Convergence: mean converges toward quadratic minimum after 30 generations
- Save/load: preserves mean / σ / covariance / generation / dim mismatch raises / evolution continues correctly from loaded state
- Memory limit: a search space whose estimated peak (9 × 8 × n² bytes) exceeds the memory limit is refused before allocating, with the weight count, sizes and the diagonal setting; no check where the limit is unknown; the lower of installed RAM and cgroup limit counts
- cgroup limit on fake `/proc/self/cgroup` and `/sys/fs/cgroup` trees: v1, v2, nested levels, path not visible in a container, unlimited, missing and unreadable files; one test on the real machine, skipped where no limit applies. The estimate itself was measured by hand and is not asserted
- State format: only `C`'s upper triangle stored (no `B`/`D`/`invsqrtC`) / identical next samples for a fixed seed, both with a current decomposition and saved straight after `update()` / old full-matrix files load and are dimension-checked / new file < 40% of the old size

### test_cmaes_diagonal.py — diagonal (sep-CMA-ES) covariance mode (issue #695)
- learning rates of Ros and Hansen, capped at 1 / one update matches the diagonal formula computed by hand
- 200-dim separable ellipsoid: reaches 1e-2 within 50,000 evaluations, an isotropic search (covariance left at identity) does not / 10-dim sphere and ellipsoids: at most 1.2 × the evaluations of full covariance
- n = 40,000: only vectors, bytes linear in n, no memory refusal
- trainer state: round trip gives the same next population / one variance per weight on disk / the other mode's state (either way, old full format too) is an error and nothing is overwritten, and the message says how to match the config before deleting
- the step-size path of one update is driven by the weighted mean of z
- a top-level grid `covariance` is saved under `policy_params`, and the experiment then resumes and evaluates (champion and mean) from that file
- `cmaes` and `sc2_cmaes`: built from `policy_params`, resume, full is the default, `initial_fn_bias` and pedal biases, `--eval` champion and mean, SC2 behaviour-cloning state, two spawn workers give the result of the serial loop
- no game binary; no run shows how the mode learns a game

### test_sc2_readme_cmaes_table.py — SC2 weight-count / CMA-ES memory table (issue #695)
- the table in `games/sc2/README.md` equals the one computed from the observation presets, function subsets and the memory estimate; `per_unit`, which has neither functions nor other policy types, is left out of both tables and its 147-weight figure is checked in the text
- issue #692: the table of the other policies, the weight and memory figures in the text, the preset dims and the `minigame` / `ladder` / `rich` index tables equal the code; the diagonal CMA-ES figure against a measured peak
- every shipped SC2 grid config needs under 4 GiB for its policies at its real population size (arithmetic; `test_grid_configs.py` builds them at a capped one); the genetic template uses the README's recommended action set and states its own size
- not tested: run times, and the memory of the SC2 binaries

### test_sc2_loading_gaps.py — SC2 `--play` and behaviour-cloning gaps (issue #694)
- `--play` uses each step's available functions and keeps the LSTM state between steps
- the grid's inline clone gets the grid's settings; a grid or saved clone it cannot serve is refused with nothing written
- `sc2_cnn` clone has one channel per spatial layer; a champion that does not fit is refused, not replaced; one with the old 3,455-output head loads and resumes
- clones record `agent_race`; a resumed `sc2_lstm` champion keeps the race mask
- a BC warm start of `sc2_neural_dqn` / `sc2_reinforce` gets the run's hyperparameters and the clone's network, also for a clone saved without the mark, as `--bc` writes it and through the grid's warm start; a trained folder is neither copied over nor marked, and keeps its learning rate and epsilon
- a warm start uses the run's `initial_sigma` (`sc2_cmaes` / `sc2_lstm` / `sc2_cnn`), `epsilon` (`epsilon_greedy`), `agent_race` (`sc2_neural_net`) and `reset_on_episode` (`sc2_lstm`), each combination its own, for new and unmarked clones; a saved run keeps its adapted values; `ucb_q` and `sc2_genetic` settings are the run's (#722)
- a BC grid over `enable_belief` is refused with nothing written, inline and with a saved clone, for every network and CMA-ES target; combos that load a linear clone by name (`sc2_genetic`, `sc2_cmaes` with the default `fn_subset`) are accepted and load; a one-item list is a value (#722)
- a relaunch with `--bc-warmstart-dir` naming the run's own folder keeps the adapted step size; an unmarked older clone there keeps its sigma and warns (#722)
- `main.py` on an unmarked older clone warns when the clone's `sigma` / `epsilon` is used instead of a different configured one (#722)
- a saved clone of another `covariance` mode is refused; a grid folder with an unfitting `sc2_cnn` champion is refused with every file unchanged
- the 65 screen points keep their order, and a champion with the old head keeps its race
- no game binary and no PySC2: the client and the replay pipeline are stand-ins

### test_analytics_no_matplotlib.py — analytics importable when matplotlib missing
- framework analytics import works without matplotlib
- TMNF analytics import works without matplotlib
- SC2 analytics import works without matplotlib

### test_tmnf_long_run_analytics.py — long-run TMNF analytics (issue #560)
- synthetic 3000-episode run (`tests/long_run_fixture.py`): every aggregated plot renders, all images stay under 3000 px, per-sim plots and table are omitted, report links resolve, `summary.md` is short; short runs keep the per-sim output
- lapped (auto-respawn) episodes: finish times and PBs shown, paths split at the respawn, lap-inclusive progress, "no lap times" note for old saves; wall-clock finish times of old saves scaled by `speed`
- runs without traces / finishes, `redo_analytics` round trip, centerline lookup, personal-best and speed-binning helpers
- SB3 `_TraceSampler`: bounded count, keeps the best episode, clears buffers, no-op without positions
- Not tested: how legible the figures are (checked by eye)

### test_tmnf_plot_projection.py — top-down plots are seen from above (issue #739)
- a path with a known left turn is drawn as a left turn, measured in screen coordinates, in every top-down plot: probe paths, cold-start and greedy best run, grid comparison paths, trajectory overlay (all panels), speed map, dashboard, best-lap trace
- the control case (plain x/z axes) comes out mirrored; `view_from_above` is idempotent
- Not tested: a real track's recorded path

### test_tmnf_medal_times.py — medal times in the registry and on the finish-time plots (issue #726)
- the registry matches what the shipped replays' map headers say; lookup by `a03` or `a03_centerline`; an unreadable replay or a damaged map body leaves its entry alone and the other tracks are still written; on both finish-time figures the personal-best label moves off a medal line, and to a place clear of both the medal lines and the median curve
- medals in range are drawn with labels; the time axis grows only down to a close next medal; far medals are listed under the axis; tracks without medals get only the lap-time note
- the note reaches `finish_progression.png` and `task_metrics.png`, and the report passes the run's track through
- a run whose finished episodes are all marked as game-timed gets the game-time note; one with an unmarked episode keeps the note naming both rules
- Not tested: how the lines and legend look

### test_analytics_task_metrics.py — `TaskMetrics` dataclass + summary table formatting
- new fields default to `None`; finish_time / lateral_offset / reward_components stored
- finish-rate aggregation: empty / none / all / partial
- summary string: empty / contains finish rate / best finish time / no time when none / lateral offset
- summary table: progress / finish-time / dash-on-no-finish / lateral-offset columns
- `plot_gs_reward_trajectories`: chart written by `save_grid_summary` / referenced in summary.md / no crash with empty sims
- `save_grid_summary` task-metric plugin: default label is "Best Task Metric" with `.4f` format; custom fn replaces label+value; custom fn drives ranking; explicit `task_metric_fmt` overrides format independently of fn
- `plot_reward_component_breakdown`: renders to file / skips when no component data / skips when no sims / skips when all-zero / positive-only / negative-only / partial-None sims use zero for missing keys
- `_reward_moving_average_md` / `plot_reward_moving_average` (issue #482 follow-up): empty-sims → empty string / no-op; rolling mean over a window smaller than history; window larger than history falls back to all sims; solved-threshold met/not-met wording; no threshold line when unset; renders `reward_moving_average.png`; zero/negative `window` clamps to 1 instead of raising `ZeroDivisionError` (both the markdown summary and the plot)
- `_clamp_window` / `_rolling_mean` (issue #482 follow-up, review fix): clamps zero/negative window to 1, clamps an over-large window to the series length, passes through in-range values, `n=0` → `0`; `_rolling_mean` matches the naive windowed-mean computation and handles empty input / zero / negative window without raising

### test_game_analytics_declaration.py — per-game `GameAnalytics` declaration (issue #443)
- default / `RACING_ANALYTICS` greedy table is byte-identical to the pre-#443 output (with and without sims); racing task-metrics table unchanged when no headline is declared
- custom columns: `("steps",)` drops Progress / Finish Time / Mean abs lat; `GreedyColumn` objects render; header and rows keep the same column count
- headline metric replaces the racing task-metrics rows (custom and default formatting); `save_grid_summary(analytics=...)` takes label/format from it
- grid-summary precedence: an explicit `task_metric_fn` borrows nothing from the declaration; Atari single-run report shows the episode-return headline and Atari `save_grid_summary` ranks by it (not `Best Task Metric`)
- Atari, SC2 and MineRL `results.md` generated from synthetic `ExperimentData` contain no racing columns (SC2 reports its win rate)

### test_analytics_capability_flags.py — `GameAnalytics` capability flags (issue #445)
- grid summary (issue #461): the golden fixture now lays out `../<name>/results/greedy_weight_evolution.png`; the weight-evolution link is emitted only when that file exists (absent when results dirs lack it)
- defaults: a bare `GameAnalytics()` / `RACING_ANALYTICS` supports throttle, path and finish time; Atari, MineRL and SC2 declare all three `False`
- `supports_finish_time`: racing task-metrics table unchanged by default; `False` with no headline yields no table; a `headline_fn` still wins; `plot_task_metrics` writes no file when `False`
- TMNF helpers: best-run figure renders for default / path-only / throttle-only declarations and writes nothing when both are off; `plot_*_action_dist` skipped without `supports_throttle`; `plot_probe_paths` skipped without `supports_path`
- TORCS helpers (reused by BeamNG / Assetto / CarRacing): best-run and action-distribution plots skipped without `supports_throttle`, rendered by default
- `save_grid_summary` gate: default / `RACING_ANALYTICS` / `analytics=None` summary equals a verbatim golden produced by the pre-change code; SC2 flags, the Atari wrapper and the new MineRL wrapper emit no Finish / Accel columns, rows or dead task-metrics / best-run links; finish and throttle flags gate independently
- `save_grid_summary` gate: default / `RACING_ANALYTICS` / `analytics=None` summary equals a verbatim golden produced by the pre-change code; SC2 flags, the Atari wrapper and the new MineRL wrapper emit no Finish / Accel columns, rows or dead task-metrics / best-run links; finish and throttle flags gate independently
- Not tested: each game's own `save_experiment_results` wiring beyond the SC2/Atari/MineRL reports already covered by `test_game_analytics_declaration.py`

### test_compare_eval.py — paired comparison of per-episode files (issue #724)

`framework/compare_eval.py` on hand-written files; no game.

- means, sample standard deviations, paired difference, standard error and higher / same / lower against a hand-computed case with ties
- rows are matched by seed, not order; identical files give a standard error of 0 and no SE-unit value
- `--threshold-se` gives PASS or FAIL; there is no verdict without it
- different seed sets (extra seeds on either side), repeated seeds and mixed settings within a file are refused
- differing settings are refused and named; `--allow-different` allows each by name
- the CarRacing `--eval` shape compares `standard_score`; files without recorded settings warn
- different games are refused; shaped `reward` only with `--score-key`
- the command prints and writes the same JSON, never overwrites, and exits 1 on FAIL, 2 on unusable input

### test_canonical_score.py — `compute_canonical_score` + canonical-score plumbing (issue #481)
- `compute_canonical_score`: full clean lap ≈1500; half-lap crash at 2m offset; `finished` flag adds a flat +500; lateral-offset penalty is quadratic; all-zero inputs → 0
- `RunTrace` new fields (`track_progress`, `finished`, `mean_lateral_offset_m`, `canonical_score`) default to `None`; stored when set
- `GreedySimResult.canonical_score` defaults to `None`; `from_dict()` reads it when present and defaults to `None` when absent
- `_gs_stats()` `best_canonical_score`: `None` on empty sims / no canonical scores; max across sims when present; ignores `None` entries
- `plot_gs_comparison_canonical`: renders `comparison_canonical.png` when any run is eligible; no-op with no eligible runs or no runs at all
- `save_grid_summary` wires in the canonical bar chart and "Best Canonical" column when eligible; omits the chart when no run has a canonical score
- `distributed/protocol.py` round-trip: canonical fields on both `RunTrace` and `GreedySimResult` survive `experiment_to_json`/`experiment_from_dict`; old JSON predating this feature (no canonical keys at all) deserializes with all new fields as `None`
- `_run_episode()` gating: canonical fields are populated when the env's `info` dict reports `track_progress`; left as `None` (not a fake `0.0`) when it doesn't, so non-racing games (SC2, Atari, ...) don't get spurious canonical-score data
- `_run_episode()` lateral-offset accumulation: `mean_lateral_offset_m` is computed generically from per-step `info["lateral_offset"]` (so non-TMNF racing envs like TORCS/BeamNG/iRacing/Assetto get a real offset penalty, not an implicit 0.0); falls back to a pre-aggregated `info["mean_abs_lateral_offset"]` when no per-step samples were seen

### test_belief.py — fog-of-war belief encoder
- initial encode all zero; update sets value+confidence; project decays confidence
- scout-then-lose-sight then decay; reset clears; per-slot τ; encode shape

### test_build_centerline.py — `tracks/registry.yaml` builder
- creates registry when absent; entry has expected fields; upsert overwrites; upsert preserves siblings; multi-track sorted keys
- upsert keeps a track's `default_par_time_s`; `main()` run from another directory adds a track to a copy of the shipped registry and leaves the other entries unchanged (issue #588)
- Not tested: reading a real ghost replay with `pygbx`

### test_tmnf_mega_replay.py — TMNF mega-replay merge (issue #562)
- Gbx: unmodified rewrite of each fixture replay keeps the body byte-exact; non-replay rejected; LZO1X literal encoder and decoder round-trip (python-lzo cross-check when installed)
- merge: raw lookback back-references of later ghosts; ghosts from different fixtures keep their uid and input names; unknown skippable chunks rejected, Competition Patch chunk kept; unreadable file named; `--colours` below 2 and improvements without flags/rewards rejected; ghost count; per-ghost skin, nickname, trail colour and legend; samples/checkpoints/inputs untouched; shared lookback strings; `--no-skins`/`--keep-nicknames`; mixed maps and empty input rejected; pygbx cross-read when installed
- skins (DDS layout, deterministic zip), car selection, gradient quantisation, episode numbering, stage-A script timestamps and generated plugin/manifest
- not tested: loading the output in TMNF, running the TMInterface plugin

### test_consolidate.py — grid-search result consolidation
- experiment-data round-trip / load missing raises / valid JSON
- creates results dir; produces summary; infers summary dir; skips missing; detects varied keys

### test_cross_grid_report.py — recursive cross-grid summary collation
- discovery: only `*__summary/summary.md` under `<policy>/vX/` is treated as a cross-grid candidate
- report generation: copies summary bundles, rewrites copied summary links back to original run assets, ranks discovered grid-search families, pushes missing-reward families to the bottom, ignores prior output trees on rerun, remaps moved reward-config/weights paths, and surfaces average/best reward + generation-to-best + population-size / hidden-layer / best-run param choices

### test_redo_analytics.py — `redo_analytics.py` re-generation script
- game detection order: explicit `training_params.game` (incl. `assetto_corsa` alias) → the `experiments/<game>/` component of the experiment dir, then of the recorded `weights_file` path → SC2-only key sniffing (`agent_race` / `step_mul` / `screen_size`; `map_name` alone no longer means SC2 because gym_classic/atari/minerl use it) → TMNF default. Legacy layouts covered: `experiments/sc2_<map>/<name>`, `experiments/<track>/<name>` (TMNF), SC2 params with no path hint; game key beats path; track names don't masquerade as games
- an experiment under `experiments/gym_classic/...` whose saved params lack `game` gets the gym_classic report (not SC2); the `--game` CLI choices accept every `GAME_ADAPTERS` key
- analytics loader: tmnf returns callables; unknown game falls back gracefully; `assetto` alias resolves to `games.assetto_corsa.analytics`
- single experiment: regenerates results.md / greedy_rewards.png; no summary without `--summary-name`; summary produced when `--summary-name` given; missing dir skipped without crash; `--no-individual` without summary raises ValueError
- multiple experiments: summary.md written; contains experiment names; individual results regenerated; `--no-individual` skips results.md but writes summary; summary dir inferred from common parent; default summary name is 'combined'; missing experiment skipped; SC2 auto-detected and run without crash; summary varied-params include reward-config differences; duplicate experiment names no longer collide in varied-key detection; malformed/unreadable reward configs are tolerated

### test_sim_retention.py — bounded per-episode bulk data (issue #729)
- `SimRetention`: trace, weights and large `game_extras` held for a thinned sample only; best reward, latest improvement, first and fastest finish kept; new bests stay until thinning; `cap=None` keeps all; the slim JSON is unchanged
- hill climbing, q-learning, genetic and CMA-ES on CartPole through `train_rl`: an unbudgeted run is bounded; a budgeted chunk writes every record in full
- SB3: the other bulk fields are thinned too, unless the run is budgeted
- TMNF / TORCS weight-evolution plots work without `plt.cm.get_cmap`; on runs of 900 to 3,500 episodes they draw a sensible number of episodes and every improvement line
- TMNF, TORCS, SC2, Rocket League, BeamNG, Assetto Corsa and iRacing reports of a 3,000-episode run: the numbers are the same with and without retention, and only the retained one says how many episodes its plots cover

### test_sim_weights_memory.py — per-episode weights and resume of the online learners (issue #714)
- `_sim_weights`: small snapshots are returned unchanged; the 2,000-number limit; large lists and arrays are dropped
- 500 q-learning episodes each of a MoveToBeacon-sized `sc2_neural_dqn` and `sc2_reinforce`: no record keeps weights, the chunk data is under 1 MB; SC2 analytics run and the data loads back; `sc2_lstm`'s record holds no network
- TMNF / TORCS weight-evolution plots skip with one log line; old data with large weights still loads
- `sc2_neural_dqn` and `sc2_reinforce` saved and rebuilt mid-run train to the same weights as an uninterrupted run (random stream handed over); each replay array is read once and the buffer loads unchanged
- Fake environment; no run of StarCraft II or of `scripts/long_run.py`

### test_curiosity.py — ICM/RND curiosity bonuses
- ICM: reward decreases on repeat / non-negative / dim mismatch raises / β raises / η scales
- RND: reward decreases / target frozen / non-negative
- factory: `none` returns `None`; ICM / RND factories; unknown kind raises

### test_discretize_obs.py — continuous→discrete obs binning
- zero→middle bin; clipped high→max; clipped low→min; symmetry; tuple-of-int return; length matches obs_dim

### test_qtable_binning.py — how Q-table states are formed, and refusal of older tables (issue #679)
- bins cover -scale..+scale; even `n_bins` keeps the sign; 0..1 features are told apart; synthetic SC2 minigame and TMNF observations give many states but not one per step; `max_states` bounds all three tables; `n_bins` < 2 rejected
- a table without the state encoding (older versions, converted pickles) or built with another `n_bins` is refused; through `main.py` the refusal changes no file, and `--re-initialize` keeps the old table in `discarded/`
- grid BC: an unusable warm-start table is refused before any combo; inline BC uses the grid's `n_bins`
- the default `max_states` falls with the feature count (3,395 included), policies and BC take it, and an explicit value that cannot fit is refused; the per-state estimate covers the traced save and load peaks, and a loaded table shares its keys
- a saved table larger than the derived cap is refused and loads with `max_states` set; one built with other features or scales is refused (also under `resume/`), one without a record loads; an odd `n_bins` warns
- grid: re-running over an old folder (`.npz` or `.pkl`) changes no file, locally, with `--distribute`, with a BC warm start and in a single combo's setup (as a worker does); inline BC builds the table at the grid's `n_bins` and refuses a swept one before it starts
- a BC warm-start table is checked against every combination's observation, on every map, before any folder is written, with `--re-initialize` too (local and `--distribute`); a good one still runs; a staged table refused in a run is reported under the real directory; a fully refused distributed grid ends with its reasons; inline BC refuses combinations with another observation (a swept `enable_belief`) before it runs
- not tested: SC2 or TMNF observations from the games themselves, and how well either policy learns

### test_gym_classic_qtable.py / test_atari_qtable.py / test_car_racing_qtable.py — states on the real envs (issue #679)
- random play on CartPole, MountainCar, Acrobot, Pendulum, LunarLander (needs Box2D) and CarRacing visits a bounded, non-trivial number of states; `test-gym-classic` and `integration-tests.yml:car-racing` run them
- a short `epsilon_greedy` / `ucb_q` training run on Pong and Breakout visits more than 10 states (skipped without ale-py; runs in `test-atari`)
- not tested: learning

### test_distributed.py — coordinator/worker protocol + HTTP server
- ComboSpec round-trip + JSON serialisable; ResultPayload round-trip + valid JSON
- payload preserves greedy_sims / throttle counts / trace / none-trace / metadata / task-metric fields / `game_extras` (SC2 analytics fields; int `action_counts` keys restored)
- legacy `experiment_data.json` with top-level SC2 fields (pre-#444) loads into `game_extras`
- numpy arrays serialised
- HTTP: serves all combos / lightweight status endpoint (counts + workers) / result accepted + done event
- mobile monitor: `/monitor` login page is public, does not prefill custom monitor usernames, `/monitor/api/status` requires session login, authenticated status includes per-run queued/in-progress/done state + selected-run details
- unknown combo rejected; duplicate result ignored; stale worker re-queued; heartbeat prevents requeue
- empty queue returns immediately; unauthorized rejected
- LAN source-IP filtering: private/loopback/link-local clients allowed by default; public IPs rejected with 403 unless `allow_non_lan=True`
- game-filter: X-Worker-Game header returns matching combo; 204 when no match; preserves queue order for non-matching items
- skip endpoint: POST /skip returns in-progress item to queue; unknown item is no-op
- ComboSpec.game defaults to 'tmnf'; explicit game values round-trip correctly
- failure handling (#535): `POST /fail` re-queues until `max_attempts` then records the combo as failed and sets the done event; unknown/not-in-progress and malformed bodies; error text truncated; one failed combo does not block the others; `/status` and monitor report `failed`; repeated heartbeat time-outs give up after `max_attempts`; `/skip` does not consume an attempt; a late result clears the failure record and the queued copy; `max_attempts < 1` rejected
- stale `/fail` from a previous dispatch ignored (attempt number); dispatch carries `run_id`, `/status` exposes it
- worker robustness (#535): saved results kept on 403/404, discarded on 400 or a different coordinator run; pending file names do not collide and the dir is bounded; 403 raises `PermissionError`; wrong token makes `run_worker` raise `PermissionError`; failing `train_rl` is reported and the grid finishes; `POST /result` retried with backoff (trained once); undeliverable result saved to the pending dir, kept while the coordinator is unreachable, re-posted later, discarded on a permanent 4xx; client errors are not retried; BC warm start: a worker without `--bc-warmstart-dir`, or with a missing or different directory, refuses with the flag named and stops, and another then runs it; a refusal uses no attempt (#747): three refusals then a good worker succeeds, with only refusing workers the grid ends after `refusal_timeout` naming each, an earlier worker's refusal (no `refused` field) is treated the same, the attempt number is not reused, a heartbeat stops the timeout, and a grid without BC counts the failure; a grid without BC ignores the flag and sends no new field; the CLI hands the flag on and exits 1 on refusal

### test_distributed_map_name.py — track/map of a distributed run (issue #728)

- a real coordinator, worker (in a thread, with a bounded wait) and `train_rl`, against a fake SC2 client: the env gets `MoveToBeacon`, not `sc2_MoveToBeacon`; the observation preset is the minigame one; folders are those of a local grid; `data.track` and the monitor show the label
- a CartPole grid lands in the same folders locally and distributed
- for every registered game, with and without a track override: the worker passes its adapter the same override as the coordinator side does, so the same folder (the run stops before the game is built)
- the monitor label is not among the fields sent to workers

### test_distributed_waiting.py — when a distributed run stops waiting (issues #737, #747)

- local workers that exit before taking work end the grid with their exit code and last stderr lines (still shown as they arrive); results that had arrived are saved
- the coordinator keeps waiting: with no local worker started, while a remote worker polls, while a combination is in progress, while a local worker runs; the 30 s for another worker start when the local ones exit; a refusal gives up on nothing while another worker runs a combination; a dead worker's combination is re-queued and then given up on
- `worker_idle_timeout` ends a wait that no worker joins (a `/status` request without `X-Worker-Id` does not count)
- a worker gives up after 60 failed polls (connection refused or error status; an answered poll restarts the count; `0` never), and the CLI exits 1
- `--refusal-timeout` / `--worker-idle-timeout` and their `distribute.*` keys reach the run
- a worker polling when the grid completes exits normally; the coordinator lingers for it at most `COMPLETE_LINGER_S`, and not at all for local workers
- the kept stderr is bounded
- every wait in the file has a limit; coordinators and workers run on free loopback ports

### test_early_stopping.py — early-stop logic in greedy + Q loops
- stops after patience-no-improvement; patience=0 runs all; streak resets on improvement; early-stop sim recorded
- Q loop: stops on patience / patience=0 runs all

### test_episode_length_ramp.py — episode-length ramp vs best-reward comparison
- `_BaselineLength`: stale only when the length changes; `None` never stale
- fake env whose reward scales with the ramped length: hill-climb loop can improve at every ramp stage (regression for rewards from different lengths being compared), final best reward is measured at full length, exactly one extra incumbent episode per length change (plus one at sim 1 when a cold-start baseline exists)
- mirrored-ES (`WeightedLinearPolicy`) branch: incumbent re-scored per length change, cold-start baseline re-scored at sim 1, no-ramp unchanged
- genetic / CMA-ES loops re-score the champion at each length change (re-score episodes are not sims); a worse offspring generation leaves the champion object and weights file intact; no extra episode when no champion exists yet (checked on the gen-1 step); parallel (evaluator) CMA-ES path makes exactly one single-candidate `[champion]` call per ramp step at 50/75/100 %, before that generation's batch, with no episodes on the main env
- Q-learning loop resets its baseline at each length change with zero extra episodes
- no-ramp (env without adjustable limit): no re-evaluation, episode counts and `improved` flags unchanged

### test_probe_cold_start_length.py — probe floor vs cold-start episode length
- fake env whose reward scales with the episode limit: best probe action is re-measured once at full length (limit restored), `floor_reward` is that value
- no adjustable limit (`get_episode_time_limit()` is `None`) or probe length == full length: no extra episode, floor unchanged
- cold-start vs the old probe-length floor stops early after restart 1 (bug repro); against the new floor all restarts run (positive and negative reward shapes)
- `ProbePhaseResult` still constructs without the new field
- `train_rl` end to end (patched greedy loop): `data.probe_floor` is the full-length value and all cold-start restarts run (fails if `train_rl` passes the probe-length reward); no-limit env unchanged
- plots: probe-rewards line sits on the best probe bar and is labelled as the best probe action; cold-start plot and table label the full-length cold-start floor

### test_env_termination.py — `_classify_termination()`
- stubs `tminterface` / `cv2` / `win32` / `mss` when not installed (only then) so the file imports on a Linux CI runner and runs in `test-framework`
- finish / crash / hard-crash / timeout / still-running; finish > crash priority; reason key always present
- no-progress grace-period termination (issue #492): disabled by default; fires after `no_progress_patience_ticks` stagnant ticks; gated by `no_progress_min_ticks`; resets only on a new episode best beyond the margin (issue #613: rocking against a wall fires it, gains under the margin add up, the margin is the same distance in metres on short and long tracks, `reset()` and an auto-respawned lap start over, the countdown counts); crash still takes priority over no-progress
- lap times with auto-respawn (issue #560): the best lap's race-clock time reaches the terminal info after a later crash and counts as finished for the canonical score; none without a finish
- the reward calculator (and so curiosity) gets observations divided by the `ObsSpec` scales; the policy still gets raw ones (issue #575)
- curiosity off by default (issue #603): the master reward config says `none`; an env built from it (client mocked) builds no ICM/RND, adds no curiosity term and passes no observations to the reward; `icm` / `rnd` still work when set
- default paths (issue #605): `TMNFEnv()` without arguments, run from another working directory, loads the shipped master reward config and A03 centerline (client mocked)

### test_tmnf_race_time.py — TMNF timing on the race clock (issue #567)
- same race-time lap gives the same finish-time reward at speed 1 and 10
- an episode on a machine slower than the requested speed is not cut short; the countdown does not count
- respawned laps add up for the limit while the reward sees each lap's own time; `reset()` clears it
- watchdog: a stalled race clock or no state at all truncates with `watchdog`; a long pause between steps does not
- `make_env` and the probe phase take the limit in race seconds (not divided by `speed`)
- Not tested: race-clock behaviour of a real TMNF/TMInterface

### test_tmnf_obs_spec.py — configurable lookahead observation (issue #493)
- `build_lookahead_steps()`: defaults (both args `None`) reproduce the legacy `[10, 25, 50]` list; either arg switches to an evenly-spaced schedule, defaulting the other to its legacy-equivalent
- `build_tmnf_obs_spec()` / `build_tmnf_obs_spec_from_steps()`: default matches the legacy 21-dim `TMNF_OBS_SPEC` (names + dim); custom schedule resizes `dim`/`names` correctly; scales stay finite and positive; `from_steps` and the equivalent `n`/`spacing` call agree; empty lookahead list drops to the 15-dim base
- scales against real-game values (issue #595): `turning_rate` has scale 1; the recorded 99th percentile of every default feature lands in [0.05, 4] after normalisation; the lateral lookahead offsets on all five shipped tracks stay within 2.5 after normalisation
- `StateData` lookahead wiring: default (`lookahead_steps=None`) calls `centerline.project_ahead()` with the legacy steps; a custom step list is passed through unchanged and populates `.lookahead` in order; no centerline still returns the right-length zero-tuple list

### test_game_adapter.py — TMNF/TORCS/SC2/BeamNG/AssettoCorsa/iRacing adapter abstractions
- registry: all games registered (including assetto); adapter instantiable
- TMNF: experiment_dir includes game/policy/track hierarchy, track override, track_label default+override, build_probe/build_warmup, decorate_reward_cfg
- TMNF: build_game_spec obs_spec.dim is 21 with default (unset) lookahead config, and resizes correctly for custom `n_lookahead_points`/`lookahead_step_spacing` + `n_lidar_rays` (issue #493)
- TORCS: experiment_dir root/dir includes game/policy/map hierarchy, track_label default+override, build_probe/warmup = None
- SC2: experiment_dir includes game/policy/map hierarchy, track override, track_label, build_probe/warmup = None
- BeamNG: experiment_dir / build_probe = None
- AssettoCorsa: experiment_dir/root includes game/policy/track hierarchy; track_label default+override+from-params; build_probe returns ProbeSpec; build_warmup returns WarmupSpec(steps=5); decorate_reward_cfg is a no-op; name="assetto"
- iRacing: experiment_dir, track_label default (laguna_seca) + override, build_probe/warmup = None
- docs roster sync (issue #323): every `GAME_ADAPTERS` key appears in `CLAUDE.md`, so the top-level roster can't silently drift from the registry
- policy docs sync (`tests/test_policy_docs.py`): the per-policy `Param | Default | Description` tables in `docs/policies/hyperparameters.md` match each registered policy's `VALID_POLICY_PARAMS` and audited defaults, and `docs/policies/README.md` keeps the "Choosing a policy" / "Sizing a run" guides (these lived in `CLAUDE.md` before #539)

### test_game_parity.py — per-game artifact completeness (issue #452)
- for every `GAME_ADAPTERS` game: README.md exists with a `## Rewards` section containing a `Parameter | Default | Description` table / both config masters (`training_params.yaml`, `reward_config.yaml`) exist / ≥1 `gs_*.yaml` grid-search template / `analytics.py` defines ≥1 own `plot_*` function (not just framework re-exports) / minimum test files (obs_spec / reward / env, with documented per-game path aliases for tmnf and assetto)
- known gaps are tracked in explicit exemption sets (`KNOWN_MISSING_GRID_TEMPLATES`, `KNOWN_STUB_ANALYTICS`, `KNOWN_MISSING_TESTS`), each entry linking its issue/PR; exempted checks `xfail`, and a stale exemption (artifact now exists but game still listed) FAILS so the sets cannot rot

### test_atari_obs_spec.py — Atari RAM observation spec
- 128-dim flat float32 spec; one feature per RAM byte
- names are unique, ordered as `ram_000`..`ram_127`, each scaled by 255.0
- every `ObsDim` carries a description

### test_atari_env.py — `AtariEnv` wrapper (mocked gymnasium / ale-py)
- reset returns a 128-dim float32 RAM vector plus an info dict
- step returns the 5-tuple shape and seeds `info["native_reward"]` / `info["action_index"]`
- episode terminates when the underlying fake env signals `terminated`
- `n_legal_actions` mirrors the underlying env's `Discrete(N).n`
- action mapping: continuous `[-1, +1]` → equal bins over `[0, N_legal-1]`; with `row_actions=True`, index passthrough in range and out-of-range clamps to NOOP
- RAM extraction (`_build_obs`): exact-128 unchanged; oversized raw truncated to 128; undersized raw zero-padded; batched `(1, 128)` flattened — all coerced to float32
- env-id resolution: bare `Pong-v5` gets the `ALE/` prefix; already-qualified ids pass through

### test_atari_actions.py — Atari action mapping and saved-weight refusal (issues #688, #699)
- every policy the README lists reaches every action of a 4-, 6- and 18-action stand-in game (random weights and RAM); `ppo`, `a2c`, `qr_dqn` on 6 actions (skipped without SB3)
- one-output-per-action policies (`hill_climbing`, `genetic`, `cmaes`, `neural_net`, `lstm`): every output is one bin centre and is sent as that action; with mostly-constant RAM, 40 random policies neither saturate to the first and last action nor mostly send one action all episode, the forced first step left out (fails before #699); they observe RAM relative to its reset value
- rows of the row-emitting policies are indices, missing rows NOOP; integer actions are indices; `[-1, 1]` splits into equal bins
- `build_game_spec` picks mapping, action table, centring and `io_encoding` from `policy_type`
- the three policy lists match sets written out in the test and hold every registered policy type Atari accepts; an unlisted type raises `ValueError`, a rejected one with its own reason
- saved weights of the old form (untagged, unrecorded, or tagged with the bins) are refused by `train_rl` (before the env is built), `load_saved_policy`, `eval_atari` and `warm_start_from`; row-policy folders as `main` wrote them still load; `--re-initialize` moves old weights aside and tags the record; a short `genetic` run saves one head per action and `eval_atari` builds the centred env for it
- a refused grid re-run (whole grid and one folder's setup) leaves the old folders byte-identical
- real ALE (Breakout, Pong, Seaquest; skipped without ale-py): random linear policies reach every action; the head size is the game's action count
- runs in the `test-atari` CI job (with ale-py) and, for the SB3 cases, in `test-sb3`; not tested: how well any policy learns

### test_atari_eval.py — Atari `--eval` on real ALE games (issue #680)
- `ppo` and `qr_dqn` trained for 200 steps on Breakout: `--eval` loads the `final` and `best` zip, plays held-out seeds greedily (checked against the saved model's own `predict(deterministic=True)`), repeats the file exactly, changes nothing but `results/eval_*.json`, and `compare_eval` pairs the two files
- no saved model: a clean "No final/best model" exit, nothing written
- `genetic` and `lstm` champions: `--eval-output`, `settings`, repeatable; `--eval-model` refused for them and for a Q-table
- a training seed in the held-out range is rejected, by the check and by `eval_atari` (nothing written)
- the printed score is the native game score (shaped by a scale and step penalty so the two differ)
- a `reinforce` champion, which samples, plays the same actions in a second evaluation
- the game window is switched off; skipped without ale-py; runs in `test-atari` (SB3 cases skip there) and `test-sb3` (all). Not tested: the window itself

### test_atari_reward.py — Atari reward calculator
- defaults: `native_reward_scale=1.0`, `clip_sign=False`, `step_penalty=0.0`
- `from_yaml` loads known fields and ignores unknown ones
- `compute` passes the native reward through, applies scale and step penalty, and (with `clip_sign`) clips to `{-1, 0, 1}` (zero stays zero)
- missing `native_reward` in `info` defaults to `0.0`

### test_atari_adapter.py — Atari game adapter
- adapter registered under the `atari` key with the expected `name` / `config_dir`
- `experiment_dir` embeds game / policy / map / experiment name; `--track` override replaces `map_name`
- `track_label` defaults to `Pong-v5`, sanitises slashes (e.g. `ALE/Pong-v5` → `ALE_Pong-v5`)
- `build_probe` / `build_warmup` / `decorate_reward_cfg` are no-ops
- `build_game_spec` wires in the 128-dim obs spec, the 18-row `DISCRETE_ACTIONS`, and a callable `make_env_fn` / `save_results_fn`
- one-output-per-action policies get a `ScoredActions` table with one row per legal action of the map (issue #699)
- `build_game_spec` threads `render_mode` from `training_params` into `make_env()` (patched to verify the kwarg)
- `build_game_spec` side-effect: `neural_dqn`, `reinforce`, and `lstm` are registered in `POLICY_REGISTRY` after the call

### test_vizdoom_obs_spec.py — ViZDoom observation spec + action table
- default spec is `time_frac` + `ammo2` (2 dims); `build_obs_spec` adds one dim per game variable (scale 100.0), including the zero-variable case; scales are float32
- action table: `combinations` enumerates all `2^n` button subsets (row 0 = no-op), `single` = no-op + one-hot rows; `discrete_actions` is an `arange(N)` index column; >8 buttons rejected for `combinations`; invalid mode / zero buttons raise; `button_name` fallback

### test_vizdoom_env.py — `VizDoomEnv` wrapper (fake `vizdoom` module)
- reset/step obs: `{"flat", "spatial"}` shapes/dtypes, `[0, 1]` range, space containment, stack pre-filled on reset and ordered oldest-first, `time_frac` + game-variable flat dims, blank frame on the terminal step
- memory bound: the frame deque never exceeds `frame_stack` over 250 steps; `reset` clears per-episode action counters and refills the stack
- actions: index → 0/1 button vector with `frame_skip` tics; out-of-range index = no-op; `single` mode table size; episode action counts / human-readable name map on the terminal step
- termination: scenario finish = terminated (`native_reward` passthrough); step cap and scenario `episode_timeout` = truncated (not terminated); death reason + `death_penalty`; `terminal_bonus` on success only
- time-limit get/set round-trip (never below one step); engine configured headless / GRAY8 / 160×120; seed forwarded; `close()`; invalid sizes rejected; `scenario_info` button/variable names; `make_env` reads `reward_config.yaml`; unknown scenario name raises

### test_vizdoom_reward.py — ViZDoom reward calculator
- defaults; `from_yaml` loads known and ignores unknown keys; master `reward_config.yaml` keys equal the dataclass fields
- native passthrough / scale / `clip_sign` / `step_penalty`; `terminal_bonus` only on a non-timeout, non-death finish; `death_penalty`; missing `native_reward` = 0

### test_vizdoom_adapter.py — ViZDoom game adapter
- registered under `vizdoom`; experiment dir / track label (override, sanitising, default `basic`); probe and warmup are `None`
- `build_game_spec` (with `scenario_info` patched): obs spec from game variables, action table shape for both modes, `_n_channels` injected from `frame_stack`; non-CNN `policy_type` rejected with a hint; `cnn_discrete` compatible with `vizdoom`

### test_vizdoom_analytics.py — ViZDoom analytics
- `save_experiment_results` writes `results.md` with a `## ViZDoom Metrics` section and the return / length / action-histogram plots

### test_cnn_discrete_policy.py — `DiscreteCNNModel` + `CNNDiscreteEvolutionPolicy` (framework)
- `DiscreteCNNModel`: returns a copy of a `discrete_actions` row; one logit per action; `with_flat` keeps the subclass and action table and round-trips outputs; argmax follows the head bias; non-dict obs raises `TypeError`; degenerate action table rejected
- `CNNDiscreteEvolutionPolicy`: registered (`LOOP_TYPE="cmaes"`) and `"cnn"` is registered at framework load (regression: previously only after `games.sc2` was imported); rejects `sc2` and flat-obs games (`tmnf`/`atari`/`car_racing`; hint names `vizdoom`, also via `_make_policy`); accepts `vizdoom` once its adapter is imported; `n_outputs` not a valid param; one ES generation yields a discrete champion; `to_cfg` policy type; save + trainer-state + `make()` resume round-trip; `make()` without channels raises

(SC2 policy/param validation moved to test_policy_registry.py with the
`compatible_with` hook in Phase D — `build_extras` was deleted.)

### test_iracing_analytics.py — iRacing-specific analytics plots and report
- `plot_lap_time_improvement`: written when at least one sim finishes; returns False when all DNF or sim list empty
- `plot_greedy_action_dist`: plot written from throttle_counts
- `plot_termination_reasons`: bar chart written from termination_reason fields
- `plot_obs_avg_panels`: all panels skipped when obs_averages absent; tire-temp/fuel/RPM/brake-bias panels written when episode_obs_averages populated
- `_iracing_summary_md`: includes finish rate + best/mean lap time when finishes exist; omits lap stats when all DNF
- `save_experiment_results`: report contains `## iRacing Metrics`, lap-time and action-dist plot refs, and headline plot file exists on disk

### test_iracing_controller.py — iRacing action injection controller
- NullController: implements BaseController, send/reset/close are safe no-ops
- axis conversion: bipolar [-1,1]→[1,32768] boundary values (−1→min, 0→mid, 1→max), clamping, half values; unipolar [0,1]→[1,32768] boundary values, clamping
- make_controller factory: `"telemetry_only"` → NullController, unknown mode raises ValueError, `"live"` without pyvjoy raises ImportError
- VJoyController (mock-based): send sets all three axes correctly, full-left/full-brake, out-of-range clamping, reset centres steer + zeros pedals, close resets axes

### test_iracing_obs_spec.py — iRacing observation spec (21-dim telemetry)
- dim is 21; names match dim and are unique; scales are positive float32 of shape (21,)
- feature order is pinned (speed/lateral/progress lead; lap_time/best_lap_time trail) so `_read_telemetry`'s by-index writes stay aligned
- four `tire_load_*` + four `tire_temp_*` corner features present
- every `ObsDim` carries a description; `raw / scales` normalisation maps a full-scale vector to all-ones; `with_extra_dims` appends new features (missing-key → 0.0 migration)

### test_iracing_env.py — iRacing env wrapper (mocked pyirsdk)
- `_read_telemetry` maps each pyirsdk channel into the correct obs slot (speed, lateral, progress, yaw, rpm, gear, fuel, throttle, brake, steering, brake-bias, lap times); the tyre-load block (10–13) reads per-corner shock deflection and the tyre-temp block (14–17) reads per-corner carcass temp — distinct channels, guarded against re-aliasing; absent channels default to 0.0 with no NaNs
- lifecycle: reset connects the SDK + resets the controller and returns a 21-dim obs; step returns the 5-tuple with `speed_ms` / `track_progress` / `termination_reason` in info; close shuts down the SDK and controller; episode time limit get/set round-trips
- action injection: steer/throttle/brake are clipped to their box bounds before being sent to the controller
- termination: `LapDistPct >= 1.0` → finish; lateral past `crash_threshold_m` → crash; elapsed past the time limit → truncated/timeout (not terminated)
- pyirsdk and a running iRacing client are mocked via a fake `irsdk.IRSDK`, so it runs on the cross-platform suite

### test_sc2_map_access_gate.py — Cross-process SC2 map-access serialiser (issue #254)
- single-process: first call returns 0 wait / second call within gap waits remainder / second call after gap waits 0 / `gap_s=0` short-circuits with no I/O / negative `gap_s` treated as disabled / corrupt or empty timestamp file treated as "no prior access" / future timestamp clamped to now (e.g. left over from before a reboot) / the default clock is monotonic, so a wall-clock step cannot shorten the gap / a caller delayed after the gate returns observes a shorter gap than the one between grants (issue #610)
- env-var configuration: `GAMER_AI_SC2_MAP_LOCK_PATH` overrides lock path / `GAMER_AI_SC2_MAP_GAP_S` overrides gap / invalid value falls back to default with warning / negative value falls back to default / `0` disables the gate
- multi-process: three concurrent fork()-spawned workers are serialised so each consecutive grant, timed by the gate's own clock reading, is ≥ `gap_s` apart and no worker returns before its slot (POSIX-only)
- real-clock integration: a single end-to-end call against the real `time.sleep` / `time.monotonic` confirms the test-seam wiring matches actual behaviour

### test_obs_fingerprint.py — observation-scale record next to weights (issue #602)
- silent without saved weights or when the record matches / a changed scale warns on every resume, naming only the changed feature / weights without a record get one INFO notice and are not stamped / `re_initialize` moves old weights and trainer state to a `discarded/<timestamp>/` set and replaces the record (an interrupted re-initialize leaves nothing stale; a failed move raises and keeps the old record), except when an SB3 crash checkpoint will be resumed / added-only features get a softer warning / the SC2 benchmark's direct champion loader checks the record / models saved without YAML (SB3 zips, `.npz`, Q-table) are checked / added and removed features listed, bounded / unreadable record warns without raising / the record is written although the first rename raises `PermissionError`, as on Windows (issue #623) / a zero, negative, NaN or infinite scale makes the record unreadable to a game with former scales / `train_rl` checks before connecting to the game

### test_reinitialize.py — `--re-initialize` keeps the old champion (issue #700)
- through `main.main()` on Gymnasium classic control: `genetic`, `cmaes` (mean file, trainer state), `neural_dqn`, `epsilon_greedy` and `hill_climbing` champions end up byte-identical in `discarded/<timestamp>/`, moved before the new run's first episode; the linear policy's construction leaves the old file alone
- nothing is moved when the run is refused: env construction, `champion_confirm_episodes`, CMA-ES memory, game compatibility, `policy_params` keys, SB3 model construction, cold-start probes that fail
- `--bc`, with and without `--re-initialize`: a fitted policy replaces a champion that is kept in a set, named in a warning (a stale trainer state goes with it); a failed validation, import, fit or unsupported target moves nothing (stub BC adapter)
- grid BC warm start (issue #704): a new folder is built from a staged copy of the BC weights; a folder with progress of its own is resumed and logged; with `--re-initialize` the champion goes into a set, named in a warning, and the BC files are in place before the first episode (also when the BC weights are in a set that the move prunes); a warm-start folder without weights moves nothing; a warm-start directory that is the run's own folder (also through a link) is ignored and the folder resumed (the warning names a gradient clone without the `bc_clone` mark); with `--re-initialize` a grid of several combinations is refused, locally and with `--distribute`, leaving all of `experiments/` unchanged (issue #728)
- a refused grid warm start (unknown `policy_params` key, game compatibility, env construction, `champion_confirm_episodes`, memory), with and without a champion and `--re-initialize`, leaves every file but the rewritten configs unchanged and makes no set
- three budgeted chunks with a warm start reach the target, and a relaunch after a crash (budgeted or not) resumes; neither makes a set
- `--distribute` leaves the folders to the workers, puts the BC files' hashes in the combos, passes local workers `--bc-warmstart-dir` and `--re-initialize` and prints the flag; a real coordinator and worker build the BC policy; the staged copy is removed
- `<timestamp>-leftovers` sets (issue #717): only the newest is kept, neither kind of set counts against or removes the other, and a renamed one stays
- issue #705: a symlinked weights file, trainer state, `resume/` or file in it is refused by `--re-initialize` and `--bc` before an episode, with every file unchanged, by a grid warm start (also a dangling link), by `discard_saved_policy` itself, and by `--restore-discarded` for the current policy; the best-score record moves with the model; a refused `--re-initialize` exits with the message; a normal resume and an empty linked `resume/` are unaffected; `--restore-discarded` on a folder without `training_params.yaml` names that file
- `--restore-discarded` / `restore_discarded`: a restored set is resumed, restoring twice loses and mixes nothing (sets lacking files included), a move that fails halfway and an unknown name change nothing; a grid folder is restored by its directory; no set is deleted; a symlinked set, file or `resume/` inside a set is refused
- for every policy type a game lists, a run started over a recognisable old policy sends the same actions as a seeded run in an empty folder (and a resumed one does not); an Atari SB3 folder refused for its encoding is not loaded and counts from step 0
- a sixth `--re-initialize` removes the oldest set; under a run budget a flagged run counts from 0
- a failed move stops the run, exits with the message and leaves every file in place / progress record, ES centre and `resume/` move too / the observation record alone makes no set
- bounds: 5 sets by default; renamed sets, loose files and symlinks are neither counted nor removed; the set just written survives later timestamps; two moves in the same instant get separate directories
- SB3 (PPO; SAC with replay buffer): a model without a checkpoint is moved; a current crash checkpoint is resumed and nothing moves (also Atari and MineRL); an Atari or MineRL folder refused for its encoding is moved whole; a checkpoint left by another policy type is moved. The SB3 cases skip without SB3; `test-sb3` runs them. Atari and MineRL use a stub env
- not covered: the distributed worker, AlphaZero, and a move interrupted by a killed process

### test_grid_configs.py — shipped grid configs build (issue #683)
- every combination of every shipped grid config (all games, `_template` excepted) goes through `grid_search._run_local` and `train_rl` until its policy is constructed; a first `hill_climbing` run is stopped at the probe phase and repeated as a resumed one
- no engine is started: the env factory is replaced, and the gym_mujoco package check and ViZDoom's scenario read are stubbed. Populations are capped at 6. Training, env construction and reward-config loading are not covered
- SB3 configs skip without SB3; `test-sb3` runs them

### test_grid_search.py — Cartesian-product expansion + naming
- every experiment-name abbreviation belongs to one key only
- a top-level `mutation_scale` is kept out of `policy_params` only for a hill-climbing policy without that parameter (the training loop reads it); a `mutation_scale` / `mutation_share` that nothing reads is still refused; a nested one is passed through
- expansion: no variation / single training axis / single reward axis / cartesian product / fixed params preserved
- flat dict: contains varied / no-flat-key when not varied
- naming: no varied / single varied / negative-float `n` prefix / multiple varied / unknown key passthrough / split `<base>__<params>` into nested folder components
- local distributed helpers: launching expected `distributed.worker` subprocess commands (including custom coordinator host wiring and `--bc-warmstart-dir`) / cascading start-stagger between consecutive worker spawns (issue #254; first immediate, subsequent wait `start_stagger_s` each) / no stagger sleep when `start_stagger_s=0` / launch-failure cleanup for already-started workers / best-effort worker shutdown (graceful terminate + timeout kill) / non-negative integer parsing used for `--local-workers` and `distribute.local_workers`
- abbreviation coverage: every default game `training_params.yaml` + `reward_config.yaml` key has a short folder-name abbreviation; all promoted top-level policy params do too
- nested policy_params: passthrough / top-level promoted / top-level overrides nested / all keys mapped / correct names
- promoted-keys: no params returns empty / lstm hidden_size / reinforce baseline / genetic mutation_scale + mutation_share / keys in map with correct names
- format helpers: int / float strips zeros / negative float / string
- `--game` flag: default tmnf / honoured / track field / track none / unaffected by game field
- BC config section: no `bc:` key returns empty dict / `bc:` contents returned verbatim / 7-tuple unpacking still valid
- BC compatible policy types: `sc2_genetic`↔`sc2_cmaes` cross-compatible / `sc2_reinforce` self-only / tabular policies self-only / all nine targets are keys
- BC warmstart validation (`_validate_bc_warmstart_combos`): passing compatible target returns `bc_target` string / `sc2_genetic` warmstart accepted by `sc2_cmaes` combo / incompatible target raises `ValueError` mentioning "incompatible" / error lists all failing combos but not passing ones / missing `bc_summary.json` raises / missing `bc_target` field in summary raises
- BC weight copy (`_copy_bc_weights`): copies `policy_weights.yaml` / copies `policy_weights.npz` (sc2_cnn) / copies `trainer_state.npz` when present / copies `policy_weights_qtable.npz` when present / silently skips absent optional files / copies the observation-scale record and removes a stale one (issue #602) / raises `FileNotFoundError` when no weight files at all / never copies `bc_summary.json`
- multi-map axis (`_extract_map_axis`): `map_name` list returns key+values / `track` list returns key+values / scalar `map_name` returns `(None, None)` / no map key returns `(None, None)` / `_MAP_AXIS_KEYS` contains expected keys / after extraction, inner `_expand_grid` does not include the map key in `varied_keys` / two maps × two inner values → 2 independent combo sets of 2 each / both map-axis keys list-valued raises `ValueError` / empty map-axis list raises `ValueError`
- continuous-game templates (issue #446): each `gs_genetic` / `gs_cmaes` / `gs_hill_climbing` template for car_racing, beamng, iracing and assetto_corsa parses through `_load_grid_config`, expands to the combo count documented in its header, and sweeps ≥1 axis / every `reward_params` key is a valid field of that game's RewardConfig dataclass
- list-valued settings (#673): a flat `screen_layers` / `minimap_layers` list is a value and a list of lists is a sweep; `gs_sc2_cnn_template.yaml` expands to 6 runs that each use all its layers, all names known to the SC2 client
- sc2_neural_net template: every `reward_params` key in `gs_sc2_neural_net_template.yaml` is a valid `SC2RewardConfig` field (tuning values intentionally not pinned — they change between runs)
- TMNF long-horizon SAC templates (issue #489, both files): parse and expand to one A03 combo, build a `RunConfig` (they need `n_sims`), use only master reward keys and accepted `sac` params; the headless one has no LIDAR rays or wall penalty and ends stuck episodes (600 / 1000 ticks)
- TMNF headless SAC reward (issue #489): on synthetic steps, including the clipped finish-time penalty, the resolved config pays exactly 0.2 x the unscaled weights; every `RewardConfig` field must be classified as weight or not

### test_info_gain.py — staleness-based intrinsic reward
- initial staleness all 1; never-observed = max; just-observed near zero; grows linearly
- reward fires stale→fresh; zero when weight=0; reset restores

### test_live_monitor.py — live GUI monitor helpers
- reward-component extraction prefers per-step components and falls back to differencing cumulative episode totals
- rolling-average values are computed from the latest 5 steps
- observation grouping detects x/y pairs, indexed vectors (including mid-index names like `wheel_0_contact`), quadrant grids, and scalar fallbacks
- reward ordering puts `total_reward` first; all other keys (including former TMNF/SC2-specific names) are sorted alphabetically
- layout helpers split rows into display columns while preserving order and switch observation panel column count from 3 to 4 on wide canvases
- action formatting renders 3-value TMNF controls with steer direction/percent, treats tiny pedal values (`<= 0.01`) as effectively zero when choosing accel-only vs brake-only display, and still truncates long vectors after six entries
- action panel (bar chart): all-no-op buffer shows "(only no-ops)" status and draws no bars; real actions produce bar entries with percentage annotations

### test_obs_memory.py — frame-stacking observation wrapper
- shape; reset fills initial; step shifts frames; k=1 passthrough; invalid k raises; most-recent zero-padded; clear

### test_reward.py — TMNF reward calculator + curiosity glue
- Imports `RewardCalculator` / `RewardConfig` from `games.tmnf.reward` (the former `rl.reward` shim was removed, #539)
- Config: defaults / custom / unknown-key raises / valid keys / partial keys
- Components: progress / no-progress / centerline quadratic / on-center zero / finish bonus / over-par penalty / no-finish-no-bonus / accel bonus (requires actual speed gain) / accel bonus suppressed when stuck (speed unchanged) / step penalty / airborne / airborne above centreline
- n_ticks scaling: centerline / speed / airborne / accel-bonus scale; finish-bonus + progress do *not* scale
- Track fields: default name / centerline path / custom / from yaml / backward-compat / default config back-compat
- Curiosity: ICM adds positive intrinsic / scales w/ n_ticks / skipped when obs missing / reset propagates / yaml accepts new keys
- `compute_with_components`: scalar matches / sum=total / keys present / progress / centerline / finish-bonus / finish-time over-par / no-finish / step-penalty / accel-bonus / curiosity zero w/o module

### test_tmnf_finish_reward.py — TMNF finish reward (#576)
- master config takes `par_time_s` from the track registry (with and without the `_centerline` suffix); an explicit value overrides; an absent key resolves too
- a track with no registry par falls back to 60 s and logs
- `decorate_reward_cfg` writes the resolved par into the experiment's config, and a later registry change does not alter it
- finish reward for representative a03 lap times; the penalty clip keeps a finishing step at least half of `finish_bonus`; no clip when `finish_bonus` is 0

### test_parallel_eval.py — intra-run parallel evaluator (issue #229)
- `ParallelEvaluator` returns results sorted by `individual_idx` regardless of submission order
- matches a serial-reference evaluation byte-for-byte on dummy env + dummy policy
- `eval_episodes>1` reports the per-episode mean reward and summed total_steps
- worker crash on one individual returns `-inf` for that idx; other workers keep serving
- `close()` joins all workers (no zombies); idempotent across repeat calls; rejects post-close `evaluate()`
- empty candidate list → empty result; `n_workers=0` raises; more candidates than workers all evaluated
- determinism: identical `base_seed` produces identical results
- `episode_time_limit_s` reaches workers without crashing the dispatch
- `_maybe_build_evaluator` returns None for `n_workers=1`, raises `ValueError` for non-population policies and `q_learning` loop dispatch, caps `n_workers` at `population_size` with a warning, and accepts `cmaes` loop dispatch for `sc2_cmaes` / `sc2_lstm` / `sc2_cnn`
- SC2 binary spawn smoke test is opt-in (skipped unless `RUN_SC2_TESTS=1`); the worker mechanics are exercised entirely against the dummy env in the unit tests

### test_train_rl_signature.py — public `train_rl()` API
- accepts game+config params; accepts optional specs (probe/warmup); `extras` param removed (Phase D); accepts control flags; no legacy flat params; `GameSpec` requires explicit `game_name` (no empty-default bypass)

### test_tmnf_canonical_plots.py — TMNF canonical-score plots (issue #481)
- `plot_greedy_canonical`: renders `greedy_canonical.png` when any greedy sim has a canonical score; no-op when none do or when there are no sims; `save_tmnf_plots` calls it
- `plot_gs_comparison_canonical_progress`: renders `comparison_canonical_progress.png` when any run is eligible; no-op when no run has canonical scores or there are no runs

### test_new_best_logging.py — `_log_new_best_details` + `_print_episode_summary`
- `_print_episode_summary`: terminated/finished/truncated one-liner; `r=` and `steps=` present; laps and progress omitted
- SC2 summary formatting: scalar `outcome` (`win`/`loss`/`draw`) plus scalar `reward=` and `score=` values
- `_log_new_best_details` — empty info emits nothing
- reward components: logs all non-zero components, always includes `score` (even when 0); `win_bonus` shown only when terminal > 0, `loss_penalty` only when terminal < 0 (neither shown on non-terminal episodes); prev-best comparison included when available
- action frequency: one log line per action; uses `episode_action_name_map` when present (e.g. `Attack_screen =`), falls back to raw key stringified when absent; count + percentage shown with labels padded to a common width so the `=` columns align; prev comparison shown
- action frequency grouped: when `episode_action_category_map` is present, actions are grouped under `[category]` headings emitted in the canonical `move`/`attack`/`build`/`train`/`upgrade` order (same layout as the periodic stats log); aligned `=` columns across all groups
- task metrics: generic `episode_task_metrics` dict (pre-formatted strings); progress, lateral offset, finish time only when present; prev comparison for each key (all on one combined line); adapters are responsible for populating and formatting values
- SC2 kills: units + structures on one line; prev comparison; absent when key not in info; suppressed when both values zero
- SC2 game-state averages: one log line per non-zero metric; zero values omitted; prev comparison
- all five groups together emit seven lines when no terminal event (2 components + 2 actions + 1 task metric + 1 kills + 1 game-state)

### test_utils.py — math/state-extraction utils
- vector magnitude: zero / unit / 3D / compute_speed alias
- yaw/pitch/roll identity = 0; 90° yaw correct
- state extraction: velocity / wheels / centerline-progress / 3-entry lookahead with centerline / zero lookahead without

### test_track.py — centreline geometry helpers
- start / end / midpoint progress; nonzero lateral; on-centreline zero lateral; forward unit vector
- lookahead: returns two floats / straight-track zero heading change / finite lateral / clamps at end / opposite sign across centreline
- `resolve_centerline_path`: `aNN_centerline.npy` falls back to the shipped `aNN.npy`; existing and unknown paths are unchanged

### test_tmnf_steering_sign.py — TMNF steering sign convention (issue #601)
- synthetic poses on a straight centreline, through `StateData`, `RLClient._compute_yaw_error` and `TMNFEnv._build_obs`: signs of `yaw_error_rad` (car turned left / right) and `lateral_offset_m` (left / right of the line), and `SimplePolicy` / `PDHeadingController` steering back towards the track
- lookahead signs on a bending centreline: `_yaw` positive for a left turn, `_lat` positive for a waypoint to the right

### test_tmnf_simple_policy.py — TMNF `SimplePolicy` response and model-car laps (issue #609)
- heading and lateral response: sign, size and saturation at full steer (`PDHeadingController` too); constructor overrides; throttle / coast / brake around the speed cap
- closed loop on the shipped A01, A02, A03 and A05 centrelines with a kinematic car (curvature estimated from the replays, delayed action): the defaults finish within 10 m of the line; the old gain at full throttle leaves it on A03. Not the game: no slip, slopes or walls

### test_version.py — git-tag version + `code_version()` reporting
- `FALLBACK_VERSION` and `package_version()` are SemVer-shaped
- with a `vX.Y.Z` tag (real throwaway git repo): `package_version()` is the highest tag, `code_version()` is `<tag>+g<sha7>`; commits after the tag keep the tag version; a dirty tree appends `.dirty`
- a pre-release tag (`v2.0.0-rc1`) does not hide the highest release tag
- no tag, or only non-release tags (`nightly`, `v3`): falls back to `FALLBACK_VERSION`
- shallow `--no-tags` clone: falls back to `FALLBACK_VERSION`
- outside a git repo / `git` unavailable: `git_revision()` returns `(None, False)` and `code_version()` is the bare `FALLBACK_VERSION`
- `code_version()` is cached (identical return on repeated calls)

### test_next_version.py — release-tag selection (`.github/scripts/next_version.py`)
- no `vX.Y.Z` tag (or only pre-release tags): nothing to tag
- patch default, Minor/Major checkboxes (the highest ticked wins); latest tag sorts numerically and ignores pre-release tags
- release PR: a top changelog heading ahead of the tag is tagged only when `FALLBACK_VERSION` matches it; an ordinary PR adding a heading is not

### test_release_script.py — `scripts/release.py`
- rejects a version equal to or below the latest tag and leaves files untouched
- a newer version sets `FALLBACK_VERSION` and promotes `[Unreleased]` in `CHANGELOG.md`
- `changelog.d/` entry files are gathered into their `### <section>` blocks (existing or new) by number then name, then deleted; `README.md` is kept; CRLF and a BOM are accepted
- without entry files the written changelog is byte-identical to the previous behaviour
- `--preview-unreleased` prints the assembled section and writes nothing
- a second run for the same version changes nothing and keeps a late entry file
- a non-UTF-8 entry file is named and nothing is written
- an invalid name, section, empty or heading-carrying text, or conflict markers stop the script with the file named, before any write; the repository's own entry files pass `--check-entries`

### test_policy_registry.py — `POLICY_REGISTRY` + `BasePolicy` registry machinery
- `register_policy` raises on duplicate `POLICY_TYPE`
- `register_policy` raises when `POLICY_TYPE == ""`
- All five built-ins (`hill_climbing`, `neural_net`, `epsilon_greedy`, `ucb_q`, `genetic`) are registered after importing `framework.policies`
- Each registered class maps to the correct concrete class
- Each registered class has `LOOP_TYPE` in `{"hill_climbing", "q_learning", "cmaes", "genetic", "sb3", "alphazero"}`
- `_validate_params` raises on unknown keys when `VALID_POLICY_PARAMS` is non-empty
- every policy registered by a game package (modules found by scanning `games/` for `register_policy`) refuses every other game
- `_validate_params` is a no-op when `VALID_POLICY_PARAMS` is empty
- `_validate_params` accepts all valid keys without raising
- `_make_policy("hill_climbing", ...)` returns a `WeightedLinearPolicy` via the registry path
- `_make_policy` raises on an unknown `policy_type`
- compatibility hook: `hill_climbing`/`genetic`/`neural_net` rejected on the `sc2` game via `_make_policy(game_name="sc2")` with a ValueError naming the bad type and the `sc2_`-prefixed migration hint; the same policies are accepted on non-SC2 games; `BasePolicy.compatible_with` defaults to allow-all; SC2 adapter registers the game via `register_continuous_action_incompatible("sc2", ...)`
- SC2-native registry policies (`sc2_genetic`/`sc2_neural_net`/`sc2_neural_dqn`/`sc2_cnn`) require `game_name=="sc2"` and reject non-SC2 game names with an explicit hint
- every registered policy with a non-empty `VALID_POLICY_PARAMS` rejects a bogus key
- SC2 policies (after importing every game's policy module): the three Phase-D-migrated types (`sc2_cnn`, `sc2_neural_net`, `sc2_neural_dqn`) are registered with the expected `LOOP_TYPE`; per-type `VALID_POLICY_PARAMS` rejects unknown keys (sc2_genetic/sc2_neural_net/sc2_cmaes/sc2_lstm/sc2_reinforce/sc2_neural_dqn/cmaes) and accepts valid + empty params — replaces the SC2 `build_extras` validation cases removed from test_game_adapter.py
- the old `games.tmnf.policies` / `games.atari.policies` names are the registered `framework/` classes (issue #671)

### test_sc2_legacy_names_rejected.py — SC2 bare legacy policy names rejected
- `_make_policy(..., game_name="sc2")` rejects TMNF bare-name `cmaes`/`reinforce`/`lstm`/`neural_dqn` with a "not compatible" ValueError
- Error message includes the expected `sc2_`-prefixed alternative for each rejected type

### test_cnn_policy.py — `CNNBackbone`, `CNNModel`, `CNNEvolutionPolicy` (framework)
- `_conv2d_valid_relu` / `_adaptive_avg_pool` — output shape and ReLU/uniform-input invariants
- `CNNBackbone` — `extract()` output shape; `param_dim` matches `to_flat()` length; varies with `n_channels`; `with_flat()` roundtrip and same forward output
- `CNNModel` — `flat_dim` formula matches `to_flat()` length; varies with `n_outputs`; `forward()` shape; `__call__` returns tanh-squashed values in `(-1, 1)`; `with_flat()` roundtrip and same call output; non-dict obs raises `TypeError`; episode hooks run without error
- `CNNEvolutionPolicy` — ES loop: `population_size` property; `sample_population()` count and type; individuals callable; `update_distribution()` returns bool; champion set and callable after update; sigma adapts; wrong-count / before-sample errors; champion-before-update raises; trainer-state roundtrip; save/load champion roundtrip; `compatible_with` accepts only games registered via `register_pixel_obs_game` (a test game is registered/unregistered) and rejects flat-obs games such as `car_racing` and `sc2`; `"cnn"` registered in `POLICY_REGISTRY` (the Discrete variant is covered in `test_cnn_discrete_policy.py`)

### test_dqn_upgrades.py — Double-DQN / Huber / gradient clipping
- `DQNPolicy` defaults are upgraded (`double_dqn`/`huber_loss` on, `max_grad_norm=10.0`)
- `to_cfg`/`from_cfg` round-trip the new knobs; a legacy cfg without them loads the upgraded defaults
- `_loss_grad` clamps the residual to ±`huber_kappa` under Huber and is `2·residual` under MSE
- gradient clipping keeps weights finite under extreme TD error; Double-DQN path runs and stays finite

### test_sb3_policies.py — Stable-Baselines3-backed deep-RL policies
- Skipped unless `stable-baselines3` / `sb3-contrib` are installed (`poetry install --with deep_rl`). In CI it is skipped by `test-framework` and actually run by the `test-sb3` job in `tests.yml` (alongside `test_game_analytics_wiring.py`, whose SB3 recorder test skips without SB3)
- `ppo`/`a2c`/`sac`/`td3`/`qr_dqn`/`recurrent_ppo` are registered with `LOOP_TYPE == "sb3"`; all gated off SC2, allowed on racing games
- unknown `policy_params` rejected; `total_timesteps` resolution (explicit vs `n_sims × steps_per_sim`)
- `NormalizeObsWrapper` (regression coverage for the SB3 loop training on raw, unnormalised observations — see `framework/sb3_support.py`): divides raw observations by `ObsSpec.scales`, matching the convention numpy-native policies apply internally; an end-to-end `train_rl()` run through a non-unit-scale `ObsSpec` completes without shape/wiring errors
- end-to-end training on a dummy Gym env (continuous `a2c`/`ppo` and discrete `qr_dqn`): episodes recorded, `*_sb3_model.zip` saved, resume + predict
- the best-reward model across resumes (issue #703; `sac` and `ppo` on an env with scripted episode rewards): worse episodes leave the file byte-identical and a better one replaces it; a folder without a score record takes the score from the checkpoint's episode history; one whose score cannot be found keeps its model until it is moved away; the score carries between runs with and without a run budget, and the first budgeted resume of an unbudgeted folder keeps the better model; the highest of the score record, the history and `run_progress.json` counts (a stale progress or score record does not hide a better model; a kill between saving a best model and the next checkpoint, then two resumes, keeps it, with and without a budget; a reset is not undone by an older progress record); the progress record counts when the history cannot say; moving the best model away voids the recorded best with and without a budget; a model saved before any episode finished is replaced
- leftover records and the kill window (issue #717): a fresh start without a model moves a leftover `run_progress.json`, score record and replay buffer into `discarded/<timestamp>-leftovers/` untouched and saves its own first best, with and without a run budget; a run killed after its first best and before its first checkpoint has no leftover buffer to load; a `warm_start_from` run into a folder with leftover records does not inherit their best and only reads its source; a fresh start also moves a TMNF best lap, so the new run records its own; a budgeted run cut before or after the model's serialisation, the progress record, the rename of the model or the score-record removal (an injected exception, which skips every later write) never has a saved new best replaced by a worse episode, and loses nothing to the record until the record is written
- crash-safe resume (issue #483): off-policy (`sac`) run leaves `*_sb3_checkpoint.zip` + `*_sb3_replay_buffer.pkl`; on-policy (`ppo`) checkpoints the model but never writes a replay buffer; resuming loads the checkpoint and continues the cumulative `num_timesteps` count (with a non-empty restored replay buffer) instead of restarting; re-running once the `total_timesteps` target is already reached is a no-op that leaves the best-reward `*_sb3_model.zip` byte-identical (no clobber from the resumed checkpoint state); checkpoint/replay-buffer/best-model writes never leave a `.tmp` sibling behind (atomic save)
- the SB3 loop copies `info["termination_reason"]` from the terminal step into `GreedySimResult.termination_reason` (`ppo` on a dummy env that classifies its terminal step records `"timeout"`) and leaves it `None` when the env sets none (added with `gym_mujoco`)
- the SB3 loop copies track telemetry (progress, finish time, canonical score) into `GreedySimResult` and records a trace with speeds (issue #560)
- `--re-initialize` is ignored (with a resume instead) when a crash-safe checkpoint already exists — a checkpoint's whole purpose is being resumed after an interruption, so honoring the flag there would silently discard in-progress training on the routine relaunch that follows a crash/restart; `test_re_initialize_is_ignored_when_a_checkpoint_exists` re-runs `re_initialize=True` against an experiment dir that already has a checkpoint and asserts it still resumes (continues the cumulative timestep count, non-empty replay buffer) rather than restarting
- graceful stop (issue #662, POSIX): an env that signals its own process mid-episode under a run budget (SIGTERM, SIGINT, SIGINT ignored as in a background job) leaves a checkpoint and replay buffer at exactly that step, records the last logged step, restores the signal handlers, and the next run resumes at the same step; without a budget (`sac`, `ppo`) the state is saved and `KeyboardInterrupt` is then raised
- warm start (issue #657): for all six algorithms a new experiment acts exactly like the source at step 0, with an empty replay buffer and fresh optimisers (SAC keeps the entropy coefficient, QR-DQN skips the 1.0 epsilon), and the source folder stays byte-identical; the warm-up is filled by the policy, not random actions, without updates; a resume ignores `warm_start_from` (source deleted); `best`/`final`/file selection and the opt-in buffer copy; mismatched scales, observation space, action bounds, algorithm or `hidden_sizes` and bad config values are refused; across PPO/A2C (and with another QR-DQN `batch_size`) the new run's own optimiser settings apply
- two signals during the save: under a run budget everything is still saved, without one `KeyboardInterrupt` gives up; a save cut short between model and buffer resumes from the model's step and says so
- a `warm_start_from` source without a record has no observation behaviours: refused for a spec that has one (issue #758)

### test_action_head.py — score head, one output per discrete action (issue #699)
- `ScoredActions` marks a table; `hill_climbing`, `neural_net`, `genetic`, `cmaes`, `lstm` return its rows, the linear one the row of the highest weighted sum
- saved champions reload and act the same; `mutated` / `with_flat` keep the head
- weights of the ordinary output form, or for another number of actions, are refused; `proportional_pedals` is refused
- a seeded 8-generation `genetic` run on CartPole through the head more than doubles the mean population return
- not tested: learning on games with more than two actions

### test_alphazero_mcts.py — AlphaZero-style model-based MCTS
- `alphazero_mcts` registered with `LOOP_TYPE == "alphazero"`; gated off non-cloneable games, allowed on a cloneable game name
- `__call__` returns a valid action from the policy head; the loop raises on a non-cloneable env
- end-to-end self-play on a toy cloneable corridor MDP reaches the goal (positive best reward), saves weights, and resumes

## TMNF policies

Trackmania-Nations-Forever-specific code under `games/tmnf/`. The TMNF policy
variants live in `games/tmnf/policies.py`; the bridge to the live game is in
`games/tmnf/clients/`.

**Tested.** Every policy listed in `docs/policies/README.md` (`WeightedLinearPolicy`,
`NeuralNetPolicy`, `EpsilonGreedyPolicy`, `UCBQPolicy`, `GeneticPolicy`,
`CMAESPolicy`, `NeuralDQNPolicy` (incl. Double / Dueling / Huber),
`REINFORCEPolicy`, `LSTMEvolutionPolicy`)
is exercised in isolation: action shape and range, deterministic forward
pass, mutation produces different weights, save/load YAML round-trips
losslessly (including replay buffer + Adam moments for DQN, σ + covariance
for CMA-ES, hidden-state reset for LSTM), `from_cfg` rejects shape
mismatches, and the optimisation loop converges on a tiny stand-in
problem (2-arm bandit, quadratic max). `RLClient`'s threading model — the
tick-window state machine, decision_idx clamping, and the finish/respawn /
hard-crash forced-commit paths — is fully covered against a `MagicMock`
TMInterface.

Note: `test_cmaes_policy.py`, `test_neural_dqn_policy.py`,
`test_reinforce_policy.py`, and `test_lstm_policy.py` now import from
`framework.cmaes`, `framework.dqn` / `framework.replay`, `framework.reinforce`,
and `framework.lstm` respectively (Phase A extraction).  They exercise the
framework classes through TMNF-flavoured instantiation
(`obs_spec=TMNF_OBS_SPEC`, TMNF action decoder / `DISCRETE_ACTIONS`), so all
TMNF-specific behaviour is still covered.

**Not tested.** The actual TMInterface bind to a running Trackmania process;
the `mss` window-grab + OpenCV LIDAR pipeline (only the *configuration* of
LIDAR is reached via reward-config tests, the raycast loop is not unit
tested); pywin32 keyboard injection; `.Gbx` replay parsing via `pygbx`; any
real driving on the `a03_centerline` track.

### test_weighted_linear_policy.py — linear `WeightedLinearPolicy`
- action in range; deterministic; accel/brake weight dominance; coast within threshold; left/right steer
- from_cfg roundtrip; mutated weights differ; obs_scales length matches names; action is int

### test_neural_net_policy.py — pure-numpy MLP policy
- action in range; deterministic; from_cfg roundtrip; hidden_sizes preserved; output 9 actions; mutated differs; weight matrix shapes

### test_genetic_policy.py — population evolutionary loop
- init random pop size + champion set; init from champion seeds pop
- init from champion: champion as first member / rest are distinct mutants / mutation_scale property getter+setter
- evaluate-and-evolve: champion reward / returns true on improve / false otherwise
- crossover from both parents; pop replaced after evolution
- eval_episodes: default=1 / stored / in to_cfg / cfg roundtrip / cfg default / single reward / 3-episode average / reset count
- adaptive mutation: mutation_scale logged in GreedySimResult / scale decreases on zero-improvement run / disabled leaves scale unchanged

### test_cmaes_policy.py — `CMAESPolicy` (framework) via TMNF factory
- defaults: pop size / μ=λ/2 / weights sum=1 / C=I at init
- init: random zero mean / from champion seeds mean / sets champion
- sample: returns count / WeightedLinearPolicy instances / fills pop_xs/ys
- update: sets champion first / true on improve / false otherwise / tracks best / generation increments / wrong reward count raises / no sample raises / mean moves
- call: raises before update / valid action after
- cfg: required keys / policy_type / save writes WL yaml
- eval_episodes: default 1 / stored / in to_cfg / clamped ≥ 1 / single reward / 3-ep average / reset count
- convergence: quadratic max / save+load roundtrip all arrays / wrong dim raises

### test_qtable_npz.py — pickle-free Q-table persistence (#532)
- `save_qtable_npz` / `load_qtable_npz` round-trip (q, n_sa, n_s), including an empty table
- saved file contains no object arrays; loader refuses a pickled `.npz`
- `scripts/migrate_qtable_pkl.py` converts a legacy `.pkl` into a loadable `.npz`
- width mismatch rejected; save is atomic (no leftover tmp); a legacy `.pkl`-only experiment is refused (pkl is not read)

### test_qtable_bound.py — Q-table size cap and LRU eviction (#536)
- filling past `max_states` keeps all three tables at the cap and in sync; the warning is logged once; `n_evictions` counts drops
- recently updated states survive while stale ones are evicted
- SC2 BC tabular seeding (`_fit_bc_tabular`) honours `max_states` (test in `test_sc2_replay_bc.py`)
- `max_states` reaches the policy via `_construct_or_resume` and `to_cfg`
- an over-cap table still saves and reloads; loading into a smaller cap trims with a WARNING; `max_states < 2` rejected

### test_epsilon_greedy_policy.py — tabular Q-learning
- action in range; greedy picks best; update +/- reward; Bellman backup; ε decays per episode; ε floored

### test_ucb_q_policy.py — UCB1 online Q (formerly mcts)
- action in range; unseen state random; visit count increments; Q changes; exploitation prefers high Q; visits accumulate

### test_neural_dqn_policy.py — `DQNPolicy` (framework) + `ReplayBuffer`
- ReplayBuffer (`framework.replay`): push+len / circular eviction / sample shapes / w/o replacement / with replacement when small
- DQNPolicy (`framework.dqn`): action shape+range / greedy discrete / random when ε=1 / buffer fills on update / ε decays / floored / target sync / weight shapes
- Cfg: roundtrip (`policy_type="dqn"`) / on_episode_end no-op / missing keys raise / shape mismatch raises (via `TMNF_OBS_SPEC.with_lidar`)
- Bandit convergence; save/load replay buffer + Adam moments; wrong obs_dim raises
- Double DQN: flags default off / `_next_state_q` = target-Q at online-argmax / `<=` vanilla max & differs when nets disagree / cfg roundtrip preserves `double_dqn` / bandit convergence
- Dueling: value head built (`value_w`/`value_b`) / `Q == V + (A − mean A)` / gradient step updates value head / cfg roundtrip preserves `dueling` + value-head weights / bandit convergence

### test_reinforce_policy.py — `REINFORCEPolicy` (framework) Monte-Carlo PG
- action shape; steer range; accel/brake discrete; action from DISCRETE_ACTIONS
- buffers: fill / clear on episode end / empty on_episode_end no-op
- weights match hidden_sizes; buffer lengths match; weights change after update; gradient direction
- entropy_coeff = 0 vs nonzero; cfg required keys (`output_dim` not `n_lidar_rays`) / policy_type / restore weights+hyperparams; save+reload; lidar via `obs_spec.with_lidar(4)`; baseline roundtrip; wrong obs dim raises

### test_lstm_policy.py — `LSTMCore` + `LSTMEvolutionPolicy` (framework)
- LSTMCore (`framework.lstm`): action shape / steer range / accel+brake binary / hidden updates / episode reset zeros / update no-op / different history → different action
- Flat encoding: dim correct / to_flat shape / roundtrip / zeros hidden / preserves weights / wrong size raises / mutated differs / same hidden_size / lidar roundtrip via `obs_spec.with_lidar(3)`
- Cfg: required keys (`obs_dim` not `n_lidar_rays`) / policy_type / from_cfg roundtrip / save+reload
- LSTMEvolutionPolicy: pop size / σ property / champion = -inf / flat dim matches template / μ=λ/2 / recomb sum=1
- Sample: count / LSTMCore type / fills buffer / distinct individuals
- Update: true first time / sets champion / tracks best / false on no improve / mean shifts / wrong count raises / no sample raises / σ adapts
- Call: raises before update / valid after; on_episode_end resets champion hidden state
- to_cfg keys (`sigma` + `champion_reward`; no `n_lidar_rays`) / policy_type / save yaml / init from champion / mean→target / save+load roundtrip / wrong flat dim raises

## TMNF I/O

Split out from the TMNF policy section because it covers the
client/threading boundary rather than learning algorithms.

**Tested.** The `RLClient` bridge: that `set_input_state` is called with the
right values on normal ticks, that the action-window state machine commits
once per window and emits states only during the observation phase, that
finish/respawn and hard-crash both force an immediate commit, and that
decision-offset and window parameters are clamped and validated.

**Not tested.** That those calls actually move the car — TMInterface and the
game itself are mocked.

### test_rl_client.py — `RLClient` (game-thread bridge, action windowing)
- set_input_state called on tick / steer+accel+brake values / brake / full-left / clamped
- only the neutral braking input on the `give_up()` tick of a finish respawn; finish-respawn resets running flag
- shape+dtype; coast straight; decision_idx computed
- action window: first tick commits / later ticks don't / observation phase emits states / transit phase drains+puts
- pending action locked after decision tick; finish forces immediate commit; hard crash forces commit
- decision_idx clamped ≥1 / ≤ window-1 / legacy window=1 commits every tick
- window must be positive; decision_offset_pct bounds
- `wait_episode_ready` raises when no episode arrives within its timeout, and returns the first state when one does; by default the first wait of a session is limited to 600 s and later ones to 120 s

### test_tmnf_recording.py — episode input recording (issue #561)
- `RLClient` + `TMNFEnv` driven by a fake game: the recorded script replays to the inputs applied on every tick; metadata and trace rows; an auto-respawn lap becomes a second race; nothing is captured between episodes
- `RaceRecorder`: script text, countdown inputs collapsing to time 0, clock reset, memory caps
- `EpisodeWriter` / `iter_episodes`: every-Nth plus improvement sampling, resume (also with `state.json` behind, lost or unreadable), failed write, size-cap thinning and stop, truncated chunk
- `export_scripts` manifest, config parsing (off by default)
- Not tested: tick timing and replay fidelity in a real TMNF/TMInterface

### test_tmnf_best_lap.py — the tracked best lap (issue #723)
- a faster lap replaces `best_lap_trace.json.gz`, a slower or equal one does not, also after a resume; file schema; size of a 20 s lap
- a write cut short (kill or full disk) leaves the old file; a lap over the sample cap is dropped with one log line; a restarted race starts over
- `RLClient` + `TMNFEnv` on the fake game with `record_episodes` off: every lap of an episode is considered, one row per tick with the input in effect at that time (action windows of 1 and 3), counters saved per episode
- the adapter passes `track_best_lap` to the env
- part of the saved policy for `discarded/` and essential in snapshots; read by the race trace
- Not tested: a running game

### test_tmnf_lap_trace.py — controls in traces and the best-lap race trace (issue #723)
- `TMNFEnv` on the fake game: `info["applied_inputs"]` is what the game is driven with (action windows of 1 and 3), with the race time
- SB3 trace sampler: controls and times at the sampled steps, `throttle_counts` over every step, buffers cleared per episode, nothing extra for games without the hooks, thinning keeps the first and fastest lap
- framework loop records `time_ms`; old saved traces load and new fields survive JSON round trips
- `lap_trace`: cut at respawns, the last race of an episode at 98%, derived timing without sample times, unfinished episodes are no lap, an episode's last race only counts when it ended in a finish (or no reason was saved), sideways sign matches `Centerline`, recorded script inputs (short taps kept), figure written from recordings and training data
- Not tested: how the figure looks; a real track's lap in TMNF

### test_tmnf_eval_laps.py — `main.py --eval` for TMNF (issue #723)
- real CLI, env and client on a fake game lapping the A03 centre line: SAC training records controls and times, then `--eval` records every episode and writes results and figure under `eval_laps/`, leaving every existing file of the experiment byte-identical (also for a `hill_climbing` champion)
- `--re-initialize` on `hill_climbing` moves the old best lap and its counters to `discarded/` untouched by the probe laps, faster or slower than the old one, and starts a new file; a failed and a successful `--bc` record no demonstrator lap
- the SAC case needs stable-baselines3: skipped without it, run by the `test-sb3` CI job
- Not tested: recording in a running game, or under Wine

### test_tmnf_missed_finish.py — finishes around a restart (issues #577, #587)
- `RLClient` + `TMNFEnv` driven by a fake game: an auto-respawned finish is rewarded, timed, counted and recorded exactly once at any reader lag, with action windows of 1 and 3 ticks
- a reader that keeps up gets the respawn on the next tick; a `reset()` with the finish still unread respawns without counting it
- a finish read by `wait_episode_ready()` releases the held respawn; held ticks are left out of the recording
- `give_up()` 0 ticks to longer than the restart wait late, on a `reset()` of a car stopped past the line and on a lap respawn: no finish in the new episode, the lap counted once
- restart during the countdown, at race time 0, mid-race and on a session's first reset: ready on the first state of the new race; if the clock never goes back `give_up()` is repeated after the wait, with a warning, and if it never takes effect no state is handed over and the reset raises, naming `give_up()`
- while waiting: no throttle or steering, the brake only until the car stops or speeds up, with and without a recorder (issue #600)
- a race clock standing still at a positive time while `give_up()` is late is not taken for a restart (issue #594)
- a respawn requested while a tick is declaring the episode ready discards that tick's state
- a real game thread (about 1 ms a tick), random `give_up()` lag and reader delays over 30 episodes: every lap counted once, no episode starts on the old race
- Not tested: real TMNF/TMInterface timing

### test_tmnf_finish_time.py — finish and lap time from the game (issue #599)
- `RLClient` + `TMNFEnv` driven by a fake game: the game's last-checkpoint report ends the lap on the next tick with the checkpoint's time, in the reward, `finish_time_s` and the recording, with action windows of 1 and 3 ticks
- the time is read before `prevent_simulation_finish()`; an unusable checkpoint time falls back to the crossing tick's race clock, with a warning
- the finish stays on the states until a lagging reader gets it; earlier checkpoints and a report during a restart are no finish
- the best-lap trace takes the game's time, not that of the tick that saw the report
- report and 0.98 progress for one crossing, in either order or on one tick, count each of two laps once with the right time, with action windows of 1, 3 and 5 ticks; a second report keeps the first time, and a report after the finish was handed over is not read
- on a real centre line, past its end with no report: the episode ends as `crash`, with no bonus or lap time; a finish just before the end still counts
- as on A02 (line past 0.98): the race runs on without a restart until the report; a lap cut off by the episode limit past 0.98 is no finish, also as the second lap
- a car beside the finish gate (past 0.98 and past the end of the centre line, no report) gets no finish, bonus, lap time, restart or best lap, and times out
- Not tested: what a real TMNF returns as the finish checkpoint's time during the callback

### test_tmnf_headless_launch.py — headless launch and TMInterface connect (issue #752)
- `connect()` with a fake interface on a fake clock: waits past 15 s, makes an unanswered or refused registration again
  and logs it, gives up within the timeout; `TMNF_CONNECT_TIMEOUT_S` is read and checked
- `headless_load_map` with a fake game: a long intro is not restarted by another `map` command; the intro flag file
  exists only during the intro, so that the shell can end it; a slow load is resent at growing intervals; each failure
  (`server`, `connect`, `menu`, `intro`, `countdown`) is named within the timeout; every client is released with its message thread stopped first (also a refused one), and
  the loader then waits for the game to drop the last one (`TMNFEnv.close()`: `test_env_termination.py`)
- Not tested: `run.sh` itself, and the real game's behaviour (checked by hand when #752 was fixed)

### test_tmnf_respawn_projection.py — track projection after a restart (issue #586)
- real `RLClient`, `StateData` and centrelines, all five shipped tracks: after a lap respawn or a `reset()`, with `give_up()` immediate or 3 ticks late, the first states report progress near 0, a small lateral offset and no finish
- Not tested: a car's real start position in TMNF

## TORCS

`games/torcs/` — the TORCS racing-simulator integration via `gym_torcs`.

**Tested.** The 19-dim observation spec (names, scales, ordering, lidar
extension); the client's mapping from a synthetic SCR sensor dict to
the observation vector and from a continuous action back to throttle / brake
/ steer (including clipping); the `TorcsEnv` Gym wrapper end-to-end against
a fake client (reset, 5-tuple step, crash termination, info keys,
close-propagation, probe / warmup specs); the TORCS reward calculator
(progress, centerline, speed, finish, accel, step penalty, n_ticks scaling,
lap wraparound); analytics smoke tests for greedy action distribution,
progress, termination reasons, weight heatmap and grid summary.

The policy-facing observation (raw / scale, once) is checked through the
adapter on a fake of upstream `gym_torcs`.

**Not tested.** The actual `gym_torcs` package or the TORCS binary;
real driving against the simulator; rendered analytics output (only that
files are written without crashing).

### test_torcs_obs_spec.py — TORCS observation spec (19-dim)
- ObsSpec instance; dim matches base; dim=19; names length; scales shape+positive; obs_spec_list match; names unique; first=speed; last=track_pos; track_edges present
- with_zero_lidar same; with_lidar extends dim+names

### test_torcs_client.py — TORCS state→obs and action mapping
- output shape; speed conversion; lateral offset; angle; progress; rpm; wheel spin; track position
- full throttle straight; full brake; steer clipped; combined accel+brake
- issue #689, on a fake `gym_torcs` with upstream's scaled observation and raw `client.S.d`: after reset and step every feature is raw / scale once; progress is 0 without a track length; a saved policy without the `torcs-raw-sensors` tag is refused with nothing written, and `--re-initialize` records the tag
- brake and throttle as the fake's clipped message would send them; `reset` hides `main.py`'s command line and restores it, also on an error

### test_torcs_env.py — Gym env wrapper
- obs/action space shape+bounds; episode time-limit get/set; reset returns obs+info; step 5-tuple; crash terminates; info keys; close calls client.close
- discrete actions shape; probe count; warmup shape

### test_torcs_reward.py — TORCS reward calc
- defaults / custom / from_yaml / unknown raises / loads torcs config
- progress / centerline / speed / finish / accel / step penalty; n_ticks scaling; lap wraparound

### test_torcs_analytics.py — TORCS plots/report
- plot greedy action dist / progress / termination reasons / cold-start dist
- weight heatmap no-file safe; weight evolution no-weights; save plots no crash; save full report; empty experiment safe; grid summary; gs comparison progress

## BeamNG

### test_beamng_analytics.py — BeamNG analytics plots and report (issue #462)
- `plot_airborne`: writes `beamng_airborne.png` (airborne fraction + per-wheel mean contact) from per-sim `obs_averages`; skipped (returns False, no file) without obs_averages or without airborne/contact keys
- `plot_mean_speed`: writes `beamng_mean_speed.png` from per-sim speed means; skipped without obs_averages
- `plot_centerline_distribution`: histogram of per-sim mean |lateral offset|; falls back to the `abs_lateral_offset_m` obs-average key; skipped when neither source exists
- `plot_lap_time_progression`: writes `beamng_lap_times.png` from `finish_time_s` of finished sims (with best-so-far step line); draws the `par_time_s` line when the reward config file exists; malformed/non-numeric config skips the par line without crashing; skipped without finished sims
- `save_experiment_results`: report contains the "BeamNG Plots" section + all four BeamNG plots plus reused torcs plots (greedy progress / termination reasons) when data present; BeamNG section omitted entirely when no game-specific data; `greedy_best_run.png` link gated on file existence (no broken links when sims carry no trace)

### test_beamng_env.py — `BeamNGEnv` episode_obs_averages telemetry (stubbed beamng_gym, issue #462)
- terminal-step info carries per-episode means (speed, |lateral offset|, 4× wheel contact, airborne fraction with the ≤1-wheel-grounded definition); absent on non-terminal steps; accumulators reset between episodes; airborne=1.0 when only one wheel is grounded

## CarRacing

### test_car_racing_lateral_offset.py — CarRacing across-track lateral features (regression)
- `lateral_offset_m` is ~0 on the centreline, +d for a d-metre right displacement, -d for left, and ~0 for along-track displacement (synthetic straight track at a non-trivial heading, plus the real CarRacing env). The `lookahead_{s}_lat` scales are `3.5 * s` (gymnasium's checkpoint spacing times the steps ahead); left and right arcs give mirrored values (also a left and a right bend of a generated track); on the centreline of 5 tracks and over a seeded 600-step scripted drive they stay within the scale and take both signs; (issue #716; old saved policies are tested in `test_car_racing_policies.py`). Not tested: the ranges under a trained policy, or whether learning changes. The whole file needs `gymnasium[box2d]` (`games.car_racing.env` cannot be imported without it) and is skipped at collection when Box2D is missing; it is run by the `car-racing` job in `integration-tests.yml`, not by `test-framework`
- lookahead `lat` features are across-track with the same sign convention
- real env: consecutive centreline points advance along `(-sin b, cos b)`, the axis the tests assume

### test_car_racing_evaluate.py — CarRacing standard score and held-out evaluation (issue #655)
- held-out seeds are a fixed list that a longer run extends; a training `seed` in the reserved range is rejected for seeded-eval games only, and by `train_rl` before an env is built; a non-standard episode length is noted
- `episode_metrics` reach `game_extras` and the log line; a greedy record without them still loads; `summarise` mean / std / median / share at 900 / lap rate / lap time
- real env (needs `gymnasium[box2d]`, else skipped): `native_return` equals the reward sum of a raw `CarRacing-v3` replay of the same seed and actions; shaped = native + step penalty x steps; the off-track crash charges the steps not run to `standard_score` and marks it an estimate; a second episode on one env starts from zero; an episode after an off-track cut-off has the same rewards, cut-off step and metrics as on a fresh env; evaluation's `standard_score` equals a plain `CarRacing-v3` rollout of the same actions that leaves the track, its `reward` equals the training env's, and the training estimate differs; tile 0 is visited at reset, one missing tile does not finish the lap, all tiles do (lap time, finish bonus)
- `--eval` on a tiny champion and (with `stable-baselines3`) a tiny SAC checkpoint gives byte-identical JSON twice; the SAC rewards and actions match a hand-written loop using `model.predict(obs / scales, deterministic=True)`; `--eval-model` rejected for champion policies and for a missing file. CI: the `car-racing` job in `integration-tests.yml` runs it with Box2D (the SB3 case skips there), `test-sb3` in `tests.yml` runs it with Box2D and SB3, and `test-framework` skips the real-env classes
- not tested: a lap actually driven to the finish, evaluation quality of a trained model, GPU determinism

### test_car_racing_policies.py — CarRacing policies train on the real env (issue #661)
- needs Box2D (`car-racing` job); the `ppo` / `sac` cases also need SB3 (`test-sb3` job)
- two short generations / episodes for every non-SB3 README policy, one short SB3 run for `ppo` and `sac`
- `cmaes` on 2 spawned workers with shared seeds and champion confirmation, then held-out evaluation of its champion
- `set_episode_seed`: same seed gives the same track, used for one reset only; a seed in the held-out range is moved out
- with 2 workers and shared seeds every candidate drives the same tracks
- a grid rerun with incompatible linear weights leaves the old folder byte-identical and evaluable
- `cmaes` `--eval-model mean` loads and evaluates the search mean
- policies saved with the former lookahead scale of 5, with and without their scale record (issue #716): `genetic`, `epsilon_greedy` and `sac` resume with the same actions and rewards as with the old spec, and do not get a new record; `genetic` and `sac` `--eval` send the same actions and give the same rows (the current scales would not); new and `--re-initialize` runs record the new scales; a grid re-run continues an old Q-table; `warm_start_from` an old source is refused
- an unreadable scale record is refused by `train_rl` and by a local or `--distribute` grid re-run with the folder unchanged
- not tested: that any policy learns to drive

### test_episode_metrics_records.py — evolutionary records with `episode_metrics` (issue #655)
- in both the genetic and the CMA-ES loop, a generation record's `episode_metrics`, termination reason and reward come from the best individual, not the last one evaluated (scripted fake env, no game)

### test_car_racing_render_skip.py — stepping CarRacing without drawing the image (issue #656)
- Real CarRacing-v3, so it needs `gymnasium[box2d]` (skipped at collection without it); run by the `car-racing` job in `integration-tests.yml`
- an env with the skip and one without it, stepped side by side, are exactly equal at every step (vector observation bytes, reward, terminated, truncated, info, hull and wheel state, tile count) over full episodes: completed laps (2 seeds), off-track crash (2), playfield exit (1), timeout with skids and grass (2)
- the library guard: the installed Gymnasium's source matches a checked fingerprint (fails on a release that changed it); a changed `step` or `reset`, a re-indented line or a missing method does not match, while trailing whitespace does not matter; an unknown fingerprint renders normally and logs a warning
- pixels: `rgb_array` drawing is unchanged, a `render_mode` on the env or registering `car_racing` as a pixel-observation game draws the observation, `renders_observation_image` says which, `skip_state_render=False` draws it, and `make_env` / the adapter pass the setting through (default on)
- not covered: `render_mode="human"` in a real window; `domain_randomize=True` (the wrapper never enables it)

### test_car_racing_analytics.py — CarRacing-specific analytics plots and report (issues #482, #461)
- CI: run by `test-framework` (without Box2D, where the real-env `TestEnvOffTrackCounters` class is skipped) and again by the `car-racing` job in `integration-tests.yml` (its own un-marked pytest step, in that job's `detect-changes` filter), which has Box2D and actually runs those tests
- `standard_score.png` draws estimated scores with their own marker and legend entry, exact ones as before, and lists only the series present (checked on the drawn artists)
- `SOLVED_REWARD_THRESHOLD` / `SOLVED_WINDOW_EPISODES` match CarRacing's published "solved" line (standard score 900 / 100 episodes); the standard-score section judges it from `standard_score` only and says "not recorded" for data without it
- `save_experiment_results` includes a "Reward Moving Average" section + `reward_moving_average.png` whenever `greedy_sims` is non-empty; of the shaped reward, with no "solved" line (that is judged in the standard-score section); section omitted when there are no greedy sims
- issue #461: report includes `greedy_action_dist.png` / `greedy_best_run.png` / `termination_reasons.png` (reused from `games/torcs/analytics.py`, which only touch generic `ExperimentData`/`RunTrace` fields) plus the two new CarRacing plots `action_histograms.png` (gas/brake/steer value histograms of the best run) and `speed_trace.png` (best-run speed over time); these and `greedy_best_run.png` are gated on the best sim having a populated `trace`/`speed_trace` and omitted from the report (no crash, no file, no broken link) when that data is absent

- issue #461 (off-track): the report shows the share of episodes that went off track and the mean off-track step fraction from `game_extras`, and labels the env's crash termination "Crash (off track / left playfield)"; a real-env test checks that steps farther than `crash_threshold_m` from the centreline are counted, including a full-gas no-steer drive that leaves the road (fails on a dead signal) and that counters reset between episodes (skipped without box2d)
- issue #461 (declaration): `CAR_RACING_ANALYTICS` declares `supports_throttle=True`, `supports_path=False`, `supports_finish_time=False` with a best-episode-return headline; the report carries a "Task Metrics" headline row and an "Off-track / Finish Rates" table (crash/finish/timeout rates from `termination_reason`) and no racing progress/finish-time rows; `save_grid_summary` wrapper forwards the declaration (no Finish Time columns)

### test_game_analytics_wiring.py — GameAnalytics wiring for beamng / iracing / assetto_corsa / atari / rocket_league (issue #449)
- per game (report level): `results.md` has no dead image links; the grid `summary.md` (laid out the way `grid_search.py` does: `<root>/<base>/<suffix>/` + `<base>__summary/`) has no dead links and shows Finish/Accel columns only where the game's flags are on
- iracing: headline is best lap time (carried as 1/lap, shown as a lap time, `—` when no lap finished); a faster run outranks a slower one with a bigger first-to-best improvement; never-finished ranks last; improvement is a secondary row
- rocket_league: win-rate headline over *recorded* results only; sims without `termination_reason` (e.g. SB3 runs) are listed as "Result not recorded", never as draws, and the headline shows `—`; position heatmap from `xy_hist`
- atari: headline uses the scalar `game_extras["native_return"]`, survives `slim_for_summary()`, falls back to the shaped reward; `_game_extras_from_info` plumbing; the SB3 recorder stores `game_extras` and `termination_reason`
- Synthetic `ExperimentData` only; none of these games is run for real here

### test_run_episode_speed_steer_trace.py — RunTrace telemetry: steer in throttle_state, speed_trace (issue #461)
- `throttle_state` entries are now `(accel, brake, steer)` 3-tuples (previously `(accel, brake)`) — steer is read from `action_stats[0]`, same source already used for the turning-rate counter
- `speed_trace` is sampled from `info["speed_ms"]` at the same cadence as `pos_x`/`pos_z` (every `_TRACE_SAMPLE_EVERY` steps); stays empty for games that never report `speed_ms` (mirrors the `track_progress` gating pattern)

### test_training_warmup_episode_start.py — `on_episode_start` and warm-up (issue #593)
- `_run_episode` calls `on_episode_start` exactly once, before the first policy action: with the reset info when there is no warm-up, with the last warm-up step's info when there is one, including an episode that ends inside the warm-up

## SC2

`games/sc2/` — the StarCraft 2 integration via PySC2. Largest per-game
section because both the minigame and Simple64 ladder paths,
plus six policy variants and three obs encodings (flat / dict / spatial),
have to be covered.

**Tested.** Own units under another unit are tested against a drawn fake screen; that SC2 draws the layers that way was checked by hand on 4.10, not in CI. All six observation specs (15-dim minigame, 46-dim ladder, 74-dim move_attack,
84-dim move_attack_split, 94-dim move_attack_targets, 96-dim move_attack_spread, 323-dim rich) and the get-spec dispatch; the `select_slot_*` and
`*_target_*` actions up to the PySC2 protobuf (not their effect in a running game, and not whether training learns to
split with them); the `spread_line` sequence, mask and resets against a fake game (not its score in the game); the shard-map attack mask, the no-`no_op` tie break and `initial_fn_bias`; the minimap enemy centroid
(`minimap_enemy_cx/cy`) that enables the policy to locate the beacon even
when it is off the current camera view (beacon-idling fix); the `_action_to_call`
no-spam fix (blocked Move_screen issues select_army once, then no_op on
consecutive blocked steps); the 116-entry `FUNCTION_IDS` table and the
`DISCRETE_ACTIONS` uniform `[command × location]` grid (3 455 rows: every
spatial fn_id gets a full 8×8 = 64-cell block, every non-spatial fn_id gets 1
row); `SPATIAL_FN_IDS` derivation; race gating (`RACE_FUNCTION_IDS`,
`fn_ids_for_race()`, pairwise-disjoint race-specific sets); the SC2 reward calculator
(score delta, win bonus, loss penalty, economy weight, idle penalty, step
penalty); the SC2 client wrapper (flat-obs construction, score-delta
threading, player_relative centroid, terminal-outcome handling, ladder
visibility tracking with fog distinction, the rich-preset extractors added
in issue #135: enemy unit-type counts, shield/energy screen summaries, creep
coverage fraction, and economy-pipeline features, and `save_replay` delegation
to PySC2 including None-guard, makedirs-inside-try, and exception safety); the
SC2 env wrapper (reset / step / done / info / custom reward config /
`save_replay` passthrough); replay saving on new-best events (`_try_save_replay`
for single-episode loops, candidate-pattern helpers `_save_candidate_replay` /
`_finalize_candidate_replay` / `_discard_candidate_replay` for multi-episode
loops: sequential naming, candidate-file exclusion from counts, exception
safety throughout); the APM limiter (`ApmLimiter`
token-bucket: construction, no-op exemption, burst cap, rolling refill,
env integration including throttled action substitution and per-episode
counters); the full lifecycle of
`SC2LinearPolicy` and the multi-head `sc2_genetic` trainer (init, crossover
from both parents, evolution, champion YAML round-trip, `from_cfg` defaulting
missing features to zero); the masked DQN with action-availability masking,
including a regression test that an illegal action is never bootstrapped from;
the CNN encoder + CMA-ES variant with spatial obs; the `play_sc2.py` script's
policy loading, episode loop, lifecycle hooks and outcome handling; that a
champion of every loadable `policy_type` reloads through the one loader of
`--eval`, `--play` and the benchmark to identical actions; a
Simple64-specific integration suite that runs every supported policy through one
training-loop iteration against a mocked env, plus trainer-state save/load
round-trips for cmaes and neural_dqn; and the SC2-specific analytics module
(`SC2_ANALYTICS` capability flags, action-frequency breakdown, obs
feature averages, spatial heatmap, outcome breakdown, and the full
`save_experiment_results` integration including that no racing plots appear);
and `SelfPlayManager` — all three opponent modes (`exact`, `mutated`, `top_n`),
pool growth/eviction semantics, and wiring through `train_rl`.

The offline replay-reader and BC fit modules (`games/sc2/replay_bc.py`, issues
#351–#354) are covered in `test_sc2_replay_bc.py`: the full PySC2 replay API
(run_config, controller, features) is replaced by lightweight fakes injected
into `sys.modules` before import, so the suite runs with no SC2 binary or
PySC2 package installed. `test_sc2_replay_bc_realmodules.py` (issue #592) runs
the same reader, and `run` up to the saved weights, with the real PySC2 and
`s2clientprotocol` and only the SC2 process faked. `validate_replay_dir` (issue #352) is tested against
real temp-dir fixtures — no fakes needed since it only touches the filesystem.
`fit_bc` (MLP and linear paths), `run` (full pipeline), and the `main.py --bc`
entry point are all unit-tested with synthetic numpy datasets and mocked
pipeline helpers (issue #353).  The policy-agnostic warm-start extension
(issue #354) adds round-trip tests for all SC2-compatible policy families:
`sc2_cmaes`, `sc2_neural_net`, `sc2_neural_dqn`, `sc2_lstm`, `sc2_cnn`,
`epsilon_greedy`, and `ucb_q`, plus error-path tests for SB3 targets and
unknown target names.

**Not tested.** PySC2 against the actual Blizzard SC2 binary; real
1v1 games against the built-in bot; minimap rendering; the deferred
fog-of-war belief machinery beyond the standalone `test_belief.py`
encoder; long-horizon RL convergence on Simple64 (loops are run for a
handful of iterations only); reading real `.SC2Replay` files end-to-end
with the SC2 binary.

### test_sc2_headless_install.py — headless SC2 install script (issue #711)

The stub tests (x86_64 Linux only) run `install.sh` with `--no-smoke-test` in a temporary
prefix, with fake `curl`, `unzip`, `df`, `uv` and `apt-get` and a sparse file for the archive.
Not tested: a real download, unpack, virtual environment or smoke test (they need about 10 GB
and the game; run `scripts/sc2_headless/install.sh` for real when changing it).

- `test_script_parses` — `install.sh` and `env.sh` pass `bash -n`.
- `test_refuses_without_licence_acceptance` — without `--accept-eula` / `SC2_ACCEPT_EULA=1`
  the script exits non-zero, names the licence and creates nothing.
- `test_env_sh_fails_without_an_install` — sourcing `env.sh` with no install says what to run.
- `test_pins_satisfy_the_poetry_groups` — `requirements.txt` holds exact pins that satisfy the
  core and `sc2` Poetry dependencies.
- `test_fresh_install_then_rerun_does_nothing` — a stubbed install finishes; a re-run with no
  free disk fetches and unpacks nothing.
- `test_rerun_after_interrupted_unpack_counts_the_partial_game` — a re-run after a killed unpack
  (game binary already executable, so only the missing stamp marks it unfinished) passes a disk
  check that only fits with the partial game counted, and unpacks again without downloading.
- `test_disk_credit_for_a_partial_game_is_capped` — the disk needed with a partial game folder,
  never credited beyond the game's size.
- `test_disk_check_refuses_a_non_numeric_du`, `test_disk_check_refuses_a_non_numeric_df` — a size
  that is not all digits (letters, `-`, empty) stops the install before any download.
- `test_too_little_disk_downloads_nothing` — too little disk fails before any download.
- `test_apt_get_updates_once_before_installing_missing_tools` — one `apt-get update` before
  installing `curl` and `unzip`, and the install is still tried if the update fails.
- `test_missing_tool_without_apt_or_root_says_what_to_install` — without `apt-get` or root the
  script names the package.
- `test_refused_github_redirect_names_both_hosts`,
  `test_failing_uv_names_the_python_download_hosts` — the error messages list every host.

### test_sc2_obs_spec.py — SC2 obs spec
- minigame dim (15); ladder dim (46); rich dim (323 = exact breakdown); ladder extends minigame; default = minigame; get_spec for minigame / ladder; minigame count; obs_names match dims
- minimap_enemy_cx/cy present in all presets (minigame, ladder, rich)
- rich spec contains new rich-only feature names (selected_avg_shields/energy, screen_visibility_frac, screen_unit_density_aa_mean, self_weapon_cooldown_mean); not present in ladder
- alert_count present in ladder and rich; absent from minigame

### test_sc2_unit_slots.py — `move_attack` preset (issue #637)

- preset has 74 unique dims, no economy inputs, and is no map's default
- own units: 0, 1, 10 and 25; a unit at the top-left corner differs from an empty slot; 25 units give 10 cluster centroids by closeness; clustering ignores input order and keeps total health; coincident units
- slot stability: a slot follows its unit when x order swaps; deaths leave other slots; a new unit takes the free slot; clusters keep slots; reset forgets; a tight 3x3 block and tight clusters walking 3 px per step keep slots by tag; going from 10 to 11 units and back
- unit tags: taken from the on-screen `raw_units` rows; cargo rows and mismatched lists get none
- only `move_attack` asks PySC2 for `raw_units` (skipped without `pysc2`); the replay path's request is checked in `test_sc2_replay_bc_realmodules.py`
- targets: Baneling and Zergling flags; nearest measured to any own unit; five individual shards; neutrals only on beacon / shard maps; no own units
- client: beacon and unit reach the observation, replay extraction gives the same vector, reset clears slots; neutral maps read from replay info
- `--play` passes the experiment's `obs_spec_preset` to the policy loader and the client
- PySC2's own `feature_units` transform (skipped without `pysc2`)

### test_sc2_own_units.py — own units under another unit (issue #758)

- a marine under the beacon, an ally, a neutral or an enemy is seen with the behaviour and not without; partial cover
- ladder and rich own-unit features (HP, shields, energy, top-k, quadrants) and the `sc2_cnn` screen layers; enemy features keep their pixels
- every preset is unchanged when no own unit is covered; `move_attack*` inputs are unchanged either way; replay extraction matches the client
- a hidden unit's pixels take its own HP and shields, not another own unit's
- `--eval`, `--play`, both benchmark scorers, the recorder (also from a search-mean file) and `framework/evaluate.py` build the client by the saved record (replay extraction: `test_sc2_replay_bc.py`)
- a saved policy's record decides (none or no key: as before; unreadable or unknown: refused); `train_rl` keeps a saved run's observation until `--re-initialize`; the adapter builds the env to match

### test_sc2_slot_select.py — `select_slot_*` actions (issue #641)

- slot functions are outside `FUNCTION_IDS` / `all`; `minigame_split` resolves; `move_attack_split` is `move_attack` plus ten selected flags
- availability: only occupied slots, none with no units, a cluster needs `select_rect`; the policy never picks an empty slot
- translation (stand-in `pysc2`): a lone unit is clicked, a cluster is boxed, a one-pixel cluster is widened, an empty slot is `no_op`; a self-play opponent selects from its own slots; selected share per slot
- CMA-ES and genetic members save and reload with the subset; `all` weights have no slot rows; slot actions are rejected without slots in the observation; `SC2Env` steps a slot action; `--play` refreshes the mask
- with the real PySC2 (skipped without it): `feature_units` to slot to `select_point` / `select_rect` protobuf; a recorded click still maps to `select_point`

### test_sc2_per_unit.py — per-unit control (issue #766)

Stand-in `pysc2.lib.actions` (with `RAW_FUNCTIONS`) and a stand-in raw game.

- unit view: rows in tag order with zero padding and a row cap; distances, counts and flags relative to each unit; absent things flagged and read far
- orders: each attack order's target, focus-fire ranking, retreat and spread points, wall fallback, units on one spot
- policy: 147 weights; two units get different orders from the same weights, one row at a time or all at once; unusable orders never picked; save / load / pickle; foreign files and references refused
- client and env: one raw command per unit in one step; screen actions send nothing; the training loop and the `--eval` loop play an episode and report order counts; a replay recording names no function for per-unit steps; no state grows; only `per_unit` asks PySC2 for raw actions, other presets' interface arguments are unchanged; unsupported modes refused
- trainers: `sc2_cmaes` starts at a reference, saves, resumes and is loaded by the champion loader; `sc2_genetic` likewise
- the committed long-run grid config is one combination starting at its reference; the adapter refuses per-unit control and `fn_subset` for policy types that cannot use them

### test_sc2_target_orders.py — `move_target_*` / `attack_target_*` actions (issue #649)

- the functions are outside `FUNCTION_IDS` / `all`; `minigame_targets` resolves; `move_attack_targets` is `move_attack_split` plus ten busy flags; other presets reject the functions
- targets are ranked from the selected units (any own unit with all or none selected), live and in replay extraction; `move_attack_split` keeps its ranking
- availability: only targets that exist and orders PySC2 lists; the policy never picks an absent one
- translation (stand-in `pysc2`): move and attack click the target's pixel and ignore `x` / `y`; absent target is `no_op`; targets forgotten between episodes; a self-play opponent uses its own
- edge cases: an order PySC2 does not list is `no_op`; a cluster slot reports the share of its units that are busy; targets are cleared when no own unit is on screen
- splitting: a scripted `SC2Env` sequence sends two marines to two shards, with reward shaping seeing the real order and click; hand-set linear weights produce that sequence and send a marine on again after its shard is taken; episode action names and categories
- CMA-ES and genetic save and resume with the subset; `--play` refreshes the mask
- with the real PySC2 (skipped without it): two marines click two shards through `transform_obs` / `transform_action`, and `order_length` sets the busy flag

### test_sc2_neutral_attack_mask.py — attack mask and the start of a search (issue #667)

- attack orders and `attack_target_j` are masked on `CollectMineralShards` only (`MoveToBeacon` still sends them): not offered, also with unit types known and from the cache, never sampled by extreme-random, sent as `no_op` if they arrive, no selection made for them
- an exact tie never goes to `no_op`; CMA-ES's saved initial mean orders both marines to a shard; a champion that preferred attack moves instead
- `initial_fn_bias` (values of `gs_cmaes_shard_targets.yaml`): off by default and bit-identical; sampled CMA-ES candidates and the genetic population play `move_target_0` on over 90% of seeded stand-in states; a resume keeps the saved weights; bad names, values and presets are rejected
- the adapter rejects a subset with no order besides attacks and a bias on a masked action, and warns about listed masked actions and shards without `move_target_*`

### test_sc2_spread_line.py — `spread_line` action (issue #691)

- `spread_line` is outside `all` and the older action sets; `minigame_spread` resolves; `move_attack_spread` is `move_attack_targets` plus two inputs; other presets reject the action
- sequence (fake game): select then move, unit by unit in their order along the line, at the computed points; observation, mask, `action_fn_idx` and click; waits while units have orders, reselects the army, then masked; `hold: false`; configured distances; another order between select and move selects again; a dead unit is skipped; a linear policy with two biases plays "spread when available, else attack"
- stall rule: orders that move nothing stop being waited for, a unit firing in place is waited for, idle steps do not count, the count is cleared by a new wave and a new episode
- resets: a new wave plans again, a rise of 3 or fewer enemies does not; cleared between episodes; queue no longer than the units on screen; units without a tag are not planned
- no spread state or info under other presets; self-play players have their own state
- `spread_line_params` validation; the adapter passes them on and rejects maps without enemies; `long_cmaes_dzb_spread.yaml` is one combination, builds a 480-weight CMA-ES policy and resumes

### test_sc2_actions.py — discrete action grid + race gating
- `TestSC2Actions`: shape (`_N_SPATIAL × N² + _N_NON_SPATIAL` rows, 4 cols) / dtype float32 / x+y in unit square
- row 0 = no_op; row 1 = select_army; fn_idx_row_layout — each fn_id has N² rows if spatial, 1 row otherwise, in ascending fn_idx order
- spatial actions span unit square (x and y both reach near 0 and near 1) for every spatial fn_id
- Move_screen cells unique (scoped to the Move_screen N² block, not all of DISCRETE_ACTIONS)
- probe actions count=5 / shape (4,) / include no_op; warmup shape (4,) / is select_army; function_ids table complete
- SPATIAL_FN_IDS contains exactly the fn_ids whose names end in `_screen` or `_minimap`
- `TestRaceGating` (9 tests): all four race keys exist in RACE_FUNCTION_IDS; each race's ids are a subset of FUNCTION_IDS; random race = all fn_ids; race-specific sets (_TERRAN / _PROTOSS / _ZERG) are pairwise disjoint; unknown race falls back to all fn_ids; Terran has Build_Barracks_screen (8) not Build_Nexus_screen (50); Protoss has Build_Nexus_screen (50) not Build_Barracks_screen (8); Zerg has Build_Hatchery_screen (82) not Build_Barracks_screen (8); all three named races include Move_screen (2) and no_op (0)
- `TestActionToFunctionCall`: fake PySC2 module validates encoding branches — `_quick` emits queue-only args, `select_point` and `select_rect` emit screen coords, `_minimap` actions scale with `minimap_size` (not `screen_size`), and `_screen` actions keep using `screen_size`
- `TestFunctionCallToAction` (#350): `function_call_to_action` (the inverse of `action_to_function_call`) round-trips `[fn_idx, x, y, queue]` for non-spatial (`no_op` / `select_army` / `select_idle_worker` → centre coords 0.5,0.5), `_quick` (queue preserved), `select_point` / `select_rect`, `_screen` (queue preserved), and `_minimap` (coords scale with `minimap_size`) actions; grid-aligned coords round-trip exactly (incl. odd `screen_size` 0.5 midpoint); an explicit mid-screen `FunctionCall` normalises coords into the unit square; unknown PySC2 function ids return `None` (skip sentinel, no exception). The id→fn_idx cache is reset inside the faked-PySC2 context per round-trip.

### test_sc2_tech_tree.py — hardcoded tech-tree preconditions (issue #346)
- `TestBuildingPrereqsMet`: no-prereq buildings always buildable; Terran chain (Barracks needs SupplyDepot; FusionCore needs Starport); Zerg OR-set semantics (Spire requires Lair OR Hive)
- `TestFnIdxSatisfiedTerran`: Build_FusionCore_screen blocked when only CC + SCV visible; unlocked once Starport exists (regression for the issue body); Build_SupplyDepot only needs a worker selected; Train_Marine needs Barracks selected (SCV selection rejected); Train_Marauder needs BarracksTechLab; Train_Battlecruiser chain (Starport + StarportTechLab + FusionCore); Effect_Stim needs Stim upgrade and Marine/Marauder selected (SCV rejected)
- `TestFnIdxSatisfiedProtoss`: Carrier needs FleetBeacon; Stalker accepts Gateway OR WarpGate selection
- `TestFnIdxSatisfiedZerg`: Morph_Hive needs Lair selected + InfestationPit exists; Train_Lurker needs Hydralisk selected + LurkerDen; Train_Baneling needs Zergling selected + BanelingNest (Roach rejected); Morph_Overseer needs Overlord selected + Lair OR Hive (Zergling rejected); Morph_Lair needs Hatchery selected + SpawningPool; Train_BroodLord needs Corruptor selected + GreaterSpire
- `TestMorphsFullyIntegrated`: morph fn_ids route through UNIT_PRODUCERS via `_train()`; Morph_Archon accepts HighTemplar OR DarkTemplar (Zealot rejected); Morph_SiegeMode needs SiegeTank + FactoryTechLab; Morph_Unsiege needs SiegeTankSieged
- `TestUniversalActions`: no_op / select_army / select_point always satisfied; Move_screen requires any unit selected
- `TestResourceCostFilter` (issue #357): insufficient minerals blocks build/train actions (0 minerals blocks SupplyDepot); boundary condition — exactly at cost is allowed, one below is not; vespene cost gates actions independently; battlecruiser double-cost (400 minerals + 300 vespene) requires both; universal no-cost actions (no_op, select_army, Move_screen) pass with zero resources; morph-only mode-change actions (SiegeMode, Unsiege) have no resource cost and pass with zero minerals; backwards-compatible call without minerals/vespene args defaults to infinity (all existing callers unaffected); every fn_idx in RESOURCE_COSTS is a known PRECONDITIONS key; Zerg morph cost (Morph_Lair: 150 minerals + 100 vespene)
- `TestPreconditionsTableShape`: every fn_idx in FUNCTION_IDS has a Preconditions entry; universal actions never require OF_TYPE selection; every Build_*_screen action (except `Build_CreepTumor_screen`, which is a Queen ability) requires worker selection

### test_sc2_reward.py — SC2 reward calc
- defaults; from_yaml; unknown raises; loads bundled config
- score delta; step penalty only; step penalty n_ticks scaling; win bonus; loss penalty; no-outcome no bonus; economy weight; idle penalty when idle / not when busy
- idle_worker_penalty (issue #358): fires per idle worker (scaled by count); zero when no idle workers; zero when key absent; disabled by default; n_ticks scaling; appears in components dict
- idle bonus: uses unit-aware max attack range when available and only fires at 95% inside that range (e.g. 19/20 fires, 20/20 skips); skipped for non-no_op / far enemy / no enemy / no self; disabled by default; n_ticks scaling
- attack_move_bonus: fires when Attack_screen target is on empty ground with enemies visible; skipped for Move_screen / no enemy; disabled by default; n_ticks scaling; persists across consecutive no_op steps until another non-no_op action is issued
- click_attack_bonus: fires when Attack_screen target is on/near enemy centroid; skipped when target far from enemy / no enemy; disabled by default; n_ticks scaling; persists across consecutive no_op steps until another non-no_op action is issued
- cooldown: default=8; same target always fires; rapid switch withheld; fires again after cooldown elapsed; reset() clears state; both bonuses mutually exclusive
- movement shaping: exploration bonus fires on first `Move_screen` command when the unit centroid is in a new grid cell (actual-visit tracking, default 8×8); visited cells are updated on any step with visible friendlies (not only `Move_screen`), so later move commands do not re-earn bonus for already-occupied cells; bonus does not fire a second time when centroid stays in the same cell; bonus fires again when centroid moves to a new cell; exploit regression — spamming move commands to far targets while units stay put yields at most one bonus; no bonus when no friendly units are visible; repeat penalty still fires for tiny command moves below the distance threshold; command move at threshold does not trigger the repeat penalty; penalty for moving to friendly centroid; self-penalty skipped when no friendly units are visible; `TestSC2IdleBonus._make_calc` disables move-shaping terms so idle-bonus isolation tests are not affected
- exploration decay (#262): a cell vacated for longer than `move_exploration_decay_steps` is rewarded again on return; a centroid that never leaves its cell is rewarded once even past the decay window (refreshes its own timestamp each step → no command-spam farming); `decay_steps == 0` keeps once-per-episode behaviour (no re-reward); `move_exploration_grid_size` controls cell granularity (a 2×2 grid merges centroids an 8×8 grid separates)
- attack_friendly_penalty: fires when Attack_screen targets near friendly centroid; skipped for target far from friendly / no friendly on screen / Move_screen; disabled when zero; n_ticks scaling; appears in components dict; default is strongly negative
- unit_loss_penalty: fires per unit lost (army_count drop); zero when no loss / army grows; disabled by default; appears in components dict
- damage_taken_penalty: fires per HP+shield point lost across visible friendlies; zero when unchanged / healing; safe default when info keys absent; disabled by default; appears in components dict
- passive_under_fire_penalty: fires on no_op or Move_screen when enemies within attack range; suppressed by Attack_screen; skipped when enemy out of range / no enemy / no self; respects explicit self_attack_range_px; n_ticks scaling; disabled by default; appears in components dict
- small_selection_bonus: fires on unit-targeted commands when selection is a single unit or less than half of visible friendly units; skipped for non-unit-targeted actions and exactly-half selections; appears in components dict
- attack_bonus: fires on any Attack_screen (fn_idx 3) regardless of target type; persists across carried attack no_op steps; skipped for pure no_op (no prior attack); disabled by default; appears in components dict
- new_action_unlock_bonus (issue #360): `_TECH_GATED_FN_IDS` class attribute is non-empty and includes fn_idx 8 (`Build_Barracks_screen`); fn_idx 7 (`Train_Marine_quick`) included via selection_target gate (Barracks has non-empty BUILDING_PREREQS); fn_idx 35 (`Train_Hellion_quick`) included via Factory prereq; fn_idx 64 (`Train_Zealot_quick`) included via Gateway prereq; fn_idx 10 (`Train_SCV_quick`) excluded (CommandCenter has no prereqs); fn_idx 95 (`Train_Drone_quick`) excluded (Larva not in BUILDING_PREREQS); fn_idx 63 (`Train_Probe_quick`) excluded (Nexus has no prereqs); end-to-end: bonus silent for fn_idx 63; non-gated fn_ids (0, 1, 2) excluded; bonus fires on first appearance of a tech-gated fn_idx in `available_fn_ids`; end-to-end: bonus fires when fn_idx 7 in available_fn_ids; silent for fn_idx 10; does not fire again same episode; fires again after `reset()`; scales with count of newly unlocked fn_ids; non-gated actions do not trigger; disabled when bonus is 0.0; missing `available_fn_ids` key does not crash; components sum equals total
- new_action_usage_bonus (issue #400): disabled when bonus is 0.0; default max_uses is 50; no bonus before action appears in `available_fn_ids`; bonus fires when tech-gated action is issued after unlock; bonus fires on the same step as unlock (unlock updates set first); fires repeatedly up to max_uses then stops; per-fn_idx counts are independent; usage counts reset after `reset()`; no_op (fn_idx 0) does not trigger; non-tech-gated fn_ids do not trigger; works independently when unlock_bonus is 0.0; both bonuses fire independently when both enabled; `components["new_action_usage"]` present even when disabled; components sum equals total
- build_bonus and train_bonus (issue #416): both disabled by default; build_bonus fires only on build fn_idx (8, Build_Barracks_screen) not train; train_bonus fires only on train fn_idx (7, Train_Marine_quick) not build; neither fires on move (2) or no_op (0); zero when disabled; train_bonus scales independently of build_bonus; canonical 4× relationship verified; n_ticks scaling for both; both present in components dict when disabled; components sum equals total
- build_repeat_penalty: disabled by default; first build issuance is never penalised; second consecutive same-fn_idx build fires penalty; third consecutive also fires; different build fn_idx does not fire; intervening move action resets counter; intervening train action resets counter; zero when weight is 0.0; n_ticks scaling; present in components dict when disabled; net zero when penalty equals -build_bonus; components sum equals total; reset() clears last build fn_idx
- train_repeat_penalty: disabled by default; first train issuance is never penalised; second consecutive same-fn_idx train fires penalty; third consecutive also fires; different train fn_idx does not fire; intervening move action resets counter; intervening build action resets counter; zero when weight is 0.0; n_ticks scaling; present in components dict when disabled; net zero when penalty equals -train_bonus; components sum equals total; reset() clears last train fn_idx
- resource_banking_penalty (issue #372): disabled by default; default thresholds mineral=300/gas=200; zero when both resources below threshold; zero at exact thresholds; fires proportionally for excess minerals only; fires proportionally for excess gas only; accumulates both resources; n_ticks scaling; zero when info keys absent; appears in components dict; zero in components when disabled; components sum equals total; custom thresholds honoured
- macro-progression rewards: supply_block fires when capped (food_used≥food_cap, cap<200) and is skipped at the 200 hard cap / when supply slack exists; supply/worker/army growth reward only increases (delta-based, first step is baseline, decreases ignored); tech_building one-shot per newly-seen structure type; expansion fires on a new running-max town-hall count (starting base not rewarded, not paid twice for the same count, temporary drops ignored); `scout_explore` rewards `minimap_explored_frac` increases and ignores decreases (named distinctly from the belief system's `scout` component to avoid collision); all new components present and zero when disabled; components sum equals total with the full progression block enabled
- components sum: new terms included in total (extended sum test)
- beacon distance term (issue #583): first observation is the baseline, approach positive / retreat negative; oscillating nets zero; the step the score rises (beacon jumped) is not penalised; hidden marine keeps the last distance, but not the distance to a beacon already scored; reset clears it; off by default

### test_sc2_client.py — PySC2 client wrapper
- neutral-target info keys: `target_count` / `target_cx` / `target_cy` on the neutral-target minigames only (issue #583)
- minigame flat obs shape; score-delta threading; player_relative centroid; terminal outcome recorded
- partial id map (#581): with a `FUNCTIONS` that raises `KeyError` for unknown names the other names are still mapped and the skipped ones are logged once; an unavailable action is masked out when the selection is already satisfied and kept when it still needs a `select_*` that the resolver can make (an any-unit action with something to select, a `Train_*` with its producer on screen); a chosen action PySC2 does not offer is replaced with `no_op`
- renamed functions (#593): the four names PySC2 spells differently are mapped; `Morph_BroodLord_quick` maps back to fn_idx 115 only, and 106 and 115 are offered together; a `LurkerDen` in `feature_units` offers fn_idx 109
- shared obs extraction (#350): the per-block extractors (`_player_features`, `_score_features`, …) and `_timestep_to_obs_info`'s flat-obs half are now thin wrappers over the module-level `extract_flat_obs` / free extractor functions in `games/sc2/client.py` (single code path shared with the offline replay reader). These tests exercise the instance-method API unchanged, so they also cover the module-level functions by delegation; flat-obs values and info-dict contents are asserted identical to before the refactor.
- ladder flat obs shape; visibility tracking; fogged ≠ visible; ladder terminal outcome; non-terminal = None
- info dict includes unit-aware `self_attack_range_px` derived from visible friendly `feature_units` (uses max friendly range from curated PySC2 unit-range table)
- `total_self_hp`: info dict sums visible friendly health+shield from `feature_units`; also exposes `visible_self_unit_count`; helper returns 0 for no-self / missing `feature_units` / short rows
- progression info keys: info dict surfaces `food_workers`, `food_army`, `minimap_explored_frac`, `owned_building_names`, and `townhall_count` for the macro-progression reward terms; `townhall_count` counts friendly town-hall `feature_units` (CommandCenter/Nexus/Hatchery + morphs) and returns 0 for no-self / missing `feature_units` / short rows
- rich extractors (#135): enemy unit-type counts (owner==4 only; neutral owner==3 excluded; ally owner==2 excluded; missing field; unknown type); shield/energy (self shield mean, no units, None screen); creep (half coverage, no creep, None minimap); economy pipeline (upgrade count, build queue, cargo, all missing); rich spec contains new names; ladder spec unchanged
- selected-unit extras: `selected_count` and shields + energy from cols 3/4 of single/multi_select; empty selection → zeros; short rows don't crash
- screen_visibility_frac: all visible → 1.0; half visible → 0.25; fogged not counted; None screen / missing layer → 0
- screen_unit_density_aa_mean: mean of unit_density_aa layer; zero layer; None screen / missing layer → 0
- self_weapon_cooldown_mean: mean for alliance==1 from col 25; all ready → 0; no self units → 0; missing feature_units → 0; too few cols → 0
- `TestAnyUnitSelectorSkipsImmobile` (#633): with no army, the move is queued behind a `select_point` on a Probe, not the Nexus, on a Drone, not a larva, a cocoon or a lowered depot, and on a Marine before a worker; with only buildings there is no selector; a rally order still selects a building
- alerts: empty array → 0; one alert → 1; two alerts → 2; missing key → 0; None value → 0; alert_count present in ladder names
- minimap enemy centroid: minimap_enemy_cx/cy computed from player_relative==4 layer; correct when beacon present; zero when no beacon on minimap (edge case)
- `test_neutral_targets_reach_obs_only_on_target_minigames`: neutral (beacon / shard) pixels fill the `*_enemy_*` obs dims on MoveToBeacon and CollectMineralShards only; `info` is unchanged
- action translation (#346): `_action_to_call` is now a thin translator — legal actions pass through, PySC2-unavailable actions become `no_op` (no implicit `select_army` / `select_point` substitution; that logic moved to `_resolve_action`)
- resolve + defer (#346): `step()` runs `_resolve_action` on the policy's chosen action; if the action requires a different unit-type selection than the current one, the right `select_*` is emitted *this* tick and the original action goes into a 1-slot deferred FIFO that replays on the next `step()`. Covers: no_op / `select_army` / legal action passes through; `Move_screen` with empty selection → `select_army` then deferred replay; `Build_Barracks` with non-worker selection → `select_idle_worker` (when available) then deferred replay; `Build_Barracks` with all workers busy and no `select_idle_worker` → `select_point` on a cached worker position (issue #346 mining/building worker requirement); `Train_Marine` with no Barracks anywhere → passes through and PySC2 no-ops it (mask should have prevented this upstream); `extreme_random` samples from `_available_fn_ids` only (tech-tree-filtered), not raw PySC2 `available_actions`; phase disabled after `_extreme_random_run_count` episodes
- state dump logging (#346 follow-up): periodic readable game-state debug log throttled to one emission per `_STATE_LOG_INTERVAL_S` (10 s); skipped when the logger isn't at DEBUG; rendered units / buildings / upgrades / selection / available-action list with selection-requirement hints; empty state renders dashes
- action-mask caching overhead (#140): _available_actions_features uses module-level cache (no per-call pysc2 import); correctness test with injected cache; deterministic regression asserting _get_pysc2_id_to_fn_idx is called exactly once per _available_actions_features invocation (not once per FUNCTION_IDS entry)
- score_features field-name access: named NamedNumpyArray access takes priority over positional; score→score_total rename applied; missing score array → all zeros
- last_fn_idx property: `_resolve_action` routing → idx=1 when select_army resolved; no_op fallback on blocked PySC2 mask → idx=0; passthrough → requested idx
- realtime param: default False stored; True stored; forwarded as kwarg to SC2Env constructor
- deferred-action oscillation fix (#356 H1): deferred `Move_screen` replays directly on step 2 even when army is still empty; `select_army` appears exactly once across both steps (not re-emitted, not re-deferred)
- owned-buildings accumulation fix (#356 H2): drives real `_timestep_to_obs_info()` with patched `_compute_owned_buildings()` — buildings seen in prior steps remain in `_owned_buildings` after the camera pans away; new buildings are unioned in each step; episode `reset()` clears both `_owned_buildings` and `_owned_buildings_seen`
- fn_idx_satisfied cache fix (#356 H3): patches `games.sc2.client.fn_idx_satisfied` to count calls — zero new calls on cache hit (identical state); fresh pass triggered when `owned_buildings`, `selected_unit_types`, or the PySC2 candidate set changes
- select_idle_worker suppression (issue #383): fn_idx 4 removed from available set when SCV is selected; present when no worker selected; suppression covers all three races (SCV / Probe / Drone)
- Refinery target snap (issue #402): `_update_unit_screen_positions` collects neutral (alliance=3) vespene-geyser positions from `feature_units` (excludes non-geyser neutrals like mineral fields, excludes friendly Refineries on top of geysers, resets cache each step); `_snap_refinery_to_geyser` rewrites Build_Refinery/Assimilator/Extractor (fn_idx 22/51/82) target coordinates to the nearest cached geyser, leaves other actions untouched, passes the snap input unchanged when no geyser is visible, and uses a +0.5-px offset so downstream int-truncation lands on the geyser pixel exactly; `_action_to_call` invokes the snap before delegating to PySC2.
- `_FU` column constants (issue #477): `TestFUColumns` verifies all 28 PySC2 `FeatureUnit` columns are present with correct indices, values are unique, and coverage is contiguous (0–27). `TestWorkerOrderLengthPreference` verifies that `_update_unit_screen_positions` caches the least-busy worker (lowest `order_length` = fewest queued orders; idle/0 beats busy/1 beats more-busy/2+); falls back to first-seen-wins when the array has fewer than 27 columns; non-worker friendly units keep first-seen-wins; and `_pick_typed_selector` returns `select_point` on the lowest-order-length worker when `select_idle_worker` is unavailable.
- `last_was_deferred` / `last_was_extreme_random` flags (issue #467): `last_was_extreme_random=True` during active extreme-random phase (policy bypassed); `False` once phase ends; `last_was_deferred=True` when the deferred-action queue fires; both `False` on a plain normal step; flags are mutually exclusive.
- `last_extreme_random_sampled_fn_idx` (issue #467 follow-up): equals the fn_idx drawn by `_sample_extreme_random_action` before `_resolve_action` runs; used by `SC2Env` so that when resolve emits a select_* and defers the real action, the sampled intent (not the selector fn_idx) is attributed in the action-count chart.

### test_sc2_env.py — SC2 env wrapper
- minigame obs space; action space shape+bounds; ladder obs space; episode time-limit get/set
- reset returns obs+info; step 5-tuple; score-delta reward; done terminates; loss outcome
- close calls client.close; info keys; prev_score threaded; prev_army_count + prev_total_self_hp seeded from reset and updated each step; executed `last_fn_idx` (not merely requested fn_idx) drives reward-shaping metadata; skipped-frame counters (default 0, per-step accumulation from game_loop deltas); custom reward config
- end-screen analytics: series absent on mid-episode step; present on terminal step; supply_capped_fraction correct; army series value; resource series sums minerals+vespene; starting units excluded from build order; new units produce events; empty build order when no unit_counts

### test_sc2_replay_viewer.py — episode recorder and replay viewer (issue #725)
- The real `SC2Env`, policy loading and `SC2Client` observation code around a fake game, with `sc2_cmaes`, `sc2_genetic` and `sc2_neural_dqn` weights saved by the policies: recording schema, one frame per step plus the end state, byte-identical re-recording, nothing written into the experiment folder, running from outside the repository
- `--check` against a `benchmark score --seeds` file (match, wrong action hash, missing seed, another policy); a weights file with a long-run config; a `fn_subset` that does not fit is refused; an unsettled old grid folder is refused without a traceback, by folder or weights file
- Bounds: step and unit caps (score still the episode's), seed limit, no overwriting
- Viewer: self-contained (no `http`, `src`, `href`), deterministic, both policies and all episodes, one recording, only shared seeds, different maps or seeding refused, labels / map / unit names cannot leave their `<script>` element, `--fragment` is the page's block; dropped units and undrawn unit kinds are said in the page
- Not tested in CI: the viewer in a browser, and a real game

### test_sc2_replay.py — SC2 replay saving on new-best events (issue #210)
- `SC2Client.save_replay`: returns None when SC2 env not running; delegates to pysc2 save_replay with correct dir and prefix keyword; `os.makedirs` inside try block so directory creation failures are swallowed; swallows SC2 exceptions and returns None
- `SC2Env.save_replay`: thin delegation to client
- `_try_save_replay` (single-episode loops): no-op for envs without save_replay; first new-best → `_best-01` prefix; second new-best → `_best-02` when one confirmed best exists; candidate (`_`-prefixed) files excluded from sequential count; replay_dir always `<experiment_dir>/replays/`; files not matching `{experiment}_best-\d+` regex pattern ignored for numbering (including same-prefix non-numeric files like `{exp}_best-notes.txt`); exception swallowed
- `_save_candidate_replay`: no-op for envs without save_replay; calls save_replay with `_candidate` prefix; exception swallowed, returns None
- `_finalize_candidate_replay`: no-op when path is None or file missing; renames to next sequential `_best-N{ext}` preserving the candidate's extension; candidate files excluded from confirmed-best count; two confirmed → `_best-02`
- `_discard_candidate_replay`: no-op on None or missing path; deletes existing file

### test_sc2_apm_limiter.py — token-bucket APM limiter + SC2Env integration
- Construction: valid / zero/negative max_apm raises / zero/negative burst_s raises / max_tokens formula / starts full
- Basic behaviour: no-op always allowed; no-op free (no token consumed); first action passes; second blocked when empty; refills over time; tokens capped at max; reset refills; burst capacity; high-APM burst; default fn_idx consumes token; burst-budget protection mode caps non-dangerous bursts at steady one-second capacity
- Rolling budget: 300 APM over 60 s allows ~300 total; first second capped at burst window
- Env integration (disabled): no limiter attribute; action passed unchanged; apm_throttled=False; episode count stays zero
- Env integration (enabled): limiter created; first action passes; second throttled to no_op; no_op never throttled; throttled-steps counter accumulates; counter resets on new episode; action passes after refill; burst budget remains protected

### test_sc2_belief_integration.py — fog-of-war belief system wired into SC2Env (issue #111)
- obs shape = base + 192 dims with `enable_belief=True` for both minigame and ladder maps
- `enable_belief=False` leaves obs shape unchanged
- reset obs: belief enc all-zero, staleness all-ones; second reset clears prior state
- step appends dims even when `minimap_vis` absent; enc non-zero + staleness drops after visible step
- scout reward > 0 on first visit with fully-visible minimap; zero when no visible regions
- `episode_reward_components` always contains `scout` key; accumulates across steps

### test_sc2_fn_subset.py — SC2 function subset for the linear policies (issue #578)

No SC2 binary. Training on the game with a subset is not tested.

- Resolving `fn_subset`: default / `all`, preset, ids and names, invalid values rejected
- Linear policy: parameter count, flat round trip, emitted function id, availability mask, `no_op` fallback, weight shape check
- Weight files: default file identical to the pre-subset format; subset save/load; mismatch fails in both directions; `--play` loader follows the file, `benchmark` loader follows `training_params`
- CMA-ES: dimension, candidates and parallel template follow the subset, resume; other subset, wrong-size trainer state and mismatched champion rejected
- Genetic: population and `from_cfg` stay in the subset; full-head weights rejected on resume
- Behaviour cloning fits only subset rows and drops other steps
- Misconfiguration: top-level `fn_subset` and a subset with only `no_op` for the race are rejected
- `long_{cmaes,genetic}_mtb.yaml` pass the preset through to `policy_params`

### test_sc2_common_seeds.py — common episode seeds (issue #583)
- `SC2Client.set_episode_seed` against a mocked PySC2 env: one game created and quicksaved per seed, quickload plus `k × EPISODE_SEED_STRIDE` restarts for episode `k` and a seed-fixed number below `EPISODE_SEED_OFFSETS`, which differs between seeds (issue #734), `close()` forgets the save; ladder, self-play and human-play games rejected, as is a PySC2 without the internals; `train_rl` rejects ladder and self-play before any worker is spawned
- genetic and CMA-ES loops: every candidate and the champion play the generation's episodes, new ones each generation; the champion's reward is replaced by its new score; no seeding by default
- parallel worker seeds each episode of a candidate
- the per-generation record's reward and reward components describe the same individual when a champion outside the generation beats all of it (serial and parallel), with the champion's score in `game_extras` only under shared seeds
- the genetic loop leaves `mutation_scale` fixed under shared seeds, and adapts it without them

**Not tested.** That SC2 itself replays an episode for a seed (checked by hand on SC2 4.10 `MoveToBeacon`; no test needs the binary).

### test_champion_confirm.py — confirming a new champion (issue #612)
- genetic and CMA-ES loops, serial and parallel, with and without common seeds: a challenger that is lucky on its ranking episodes does not take the title or overwrite the saved champion, and one that also wins the confirmation does
- off by default: no extra episodes, the lucky challenger wins as before
- a fresh run saves its first champion, even when the genetic loop's random placeholder would win or tie the confirmation; a champion loaded from file without a reward is still defended
- both sides play the same confirmation episodes from a seed apart from the generation's; a tie or a failed worker keeps the champion; a champion that out-scores itself does not raise the unseeded bar
- the CMA-ES distribution mean is written to `*_mean.yaml` and loads back
- `train_rl` passes `champion_confirm_episodes` to the loop; negative values and loops without a champion rule are rejected

**Not tested.** How often confirmation rejects a really better challenger, or its cost, on a real game.

### test_sc2_cmaes_policy.py — `SC2CMAESPolicy` (CMA-ES over multi-head linear policy)
- Dimension: θ = (N_FUNCTION_IDS + N_SPATIAL_ROWS) × obs_dim for minigame and ladder obs specs
- Sample population: count matches λ / all individuals are SC2MultiHeadLinearPolicy
- Mechanics: update_distribution before sample raises / σ adapts across generations / champion improves monotonically / wrong reward count raises
- Call: raises before first generation / returns valid 4-vec after one generation
- Masking: restricts fn_idx to available set / fallback to no_op when set empty / updated via update() kwargs / no masking when None
- Serialisation: champion YAML round-trip lossless / trainer-state npz round-trip / dim mismatch raises / initialize_from_champion sets mean / initialize_random zeros mean
- construction fails with the weight count when the covariance matrices exceed installed RAM

### test_sc2_lstm_policy.py — `SC2LSTMPolicy` + `SC2LSTMEvolutionPolicy`
- Structure: hidden state zero at init / W_out shape = (N_FUNCTION_IDS+N_LSTM_SPATIAL_CELLS, hidden_size) / flat_dim formula matches both minigame and ladder / to_flat length correct / with_flat round-trip / wrong size raises
- Action: shape (4,) / fn_idx in [0, N_FUNCTION_IDS) / x,y in [0,1] / hidden state advances after step
- Masking: never selects unavailable fn / set via on_episode_start info / updated via update kwargs / fallback to no_op when all masked
- Hidden state reset: reset_on_episode=True zeros state on episode start + end / reset_on_episode=False carries state across resets
- Serialisation: to_cfg / from_cfg round-trip lossless / save / load round-trip / policy_type = "sc2_lstm" / explicit `race=` argument to `from_cfg` takes precedence over any stored cfg race
- Evolution: population size / individuals are SC2LSTMPolicy / call raises before generation / champion set after one generation / σ adapts / wrong reward count raises / flat_dim mismatch raises / initialize_from_champion sets mean / on_episode_start forwarded to champion / save writes yaml / trainer-state round-trip / dim mismatch raises

### test_sc2_genetic_policy.py — `SC2MultiHeadLinearPolicy` + genetic trainer
- Weight shapes (fn / spatial × minigame / ladder); flat dim (mini/ladder); explicit weights stored
- Call: returns 4-vec / fn_idx range / spatial unit range / queue=0 / max-fn / max-spatial
- Cfg: keys / *_weights suffix / values are obs-name dicts / from_cfg roundtrip / yaml lossless / missing default zero
- Flat: length / roundtrip / mutated differs / preserves spec / weights differ / share=0 unchanged
- Genetic: pop / elite_k / eval_episodes / head names cover rows
- Init random: pop size / SC2 policies / champion set / pop θ dim
- Init from champion: pop size / champion / first member is champion / rest are mutants / all SC2 policies
- Crossover: valid policy / from both parents / θ dim / weights only from parents
- Evolve: champion reward / true on improve / false otherwise / elite count preserved / new members are SC2
- Save: yaml / champion lossless / cfg policy_type=sc2_genetic / from_cfg roundtrip / restores champion / no champion key OK
- Call: 4-vec after init / raises before init
- Available-actions masking: no-mask selects highest fn / None by default / masking blocks unavailable fn / selects best available / on_episode_start caches ids / no key clears mask / None info clears mask / update caches ids / no key in update leaves unchanged / mask applied after on_episode_start / mask applied after update / empty set falls back to no_op

### test_sc2_hierarchical_policy.py — `SC2HierarchicalLinearPolicy` + `SC2HierarchicalGeneticPolicy` (issue #388)
- Categories: all fn_ids covered / no fn_id in multiple categories / names match keys / N_CATEGORIES correct / inverse map complete / inverse map consistent / sentinel members in correct categories
- Init: meta/fn/spatial/queue weight shapes (minigame + ladder) / default race=random
- Call: output shape (4,) / dtype float32 / fn_idx in valid range / spatial in unit square / queue is 0 or 1 / positive logit → queue=1 / negative logit → queue=0 / respects availability mask / meta scores route to correct category / empty category falls back / selected fn_idx always in chosen category
- Serialisation: to_cfg has meta + queue keys / cfg round-trip / save+load round-trip / missing keys default zero
- Flat: length = (N_CATEGORIES + N_FUNCTION_IDS + N_SPATIAL_ROWS + N_QUEUE_ROWS) × obs_dim / round-trip / mutated differs / same shape after mutation
- Genetic: policy_type=sc2_hierarchical / compatible with sc2 / incompatible with tmnf / initialize_random + call / save champion + reload / from_cfg round-trip

**Not tested:** actual two-player SC2 binary execution, multi-generation evolution convergence.

### test_sc2_neural_net_policy.py — hill-climbing MLP policy for SC2
- Action: shape (4,) / fn_idx range / x+y unit square / queue binary
- Determinism and cfg roundtrip: deterministic calls / from_cfg action-equivalent
- Params and weights: hidden_sizes preserved / layer shapes match architecture
- Mutation and masking: mutated weights differ / unavailable fn_idx masked / update caches available_fn_ids

### test_sc2_neural_dqn_policy.py — masked DQN for SC2
- fn_idx_for_cell: centre=select_army / others=move_screen / consistent / int
- Available mask: all fn_ids / empty / select_army only / move_screen only / both / dtype bool
- Policy: illegal never picked greedy / random respects mask / all-true mask allows all fn_idx values / mask cached from update info / missing info resets to all-true / on_episode_start primes from reset info
- Cfg + trainer state: policy_type / from_cfg roundtrip / trainer-state roundtrip / shape mismatch raises
- available_fn_ids: None when missing / key always present

### test_sc2_cnn_policy.py — CNN feature extractor + CMA-ES variant
- Conv layer: output shape / ReLU zeros negatives
- Pool: output shape / uniform input preserved
- CNN: flat_dim formula / varies w/ channels / forward shapes / callable returns 4-vec / with_flat roundtrip / wrong size raises / non-dict obs raises / flat-concat dim
- CMA-ES: pop size / sample correct count / individuals callable / update returns bool / champion improves / champion callable / wrong rewards raises / no sample raises / σ adapts / trainer-state roundtrip / save+load champion
- Spatial obs: flat space when no layers / dict space when layers / spatial shape matches channels / reset dict obs / fills zeros when none / step dict obs / spatial in info / normalised / no spatial when no layers

### test_sc2_reinforce_policy.py — REINFORCE policy for SC2
- Action: 4-vec shape / fn_idx in range / x+y in unit square / queue=0
- Buffers: episode buffer fills / clears on end / empty end no-op
- Gradient: weights change after update / direction improves expected action
- Available-actions masking: illegal fn_idx masked out / mask updates from info kwarg
- Serialisation: cfg keys / policy_type / from_cfg roundtrip / save+reload / wrong obs dim raises
- Gradient check: analytic vs numerical for function head, Gaussian spatial head and trunk, with steps with and without a coordinate
- Toy task: one-step episodes rewarded by click distance to a target in the obs; the mean click learns it
- Spatial sampling: sampled and clipped / mean when sampling is off / no spatial update without a coordinate or without sampling / non-positive std raises
- Grid template: at `gs_reinforce_template.yaml`'s settings, a reward unrelated to the click does not drive the mean click to the screen edge, at two seeds
- Multi-step toy: 60-step episodes at the default `gamma` 0.995 learn the click with the value head (issue #658)
- Value head: learns the discounted return past a time limit, gives a won or lost game and an episode ending with no own units no future, weights later steps by `gae_lambda`, clips to the largest possible return, warns when an older baseline is resumed, clears its episode buffers, round-trips, is absent from older files (which keep their baseline), and is the default
- `spatial_std`: saved value wins on resume / weights without it load and take the config value / new policy takes it from params

### test_sc2_eval.py — `--eval` evaluation mode
- CLI validation (real main.py parser): num_episodes 0/negative rejected; 1 accepted; eval_speed 0 rejected; positive accepted; --play/--eval mutually exclusive; cheater_easy/elite rejected; valid names accepted
- _print_action_breakdown: fn names present; 70/30% correct; substitution line shown when nonzero / hidden when zero; zero total_steps no divide-by-zero
- _print_aggregate_summary: 66.7% win rate for 2/3 wins; 100% all wins; single episode no crash
- _run_episode: policy called each step; step count matches env steps; on_episode_start(info=<dict>) — info kwarg present with available_fn_ids; update(prev_obs, action, reward, next_obs, done, info=info) — shapes, available_fn_ids, done=True on last step; outcome from terminal info; substitution counted when executed≠requested; no substitution when match; cumulative reward summed
- Evaluation does not train (issue #658): `sc2_reinforce` and `sc2_neural_dqn` champions have bit-identical weights and learner state after an `--eval` and a benchmark episode; the same episode does change them when not frozen
- Evaluation is greedy (issue #666): a `sc2_neural_dqn` champion saved at epsilon 1.0 gives one action for one observation; `--eval` prints the action selection

### test_greedy_evaluation.py — no exploration during evaluation (issue #666)
- DQN (plain and action-masked, epsilon 1.0) takes the highest-Q action and keeps its saved epsilon; `sc2_neural_dqn` likewise gives one action
- `epsilon_greedy`: greedy action; no update, no new table state for an unseen observation (row 0), no epsilon decay
- `ucb_q`: the UCB bonus prefers an untried action in training and is dropped in evaluation; row 0 for an unseen state
- every registered SB3 policy (including `qr_dqn`) calls `predict(deterministic=True)` (stub model, no SB3 needed); held-out `--eval` records `action_selection`
- `eval_atari` on saved `epsilon_greedy` and `neural_dqn` champions plays one action on a constant observation and prints it; the SC2 benchmark score file records `action_selection` (fake envs)
- `reinforce` and `sc2_lstm` report that they sample; a frozen `reinforce` records nothing
- not tested: a real game, or how greedy play scores

### test_sc2_play.py — `play_sc2.py` script
- Missing weights raises; loads sc2_multi_head for sc2_genetic / correct weights / sc2_neural_dqn / sc2_reinforce (clicks at the mean) / sc2_lstm; legacy bare-name reinforce/lstm weight formats fail fast; cmaes no policy_type → SC2Linear; a file with an unknown `policy_type` or no readable weights is refused; every SC2 policy type loads as its own class (`sc2_cnn` is refused); `epsilon_greedy` / `ucb_q` play their saved table and are refused without it; `--play` prints the action selection
- Outcome handling: win / loss / draw / none
- Episode loop: calls policy each step / client until done / on_episode_start(info=<dict>)+end / works without lifecycle hooks
- Play-mode flag: stored / default false; `make_sc2_env` lazy on reset
- Game loop: present in info / value extracted from obs

### test_sc2_champion_reload.py — reloaded champions play as trained (issue #684)
- Every loadable SC2 `policy_type`, built with a non-default race and settings, trained a little, saved and reloaded: identical actions on 300 seeded observations (including an `fn_subset` with belief observations and `initial_fn_bias`); a new SC2 policy type without a case fails
- The comparison notices a lost race mask; a weights file without a `race` key takes the config's; a configured `fn_subset` that does not fit the file is refused
- `--eval`, `--play` and the benchmark pass the experiment's `training_params` to the loader; `--play` refuses an `enable_belief` champion

### test_sc2_simple64_training.py — Simple64 ladder integration
- Obs: 21 dim; reset shape; step 5-tuple
- Outcomes: win+bonus / loss+penalty; economy reward flows through
- Action: fn_idx valid / xy continuous / queue binary / shape
- Pop usage: sc2_genetic uses SC2Linear / cmaes offspring use SC2Linear; SC2Linear and sc2_genetic action shape
- Per-policy on Simple64: epsilon_greedy / ucb_q / sc2_neural_dqn shape+update / sc2_cmaes sample+update / sc2_reinforce shape+episode / sc2_lstm shape / sc2_lstm-evolution sample+update
- Training loops (mocked env): sc2_genetic / sc2_cmaes / sc2_neural_dqn / sc2_reinforce / sc2_lstm
- Trainer state roundtrips: sc2_cmaes / sc2_neural_dqn

### test_sc2_self_play.py — `SelfPlayManager` (three self-play opponent modes)
- `TestSelfPlayManagerExactMode`: invalid mode raises / `build_initial_opponent` returns a callable / `step` returns a fresh callable every generation regardless of `improved`
- `TestSelfPlayManagerMutatedMode`: `step` calls `mutated()` on the champion when available / falls back to deepcopy when policy has no `mutated` method
- `TestSelfPlayManagerTopNMode`: pool grows on improvement / capped at `top_n` / weakest entry replaced by a stronger champion / no pool update when not improved and pool is non-empty / callable returned from pool / weak champion does not displace a stronger pool entry
- `TestGreedyLoopCmaesWithSelfPlay`: `_greedy_loop_cmaes` calls `manager.step()` once per generation and forwards the returned opponent to `env.set_opponent_policy()`; without a manager `set_opponent_policy` is never called
- `TestTrainRLSelfPlayModes`: verifies that all three modes (`exact`, `mutated`, `top_n`) wire a `SelfPlayManager` through `train_rl` and that the genetic greedy loop receives the correct `self_play_manager` kwarg
- `TestSC2SelfPlayStatePerPlayer` (#654, stand-in `pysc2`): the two players send different functions and each reports its own last one; the opponent's order is checked against its own `available_actions`; buildings, score and explored map are not shared; `reset` clears the opponent's state

### test_sc2_analytics.py — SC2-specific analytics plots and flags
- `SC2_ANALYTICS.supports_throttle/supports_path/supports_finish_time` are `False`; the old module-level `SUPPORTS_THROTTLE` / `SUPPORTS_PATH` constants are gone (issue #445)
- `GreedySimResult.game_extras` keys `action_counts` / `obs_averages` / `xy_hist` / `skipped_frames` — absent → None via `extra()`; stored correctly
- `GreedySimResult.game_extras` end-screen keys `supply_capped_fraction` / `build_order` / `army_count_series` / `resource_series` — absent → None; stored correctly
- `plot_action_frequency`: renders to file / skips when no data / skips when no sims / single fn_idx / no_op (fn_idx 0) excluded from all panels (issue #382) / all-no_op input → no file written (early return)
- `plot_obs_averages`: renders to file / skips when no data / skips when all-zero / unknown feature key safe
- `plot_spatial_heatmap`: renders to file / skips when no data / skips all-zero hist / partial None sims ignored
- `plot_outcome_breakdown`: renders to file / skips when all None / skips when no sims / win+loss ladder
- `plot_skipped_frames`: renders to file / skips when all None / zero-only still renders
- `plot_supply_capped`: renders to file / skips when all None / skips when no sims / zero fraction renders
- `plot_resource_series`: renders to file / uses best sim / skips when no series / skips when no sims / falls back to last sim when none improved
- `plot_army_count`: renders to file / skips when no series / skips when no sims
- `plot_build_order`: renders to file / skips when no build order / skips when no sims / single unit type / multiple unit types
- `save_experiment_results`: writes results.md / writes SC2 plots (incl. skipped_frames) / mentions game / no crash empty sims / no racing plots written
- `plot_reward_component_breakdown` (framework): diverging stacked bar per sim — renders to file / skips when no component data / positive stack above zero / negative stack below zero / zero-everywhere components omitted (tested in `test_analytics_task_metrics.py`)
- `plot_gs_reward_component_breakdown`: cross-experiment diverging horizontal bar — renders to file / skips when no component data / skips empty runs / skips all-zero components / single experiment / written by `save_grid_summary` / linked in summary.md
- `save_experiment_results` now also writes `reward_component_breakdown.png` (regression-guarded in `test_writes_sc2_plots`)
- `save_grid_summary`: forwards config-normalized rewards **and per-component contributions** using `v / max(abs(weight), 1.0)` — weights ≥ 1.0 are divided (making large-weight components comparable across grid-search runs), weights < 1.0 use the raw value (which already encodes the weight, so dividing would amplify by ×1000); wires SC2 extra-plot hook into framework summary generation; covers no-components fallback, multi-sim normalization, malformed YAML fallback, non-mapping YAML fallback, non-numeric weight fallback, allow-listed `scout` component (belief intrinsic reward, no unmapped-key warning) and the reward calculator's normally-scaled `scout_explore` map-exploration component (also no unmapped-key warning), step_penalty with sub-1.0 weight passes through raw (-0.5 not -500), idle_penalty with sub-1.0 weight passes through raw, any sub-1.0 weight (0.0001 or 0.001) both use scale=1.0, the new `unit_loss` / `damage_taken` / `passive_under_fire` components normalize through their config weights without unmapped-key warnings, realistic positive reward stays positive after normalization (313.5 ✓), and emits SC2 cross-run charts + summary links; passes `task_metric_fn`, `task_metric_fmt` (percentage formatter) to framework; `attack_bonus` mapped to `attack_bonus` config key in normalisation
- `_sc2_task_metric`: empty sims → 0.0; win+finish counted as success; loss/timeout/None/other not counted; all-wins → 1.0; `_GS_SUCCESS_REASONS` constant contains win+finish, excludes loss+timeout

### test_sc2_client_realmodules.py — `SC2Client` constants against the real PySC2 (issues #633, #634, #644)
- every unit name in the attack-range table and the immobile list exists in `pysc2.lib.units`; every `_FU` column matches `features.FeatureUnit`. Skipped without PySC2; run by the Integration Tests `sc2` job

### test_sc2_replay_bc_realmodules.py — SC2 replay BC with the real PySC2 (issue #592)
- `test_replays_to_weights_with_real_protocol_modules`: a fake SC2 process answers with real protobuf messages; `replay_observations` yields the expected action vectors for a UI action and a feature-layer command and skips a raw-only action with a warning and a count in `bc_summary.json`, and `run` writes the weights; checks the interface options (fog of war as live), the map data, that a relative replay path is made absolute and that each action is paired with the observation before it, the last step's included. Runs in a subprocess (other modules stub `pysc2`); skipped when PySC2 is not installed

### test_sc2_replay_bc.py — SC2 replay BC: dataset, fit, run, and `--bc` CLI (issues #351–#354)
- `TestValidateReplayDir`: nonexistent folder raises `ValueError`; file path raises `ValueError`; empty
  folder raises with "No .SC2Replay files found"; returns only `.SC2Replay` files sorted; race filter warning
  emitted when race is non-null/non-"any"; no warning for `race="any"` or `race=None`; version mismatch
  warning emitted when filenames don't contain the version string; no warning when all filenames match;
  partial mismatch warning includes count ratio (e.g. "1/2")
- `TestIterReplays`: finds only `.SC2Replay` files; sorted order; empty folder returns `[]`
- `TestParseReplayInfo`: winner + races parsed correctly; winner is player 2; undecided returns `(0, {})`;
  race integer mapping (1=terran, 2=zerg, 3=protoss, 4=random); unknown race falls back to `"random"`
- `TestResolvePlayerId`: `"winner"` resolves to winner pid; fallback to 1 when winner=0; explicit int id;
  explicit int id with zero winner
- `TestPickBestAction`: empty returns None; `"first"` returns first even if no_op; `"first_non_noop"` skips
  no_op; fallback to first when all no_op; single action returned regardless of strategy
- `TestReplayObservations`: `last_fn_*` holds the action that led to the observation; `TestPickBestAction` also covers actions outside the action set and screen actions after a camera move; each action is paired with the observation before the one that lists it (issue #635); obs shape matches spec (float32, `[D]`); action shape+dtype `([4], float32)`;
  fn_idx preserved in action vector; temporal order preserved via monotonically increasing x-coord;
  steps with no actions skipped; `[no_op, Move_screen]` → `Move_screen` selected; unknown PySC2 fn_id
  skipped; `winner_id=0` falls back to player 1; explicit `player_id=2` overrides winner; `controller.step()`
  called once per step including no-action steps; unknown fn_id still calls `step()`
- `TestReadOneReplay`: race match returns `(True, player_race, pairs)`; race mismatch returns `(False, ..., [])`;
  no race filter processes all; race filter drops replay → `start_replay` not called; `player_race` always
  returned even when filter drops replay
- `TestBuildDataset` (mocks `_read_one_replay`): unreversible actions are summed over replays into `meta`; single replay writes correct NPZ with `n_episodes=1`;
  `obs`/`actions` shapes correct; episode boundaries for two replays (`episode_starts`, `episode_lengths`,
  `episode_id`); temporal order preserved within episode; meta JSON round-trip (`player_id`, `step_mul`,
  `screen_size`, `source_filenames`); all replays dropped by race filter raises `ValueError` with race name
  in message; no replay files raises `ValueError`; `race="any"` keeps all; `source_filenames` recorded
  in meta; `episode_id` covers all rows
- `TestLoadDataset`: flat load returns all expected keys; correct shapes; `as_episodes=True` yields correct
  per-episode shapes; episode `episode_starts` partitions correctly; temporal order preserved per episode;
  `meta` parsed as dict in `as_episodes` mode; round-trip save+load preserves obs+action values
- `TestFitBCMLP` (issue #353): loss decreases over more epochs on a separable dataset; saved weights
  load back as `SC2REINFORCEPolicy` via `from_cfg`; all-noop dataset raises `ValueError` when
  `bc_ignore_noop=True`; `bc_ignore_noop=False` keeps all steps; pairwise accuracy > 80%
  (logit of correct fn_idx class exceeds logit of the alternative class) after 20 epochs with a
  linear model (`hidden_sizes=[]`) on a linearly-separable two-class dataset; accepts a `Path`
  argument in place of a dict dataset
- `TestFitBCLinear` (issue #353): returns a loadable `SC2MultiHeadLinearPolicy`; saved weights load back
  via `sc2_genetic` path; `fn_weights` shape is `(N_FUNCTION_IDS, obs_dim)`; `sp_weights` shape is
  `(2, obs_dim)` for spatial fn_idx actions; when no spatial steps are present `sp_weights` are all zero
- `TestRunBC` (issue #353, mocks `validate_replay_dir`/`build_dataset`/`load_dataset`): writes
  `policy_weights.yaml`; writes `bc_summary.json` with all required keys (`n_replays_kept`,
  `n_replays_skipped_race`, `n_episodes`, `n_pairs`, `fn_idx_histogram`, `bc_player_id`, `bc_race`,
  `bc_target`, `final_bc_loss`); `fn_idx_histogram` covers all actions from the synthetic dataset;
  writes `trainer_state.npz` for the MLP target; linear target writes `policy_weights.yaml` without
  trainer state; `winner` player id and passed race filter appear in summary
- `TestBCCLIMain` (issue #353): `--bc` flag is parsed; default player is `None` (config fallback);
  `winner`/`1`/`2` are valid `--bc-player` choices; all four race choices accepted for `--bc-race`;
  `sc2_reinforce`/`sc2_genetic` accepted for `--bc-target`; `--bc` with `--game != sc2` raises
  `SystemExit`; `--bc` and `--play` are mutually exclusive; `--bc` and `--eval` are mutually exclusive
- `TestFitBCCMAES` (issue #354): returns `SC2CMAESPolicy`; `_champion` is set after fit; distribution
  mean equals `champion.to_flat()`; champion callable → `(4,)` action
- `TestFitBCNeuralNet` (issue #354): returns `SC2NeuralNetPolicy`; layer weight shapes match
  `[obs_dim, hidden, 4]`; callable → `(4,)` action after fit; loss decreases over more epochs; round-trip
  save+reload via `SC2NeuralNetPolicy.from_cfg`
- `TestFitBCDQN` (issue #354): returns `SC2NeuralDQNPolicy`; replay buffer has transitions after fill;
  `bc_loss` equals fill fraction `len(replay) / capacity`; episode boundary steps marked done
- `TestFitBCLSTM` (issue #354): returns `SC2LSTMEvolutionPolicy`; `_champion` is set; champion callable;
  loss is finite and non-negative; `_mean` equals `champion.to_flat()`; round-trip save+reload via
  `SC2LSTMPolicy.from_cfg`
- `TestFitBCCNN` (issue #354): returns `SC2CNNEvolutionPolicy`; `_champion` is set; `_mean` equals
  `champion.to_flat()`; `W1`/`W2` (conv layers) are zeroed; obs-portion of `W3` is non-zero
- `TestFitBCTabular` (issue #354): `epsilon_greedy` returns `EpsilonGreedyPolicy`; `ucb_q` returns
  `UCBQPolicy`; Q-table populated after seeding; `_n_sa` populated; Q-values normalised by visit count
  in `[0, 1]`; `epsilon_greedy` callable → `(4,)` action
- `TestFitBCUnknownTarget` (issue #354): SB3 targets (`ppo`, `a2c`, `sac`, `td3`, `qr_dqn`,
  `recurrent_ppo`) each raise `ValueError` mentioning "SB3"; completely unknown targets raise
  `ValueError` with the target name in the message; error message lists supported targets
- `TestBugFixes354`: tabular Q-values sum to exactly 1.0 per state (not per-action count-divided);
  DQN terminal transitions store a zero-vector `next_obs` (not the next episode's first obs);
  `sc2_lstm` raises `ValueError` with "episode_starts" in the message when those keys are absent
- `sc2_neural_dqn` takes `hidden_sizes` (PR #686)
- replay extraction follows the spec's observation behaviour (issue #758)

### test_sc2_replay_live_parity.py — replay and live observation vectors (issues #635, #643)
- The same observation sequence through `SC2Client` and through `extract_flat_obs` as replay cloning calls it gives equal vectors, feature by feature, for `minigame`, `ladder`, `rich` and `move_attack` on both neutral-target maps and `DefeatRoaches`
- on `MoveToBeacon` and `CollectMineralShards` the neutral pixels are in the `screen_enemy_*` inputs
- synthetic observations, no PySC2; not tested: `move_attack_targets` and `move_attack_spread`, and what a real replay records

### test_sc2_bc_targets.py — `--bc` writes what the run can load (issue #645)
- `main.py --bc` with a made-up dataset, then the policy as the training run builds it: the default config clones `sc2_genetic` and the champion loads; every supported `policy_type` clones into itself and loads
- `--track Simple64` fits on the ladder observation
- a target the `policy_type` cannot load, or a `policy_type` without cloning, is refused with and without `--re-initialize`, new experiment or existing, with the whole tree unchanged
- a weights file of another format is refused and left as it is, for each SC2 policy
- clones without the current `replay_extraction` are recognised; a run and a grid warm start warn
- an inline grid `bc:` with no target follows `policy_type`, listed values included; one no clone can serve is refused before cloning
- per-unit and linear champions each resume under their own `sc2_cmaes` / `sc2_genetic` run and are refused, naming the file, under the other; the inline grid `bc:` refuses `obs_spec_preset: per_unit`
- `bc_step_mul` empty means `step_mul`; moving a policy aside takes `bc_summary.json`, which alone is no saved policy beside a progress record (#748)
- not tested: reading replays (the dataset is faked), and training after loading

### test_sc2_bc_adapter.py — SC2 BC adapter ↔ framework integration (issue #394)
- Protocol surface: `name="sc2"`, `default_target="sc2_reinforce"`, all nine
  `sc2_*` / tabular targets in `supported_targets`, all four protocol methods
  callable
- `validate_replay_dir(None)` raises with a pointer to `--replay-dir` /
  `bc_replay_dir`
- End-to-end through `framework.bc.run` with mocked SC2 pipeline: emits the
  canonical framework summary (`game`, `bc_target`, `n_episodes`, `n_pairs`,
  `bc_race`, `extras`); SC2 stats (`fn_idx_histogram`, `bc_player_id`,
  `n_replays_kept`, `n_replays_skipped_race`) land under `extras`;
  `policy_weights.yaml` written; on-disk JSON matches return value
- `supported_targets` membership is asserted explicitly so a new
  per-target fitter added to `games.sc2.replay_bc.fit_bc` without the
  corresponding adapter entry fails this test rather than silently being
  unreachable from `--bc`
- `hidden_sizes`, `n_bins` and `hidden_size` are read from `policy_params`, which
  wins over the top level; top-level values and `bc_lstm_hidden_size` still work
  (issue #677)

## Framework BC seam

`framework/bc.py` and `framework/bc_io.py` — game-agnostic BC orchestrator
(issue #393, parent #392).  Two game-specific implementations are wired
on top: `games/sc2/bc_adapter.py` (issue #394) and
`games/tmnf/bc_adapter.py` (issue #395).  See
`docs/framework/bc_adapter.md` for the full protocol contract.

**Tested.** `BCAdapter` Protocol conformance via a fake adapter, the
generic `run()` orchestrator's validate → build → fit → save flow, NPZ
dataset round-trips (flat and per-episode), and `bc_summary.json` JSON
shape.  These tests do not touch any game.

### test_framework_bc.py — `BCAdapter` Protocol + `framework.bc.run` orchestrator (issue #393)
- `bc_io.load_dataset` round-trip (flat): all six keys present; obs / actions
  / `episode_starts` / `episode_lengths` / `episode_id` shapes and contents
  match what was written; `meta` JSON parses to original dict
- `bc_io.load_dataset` (as_episodes=True): returns one `(obs_seq, act_seq)`
  per episode in temporal order; episode boundaries preserved
- `bc_io.load_dataset` rejects an NPZ missing required keys with `KeyError`
- `bc_io.save_summary` writes indented JSON; creates missing
  `experiment_dir` ancestors
- `bc.run` orchestrator drives `validate_replay_dir` → `build_dataset` →
  `fit_bc` in order; passes the orchestrator's `training_params` through
  to `fit_bc` unchanged; canonical summary shape (`game`, `bc_target`,
  `n_episodes`, `n_pairs`, `bc_race`, `final_bc_loss`, `extras`); on-disk
  JSON matches return value
- `bc.run` saves `policy_weights.yaml` via the policy's `save()` method
- Race normalisation: `"ANY"` / `""` / `None` → no filter in the summary
  (`bc_race == "any"`); `"Terran"` → lowercase passed to the adapter
- Unsupported `target` raises `ValueError` before any adapter method is
  called
- `bc.run` creates the experiment directory if it doesn't exist
- Protocol attribute surface: a fake adapter satisfies the `BCAdapter`
  shape; the `GameAdapter` Protocol declares the optional `bc` attribute

## TMNF BC

`games/tmnf/bc_adapter.py` — TMNF implementation of the framework BC seam
introduced in issue #395.  Uses the in-game `SimplePolicy` as the
demonstration source (`.Replay.Gbx` replay-file ingest not currently supported).

**Tested.** Protocol surface, lstsq fit recovers a synthetic target
policy, full pipeline through `framework.bc.run` with a stubbed env, the
lap counting and step/time limits of demonstration collection, and the
removal of the legacy `do_pretrain: true` / `rl/pretrain.py` landing pad.
The real TMNF env (TMInterface + Trackmania) is not exercised —
`_make_tmnf_env` is patched out and a fake env emits the episodes.

### test_tmnf_bc.py — TMNF BC adapter (SimplePolicy source) + `do_pretrain` removal (issue #395)
- Protocol surface: `name="tmnf"`, `supported_targets=("hill_climbing",)`,
  `default_target="hill_climbing"`, all four methods callable
- `validate_replay_dir(None)` returns a synthetic
  `"<simple-policy-live-demos>"` marker
- `validate_replay_dir(<dir with .Replay.Gbx>)` raises `ValueError`
  with "not currently supported"; `build_dataset` with a non-None
  `replay_dir` raises the same way
- `fit_weighted_linear` recovers a synthetic target weight vector via
  lstsq (tolerance `1e-4`) when the training signal is noiseless
- `fit_bc` returns `(policy, loss)` where `loss` matches
  `_bc_residual_loss` on the same inputs; non-`hill_climbing` targets
  raise `ValueError`
- `collect_demos` produces the requested number of laps (`n_laps × ep_steps`
  rows, float32)
- `collect_demos` counts laps reported without `terminated`/`truncated`
  (auto-respawn), within one episode and across time-limit resets
- `collect_demos` raises `ValueError` at the step limit or the wall-clock limit
  when the laps are not done, and accepts a last lap that lands on the step limit
- `build_dataset` applies `bc_max_demo_steps` / `bc_max_demo_time_s`, closes the
  env and writes no dataset when one is hit, and rejects non-positive values
- `build_dataset` writes a framework-loadable NPZ: `meta["source"] ==
  "simple_policy"`, single contiguous episode, dimensions match the
  obs_spec
- `build_dataset` default `bc_n_demo_laps` matches the historical
  `N_DEMO_LAPS = 3` constant
- `bc_n_demo_laps <= 0` raises `ValueError` before any env is built
- End-to-end through `framework.bc.run` with a stubbed env: canonical
  summary shape; `policy_weights.yaml` and `bc_summary.json` written
- `TMNFAdapter.bc` is a `TMNFBCAdapter` instance
- `--bc` with the default and a non-default lookahead plus LIDAR, through `framework.bc.run` and a fake env factory:
  the clone's observation record and weight names equal the training run's, and it loads without a warning;
  changing the spacing afterwards warns; demos of another width are rejected (issue #630)
- `do_pretrain` removal: `do_pretrain` no longer a `RunConfig` field;
  `rl/pretrain.py` deleted; legacy `do_pretrain: true` in
  `training_params.yaml` is silently dropped by
  `RunConfig.from_training_params` rather than raising

## MineRL

`games/minerl/` — Phase 1 scaffold for Minecraft RL via MineRL (issue #215).

**Tested.** The 3-dim vector observation spec (compass angle, dirt inventory,
log inventory); the reward calculator (native reward scaling, step penalty,
finish bonus, reset clears episode accumulator); the game adapter (registered
in `GAME_ADAPTERS`, experiment dir layout, track label with slash sanitisation,
build_game_spec wires the correct obs_spec / head_names / discrete_actions);
action coverage for every listed policy and the refusal of older saved weights; and the `MineRLEnv` wrapper mocked without a real `minerl` install (reset shape,
obs values, step count, truncation, close delegation, time-limit get/set, and
ImportError when `minerl` is absent).

**Not tested.** Real episode rollouts against a live MineRL environment;
MineRL-specific obs dict parsing beyond compass + inventory fields.

### test_minerl_obs_spec.py — MineRL observation spec (3-dim vector)
- dim=3; names length=3; names unique; `compass_angle`, `inventory_dirt`, `inventory_log` present; compass scale=180.0; inventory scales=64.0; all dims carry descriptions

### test_minerl_adapter.py — MineRL game adapter
- registered under `minerl` key; `name`/`config_dir` correct; `experiment_dir` embeds game/policy/map/run; track override replaces map_name; `track_label` defaults to `MineRLNavigateDense-v0`; sanitises slashes; `build_probe`/`build_warmup` return None; `decorate_reward_cfg` is a no-op; `build_game_spec` returns correct `game_name`/`head_names`/`obs_spec`/`discrete_actions` shape (9,1)

### test_minerl_reward.py — MineRL reward config and calculator
- config defaults; `from_yaml` loads fields and ignores unknown keys; `compute` scales native reward, applies step penalty, adds finish bonus on termination only; missing `native_reward` defaults to 0.0; `reset()` clears `_total_native_reward` accumulator

### test_minerl_env.py — MineRL env wrapper (mocked minerl)
- reset returns float32 array of shape (3,); obs values returned raw (policies apply the scales); reset clears step count; step returns correct obs shape/dtype; step increments step count; truncates at max_episode_steps; all 9 action indices accepted; info contains `native_reward`; close propagates; `get_episode_time_limit()` matches constructor; `set_episode_time_limit()` updates `_max_episode_steps`; ImportError raised when `minerl` is absent; legacy-`gym` fallback (adapter normalises reset/step, `_make_inner_env` falls back when the id is not in Gymnasium)

### test_minerl_actions.py — every MineRL policy reaches every action (issue #682)
- for each policy in the README table, randomly weighted individuals on random observations make the env send all nine actions (`lstm` with `initial_sigma: 0.3`); the SB3 rows skip without SB3 and run in `test-sb3`
- table rows and integer `Discrete(9)` actions decode to their own row; the master config acts on all-zero observations
- weights saved under the old encoding are refused, and `--re-initialize` moves them aside
- a local or `--distribute` grid re-run over such a folder is refused before any config file is rewritten
- a `warm_start_from` source without the tag is refused (PPO through `train_rl`), as is `--eval` loading; an untagged game (TORCS spec, stub env) warm-starts from a record without a tag, or with none, as before
- not covered: the real MineRL env, learning

## Gymnasium classic control

### test_gym_classic_evaluate.py — `--eval` settings (issue #724)

Real CartPole with a random linear champion.

- `--eval` records the track and the resolved step cap; two spellings of the same cap compare, different caps are refused by `compare_eval`

`games/gym_classic/` (issue #216) plus the shared `framework/gym_support.py`
it is built on.

**Tested.** The per-env observation specs and the hand-written env-spec table
(dimensions, names, scales, supported-id resolution, and — against the real
installed Gymnasium — that every table entry still matches the env's actual
observation/action space and `reward_threshold`); `GymActionCodec`
(Discrete equal-width binning, Box rescaling, the `discrete_actions` table, round-trips of
every table row, NaN/out-of-range safety, multi-dim table cap); the reward
config/calculator (knobs, component breakdown, YAML key validation, master
YAML in sync with the dataclass); `GymnasiumEnv` and `make_env` against a
scripted fake env (terminal-step classification per env, step-cap precedence,
episode-length ramp off by default, per-episode counters cleared) and against
the real pure-Python classic-control envs; the adapter (registry, dirs,
`GameSpec` shapes per env, unsupported-id and missing-Box2D errors raised at
spec-build time, policy-shell registration, `alphazero_mcts` gate); and the
analytics report.

**Not tested.** Learning quality beyond the CartPole integration check;
rendering (`render_mode`); the SB3-backed policies against this game (they
need torch, which the CI jobs do not install).

### test_gym_support.py — shared Gymnasium helpers (`GymActionCodec`, `GymnasiumEnv`, …)
- `obs_spec_from_box_space`: default names/scales from bounds; unbounded and zero-range dims get scale 1.0; explicit names/scales/descriptions win; custom prefix; length mismatches, non-positive scales and non-flat spaces raise
- `GymActionCodec` Discrete: equal-width bin-centre table, every row round-trips to its index, continuous values fall in equal-width bins (each action owns the same share of the range, edges go to the upper bin), `0.0`/`1.0` are continuous values (not indices), out-of-range/NaN/empty inputs never raise, `Discrete(1)`, `start` offset, normalised space, table returned as a copy
- `GymActionCodec` Box: rescale onto bounds with clipping, asymmetric bounds + float32 output, zero-padding of short actions, head-name override/validation, full N-D table vs. axis-aligned fallback and its configurable cap, infinite bounds / bad `n_levels` / unsupported spaces rejected
- `GymRewardConfig`/`GymRewardCalculator`: native passthrough, all four knobs, components sum to total, `step_penalty` scales with `n_ticks`, `from_yaml` rejects unknown keys and accepts empty files
- `GymnasiumEnv` with a fake inner env: `gym.make` arguments, spaces, float32 obs, action decoding, `info` fields, terminal `episode_action_counts`, counters cleared on reset, Box action pass-through, custom terminal classifier, obs-dim mismatch raises (no padding), `close()`, episode-time-limit ramp off by default / opt-in / setter updates the TimeLimit wrapper

### test_gym_classic_obs_spec.py — per-env observation specs + env-spec table
- dims 4/2/6/3/8 for CartPole/MountainCar/Acrobot/Pendulum/LunarLander; unique names, positive float32 scales, descriptions present; CartPole feature order pinned
- every supported id resolves; other version suffixes resolve; unsupported ids (`Hopper-v5`, bare `CartPole`, wrong case, ALE ids) raise listing the supported envs
- the table matches the real installed Gymnasium env (obs dim, action space type/size/bounds, `reward_threshold`; LunarLander skipped without Box2D)

### test_gym_classic_reward.py — reward config + calculator
- defaults are pure native reward; the shipped `reward_config.yaml` equals the defaults and covers every dataclass field; unknown YAML keys rejected
- `native_reward_scale` / `step_penalty`; `finish_bonus` only when finished; `crash_penalty` keyed on `termination_reason`; missing `native_reward` counts as 0

### test_gym_classic_env.py — env factory (mocked `gymnasium.make` + real classic-control envs)
- mocked step: CartPole `terminated` → `crash` with action counts; MountainCar `terminated` → `finish` + bonus; truncation → `timeout` without bonus; LunarLander terminal reward sign decides `finish`/`crash`; Pendulum torque rescaled to ±2 and never finishes
- step-cap precedence (`max_episode_steps` > `in_game_episode_s` > Gymnasium default); progressive episode-length scaling disabled; reward config read from the experiment dir; `discrete_levels` only affects Box envs; unsupported id fails before `gym.make`
- LunarLander without Box2D raises an `ImportError` naming `gymnasium[box2d]` before building; classic-control envs never need Box2D
- real envs (CartPole, MountainCar, Acrobot, Pendulum): reset/step shapes and finiteness, CartPole crashes under a constant push and resets, step cap honoured, seeded reset deterministic; real LunarLander when Box2D is installed

### test_gym_classic_adapter.py — game adapter
- registered as `gym_classic` with the expected `config_dir`; experiment dir layout; `--track` overrides `map_name`; probe/warmup `None`; `decorate_reward_cfg` no-op
- `GameSpec` per env: obs dim, `discrete_actions` shape/dtype, head names, track, `game_name`; `discrete_levels` sizes the Pendulum table; default env is CartPole
- unsupported env raises at spec-build; LunarLander without Box2D raises `ImportError` at spec-build
- `make_env_fn` builds a working env; `max_episode_steps` reaches the env
- episode length: the master config (`use_env_episode_length: true`) gives every env its native Gymnasium step limit instead of `in_game_episode_s`; `false` honours `in_game_episode_s` (×50 steps/s); `max_episode_steps` beats both
- building a spec registers `cmaes`/`neural_dqn`/`reinforce`/`lstm`; every registered framework policy accepts `gym_classic` (other games' policies in the process-wide registry are left out, so the result does not depend on test order) except `alphazero_mcts` (no `clone()`) and the pixel-only `cnn` / `cnn_discrete` (need dict observations), which are gated off

### test_gym_classic_analytics.py — analytics plots and report
- report contains the "Gym Classic Metrics" table, outcome counts (one episode per simulation), the solved-threshold line for CartPole, and all five plots on disk
- threshold lookup per env (`None` for Pendulum and unknown tracks); no action histogram / threshold section for continuous envs; empty runs still write a report

## Gymnasium MuJoCo

`games/gym_mujoco/` (issue #216, PR 2 of 2), built on the shared
`framework/gym_support.py` (tested under *Gymnasium classic control* above).

**Tested.** The per-env observation specs and the hand-written env-spec table
(dimensions, documented Gymnasium layout order for Hopper / Ant / Humanoid,
deliberate scales for unbounded dims, supported-id resolution, and — against the
real installed Gymnasium and `mujoco` — that every entry still matches the env's
observation/action space, `reward_threshold` and step limit); the reward
config/calculator; `GymnasiumEnv` / `make_env` against a scripted fake env
(per-head Box rescaling incl. Humanoid's ±0.4, terminal-step classification,
step-cap precedence, episode-length ramp off, observation-length mismatch raises)
and against the real MuJoCo envs (reset/step shapes for all five envs, Hopper falls
when unactuated, HalfCheetah never terminates, per-head independence, seeded reset
determinism); the adapter (registry, dirs, `GameSpec` shapes, missing-`mujoco`
and unsupported-id errors at spec-build, the policy-compatibility gate —
steer/accel/brake policies rejected with a pointer to SB3, SB3 policies and other
games unaffected, `alphazero_mcts` gated); the analytics report; and, in
`tests/integration/test_gym_mujoco.py`, real SAC / TD3 / PPO runs through
`train_rl` on all five envs.

**Not tested.** Learning quality (the integration budgets are a few hundred env
steps; see the game README for the longer manual runs and their results);
rendering (`render_mode`); the SB3 policies beyond `sac`, `td3` and `ppo` against
this game (`a2c` and `recurrent_ppo` were run manually, see the README table).

### test_gym_mujoco_obs_spec.py — per-env observation specs + env-spec table
- dims 11/17/17/105/348 for Hopper/HalfCheetah/Walker2d/Ant/Humanoid; unique names (no generic `obs_N`), positive float32 scales, descriptions present
- Hopper feature order pinned; Ant (`qpos | qvel | cfrc_ext`) and Humanoid (`qpos | qvel | cinert | cvel | qfrc_actuator | cfrc_ext`) block boundaries pinned; unbounded velocity dims get the deliberate (non-1.0) scales
- supported ids cover every table entry; other version suffixes resolve; unsupported ids raise listing the supported ones
- action names match the action-space dimensionality
- table matches the real Gymnasium spaces / `reward_threshold` / step limit (skips without `mujoco`)

### test_gym_mujoco_reward.py — reward config + calculator
- defaults are pure native reward; master YAML covers every dataclass field and matches the defaults; unknown YAML keys rejected
- native scale + step penalty; finish bonus only when finished; crash penalty keyed on `termination_reason`; missing `native_reward` counts as 0

### test_gym_mujoco_env.py — env factory (mocked `gymnasium.make` + real MuJoCo envs)
- mocked: each action head rescaled independently; Humanoid actions land on ±0.4; head names are actuator names; fall = `crash` (+ crash penalty), truncation = `timeout` (no bonus); step-cap precedence; no episode-length ramp; reward config read from the experiment dir; wrong observation length rejected; unsupported id fails before `gym.make`
- missing `mujoco` raises an actionable `ImportError` before any env is built; MuJoCo's C-level warnings go to `logging` and no `MUJOCO_LOG.TXT` is created in the working directory
- real (skip without `mujoco`): reset/step shapes and finiteness for all five envs; unactuated Hopper falls (`crash`) and resets; HalfCheetah only times out; per-head independence; seeded reset determinism

### test_gym_mujoco_adapter.py — game adapter + policy-compatibility gate
- registered as `gym_mujoco` with the expected `config_dir`; experiment dir layout; `--track` overrides `map_name`; probe/warmup `None`; `decorate_reward_cfg` no-op
- `GameSpec` per env: obs dim, head count, `discrete_actions` shape (full grid for Hopper, axis-aligned for Ant), track, `game_name`; default env is Hopper
- unsupported env / missing `mujoco` raise at spec-build; `make_env_fn` builds a working env
- gate: `hill_climbing`/`neural_net`/`genetic`/`cmaes`/`lstm` rejected for `gym_mujoco` with a hint naming an SB3 policy; `sac`/`td3`/`ppo`/`a2c`/`recurrent_ppo` and the table-based `neural_dqn`/`reinforce`/`qr_dqn`/`epsilon_greedy`/`ucb_q` accepted; table sizes per env match the README; the gate does not leak to other games; `train_rl`'s pre-flight check raises; `alphazero_mcts` gated off

### test_gym_mujoco_analytics.py — analytics plots and report
- report contains the "Gym MuJoCo Metrics" table, outcome counts, the fall count, the solved-threshold line (Hopper 3800), and the plots on disk; no action histogram
- threshold lookup per env (`None` for Walker2d / Humanoid / unknown tracks); empty runs still write a report

## Rocket League

`games/rocket_league/` — single-agent RL for Rocket League via RLGym.

**Tested.** The 142-dim observation spec (self car, ball, 2 teammates,
3 opponents, relative features, boost pads); the reward calculator (velocity-to-ball dense
shaping, one-shot touch bonus that resets each episode, goal-scored /
goal-conceded sparse rewards, step penalty, combined additive total); and the
observation builder and env wrapper on a fake of RLGym 1.2.0, plus action
coverage for every listed policy, so no Rocket League install is required.

**Not tested.** The actual RLGym + Bakkesmod + Rocket League binary plumbing;
real episode rollouts and goal-detection signals from the game process.

### test_rocket_league_obs_spec.py — Rocket League observation spec (142-dim)
- ObsSpec instance; dim matches base; dim=142; names length; scales shape+positive; obs_spec_list match; names unique; first=car_pos_x; boost_amount present; ball/friendly/opponent features present; relative features present; boost pad features present (10)
- car features are indices 0–17; ball features are 18–26; teammates are 27–62; opponents are 63–116; boost pads are 132–141
- with_zero_lidar same; with_lidar extends dim

### test_rocket_league_reward.py — Rocket League reward calc
- defaults; custom values; from_yaml; unknown key raises; loads bundled config
- step penalty; vel_to_ball; touch bonus fires once per episode; touch bonus resets after episode reset; goal scored; goal conceded; boost weight; combined additive total

### test_rocket_league_env.py — Rocket League env and observation builder (fake RLGym 1.2.0)
- observation builder: every one of the 142 features is raw and in spec order; the 10 nearest boost pads; teammate / opponent slots and the mirrored data for orange; an observation of another shape raises
- `rlgym.make` gets one car, no opponents and only the goal condition; spaces, time limit, close; one `(1, 8)` action with buttons at > 0.5
- goals read from the score (also in a second episode) and rewarded; a touch read from the player, rewarded once; the time limit counts game time
- per-episode averages and the 10x8 heatmap (reset each episode, clamped outside the field)
- one `genetic` generation through the adapter and `train_rl` on the fake
- action definitions stay in bounds
- not covered: anything the real game or Bakkesmod plugin does

### test_rocket_league_actions.py — every Rocket League policy uses the whole action space (issue #682)
- for each policy in the README table, the env sends both signs of throttle/steer/pitch/yaw/roll and both states of jump/boost/handbrake
- the master config steers with intermediate values; 12 policy heads decode to the eight-value action (per agent too), table rows round-trip
- `train_rl` refuses Rocket League and MineRL weights saved before the change, without starting the game; also a folder tagged `rocket_league-paired-heads` (old observation), with nothing written
- the `lstm` rejection names the real reason
- not covered: RLGym or the running game

### test_rocket_league_analytics.py — Rocket League match analytics plots and report (issue #466)
- `plot_match_results`: writes `rl_match_results.png` (win/loss/draw from `termination_reason` — episodes end on the first goal, so the reason is the result); sims with no/unknown reason are left out of the breakdown (not draws); skipped when no sim has a recorded result
- `plot_ball_touches` / `plot_boost_usage`: per-episode touch counts / mean boost from `obs_averages`; skipped without obs_averages
- `plot_ball_pursuit`: two-panel mean dist_to_ball + vel_towards_ball per episode; skipped without obs_averages or when the pursuit keys are absent
- issue #449: `plot_position_heatmap` writes `rl_position_heatmap.png` from `game_extras["xy_hist"]`; env tests (`test_rocket_league_env.py`) cover the bounded 10x8 per-episode grid: centre, an off-centre cell, and out-of-range positions that must hit the clamp
- `save_experiment_results`: report contains the "Rocket League Plots" section with all four plots when data present; match-results plot still fires without obs_averages (termination_reason is always recorded); section omitted entirely without greedy sims

## CLI / misc

### test_experiment_lookup.py — one experiment folder for every entry point (issues #697, #701)

- a grid folder resumed through `main.py` builds the same policy as through `grid_search.py` (same `policy_params`, same state and next population with fixed seeds), for each numpy policy family on CarRacing / CartPole / SC2, both as saved now and as saved before (top-level keys only); the file is not rewritten
- SB3 policies get the top-level settings when there is no checkpoint (no torch needed)
- a key in both places is saved as trained; a loop key of a master copy is not given to a policy without it; every shipped grid config saves only added `policy_params` and the marker, and its pre-marker dump is not taken for a `main.py` copy
- folders written before `settings_format`: settled by `experiment_data.json` / chunk records, else refused (bytes unchanged) when the two readings differ; the refusal's lines settle it; agreeing readings pass; a hand value that loses to a record, and a record a master copy overrides, are warned about; `main.py`-made SC2 folders keep 0.1 / 0.3 with and without a record, and comment-less ones are never given the top-level values
- every version of every master config in git history (`fixtures/master_config_history.json.xz`), untouched, edited and re-saved: what `main.py` built, or refused; new copies are marked and follow `policy_params` edits
- the decorated reward config is staged and written only once `train_rl` is sure to start (the TMNF adapter passes the staged file to `make_env`, which loads it instead of the experiment's; `--bc` stages it too); an unchanged one is not rewritten; edits during a failing run survive
- a champion without `training_params.yaml`, a missing `reward_config.yaml`, another game's directory and a refused run change nothing; symlinked duplicates count once; read-only modes refuse unknown names; continuing another `policy_type` warns
- lookup by name and directory of a non-default `policy_type`; several matches, grid base folders and missing paths refused; `--track` narrowing and the track a folder was made on
- `--eval` (real CartPole, Atari `neural_dqn` with a fake env), SC2 `--eval` / `--play`, `--restore-discarded`, `--bc` overwrite refusal
- `long_run.py` / `run_supervised.py` open the folder `main.py` opens; a `--grid-config` resume keeps its folder and writes the same bytes

### test_run_budget.py — bounded training chunks (issue #558)

- `test_inert_without_progress_file` — ordinary runs are unaffected.
- `test_stops_on_deadline_or_iteration_count` — wall-clock and iteration budgets.
- `test_tick_flushes_when_due_and_next_chunk_continues` — timed state flush; progress carries over.
- `test_unreadable_progress_starts_at_zero` — a half-written progress file is ignored.
- `test_train_rl_in_chunks_matches_one_target` — two real CartPole chunks continue numbering up to `n_sims` (genetic, Q-learning).
- `test_q_learning_keeps_champion_and_latest_learner_apart` — best weights and resume state are separate files.
- `test_crash_after_a_new_best_...` / `test_es_search_centre_survives_a_chunk_boundary` — the champion score and the ES centre survive.
- `test_empty_replay_buffer_defers_updates_without_compounding` — SB3 off-policy resume (fake algorithm).
- `test_note_step_records_the_logged_step_without_moving_the_saved_one` — `last_step` in the progress file (issue #662).

### test_snapshot.py — git snapshot branch (issue #558, local bare repos)

- `test_round_trip_...` / `test_replay_buffer_opt_in_...` — push/restore, exclusions, gzip, size cap; checkout untouched.
- `test_history_is_bounded` — only the newest `keep` commits remain.
- `test_half_written_file_keeps_previous_version` — an unreadable file does not replace a good one.
- `test_push_that_lands_but_errors_is_recognised_as_ours` — an ambiguous push is not a conflict.
- `test_empty_or_truncated_resume_files_are_detected` — the integrity check.
- `test_total_cap_drops_other_files_first_and_never_the_resume_state`.
- `test_progress_record_is_staged_before_the_weights`, `test_replace_retries_a_briefly_locked_target`, `test_interrupted_sc2_save_keeps_the_old_weights`.
- `test_snapshot_objects_stay_out_of_the_working_repository`, `test_remote_that_looks_like_an_option_is_rejected`.
- `test_stale_runner_cannot_overwrite` / `test_refuses_branches_that_are_not_run_snapshots` / `test_unreachable_remote_...` — safety checks.

### test_long_run_restore.py — restoring a long run on another machine (issue #707)

Temporary copies of the code as "machines", the real `long_run.py`, a local bare repository. Each starting
snapshot is trained once per module with `gym_classic` / `genetic` and copied per test (one by name, one by
`--grid-config`, one without `--track`). The real trainer runs on a second machine once per form; elsewhere it
is a no-op that notes its command line, which is asserted exactly. `--runner` restores (TMNF under Wine) and a
push to GitHub are not tested.

- `test_fresh_machine_restores_to_the_recorded_folder_and_trains_it` — name and `--grid-config`, with and without `--track` (the omitted cases train), another master `policy_type`; `--status` matches the first machine's.
- `test_both_machines_hold_the_same_files_after_a_restore`, `test_directory_form_restores_without_game_or_track`.
- `test_conflicting_arguments_...`, `test_grid_config_that_means_another_folder_...`, `test_another_run_of_the_same_name_elsewhere_...` — refused, nothing written.
- `test_part_of_a_nested_name_is_refused` — `x`, `foo` and `bar/foo/x` for a run recorded as `foo/x`.
- `test_every_spelling_of_the_name_trains_in_the_recorded_folder` — `foo/x`, trailing and doubled slashes, and the directory written three ways.
- `test_another_run_in_the_destination_is_not_overwritten` — a local folder never pushed to the branch, and a folder of `runs/x` called with `--branch runs/y`.
- `test_old_snapshot_gets_folder_and_track_from_its_chunk_data`, `..._without_a_finished_chunk_needs_the_track` —
  a snapshot without the recorded folder and track is read from its chunk data; before the first finished chunk
  it is refused without `--track` (nothing written or pushed) and restored with it.
- `test_the_first_snapshot_of_a_run_records_its_folder_and_track` — the commit pushed before training has both.

### test_long_run_restart.py — where a chunk counts from (issue #748)

A fake trainer and a local bare repository, plus the real `train_rl` on CartPole; the last test runs the real `long_run.py` and `main.py` (SB3 PPO,
CartPole, one chunk), so it needs `stable_baselines3` and runs in the `test-sb3` job.

- `test_resume_model_is_the_checkpoint_else_the_best_model` — the rule shared with the trainer, and reading `num_timesteps` from the zip.
- `test_a_chunk_trains_the_asked_number_of_iterations` — SB3 with no model, a matching model and a model behind the record; `cmaes`, `genetic` and `hill_climbing` with nothing saved.
- `test_a_framework_run_with_any_learner_state_counts_on` — weights, `_mean`, trainer state, `es_theta.npy` or `resume/`.
- `test_a_framework_run_does_not_inherit_a_leftover_score` — `genetic`, `neural_net`, `cmaes`, `epsilon_greedy`, `hill_climbing` with a leftover best of 900: a champion is saved, two chunks end at 3 and 5.
- `test_a_fresh_chunk_that_ends_late_after_progress_is_not_failed`, `test_a_stuck_fresh_chunk_is_not_taken_for_the_earlier_run` — the "advanced" check after a fresh start, with a leftover record that may say `complete`.
- `test_the_real_trainer_agrees_with_the_harness` — leftover record at step 2,000, no model, 500 asked for: the chunk ends at 500.

### test_long_run.py — long-run harness (issue #558, fake training script)

- `test_decide_restore`, `test_other_runner_active_...` — resume and live-runner decisions.
- `test_unconfirmed_push_...`, `test_push_that_lands_but_errors_does_not_stop_or_rewind_the_run`, `test_unreadable_local_weights_are_restored_from_the_snapshot`.
- `test_windows_lock_only_kills_an_identified_orphan` (mocked `kernel32` / `taskkill`), `test_stale_temp_dirs_of_dead_harnesses_are_removed`.
- `test_lock_refuses_a_live_harness_and_stops_an_orphaned_trainer`, `test_stop_process_kills_the_whole_group` (POSIX).
- `test_archive_chunk_moves_data_and_thins_the_middle` — bounded per-chunk history.
- `test_resumes_after_the_experiment_directory_is_lost` — restore, continue, complete, then no-op.
- `test_completed_run_is_pushed_again_after_its_final_push_failed`, `test_failed_final_push_does_not_lock_out_the_same_machine` — a bare remote whose hook rejects the final push (#614).
- `test_claim_that_lands_without_a_reply_does_not_lock_out_the_same_machine`, `test_completion_alert_is_sent_once_when_the_final_push_reply_was_lost` (each with the remote unreachable afterwards, and with only the pushes failing), `test_repushed_final_snapshot_has_the_last_chunk_in_its_history`, `test_failed_takeover_does_not_let_the_next_call_past_a_live_runner` — lost push replies, the re-pushed history row and the guard on a failed `--takeover` (#617).
- `test_refuses_to_run_beside_a_live_runner`, `test_failed_training_...`, `test_unreachable_remote_...`, `test_chunk_runner_stops_an_overrunning_child`.

- `test_runner_gets_repository_relative_paths_and_resumes`, `test_grid_config_outside_the_repository_is_refused_with_a_runner` — `--runner` with a fake runner (#574).
- `test_runner_is_relaunched_after_a_frozen_game_but_not_for_ever`, `test_no_relaunch_once_the_wall_clock_budget_is_spent`, `test_no_relaunch_when_the_restart_delay_crosses_the_deadline`.
- `test_relaunches_are_counted_in_the_status`, `test_overrun_without_a_finished_iteration_fails_the_chunk`, `test_a_second_stop_signal_does_not_abandon_a_saving_trainer` (POSIX).
- `test_overrunning_runner_is_asked_to_stop_with_sigterm`, `test_orphaned_runner_is_stopped_through_its_leader_only` (POSIX).
- `test_tmnf_root_is_claimed_once_and_freed_by_a_dead_or_zombie_owner`, `test_budget_variables_reach_the_windows_python_but_the_webhook_does_not` — shell functions of `scripts/tmnf_headless/common.sh` (no Wine).

- `test_trainer_takes_sigint_although_the_harness_ignores_it` (POSIX) and `test_warns_when_the_saved_state_is_behind_the_last_logged_step` (issue #662).

Not tested here: SB3 resume through the harness (needs `deep_rl`; stop and resume of `train_rl` itself are in `test_sb3_policies.py`), pushing to GitHub, and `run.sh` itself (needs the Wine install): its launch, stop and freeze paths were checked by hand (PR for #574).

### test_run_supervised.py — long-run supervisor, alerts, Azure self-deallocate (issue #489)
- a grid config with a one-value list is refused (a map list is not); the refusal says to put a list-valued setting such as `hidden_sizes` under `policy_params`, and the SC2 REINFORCE template is accepted; top-level `screen_layers` / `minimap_layers` lists are accepted; `gs_cmaes.yaml` is one unswept combination (`test_grid_search.py`); a distributed worker reports a refused experiment folder (`test_distributed.py`)

- `test_supervise_restarts_until_clean_exit` — non-zero exits restart; clean exit stops.
- `test_supervise_gives_up_after_max_restarts` — `max_restarts` bounds restarts.
- `test_send_alert_writes_log_and_posts_json` — alert log + JSON/plain webhook bodies.
- `test_send_alert_never_raises` — webhook/log failures are swallowed.
- `test_deallocate_calls_arm_with_imds_identity` — IMDS lookups + ARM deallocate POST (fake HTTP).
- `test_deallocate_outside_azure_returns_false` — fails harmlessly off-Azure.
- `test_supervise_gives_up_on_consecutive_fast_failures` / `..._long_runs_reset_fast_failure_counter` — crash-loop guard with backoff; long runs never trip it.
- `test_send_alert_sets_user_agent_and_does_not_log_url` — explicit User-Agent; webhook URL never logged.
- `test_main_completion_alerts_marks_and_deallocates` — completion alert, marker, deallocate; marker short-circuits a re-boot.
- `test_main_failed_deallocate_sends_second_alert` — failed deallocate triggers a "VM still running" alert.
- `test_main_requires_exactly_one_target`, `test_grid_mode_runs_grid_search_with_track` — CLI target selection and `--track` passthrough.
- `test_resolved_dirs_match_what_each_entry_point_computes` — real TMNF adapter: grid mode -> `experiments/tmnf/sac/...`, main.py mode -> master policy dir.
- `test_same_named_dirs_do_not_collide_marker_follows_resolved_dir` — two same-named dirs; marker follows the resolved one.
- `test_stall_watcher_alerts_once_and_rearms`, `test_stall_watcher_without_any_file_counts_from_start` — opt-in checkpoint-staleness alert (alert only).
- `test_main_failure_alerts_and_returns_exit_code` — give-up alert + exit code.

Not tested: the real subprocess/`main.py` loop, real Azure/webhook endpoints, the PowerShell wrapper and the Terraform (no `terraform` available to validate).

The entry point in `main.py` and the Assetto Corsa adapter, which is recent
enough to only have a smoke test.

**Tested.** That `main.py --game <name>` accepts every supported choice,
rejects unknown ones, exposes the option in `--help`, accepts `--track`,
and dispatches to `_run_one` for all games including assetto (now unified
via the `GameAdapter` protocol); that the Assetto Corsa adapter is
registered in `GAME_ADAPTERS`; that the Assetto Corsa adapter's obs spec,
env wrapper, reward calc and a 5-episode training loop all run against a
stubbed client.

**Not tested.** The interactive CLI itself (no terminal harness); the real
Assetto Corsa shared-memory client.

### cli/test_game_flag.py — `--game` CLI flag in `main.py`
- default tmnf; all valid choices accepted; invalid → SystemExit; help text mentions flag; `--track` accepted; main parser has all choices; `main._build_arg_parser()`'s real `--game` choices equal `set(GAME_ADAPTERS)` (guards against drift, e.g. a missing `minerl`)
- dispatch: all games (tmnf / beamng / car_racing / torcs / sc2 / assetto / rocket_league / iracing) → run_one; assetto registered in GAME_ADAPTERS; adapter experiment_dir contains game name

### assetto_corsa/test_smoke.py — Assetto Corsa smoke tests (against fake client)
- obs spec dimensions match base obs_dim; env reset obs shape; step 5-tuple finite reward; info reflects current step; env terminates on finish; vision features; reward calc finite; 5-episode training loop with linear policy
- `episode_obs_averages` (issue #464): terminal-step info carries per-episode means (speed, |lateral offset|, RPM, gear, 4× wheel slip); absent on non-terminal steps; accumulators reset between episodes

### assetto_corsa/test_analytics.py — Assetto Corsa analytics plots and report (issue #464)
- `plot_wheel_slip`: writes `ac_wheel_slip.png` from per-sim `obs_averages`; skipped (returns False, no file) without obs_averages or without slip keys
- `plot_rpm_gear`: writes `ac_rpm_gear.png` from per-sim RPM/gear means; skipped without obs_averages
- `plot_centerline_distribution`: histogram of per-sim mean |lateral offset|; falls back to the `abs_lateral_offset_m` obs-average key; skipped when neither source exists
- `plot_lap_time_progression`: writes `ac_lap_times.png` from `finish_time_s` of finished sims (with best-so-far step line); draws the `par_time_s` line when the reward config file exists; skipped without finished sims
- `save_experiment_results`: report contains the "Assetto Corsa Plots" section + all four AC plots plus reused torcs plots (greedy progress / termination reasons) when data present; AC section omitted entirely when no AC-specific data; `greedy_best_run.png` link gated on file existence (no broken links when sims carry no trace)

---

### test_sc2_minigame_benchmark_config.py — SC2 minigame benchmark grid config (issue #486)

Static checks on `games/sc2/config/gs_minigame_benchmark.yaml`; the grid is only expanded, never run (no SC2 binary needed). The benchmark run itself is not tested.

- `test_expands_to_16_combos_per_map`: the `map_name` list is the outer axis (2 maps) and each map expands to 16 combos (32 total)
- `test_elite_k_always_below_population_size`: no combination produces `elite_k >= population_size`
- `test_every_run_has_thousands_of_episodes`: per-run budget `n_sims × population_size × eval_episodes` is at least 2,000 and the sweep totals 144,000
- `test_merged_reward_is_raw_score_only`: via the real `_setup_experiment_dir` + `SC2RewardConfig.from_yaml`, master `reward_config.yaml` + the grid's `reward_params` leaves `score_weight: 1.0` as the only non-zero reward weight, so reported reward equals the raw PySC2 score
- `test_episode_cap_is_a_loose_wall_clock_cap`: `in_game_episode_s` (a wall-clock cap in SC2) is large enough that even the 25% scaled cap exceeds the 120 s map timer
- `test_cmaes_grid_matches_genetic_reward_and_cap`: `gs_minigame_benchmark_cmaes.yaml` uses the same raw-score reward, maps and loose cap, with at least 2,000 episodes per run
- `test_long_run_configs_are_single_combo`: each `long_*.yaml` is one combination (what `scripts/long_run.py` needs) with the right map and policy; raw-score reward, plus for the `mtb` ones the distance term and common episode seeds (issue #583)

### test_sc2_benchmark.py — SC2 benchmark scoring/report and PySC2 3.11+ shim (issue #486)

Fake env and policy, or the real `SC2Env` around a fake client; no SC2 binary or PySC2 install. Real scoring episodes are not tested, nor whether a real seeded game replays.

- the report marks a score of an exploring policy that has no `action_selection`
- `test_fixed_shuffle_matches_pre_311_shuffle_with_half`: the shim's shuffle reproduces `random.shuffle(x, lambda: 0.5)`
- `test_references_cite_a_source_for_every_score`: each reference source has a URL and metric; the Reaver values from issue #486 are present
- `test_summarise`: mean / population std / min / max
- `test_training_episodes_counts_recorded_generations`: generations in `experiment_data.json` (or `run_progress.json`, which wins) × population × eval episodes; `None` without either
- `test_report_picks_best_run_per_map_and_policy`: one row per (map, policy) with the run count and references
- `test_report_flags_preliminary_results`: under-trained, unknown-budget or under-sampled rows are preliminary
- `test_status_reports_configured_budget_and_random_floor`: partial / complete budget labels and the at-or-below-random flag
- `test_score_continues_past_a_failing_directory`: the rest are still scored and the command exits non-zero
- `test_collect_results_reads_each_file_once`: overlapping roots don't double count
- `test_play_episode_warms_up_then_returns_final_score`: warm-up action first, final `score` returned, and the policy starts on the warm-up step's info (#593)
- `test_cmaes_policy_provides_a_parallel_eval_template`: `sc2_cmaes` exposes the template that `n_workers > 1` needs
- `--seeds` rows (issue #724): every seed reaches `set_episode_seed`; each row has seed, score, env steps, action hash, the weights file's SHA-256, code version and settings (with `episode_seeding`); no `benchmark_score.json` is written
- the same seeds give identical rows again and other seeds other episodes; `--seed-start` moves them; `compare_eval` reads the files
- an existing `--out` or `.partial` file is never overwritten
- `--verify` fails on a policy that does not replay and leaves only the `.partial` file
- a sampling champion (`sc2_lstm`) replays because its generator is seeded from the episode seed
- `--eval-model mean` plays and hashes `policy_weights_mean.yaml`; unseeded, it writes a file `report` ignores
- an `epsilon_greedy` champion is loaded with its `.npz` table, which the hash covers, and replays
- without `--seeds`, no seed is set and the score file is as before
- bad argument combinations exit with a usage error

## Integration tests (`tests/integration/`)

End-to-end tests that spin up a real gymnasium environment (no mocking) and
exercise actual game physics.  Marked `integration` so they are excluded from
the fast unit-test suite.  Run by the `integration-tests` workflow after PR
approval (final gate before merge to `main`); also available on demand via::

    pytest tests/integration/ -m integration -v

The ``integration-tests`` workflow only runs the suites relevant to the files
that changed in the PR:

- Changes confined to ``games/sc2/`` (or ``tests/integration/test_sc2.py``)
  trigger only the **sc2** job.
- Changes confined to ``games/vizdoom/`` (or
  ``tests/integration/test_vizdoom.py``) trigger only the **vizdoom** job.
- Changes confined to ``games/car_racing/`` (or
  ``tests/integration/test_car_racing.py``) trigger only the **car-racing** job.
- Changes confined to ``games/gym_classic/`` (or
  ``tests/integration/test_gym_classic.py``) trigger only the **gym-classic** job.
- Changes confined to ``games/gym_mujoco/`` (or
  ``tests/integration/test_gym_mujoco.py``) trigger only the **gym-mujoco** job.
- Changes to shared code (``framework/``, ``main.py``, ``grid_search.py``,
  ``policies.py``, ``analytics.py``, ``config/``, ``pyproject.toml``) trigger
  **all** jobs because they could affect any game.
- A manual ``workflow_dispatch`` run always executes **all** suites regardless
  of path changes.

**Requires** `gymnasium[box2d]` (`poetry install --with car_racing`).  The
tests are skipped gracefully with `pytest.mark.skipif` when the extra is
absent.

CarRacing is the only game in this repository that can run headless on a CPU-only
GitHub runner without an external binary or display server: it uses the
`Box2D` physics engine (pure Python/C) and `pygame-ce` for its renderer,
which is never called in headless mode.

### integration/test_car_racing.py — CarRacing real-env end-to-end tests

**Tested.** That `CarRacingEnv.reset()` returns a float32 array of the right
shape; that reset is repeatable under the same seed; that `step()` returns a
valid 5-tuple with finite rewards; that `info['native_reward']` and
`info['termination_reason']` are populated correctly; that episodes truncate
within the step limit; that total accumulated reward is finite; that multiple
reset/step cycles leave no leaked state.  Three training-loop tests run 1
hill-climbing sim, 1 genetic generation (population 2), and 1 ε-greedy episode
against the real CarRacing environment to verify the full stack end-to-end.
Issue #461: `info['speed_ms']` (derived from the car's Box2D hull velocity)
is present and finite; forcing the car out of the playfield reports
`termination_reason="crash"` (not `"finish"`) and does not grant the reward
config's `finish_bonus` — CarRacing-v3 sets `terminated=True` on both a real
lap finish and an out-of-bounds crash, distinguished only by
`info['lap_finished']`.
`TestCarRacingOffTrackTermination`: the env ends an episode as a crash
(`terminated=True`, `termination_reason="crash"`) after exactly
`off_track_patience_steps` consecutive steps beyond `crash_threshold_m` (the car
is teleported far from the centreline on a real env; default patience 25),
with the remaining-time charge on the terminal reward (and a parked car scores the same total with termination on or off); two excursions each
shorter than the window do not terminate and the consecutive counter resets on
return while the analytics counter keeps counting; `crash_threshold_m` of `0`
or negative disables termination and the off-track counters (fraction 0); the counter resets between episodes; a
lane-keeping controller never terminates over 500 steps on four seeds at the
default threshold.
`TestCarRacingEpisodeLengthIsFixed`: the env reports no adjustable episode
length (`get_episode_time_limit()` is `None`), setting one does not change
how many steps an episode runs, and a Q-learning run's `best_reward` is the
maximum over all its episodes (no re-baselining at fake ramp steps).

Regression coverage: `CarRacingEnv._build_obs()` previously returned a
constant all-zero vector from both `reset()` and `step()` — the documented
9-feature vector (speed, angular velocity, 4 wheel angular velocities,
steer/gas/brake) was never wired up, so every policy trained against this
env was learning from no state information at all. Continuous-weight and
gradient policies (`hill_climbing`, SAC, ...) degrade to noise under a
constant observation; `test_convergence_smoke.py`'s tabular `epsilon_greedy`
test did not catch it because binning a constant observation collapses the
Q-table to a single state, so it still "learns" the single best action as a
stateless bandit and clears the reward threshold regardless. Fixed by
reading real per-step values off the Box2D `car` object
(`car.hull.linearVelocity`/`angularVelocity`, `car.wheels[i].omega`) plus the
last commanded action for steer/gas/brake.
`test_obs_reflects_car_state_not_constant_zero` guards against this
regression directly: under full throttle the `speed` feature must be
nonzero and the `gas` feature must echo the commanded action.

- basics: reset obs shape; seed repeatability; step 5-tuple; reward finite; obs shape consistent; obs reflects real car state (not a constant-zero stub); termination reason set; native_reward present; close idempotent; speed_ms present and finite; out-of-bounds termination reports crash (not finish) and doesn't grant finish_bonus
- full episode: terminates within step limit; total reward finite; multiple resets safe
- training loop: hill_climbing 1 sim; genetic 1 generation (pop=2); epsilon_greedy 1 episode

### integration/test_gym_classic.py — gym_classic real-env end-to-end tests

Real Gymnasium envs through the real adapter and `train_rl()` — no mocking. The
classic-control envs are pure Python; the LunarLander case skips without
`gymnasium[box2d]`.

- CartPole + `cmaes` (15 generations × 10 individuals): best episode return ≥ 100 (a random linear policy averages ~20; CMA-ES reached the 500 cap in 30 of 30 repeat runs of this config)
- CartPole + `genetic` with an explicit 100-step cap: the first quarter of the run already gets full-length episodes (no 25 % → 100 % ramp) and the cap is honoured
- every classic-control env runs end-to-end with `hill_climbing` and `epsilon_greedy`, with finite rewards and episodes inside the step cap
- Pendulum: the +max and -max actions push `theta_dot` in opposite directions from the same seeded start (Box rescaling reaches the real env)
- LunarLander runs end-to-end with `hill_climbing` (Box2D only)

### integration/test_gym_mujoco.py — gym_mujoco real-env end-to-end tests

Real MuJoCo envs through the real adapter, the SB3 policies and `train_rl()` — no
mocking. Skips without `mujoco` or `stable-baselines3` / `sb3-contrib`.

- Hopper + `sac` (600 steps): several episodes recorded, outcomes are `crash` / `timeout` with at least one `crash`, weights + `*_sb3_model.zip` written
- HalfCheetah / Walker2d / Ant / Humanoid × (`ppo`, `td3`) run end-to-end with finite rewards and the explicit step cap honoured
- HalfCheetah never falls: every episode is a `timeout`
- gated policies (`genetic`, `hill_climbing`, `cmaes`, `neural_net`) fail fast with a message pointing at `sac` / `ppo`
- each of HalfCheetah's six action heads, driven alone at an intermediate value, produces a distinct state (no head is thresholded or dropped)

### integration/test_convergence_smoke.py — convergence regression smoke test (issue #484)

**Tested.** That `train_rl()`'s `epsilon_greedy` Q-learning loop actually
improves against the real CarRacing-v3 env, not just that it runs. 45
episodes (200 steps, ε decaying 1.0 → 0.05) must produce a best-episode
reward above `0.0` — a conservative threshold well below CarRacing's
published "solved" benchmark (900 reward / 100 episodes), chosen with a wide
empirical margin: learning runs scored in the tens-to-hundreds once ε decays
enough to exploit, while a "never learns" control (ε pinned at 1.0) topped
out around -18 across repeated trials. The run is seeded (issue #619): the
global `np.random` for the policy's actions, and one `env.reset(seed=...)`
before the loop for the track sequence, so a given install gets the same
result every time. `epsilon_greedy` was chosen over a
from-scratch continuous-weight search (`hill_climbing` / `genetic` /
`cmaes`) because CarRacing's `brake` observation feature is self-referential
— independent random-initialised `accel`/`brake` linear heads tend to lock
into an "always braking" attractor that small-budget evolutionary search
cannot reliably escape, whereas Q-learning selects directly from
`DISCRETE_ACTIONS` (one row is plain "accelerate straight") and can
learn to prefer it. Since CarRacing's observation gained track-relative
perception features (lateral offset, heading error, progress, lookahead —
see `games/car_racing/obs_spec.py`), the test uses a lookahead-free,
coarser-binned `ObsSpec` (`build_car_racing_obs_spec_from_steps([])`,
`n_bins=2` — 12 dims, 4096 states) rather than the full production spec: the
full spec's lookahead dims push the tabular state space
(`n_bins ** obs_dim`) well past what a few dozen episodes can visit, a known
limitation of tabular methods at higher dimensionality (see the
policy-selection guidance in `docs/policies/README.md`) rather than a training-loop regression. The
trimmed spec still includes the core perception features the policy needs
to learn to follow the track at all. Runs in ~65 s.

- 45-episode ε-greedy run (lookahead-free 12-dim ObsSpec, `n_bins=2`) against real Box2D CarRacing physics: best reward across the run exceeds a conservative, empirically-margined threshold

### integration/test_sc2.py — SC2 real-binary end-to-end tests

**Requires** the Blizzard SC2 headless Linux binary (4.10), PySC2 mini-game
maps in `$SC2PATH/Maps/mini_games/`, and the `pysc2` Python package.  Skipped
gracefully when any of these are absent.  The CI workflow downloads the binary
and maps automatically; locally set `SC2PATH` and run::

    pytest tests/integration/test_sc2.py -m integration -v

**Tested.** SC2Client low-level: `reset()` returns a numpy obs + info dict;
`step()` returns a valid 4-tuple (obs, score, done, info); `select_army` →
`Move_screen` sequence works.  SC2Env lifecycle: `reset()` returns correct obs
dimension; `step()` returns gymnasium 5-tuple with finite rewards; episode
terminates within time limit; `close()` is idempotent; multiple resets mid-episode
are safe.  Full episode: varied `select_army` + `Move_screen` actions run to
completion with finite reward; `info["score"]` present.  Training loop: 1
generation of `SC2GeneticPolicy` (pop=2) and 1 `EpsilonGreedyPolicy` episode
both execute end-to-end against the real SC2 binary.

- SC2Client basics: reset returns obs+info; step returns 4-tuple; select_army then Move_screen
- SC2Env lifecycle: reset obs shape; step 5-tuple; reward finite; obs shape consistent; episode terminates; close idempotent; multiple resets
- full episode: varied actions; info contains score
- training loop: genetic 1 generation (pop=2); epsilon_greedy 1 episode
- per-unit control (issue #766): nine marines given nine different raw move orders in one step each walk towards their own

### integration/test_vizdoom.py — ViZDoom real-engine end-to-end tests

**Tested.** Against the real headless ViZDoom `basic` scenario: reset returns the `{"flat", "spatial"}` pixel dict with the configured stack/frame shape in `[0, 1]`; the scenario's three buttons yield an 8-row combination table; an episode always ends, reports per-episode action counts and never holds more than `frame_stack` frames; the native reward in `info` is a float; and one full `cnn_discrete` ES generation (sample → evaluate on the real env → `update_distribution`) produces a finite champion reward. Skipped when `vizdoom` is not installed.

## Why tests run fast

These tests look heavy because of the names ("training loop", "env reset", "DQN convergence") but operationally they're almost all pure-Python unit tests with zero external I/O:

1. **No game binaries are launched.** TMInterface, the SC2 binary, and TORCS are never started. `RLClient`, `SC2Client`, the SC2 env, and the TMNF env are all driven through fakes and `MagicMock` patches (e.g. `test_rl_client.py`, `test_env_termination.py`, `test_sc2_play.py`). The single "five-episode training loop" smoke test (`assetto_corsa/test_smoke.py`) runs against a stubbed client.
2. **All "policies" are pure numpy.** No PyTorch, no TensorFlow, no GPU. The DQN, REINFORCE, LSTM, CMA-ES, CNN, and SC2 multi-head policies are hand-rolled numpy with hidden sizes like `[8, 8]` or `hidden_size=4` in tests. Forward+backward passes are sub-millisecond.
3. **Tiny tensors.** Where convergence is asserted (`test_neural_dqn_policy.test_bandit_convergence`, `test_cmaes_policy.test_converges_toward_quadratic_maximum`, `test_reinforce_policy.test_gradient_direction`), the problem is a 2-arm bandit or a quadratic — a few hundred steps on tiny vectors.
4. **Whole files are config / dataclass tests.** `test_grid_search.py`, `test_reward.py`, `test_sc2_genetic_policy.py`, `test_torcs_obs_spec.py`, `test_analytics_task_metrics.py`, `test_game_adapter.py` are mostly "from_yaml round-trip / shape / default-value / cartesian product" — microseconds each.
5. **No matplotlib rendering.** TORCS analytics tests use `Agg` (non-interactive) and dump to `tmp_path`; `test_analytics_no_matplotlib.py` explicitly checks the import path that *avoids* it.
6. **Filesystem work uses `tmp_path`** (RAM-backed `/tmp`), and the only network is the distributed tests binding `localhost` for the HTTP coordinator. Their waits for heartbeat, refusal and no-worker timeouts are real time, so `test_distributed.py` and `test_distributed_waiting.py` take seconds.
7. **Heavy collection work is amortised.** `pytest`'s collection phase is a small share of wall clock; once collected, the assertions run in seconds.

The suite contains no tests that wait on a game tick, a network packet, or a GPU.

The integration tests in `tests/integration/` are excluded from the fast unit-test run. CarRacing's env/API tests run real Box2D physics and take ~2 s; the convergence smoke test runs a real 45-episode training loop and takes ~65 s; SC2 tests launch the Blizzard headless binary and take ~1–3 minutes for test execution (the CI workflow additionally downloads the ~2 GB binary once during the setup step).
