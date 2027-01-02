"""RL training entry point.

Thin glue layer: reads experiment config, wires game-specific objects into the
game-agnostic framework.training.train_rl(), then saves results.

Supports multiple games via the ``--game`` flag:
    python main.py <experiment>                       # default: tmnf
    python main.py <experiment> --game tmnf
    python main.py <experiment> --game beamng
    python main.py <experiment> --game assetto
    python main.py <experiment> --game car_racing
    python main.py <experiment> --game torcs
    python main.py <experiment> --game sc2
    python main.py <experiment> --game rocket_league
    python main.py <experiment> --game iracing
    python main.py <experiment> --game atari
    python main.py <experiment> --game gym_classic

All algorithm logic lives in framework/training.py.
Game-specific logic lives in games/<name>/.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import logging
import os
import shutil
import sys
import tempfile

import yaml

from framework.env_loader import load_dotenv

load_dotenv()

from framework.discard import (
    DiscardError,
    check_movable,
    discard_saved_policy,
    discarded_sets,
    restore_discarded,
)
from framework.evaluate import SEEDED_EVAL_GAMES, eval_saved_policy
from framework.experiment import (
    Experiment,
    ExperimentLookupError,
    find_experiment,
    load_training_params,
    new_training_params,
)
from framework.fsio import atomic_path
from framework.game_adapter import GAME_ADAPTERS
from framework.run_config import RunConfig
from framework.training import train_rl
from framework.version import code_version

logger = logging.getLogger(__name__)


def _build_arg_parser() -> argparse.ArgumentParser:
    """Return the fully configured argument parser for main().

    Extracted so tests can import and exercise the real parser without
    invoking the full training stack.
    """
    parser = argparse.ArgumentParser(description="RL training (multi-game)")
    parser.add_argument(
        "experiment",
        help=(
            "Experiment name or directory.  A name is looked up under every policy_type and track of "
            "the game; without a match a new experiment is created in experiments/<...>/<name>/."
        ),
    )
    parser.add_argument(
        "--game",
        default="tmnf",
        choices=sorted(GAME_ADAPTERS),
        help=(
            "Select which simulator to use. "
            "Choices: tmnf (default), beamng, assetto, car_racing, torcs, sc2, "
            "rocket_league, iracing, atari, minerl, gym_classic, gym_mujoco, vizdoom. "
            "beamng, assetto, rocket_league and iracing require optional simulator "
            "dependencies; atari requires ale-py; gym_classic needs only gymnasium "
            "(LunarLander additionally needs gymnasium[box2d]); gym_mujoco needs "
            "gymnasium[mujoco] and SB3 policies (poetry install --with gym_mujoco,deep_rl); "
            "vizdoom requires vizdoom."
        ),
    )
    parser.add_argument(
        "--track",
        default=None,
        help="Override the track / map name from the config (e.g. aalborg, CollectMineralShards).",
    )
    parser.add_argument(
        "--no-interrupt",
        action="store_true",
        help="Skip all 'Press Enter' prompts and run all phases automatically",
    )
    parser.add_argument(
        "--restore-discarded",
        nargs="?",
        const="",
        default=None,
        metavar="SET",
        help=(
            "Put the saved policy in discarded/SET/ of the experiment back, moving the current one "
            "into a new set, then exit.  Without SET, list the sets.  Stop any run of the experiment first."
        ),
    )
    parser.add_argument(
        "--re-initialize",
        action="store_true",
        help="Ignore any existing weights file and restart from scratch, including probe and cold-start phases.",
    )
    parser.add_argument(
        "--live-gui",
        action="store_true",
        help=(
            "Show a live GUI window with per-step reward components (rolling avg "
            "of 5 steps) and observation values during training."
        ),
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help=(
            "Open a human-visible game window while training (Atari only). "
            "Ignored for all other games. "
            "Slows training to roughly real-time (~60 fps); not suitable for grid search."
        ),
    )

    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--play",
        action="store_true",
        help=(
            "Human-vs-AI interactive play mode (SC2 only).  "
            "Loads the champion policy from the experiment and launches a "
            "two-player PySC2 session where you play via the SC2 UI against "
            "the trained agent.  No weight updates occur."
        ),
    )
    mode_group.add_argument(
        "--eval",
        action="store_true",
        help=(
            "Evaluation mode (TMNF, SC2, Atari, car_racing, gym_classic, gym_mujoco).  "
            "Loads the saved policy from the experiment and runs it for "
            "--num-episodes episodes, reporting aggregate statistics.  "
            "For Atari, opens a human-visible game window automatically.  "
            "Atari, car_racing and the Gymnasium games play a fixed list of held-out seeds "
            "and write the results to a JSON file.  TMNF drives the saved policy "
            "with episode recording on and writes laps, results and a race trace "
            "into a new eval_laps/ folder.  No weight updates occur."
        ),
    )
    mode_group.add_argument(
        "--bc",
        action="store_true",
        help=(
            "Behaviour-cloning pre-training mode.  Available for any game whose "
            "adapter exposes a BCAdapter (SC2 and TMNF today).  "
            "Reads replay files from --replay-dir (or from a per-game live "
            "demonstration source when None), fits a policy to the data, and "
            "writes policy_weights.yaml into the experiment directory.  Run "
            "without --bc afterwards to fine-tune from the pre-trained weights."
        ),
    )

    parser.add_argument(
        "--replay-dir",
        default=None,
        metavar="DIR",
        help=(
            "Directory of replay files for --bc mode (e.g. .SC2Replay for SC2).  "
            "May also be set via bc_replay_dir in training_params.yaml.  Some "
            "games (e.g. TMNF live-demo source) accept no replay-dir."
        ),
    )
    parser.add_argument(
        "--bc-player",
        default=None,
        choices=["winner", "1", "2"],
        help=("Which player to clone (SC2 only): 'winner' (default), '1', or '2'.  Overrides bc_player_id in config."),
    )
    parser.add_argument(
        "--bc-race",
        default=None,
        choices=["terran", "protoss", "zerg", "any"],
        help=("Race filter for --bc mode (SC2 only, default: any).  Overrides bc_race in config."),
    )
    parser.add_argument(
        "--bc-target",
        default=None,
        metavar="POLICY_TYPE",
        help=(
            "Policy type to pre-train.  Overrides bc_target in config.  "
            "Validated against the active game's BCAdapter.supported_targets "
            "at runtime."
        ),
    )

    def _positive_int(name: str):
        def _check(v: str) -> int:
            iv = int(v)
            if iv < 1:
                raise argparse.ArgumentTypeError(f"{name} must be ≥ 1, got {v}")
            return iv

        return _check

    parser.add_argument(
        "--num-episodes",
        type=_positive_int("--num-episodes"),
        default=None,
        help=(
            "Number of evaluation episodes (used with --eval).  Default: 100 held-out "
            "seeds for car_racing / gym_classic / gym_mujoco, 3 for TMNF, 1 for SC2 and Atari."
        ),
    )
    parser.add_argument(
        "--eval-model",
        default=None,
        choices=["final", "best", "mean"],
        help=(
            "Which SB3 model --eval loads: 'final' (default, the last resume checkpoint) or "
            "'best' (saved at the best single training episode), or 'mean' for the CMA-ES search "
            "mean instead of its champion.  tmnf / atari / car_racing / gym_* only."
        ),
    )
    parser.add_argument(
        "--eval-output",
        default=None,
        metavar="PATH",
        help=(
            "JSON file for --eval results (tmnf / atari / car_racing / gym_*; default "
            "<experiment>/results/eval_<model>.json, for tmnf in its eval_laps/ folder)."
        ),
    )
    parser.add_argument(
        "--bot-difficulty",
        default=None,
        choices=[
            "very_easy",
            "easy",
            "medium",
            "medium_hard",
            "hard",
            "harder",
            "very_hard",
            "cheat_vision",
            "cheat_money",
            "cheat_insane",
        ],
        help=(
            "SC2 built-in bot difficulty for ladder maps during --eval "
            "(default: use experiment config, fallback very_easy).  "
            "Ignored for minigame maps."
        ),
    )
    parser.add_argument(
        "--eval-speed",
        type=_positive_int("--eval-speed"),
        default=None,
        metavar="STEP_MUL",
        help=(
            "Override step_mul during --eval.  Controls how many game ticks "
            "advance between policy calls — i.e. observation granularity, "
            "not action rate (max_apm governs that).  Defaults to the "
            "experiment's configured step_mul; best left there so the agent "
            "sees the same state deltas it was trained on."
        ),
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO)",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        metavar="PATH",
        help=(
            "Write logs to PATH in addition to the terminal.  The file always "
            "captures full DEBUG output regardless of --log-level, while the "
            "terminal verbosity stays governed by --log-level.  The file is "
            "opened fresh on each run (overwrites).  At DEBUG the file also "
            "captures SC2 state snapshots (available actions, units, buildings) "
            "every ~10 s."
        ),
    )
    parser.add_argument(
        "--workers",
        type=_positive_int("--workers"),
        default=None,
        metavar="N",
        help=(
            "Override training_params n_workers — number of local SC2 binaries "
            "used to evaluate population members in parallel (issue #229).  "
            "1 = serial.  Only meaningful for population-based SC2 policies "
            "(sc2_genetic, sc2_cmaes, sc2_lstm, sc2_cnn)."
        ),
    )
    parser.add_argument(
        "--log-stats-every",
        type=int,
        default=None,
        metavar="N",
        dest="log_stats_every",
        help=(
            "Override training_params log_stats_every_n_sims — print an action "
            "and reward breakdown every N episodes/generations.  1 = every episode.  "
            "0 = disable.  Fires on every Nth episode regardless of whether a new "
            "best was found."
        ),
    )
    return parser


def main() -> None:
    # Handle --version before argparse so it doesn't trip over the
    # otherwise-required `experiment` positional.
    if "--version" in sys.argv[1:]:
        print(code_version())
        return

    parser = _build_arg_parser()
    args = parser.parse_args()

    _log_level = getattr(logging, args.log_level)
    _log_fmt = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"
    _log_datefmt = "%H:%M:%S"
    # The terminal verbosity is controlled by --log-level; the file always
    # captures DEBUG.  The root logger must therefore sit at the most verbose
    # of the two (DEBUG when a file is requested) so records can reach the file
    # handler, while the console handler is filtered to --log-level on its own.
    _root_level = min(_log_level, logging.DEBUG) if args.log_file else _log_level
    logging.basicConfig(level=_root_level, format=_log_fmt, datefmt=_log_datefmt)
    if args.log_file:
        # Keep the terminal at --log-level even though the root is now DEBUG.
        for _h in logging.getLogger().handlers:
            _h.setLevel(_log_level)
        _fh = logging.FileHandler(args.log_file, mode="w", encoding="utf-8", delay=False)
        _fh.setLevel(logging.DEBUG)
        _fh.setFormatter(logging.Formatter(_log_fmt, datefmt=_log_datefmt))
        logging.getLogger().addHandler(_fh)
        logger.info("Logging to file: %s (DEBUG level)", args.log_file)
    logger.info("gamer-ai code version: %s", code_version())

    if args.play and args.game != "sc2":
        raise SystemExit("--play is only supported with --game sc2")

    if args.eval and args.game not in ("tmnf", "sc2", "atari", *SEEDED_EVAL_GAMES):
        raise SystemExit(f"--eval is only supported with --game tmnf, sc2, atari, {', '.join(SEEDED_EVAL_GAMES)}")

    if args.restore_discarded is not None:
        if args.re_initialize or args.bc or args.play or args.eval:
            raise SystemExit("--restore-discarded only restores: drop --re-initialize / --bc / --play / --eval")
        _restore_discarded(GAME_ADAPTERS[args.game](), args)
        return

    if args.play:
        _run_play_sc2(args)
        return

    if args.eval:
        if args.game in SEEDED_EVAL_GAMES:
            eval_saved_policy(GAME_ADAPTERS[args.game](), args)
            return
        if args.game == "tmnf":
            from games.tmnf.eval import eval_tmnf

            eval_tmnf(GAME_ADAPTERS[args.game](), args)
            return
        args.num_episodes = args.num_episodes or 1
        if args.game == "sc2":
            _run_eval_sc2(args)
        else:
            _run_eval_atari(args)
        return

    adapter = GAME_ADAPTERS[args.game]()

    if args.bc:
        _run_bc(adapter, args)
        return

    _run_one(adapter, args)


# ======================================================================
# Unified runner
# ======================================================================


def _find(adapter, args: argparse.Namespace, **kwargs) -> Experiment:
    try:
        return find_experiment(adapter, args.experiment, args.track, **kwargs)
    except ExperimentLookupError as exc:
        raise SystemExit(str(exc)) from exc


def _open_experiment(adapter, found: Experiment, *, reward_required: bool = True) -> tuple[dict, str]:
    """``(training_params, reward_config file)`` of *found*, creating the files of a new run.

    Master configs are only copied where a new run of the name goes, never into
    a folder that was found elsewhere.
    """
    training_params_file = f"{found.path}/training_params.yaml"
    reward_cfg_file = f"{found.path}/reward_config.yaml"
    master_reward_cfg = os.path.join(adapter.config_dir, "reward_config.yaml")
    reward_missing = not os.path.exists(reward_cfg_file) and (reward_required or os.path.exists(master_reward_cfg))
    if reward_missing and not found.may_start:
        raise SystemExit(f"{found.path} has no reward_config.yaml; restore it, or use another name.")
    os.makedirs(found.path, exist_ok=True)
    if reward_missing:
        shutil.copy(master_reward_cfg, reward_cfg_file)
        logger.info("Copied master reward config → %s", reward_cfg_file)
    if found.params is not None:
        return found.params, reward_cfg_file
    master_cfg = os.path.join(adapter.config_dir, "training_params.yaml")
    if not os.path.exists(training_params_file):
        new_training_params(master_cfg, training_params_file)
        logger.info("Copied master training params → %s", training_params_file)
    return load_training_params(training_params_file, master_cfg), reward_cfg_file


def _decorate_reward_cfg(adapter, reward_cfg_file: str, p: dict, track: str | None) -> dict | None:
    """*reward_cfg_file* with the game's own keys (e.g. TMNF centerline_path), or None if it has them."""
    with open(reward_cfg_file) as f:
        saved = yaml.safe_load(f) or {}
    reward_cfg = dict(saved)
    adapter.decorate_reward_cfg(reward_cfg, p, track)
    return reward_cfg if reward_cfg != saved else None


def _write_yaml(path: str, data: dict) -> None:
    with atomic_path(path) as tmp, open(tmp, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)


@contextlib.contextmanager
def _decorated_reward_cfg(adapter, reward_cfg_file: str, p: dict, track: str | None):
    """``(file for the env to read, commit)``: the experiment's file is not written until ``commit()``.

    Until then a decorated config that differs from the file stands in a
    temporary directory, so a refused run leaves the experiment as it was.
    ``commit`` decorates the file as it is by then, keeping edits made meanwhile.
    """

    def _commit() -> None:
        reward_cfg = _decorate_reward_cfg(adapter, reward_cfg_file, p, track)
        if reward_cfg is not None:
            _write_yaml(reward_cfg_file, reward_cfg)

    reward_cfg = _decorate_reward_cfg(adapter, reward_cfg_file, p, track)
    if reward_cfg is None:
        yield reward_cfg_file, _commit
        return
    with tempfile.TemporaryDirectory(prefix="gamer-ai-reward-") as tmp:
        staged = os.path.join(tmp, "reward_config.yaml")
        _write_yaml(staged, reward_cfg)
        yield staged, _commit


def _run_one(adapter, args: argparse.Namespace) -> None:
    found = _find(adapter, args)
    experiment_dir = found.path
    weights_file = f"{experiment_dir}/policy_weights.yaml"
    p, reward_cfg_file = _open_experiment(adapter, found)

    # CLI override for intra-run parallel evaluation (issue #229).
    if getattr(args, "workers", None) is not None:
        p["n_workers"] = int(args.workers)
        logger.info("Overriding training_params n_workers = %d from --workers", p["n_workers"])
    if getattr(args, "log_stats_every", None) is not None:
        p["log_stats_every_n_sims"] = int(args.log_stats_every)
        logger.info(
            "Overriding training_params log_stats_every_n_sims = %d from --log-stats-every",
            p["log_stats_every_n_sims"],
        )
    if getattr(args, "live_gui", False):
        p["live_gui"] = True
        logger.info("Live GUI telemetry enabled via --live-gui")
    if getattr(args, "render", False):
        if adapter.name == "atari":
            p["render_mode"] = "human"
            logger.info("Human-visible rendering enabled via --render")
        else:
            logger.warning("--render is only supported for Atari; flag ignored for game %r", adapter.name)

    if adapter.name == "sc2" and not args.re_initialize:
        from games.sc2.replay_bc import stale_clone_warning

        stale = stale_clone_warning(experiment_dir)
        if stale:
            logger.warning(stale)

    with _decorated_reward_cfg(adapter, reward_cfg_file, p, found.track) as (env_reward_cfg_file, commit):
        game_spec = adapter.build_game_spec(
            found.name,
            experiment_dir,
            weights_file,
            env_reward_cfg_file,
            p,
            found.track,
        )
        try:
            train_rl(
                game=dataclasses.replace(game_spec, reward_config_file=reward_cfg_file, before_first_write=commit),
                config=RunConfig.from_training_params(p),
                probe=adapter.build_probe(p),
                warmup=adapter.build_warmup(p),
                no_interrupt=args.no_interrupt,
                re_initialize=args.re_initialize,
            )
        except DiscardError as exc:
            raise SystemExit(str(exc)) from exc
        commit()


def _restore_discarded(adapter, args: argparse.Namespace) -> None:
    """``--restore-discarded``: swap a discarded set back into the experiment."""
    experiment_dir = _find(adapter, args, must_exist=True, read_settings=False).path
    weights_file = os.path.join(experiment_dir, "policy_weights.yaml")
    sets = discarded_sets(weights_file)
    if not sets:
        raise SystemExit(
            f"No discarded/ sets in {experiment_dir}. For a grid-search combination, pass its directory "
            "or <base_name>/<params>."
        )
    if not args.restore_discarded:
        raise SystemExit(f"Sets in {os.path.join(experiment_dir, 'discarded')}: {', '.join(sets)}")
    try:
        previous = restore_discarded(weights_file, args.restore_discarded)
    except DiscardError as exc:
        raise SystemExit(str(exc)) from exc
    logger.info("Restored %s into %s", args.restore_discarded, experiment_dir)
    if previous is not None:
        logger.info("The policy that was there is now in %s", previous)


# ======================================================================
# SC2 evaluation entry point
# ======================================================================


def _run_eval_sc2(args: argparse.Namespace) -> None:
    try:
        from games.sc2.eval import eval_sc2

        eval_sc2(args.experiment, args)
    except ImportError as exc:
        raise SystemExit(
            f"Cannot import SC2 eval dependencies: {exc}\nInstall pysc2 with:  poetry install --with sc2"
        ) from exc


def _run_eval_atari(args: argparse.Namespace) -> None:
    from games.atari.eval import eval_atari

    eval_atari(args.experiment, args)


# ======================================================================
# SC2 play entry point
# ======================================================================


def _run_play_sc2(args: argparse.Namespace) -> None:
    try:
        from games.sc2.play import play_sc2

        play_sc2(args.experiment, args)
    except ImportError as exc:
        raise SystemExit(
            f"Cannot import SC2 play dependencies: {exc}\nInstall pysc2 with:  poetry install --with sc2"
        ) from exc


# ======================================================================
# SC2 behaviour-cloning entry point
# ======================================================================


def _run_bc(adapter, args: argparse.Namespace) -> None:
    """Game-agnostic behaviour-cloning entry point.

    Drives the framework BC orchestrator (:func:`framework.bc.run`) via the
    game's :class:`framework.bc.BCAdapter`.  Games without a BC adapter wired
    on their :class:`GameAdapter` raise a clean error here.
    """
    bc_adapter = getattr(adapter, "bc", None)
    if bc_adapter is None:
        raise SystemExit(
            f"--bc is not supported for --game {args.game}: no BCAdapter wired on "
            f"the game adapter.  See framework/bc.py for the integration contract."
        )

    from framework.bc import run as bc_run

    found = _find(adapter, args)
    experiment_dir = found.path
    weights_file = f"{experiment_dir}/policy_weights.yaml"
    # Refuse before a file is written.
    try:
        check_movable(weights_file)  # the saved policy is moved aside before BC saves
    except DiscardError as exc:
        raise SystemExit(str(exc)) from exc
    sc2_target = None
    if adapter.name == "sc2":
        sc2_target = _sc2_bc_target(adapter, args, experiment_dir, found.params)
    elif found.params is not None and not args.re_initialize:
        target = getattr(args, "bc_target", None) or found.params.get("bc_target")
        _check_bc_target(adapter, args, experiment_dir, found.params, target)
    # Some games (e.g. TMNF) build an env during BC and need reward_config.yaml too.
    p, reward_cfg_file = _open_experiment(adapter, found, reward_required=False)

    obs_spec = _build_bc_obs_spec(args.game, p, found.track)

    # CLI flags override config; config overrides BCAdapter default.
    replay_dir = getattr(args, "replay_dir", None) or p.get("bc_replay_dir")
    race = getattr(args, "bc_race", None) or p.get("bc_race", "any")
    target = sc2_target or getattr(args, "bc_target", None) or p.get("bc_target", bc_adapter.default_target)

    # SC2-specific: --bc-player overrides bc_player_id in the training params
    # the BCAdapter will read.  Other games can ignore the key.
    if getattr(args, "bc_player", None):
        p = dict(p, bc_player_id=args.bc_player)

    # Pass the resolved experiment directory through so adapters that build
    # an env during BC (e.g. TMNF) can find reward_config.yaml on disk.
    p = dict(p, _bc_experiment_dir=experiment_dir)

    # With reward config keys to add (TMNF), the env reads a staged copy until BC saves.
    stage = (
        _decorated_reward_cfg(adapter, reward_cfg_file, p, found.track)
        if os.path.exists(reward_cfg_file)
        else contextlib.nullcontext((None, lambda: None))
    )
    try:
        with stage as (env_reward_cfg_file, commit):

            def _before_save() -> None:
                commit()
                # BC writes where the saved policy is, so that one is moved aside first.
                moved = discard_saved_policy(weights_file)
                if moved:
                    logger.warning(
                        "--bc: the saved policy of %s was moved to %s (restore with --restore-discarded %s)",
                        experiment_dir,
                        moved,
                        os.path.basename(moved),
                    )

            bc_run(
                bc_adapter,
                replay_dir,
                experiment_dir,
                obs_spec=obs_spec,
                target=target,
                training_params=dict(p, _bc_reward_config=env_reward_cfg_file),
                race=race,
                max_replays=p.get("bc_max_replays"),
                before_save=_before_save,
            )
            commit()
    except DiscardError as exc:
        raise SystemExit(str(exc)) from exc
    except ValueError as exc:
        # Adapter/orchestrator validation errors (missing --replay-dir,
        # unsupported target, empty replay directory, race filter dropped
        # all replays, ...) should exit cleanly with the message rather
        # than dump a traceback at the user.
        raise SystemExit(str(exc)) from exc
    except ImportError as exc:
        # Optional game-specific deps (pysc2 for SC2, tmnf group for TMNF,
        # etc.) are imported lazily inside the adapter; surface a clean
        # install hint instead of a raw traceback.
        raise SystemExit(
            f"Cannot import {args.game} BC dependencies: {exc}\n"
            f"Install the {args.game} dependencies with:  poetry install --with {args.game}"
        ) from exc
    logger.info(
        "BC complete — run 'python main.py %s --game %s' to fine-tune from pre-trained weights.",
        args.experiment,
        args.game,
    )


def _check_bc_target(adapter, args, experiment_dir: str, p: dict, target: str | None) -> None:
    """Refuse to clone over the saved policy of another policy type found by name or path.

    An experiment of the master config's policy_type takes any target, as before.
    """
    from grid_search import _BC_COMPATIBLE_POLICY_TYPES

    weights = [os.path.join(experiment_dir, f"policy_weights.{ext}") for ext in ("yaml", "npz")]
    if not any(os.path.exists(w) for w in weights):
        return
    with open(os.path.join(adapter.config_dir, "training_params.yaml")) as f:
        master_policy = yaml.safe_load(f).get("policy_type", "hill_climbing")
    policy_type = p.get("policy_type", "hill_climbing")
    target = target or adapter.bc.default_target
    if policy_type == master_policy or policy_type in _BC_COMPATIBLE_POLICY_TYPES.get(target, {target}):
        return
    raise SystemExit(
        f"--bc would write a {target!r} policy over the {policy_type!r} one in {experiment_dir}. Pass "
        "--re-initialize to move it into discarded/ first, --bc-target, or another experiment name."
    )


def _sc2_bc_target(adapter, args, experiment_dir: str, p: dict | None) -> str:
    """The SC2 clone target, refused unless the experiment's own ``policy_type`` can load it (issue #645).

    *p* is None for a new experiment, which gets the master config.  Writes nothing.
    """
    from grid_search import _BC_COMPATIBLE_POLICY_TYPES

    params_file = os.path.join(experiment_dir, "training_params.yaml")
    if p is None:
        params_file = os.path.join(adapter.config_dir, "training_params.yaml")
        with open(params_file) as f:
            p = yaml.safe_load(f)
    policy_type = p.get("policy_type", "sc2_genetic")
    flag = getattr(args, "bc_target", None)
    target = flag or p.get("bc_target") or policy_type
    if target not in adapter.bc.supported_targets:
        if target != policy_type:
            return target  # framework.bc.run refuses an unknown target by name
        raise SystemExit(
            f"--bc cannot clone into policy_type {policy_type!r} ({params_file}). Set policy_type to one of "
            f"{', '.join(adapter.bc.supported_targets)}."
        )
    if policy_type in _BC_COMPATIBLE_POLICY_TYPES[target]:
        return target
    source = "--bc-target" if flag else f"bc_target in {params_file}"
    usable = [t for t in adapter.bc.supported_targets if policy_type in _BC_COMPATIBLE_POLICY_TYPES[t]]
    other = (
        f"leave bc_target empty in that file, or set it to {' or '.join(usable)}"
        if usable
        else "use a policy_type that behaviour cloning supports"
    )
    raise SystemExit(
        f"--bc would write a {target!r} policy, which the {policy_type!r} run in {experiment_dir} cannot load "
        f"(the target is from {source}). To clone into {target!r}, set policy_type: {target} in {params_file}; "
        f"else {other}."
    )


def _build_bc_obs_spec(game: str, training_params: dict, track: str | None = None):
    """Build the active observation spec for a BC run.

    Each game decides its own obs_spec wiring.  The CLI asks the game
    module directly; new games add a branch here when they wire a BCAdapter.
    """
    if game == "sc2":
        from games.sc2.adapter import _get_obs_spec

        map_name = track or training_params.get("map_name", "MoveToBeacon")
        preset = training_params.get("obs_spec_preset")
        enable_belief = training_params.get("enable_belief", False)
        return _get_obs_spec(map_name, preset, enable_belief)

    if game == "tmnf":
        from games.tmnf.obs_spec import build_tmnf_obs_spec_from_steps, lookahead_steps_from_params

        n_lidar_rays = training_params.get("n_lidar_rays", 0)
        return build_tmnf_obs_spec_from_steps(lookahead_steps_from_params(training_params)).with_lidar(n_lidar_rays)

    raise SystemExit(
        f"BC obs_spec for --game {game} is not wired into main.py yet.  See _build_bc_obs_spec in main.py."
    )


if __name__ == "__main__":
    main()
