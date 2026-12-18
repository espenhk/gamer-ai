#!/usr/bin/env python
"""Re-generate analytics for one or more completed experiments.

Each experiment folder must contain ``results/experiment_data.json``.

Usage
-----
Regenerate plots and ``results.md`` for a single experiment::

    python redo_analytics.py experiments/a03_centerline/my_experiment

Regenerate individual results for several experiments and produce a
combined summary report (same format as a grid-search summary)::

    python redo_analytics.py experiments/a03/exp1 experiments/a03/exp2 \\
        --summary-name my_summary

Only write the combined summary without re-running individual plots::

    python redo_analytics.py experiments/a03/exp1 experiments/a03/exp2 \\
        --summary-name combined --no-individual

Only write the summary (skip individual plots, works for a single experiment too)::

    python redo_analytics.py experiments/a03/exp1 experiments/a03/exp2 \\
        --summary-only

Always write a combined summary even for a single experiment::

    python redo_analytics.py experiments/a03/exp1 \\
        --summary-name single_summary
"""

from __future__ import annotations

import argparse
import logging
import os
from typing import TYPE_CHECKING

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from framework.analytics import ExperimentData


# ---------------------------------------------------------------------------
# Game detection
# ---------------------------------------------------------------------------

# ``map_name`` is deliberately NOT here: several games (gym_classic, atari, minerl)
# use it, so it cannot identify SC2 on its own.
_SC2_KEYS = {"agent_race", "step_mul", "screen_size"}
_GAME_ALIASES = {
    "assetto_corsa": "assetto",
    "assetto-corsa": "assetto",
}
_ANALYTICS_MODULES = {
    "assetto": "assetto_corsa",
}


def _normalize_game_name(game: str | None) -> str:
    if game is None:
        return ""
    game = str(game).strip().lower()
    game = _GAME_ALIASES.get(game, game)
    return game


def _game_from_path(path: str | None) -> str:
    """Return the game named by the ``experiments/<game>/...`` path component, or ``""``.

    Current adapters all write ``experiments/<game_dir>/<policy>/<track>/<name>``.
    Older TMNF layouts (``experiments/<track>/<name>``) have no game component and
    return ``""``; older SC2 layouts used ``experiments/sc2_<map>/<name>``.
    """
    if not path:
        return ""
    from framework.game_adapter import GAME_ADAPTERS

    parts = [p for p in os.path.normpath(os.path.abspath(path)).split(os.sep) if p]
    if "experiments" not in parts:
        return ""
    idx = len(parts) - 1 - parts[::-1].index("experiments")  # innermost "experiments"
    if idx + 1 >= len(parts):
        return ""
    comp = _normalize_game_name(parts[idx + 1])
    if comp in GAME_ADAPTERS:
        return comp
    if comp.startswith("sc2_"):
        return "sc2"
    return ""


def _detect_game(training_params: dict, experiment_dir: str | None = None, weights_file: str | None = None) -> str:
    """Infer the game; defaults to 'tmnf'.

    Order: explicit ``game`` key in the saved params → the ``experiments/<game>/``
    component of the experiment dir (or of the recorded weights path, which
    survives the dir being moved) → SC2-only key sniffing → ``tmnf``.
    """
    game = _normalize_game_name(training_params.get("game", ""))
    if game:
        return game
    for path in (experiment_dir, weights_file):
        game = _game_from_path(path)
        if game:
            return game
    if _SC2_KEYS & set(training_params):
        return "sc2"
    return "tmnf"


# ---------------------------------------------------------------------------
# Analytics module loader
# ---------------------------------------------------------------------------


def _load_analytics_fns(game: str):
    """Return ``(save_experiment_results, save_grid_summary)`` for *game*.

    Falls back to the framework-level ``save_grid_summary`` when the
    game-specific module does not export one.
    """
    save_exp = save_grid = None
    game = _normalize_game_name(game)
    module_game = _ANALYTICS_MODULES.get(game, game)
    try:
        mod = __import__(
            f"games.{module_game}.analytics",
            fromlist=["save_experiment_results", "save_grid_summary"],
        )
        save_exp = getattr(mod, "save_experiment_results", None)
        save_grid = getattr(mod, "save_grid_summary", None)
    except ImportError:
        pass

    if save_exp is None:
        from games.tmnf.analytics import save_experiment_results as _fn

        save_exp = _fn

    if save_grid is None:
        from framework.analytics import save_grid_summary as _fn

        save_grid = _fn

    return save_exp, save_grid


# ---------------------------------------------------------------------------
# Core function (importable for testing)
# ---------------------------------------------------------------------------


def _normalize_paths(data: "ExperimentData", experiment_dir: str) -> None:
    """Remap stored path fields to local copies when the stored path is missing."""
    for attr, filename in (
        ("weights_file", "policy_weights.yaml"),
        ("reward_config_file", "reward_config.yaml"),
    ):
        stored = getattr(data, attr)
        if stored and not os.path.exists(stored):
            candidate = os.path.join(experiment_dir, filename)
            if os.path.exists(candidate):
                setattr(data, attr, candidate)
                logger.debug("Remapped %s → %s", attr, candidate)


def redo_analytics(
    experiment_dirs: list[str],
    game: str | None = None,
    summary_name: str | None = None,
    summary_dir: str | None = None,
    no_individual: bool = False,
    summary_only: bool = False,
) -> None:
    """Re-generate analytics for one or more completed experiments.

    Parameters
    ----------
    experiment_dirs:
        Paths to experiment folders; each must contain
        ``results/experiment_data.json``.
    game:
        Game identifier (``'tmnf'``, ``'sc2'``, ``'torcs'`` …).  Auto-detected
        from the first successfully loaded experiment's ``training_params`` when
        *None*.
    summary_name:
        Base name for the combined summary.  When *None* and multiple
        experiments are given, defaults to ``'combined'``.  Pass any non-None
        value to force a summary even for a single experiment.
    summary_dir:
        Explicit output directory for the combined summary.  When *None*,
        inferred as ``<common-parent>/<summary_name>__summary/``.
    no_individual:
        Skip regenerating individual experiment results; only write the
        combined summary (requires *summary_name* or multiple experiments).
    summary_only:
        Skip individual experiment results and write only the summary.
        Implies *no_individual* and forces a summary even for a single
        experiment (using the experiment name as the summary name when
        *summary_name* is not given).
    """
    if summary_only:
        no_individual = True
    from framework.analytics import infer_varied_summary_keys, load_experiment_data

    effective_game: str | None = game
    save_experiment_results = None
    # Slimmed records accumulate for summary; probe/cold-start data and all
    # per-sim bulk fields (trace, weights, time-series) are stripped so peak
    # memory per record is small regardless of how long the run was.
    summary_runs: list[tuple[str, "ExperimentData"]] = []
    successful_dirs: list[str] = []

    for d in experiment_dirs:
        try:
            data = load_experiment_data(d)
        except FileNotFoundError:
            logger.error("No experiment_data.json found in %s/results/ — skipping.", d)
            continue

        if effective_game is None:
            effective_game = _detect_game(data.training_params, d, getattr(data, "weights_file", None))
            logger.info("Auto-detected game: %s", effective_game)

        if save_experiment_results is None:
            save_experiment_results, _ = _load_analytics_fns(effective_game)

        _normalize_paths(data, d)

        best = max((s.reward for s in data.greedy_sims), default=float("-inf"))
        logger.info("  Loaded %-50s  best_reward=%+.1f", data.experiment_name, best)
        successful_dirs.append(d)

        # Extract summary record before any heavy processing so it's always
        # collected even when no_individual=True.
        summary_runs.append((data.experiment_name, data.slim_for_summary()))

        if not no_individual:
            results_dir = os.path.join(d, "results")
            logger.info("Regenerating %s → %s/", data.experiment_name, results_dir)
            save_experiment_results(data, results_dir)

        del data  # release full data before loading the next experiment

    if not successful_dirs:
        logger.error("No experiment data loaded — nothing to do.")
        return

    effective_game = effective_game or "tmnf"

    do_summary = len(successful_dirs) > 1 or summary_name is not None or summary_only
    if not do_summary:
        if no_individual:
            raise ValueError(
                "--no-individual was set but no summary will be written: "
                "pass --summary-name or provide multiple experiments."
            )
        return

    _, save_grid_summary = _load_analytics_fns(effective_game)

    name = summary_name or (summary_runs[0][0] if summary_only and len(summary_runs) == 1 else "combined")
    if summary_dir is None:
        parent = os.path.commonpath(successful_dirs)
        summary_dir = os.path.join(parent, f"{name}__summary")

    varied_keys = infer_varied_summary_keys(summary_runs)

    logger.info("Writing summary (%d experiment(s)) → %s/summary.md", len(summary_runs), summary_dir)
    save_grid_summary(summary_runs, varied_keys, summary_dir, name)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    from framework.game_adapter import GAME_ADAPTERS

    parser = argparse.ArgumentParser(
        description="Re-generate analytics for one or more completed experiments.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "experiment_dirs",
        nargs="+",
        metavar="DIR",
        help="Path(s) to experiment folder(s) containing results/experiment_data.json",
    )
    parser.add_argument(
        "--game",
        default=None,
        choices=sorted(GAME_ADAPTERS),
        help=(
            "Game analytics module to use. "
            "Auto-detected from training_params when not given "
            "(uses training_params['game'] when available, "
            "otherwise the experiments/<game>/ path component, then SC2 keys such as 'agent_race')."
        ),
    )
    parser.add_argument(
        "--summary-name",
        default=None,
        metavar="NAME",
        help=(
            "Base name for the combined summary report. "
            "If given, a summary is written even for a single experiment. "
            "Defaults to 'combined' when multiple experiments are provided."
        ),
    )
    parser.add_argument(
        "--summary-dir",
        default=None,
        metavar="PATH",
        help=("Output directory for the combined summary. Defaults to <common-parent>/<summary-name>__summary/"),
    )
    parser.add_argument(
        "--no-individual",
        action="store_true",
        help="Skip regenerating individual experiment results; only write the combined summary.",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help=(
            "Skip individual experiment results and write only the summary. "
            "Implies --no-individual and forces a summary even for a single experiment."
        ),
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    redo_analytics(
        experiment_dirs=args.experiment_dirs,
        game=args.game,
        summary_name=args.summary_name,
        summary_only=args.summary_only,
        summary_dir=args.summary_dir,
        no_individual=args.no_individual,
    )


if __name__ == "__main__":
    main()
