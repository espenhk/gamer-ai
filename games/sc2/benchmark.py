"""SC2 minigame benchmark: score champions headless and compare with published results.

Usage::

    python -m games.sc2.benchmark score <experiment_dir>... [--episodes 100]
    python -m games.sc2.benchmark report <root>... [--output table.md]

``score`` plays the saved champion of each experiment directory (no weight
updates, no rendering, not real-time) and writes
``results/benchmark_score.json``.  ``report`` collects those files and prints
the best run per map and policy next to the published scores in
``config/benchmark_references.yaml``.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
from pathlib import Path

import yaml

from framework.policies import start_evaluation
from framework.version import code_version

logger = logging.getLogger(__name__)

SCORE_FILE = "benchmark_score.json"
REFERENCES_FILE = Path(__file__).parent / "config" / "benchmark_references.yaml"

# A result is "preliminary" below either bound.  2,000 is the cheapest cell of
# gs_minigame_benchmark.yaml; 100 is the episode count Reaver reports means over.
MIN_TRAINING_EPISODES = 2000
MIN_SCORE_EPISODES = 100


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------


def training_episodes(experiment_dir: Path, training_params: dict) -> int | None:
    """Training episodes spent on the champion, or None if unknown.

    Counted from generations actually run, not the configured ``n_sims``: the
    long-run harness's ``run_progress.json`` if present, else the latest
    invocation's ``experiment_data.json``.
    """
    progress_file = experiment_dir / "run_progress.json"  # scripts/long_run.py, all chunks
    data_file = experiment_dir / "results" / "experiment_data.json"
    if progress_file.exists():
        with open(progress_file) as f:
            generations = int(json.load(f).get("iterations_done") or 0)
    elif data_file.exists():
        with open(data_file) as f:
            generations = len(json.load(f).get("greedy_sims") or [])
    else:
        return None
    params = {**training_params, **(training_params.get("policy_params") or {})}
    population = params.get("population_size")
    if not generations or population is None:
        return None
    return generations * int(population) * int(params.get("eval_episodes", 1))


def configured_episodes(training_params: dict) -> int | None:
    """Episodes the run is configured to train for, or None if unknown."""
    params = {**training_params, **(training_params.get("policy_params") or {})}
    n_sims, population = params.get("n_sims"), params.get("population_size")
    if n_sims is None or population is None:
        return None
    return int(n_sims) * int(population) * int(params.get("eval_episodes", 1))


def summarise(scores: list[float]) -> dict:
    """Mean, standard deviation and range of raw episode scores."""
    return {
        "episodes": len(scores),
        "mean": statistics.fmean(scores),
        "std": statistics.pstdev(scores),
        "min": min(scores),
        "max": max(scores),
    }


def play_episode(env, policy) -> float:
    """Play one episode as the training loop does and return the raw PySC2 score."""
    from games.sc2.actions import WARMUP_ACTION

    obs, _ = env.reset()
    # Same one-step warm-up as training (SC2Adapter.build_warmup).
    obs, _, terminated, truncated, info = env.step(WARMUP_ACTION)
    policy.on_episode_start(info=info)
    while not (terminated or truncated):
        action = policy(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        policy.update(obs, action, reward, next_obs, terminated or truncated, info=info)
        obs = next_obs
    if hasattr(policy, "on_episode_end"):  # not on SC2MultiHeadLinearPolicy
        policy.on_episode_end()
    return float(info["score"])


def _load_champion(weights_file: str, training_params: dict):
    from framework.obs_fingerprint import check_obs_fingerprint
    from games.sc2.obs_spec import get_spec
    from games.sc2.play import _load_champion_policy

    map_name = training_params["map_name"]
    preset = training_params.get("obs_spec_preset")
    enable_belief = bool(training_params.get("enable_belief", False))
    if training_params.get("policy_type") in ("sc2_genetic", "sc2_cmaes") and not enable_belief:
        from games.sc2.sc2_policies import SC2MultiHeadLinearPolicy

        # Loaded here rather than through _load_champion_policy to keep the
        # race action mask the champion was trained with.
        obs_spec = get_spec(map_name, preset=preset)
        check_obs_fingerprint(weights_file, obs_spec)
        return SC2MultiHeadLinearPolicy.load(
            weights_file,
            obs_spec,
            race=training_params.get("agent_race", "random"),
            fn_ids=(training_params.get("policy_params") or {}).get("fn_subset"),
        )
    return _load_champion_policy(weights_file, map_name, obs_spec_preset=preset, enable_belief=enable_belief)


def score_experiment(experiment_dir: str | Path, episodes: int) -> dict:
    """Score the champion in *experiment_dir* over *episodes* fresh episodes."""
    from games.sc2.env import make_env

    experiment_dir = Path(experiment_dir)
    weights_file = experiment_dir / "policy_weights.yaml"
    if not weights_file.exists():
        raise SystemExit(f"No champion weights in {experiment_dir}")
    with open(experiment_dir / "training_params.yaml") as f:
        params = yaml.safe_load(f)

    policy = _load_champion(str(weights_file), params)
    action_note = start_evaluation(policy)
    if action_note:
        logger.info("actions: %s", action_note)
    env = make_env(
        experiment_dir=str(experiment_dir),
        map_name=params["map_name"],
        max_episode_time_s=params.get("in_game_episode_s", 600.0),
        step_mul=params.get("step_mul", 8),
        screen_size=params.get("screen_size", 64),
        minimap_size=params.get("minimap_size", 64),
        agent_race=params.get("agent_race", "random"),
        obs_spec_preset=params.get("obs_spec_preset"),
        spread_line_params=params.get("spread_line_params"),
        enable_belief=bool(params.get("enable_belief", False)),
        max_apm=params.get("max_apm"),
        apm_burst_s=params.get("apm_burst_s", 2.0),
    )
    scores: list[float] = []  # bounded by `episodes`
    try:
        for i in range(episodes):
            scores.append(play_episode(env, policy))
            logger.info("episode %d/%d score=%.1f", i + 1, episodes, scores[-1])
    finally:
        env.close()

    result = {
        "map_name": params["map_name"],
        "policy_type": params.get("policy_type", "sc2_genetic"),
        "run": experiment_dir.name,
        "step_mul": params.get("step_mul", 8),
        **({"action_selection": action_note} if action_note else {}),
        "training_episodes": training_episodes(experiment_dir, params),
        "configured_episodes": configured_episodes(params),
        "code_version": code_version(),
        **summarise(scores),
        "scores": scores,
    }
    out = experiment_dir / "results" / SCORE_FILE
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    logger.info("mean=%.2f std=%.2f n=%d -> %s", result["mean"], result["std"], episodes, out)
    return result


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


def load_references(path: Path = REFERENCES_FILE) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)["sources"]


def collect_results(roots: list[str]) -> list[dict]:
    """Every ``benchmark_score.json`` under *roots*, each file read once."""
    files = sorted({p.resolve() for root in roots for p in Path(root).rglob(SCORE_FILE)})
    results = []
    for path in files:
        with open(path) as f:
            results.append(json.load(f))
    return results


def is_preliminary(result: dict) -> bool:
    trained = result.get("training_episodes")
    return trained is None or trained < MIN_TRAINING_EPISODES or result["episodes"] < MIN_SCORE_EPISODES


# A score of these without "action_selection" was not measured greedily.
_EXPLORING_POLICY_TYPES = ("sc2_neural_dqn", "neural_dqn", "epsilon_greedy", "ucb_q")


def status(result: dict, sources: dict) -> str:
    """What is known about a row's training budget and whether it beat random play."""
    trained = result.get("training_episodes")
    configured = result.get("configured_episodes")
    if is_preliminary(result):
        label = "**preliminary (under-trained or under-sampled)**"
    elif configured is None:
        label = f">= {MIN_TRAINING_EPISODES:,} training episodes"
    elif trained < configured:
        label = f"**partial budget ({trained:,} of {configured:,} episodes)**"
    else:
        label = f"configured budget ({configured:,} episodes)"
    # The measured baseline if there is one for this map, else the published one.
    for key in ("env_random", "sc2le_random"):
        random_score = sources.get(key, {}).get("scores", {}).get(result["map_name"])
        if random_score is not None:
            if result["mean"] <= random_score:
                label += "; **no usable result (at or below random)**"
            break
    if result.get("policy_type") in _EXPLORING_POLICY_TYPES and "action_selection" not in result:
        label += "; **not scored greedily (old score file): score again**"
    return label


def format_report(results: list[dict], sources: dict) -> str:
    """Markdown table of the best run per (map, policy) against *sources*."""
    best: dict[tuple[str, str], dict] = {}
    counts: dict[tuple[str, str], int] = {}
    for r in results:
        key = (r["map_name"], r["policy_type"])
        counts[key] = counts.get(key, 0) + 1
        if key not in best or r["mean"] > best[key]["mean"]:
            best[key] = r
    if not best:
        return f"No {SCORE_FILE} files found.\n"

    labels = [s["label"] for s in sources.values()]
    header = ["Map", "Policy", "Best run (of n)", "Training episodes", "Score mean ± std [min, max] (episodes)"]
    header += [*labels, "Status"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for key in sorted(best):
        r = best[key]
        trained = r.get("training_episodes")
        row = [
            r["map_name"],
            r["policy_type"],
            f"{r['run']} (of {counts[key]})",
            "unknown" if trained is None else f"{trained:,}",
            f"{r['mean']:.1f} ± {r['std']:.1f} [{r['min']:.0f}, {r['max']:.0f}] ({r['episodes']})",
        ]
        row += [f"{s['scores'][r['map_name']]:g}" if r["map_name"] in s["scores"] else "—" for s in sources.values()]
        row.append(status(r, sources))
        lines.append("| " + " | ".join(row) + " |")

    lines += ["", "Reference sources:", ""]
    lines += [f"- {s['label']}: {s['metric']}, <{s['url']}>" for s in sources.values()]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    score = sub.add_parser("score", help="score saved champions on fresh episodes")
    score.add_argument("experiment_dirs", nargs="+")
    score.add_argument("--episodes", type=int, default=MIN_SCORE_EPISODES)
    report = sub.add_parser("report", help="tabulate scores against published results")
    report.add_argument("roots", nargs="+")
    report.add_argument("--output", help="also write the table to this file")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.command == "score":
        if args.episodes < 1:
            parser.error("--episodes must be >= 1")
        failed = []  # bounded by the number of directories given
        for experiment_dir in args.experiment_dirs:
            try:
                score_experiment(experiment_dir, args.episodes)
            except (Exception, SystemExit):
                logger.exception("could not score %s; continuing", experiment_dir)
                failed.append(experiment_dir)
        if failed:
            raise SystemExit(f"{len(failed)} of {len(args.experiment_dirs)} not scored: {', '.join(failed)}")
    else:
        table = format_report(collect_results(args.roots), load_references())
        print(table, end="")
        if args.output:
            Path(args.output).write_text(table)


if __name__ == "__main__":
    main()
