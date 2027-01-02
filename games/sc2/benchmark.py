"""SC2 minigame benchmark: score champions headless and compare with published results.

Usage::

    python -m games.sc2.benchmark score <experiment_dir>... [--episodes 100]
    python -m games.sc2.benchmark score <experiment_dir> --seeds 100 --out episodes.jsonl [--verify 3]
    python -m games.sc2.benchmark report <root>... [--output table.md]

``score`` plays the saved champion of each experiment directory (no weight
updates, no rendering, not real-time) on fresh, unseeded episodes and writes
``results/benchmark_score.json``.  With ``--seeds`` it instead plays the fixed
episode seeds ``--seed-start .. --seed-start + N - 1`` and writes one JSON line
per episode to ``--out``; compare two such files with
``python -m framework.compare_eval``.  ``report`` collects the unseeded score
files and prints the best run per map and policy next to the published scores
in ``config/benchmark_references.yaml``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import statistics
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import yaml

from framework.obs_fingerprint import fingerprint_path
from framework.policies import start_evaluation
from framework.training import _mean_weights_path
from framework.version import code_version

logger = logging.getLogger(__name__)

SCORE_FILE = "benchmark_score.json"
# --eval-model mean writes here, so ``report`` never mistakes it for the champion.
MEAN_SCORE_FILE = "benchmark_score_mean.json"
# First seed of --seeds.  Fixed: files made with the default are comparable.
DEFAULT_SEED_START = 100_000
# PySC2 sends the seed as an unsigned 32-bit integer.
_SEED_LIMIT = 2**31
EPISODE_SEEDING = 2  # 1: no seed-dependent extra restarts (before issue #734)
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


def play_episode(env, policy, on_action: Callable | None = None) -> float:
    """Play one episode as the training loop does and return the raw PySC2 score.

    *on_action* is called with every action sent to the env, the warm-up included.
    """
    from games.sc2.actions import WARMUP_ACTION

    def _step(action):
        if on_action is not None:
            on_action(action)
        return env.step(action)

    obs, _ = env.reset()
    # Same one-step warm-up as training (SC2Adapter.build_warmup).
    obs, _, terminated, truncated, info = _step(WARMUP_ACTION)
    policy.on_episode_start(info=info)
    while not (terminated or truncated):
        action = policy(obs)
        next_obs, reward, terminated, truncated, info = _step(action)
        policy.update(obs, action, reward, next_obs, terminated or truncated, info=info)
        obs = next_obs
    if hasattr(policy, "on_episode_end"):  # not on SC2MultiHeadLinearPolicy
        policy.on_episode_end()
    return float(info["score"])


def _load_champion(weights_file: str, training_params: dict, record_file: str | None = None):
    from games.sc2.play import _load_champion_policy

    extra = {} if record_file in (None, weights_file) else {"record_file": record_file}
    return _load_champion_policy(weights_file, training_params["map_name"], training_params, **extra)


def env_settings(params: dict, champion_file: str | Path) -> dict:
    """The ``make_env`` arguments of a saved policy.

    Every tool that plays one builds its env from these: the experiment's
    ``training_params``, and from the record of *champion_file* the observation
    the policy was trained with.
    """
    from games.sc2.play import champion_own_units_on_top

    return {**_training_settings(params), "own_units_on_top": champion_own_units_on_top(str(champion_file))}


def _training_settings(params: dict) -> dict:
    """The ``make_env`` arguments that the experiment's ``training_params`` give."""
    return {
        "map_name": params["map_name"],
        "max_episode_time_s": params.get("in_game_episode_s", 600.0),
        "step_mul": params.get("step_mul", 8),
        "screen_size": params.get("screen_size", 64),
        "minimap_size": params.get("minimap_size", 64),
        "agent_race": params.get("agent_race", "random"),
        "obs_spec_preset": params.get("obs_spec_preset"),
        "spread_line_params": params.get("spread_line_params"),
        "enable_belief": bool(params.get("enable_belief", False)),
        "max_apm": params.get("max_apm"),
        "apm_burst_s": params.get("apm_burst_s", 2.0),
    }


def _load_training_params(experiment_dir: Path) -> dict:
    with open(experiment_dir / "training_params.yaml") as f:
        return yaml.safe_load(f)


def _weights_files(experiment_dir: Path, model: str) -> tuple[Path, Path]:
    """``(champion_file, file_to_load)`` for ``--eval-model`` *model*."""
    champion = experiment_dir / "policy_weights.yaml"
    load = Path(_mean_weights_path(str(champion))) if model == "mean" else champion
    if not load.exists():
        what = "search-mean" if model == "mean" else "champion"
        raise SystemExit(f"No {what} weights in {experiment_dir} ({load.name})")
    return champion, load


def score_experiment(experiment_dir: str | Path, episodes: int, model: str = "final") -> dict:
    """Score the policy in *experiment_dir* over *episodes* fresh (unseeded) episodes."""
    from games.sc2.env import make_env

    experiment_dir = Path(experiment_dir)
    champion_file, weights_file = _weights_files(experiment_dir, model)
    params = _load_training_params(experiment_dir)

    policy = _load_champion(str(weights_file), params, record_file=str(champion_file))
    action_note = start_evaluation(policy)
    if action_note:
        logger.info("actions: %s", action_note)
    env = make_env(experiment_dir=str(experiment_dir), **env_settings(params, champion_file))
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
        **({"model": model} if model != "final" else {}),
        **({"action_selection": action_note} if action_note else {}),
        "training_episodes": training_episodes(experiment_dir, params),
        "configured_episodes": configured_episodes(params),
        "code_version": code_version(),
        **summarise(scores),
        "scores": scores,
    }
    out = experiment_dir / "results" / (MEAN_SCORE_FILE if model == "mean" else SCORE_FILE)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    logger.info("mean=%.2f std=%.2f n=%d -> %s", result["mean"], result["std"], episodes, out)
    return result


# ---------------------------------------------------------------------------
# seeded score
# ---------------------------------------------------------------------------


def score_settings(params: dict) -> dict:
    """Everything besides the weights and the seed that can change an episode's score."""
    from games.sc2.actions import resolve_fn_subset

    settings = _training_settings(params)
    settings["fn_subset"] = list(resolve_fn_subset((params.get("policy_params") or {}).get("fn_subset")))
    # Which episode a seed means; bump when set_episode_seed changes, so that
    # compare_eval refuses to pair files that played different episodes.
    settings["episode_seeding"] = EPISODE_SEEDING
    return settings


def _snapshot_weights(weights_file: Path, record_file: Path, into: Path) -> tuple[Path, Path, str]:
    """Copy the policy's files into *into*, so what is hashed is what is played.

    A live run overwrites its weights.  Returns the copied weights file, the
    copied record file name and the SHA-256 of the policy: of the weights file
    alone, or of it and its ``.npz`` companions (Q-table, CNN) when it has any.
    """
    copy = into / weights_file.name
    shutil.copyfile(weights_file, copy)
    files = [copy]
    for suffix in ("_qtable.npz", ".npz"):
        companion = weights_file.with_name(weights_file.stem + suffix)
        if companion.exists():
            files.append(Path(shutil.copyfile(companion, into / companion.name)))
    sidecar = Path(fingerprint_path(str(record_file)))
    if sidecar.exists():
        shutil.copyfile(sidecar, into / sidecar.name)
    if len(files) == 1:
        digest = hashlib.sha256(copy.read_bytes())
    else:
        digest = hashlib.sha256()
        for path in files:
            data = path.read_bytes()
            digest.update(f"{path.name}:{len(data)}:".encode())
            digest.update(data)
    return copy, into / record_file.name, digest.hexdigest()


def _seed_policy(policy, seed: int) -> None:
    """Make the policy's own random choices and carried state depend on *seed* only.

    Some champions sample their actions (``sc2_lstm``, ``sc2_reinforce``), and a
    Q-table policy picks at random in an unseen state.
    """
    np.random.seed(seed % 2**32)
    if isinstance(getattr(policy, "_rng", None), np.random.Generator):
        policy._rng = np.random.default_rng((seed, 1))
    # sc2_lstm with reset_on_episode false would carry memory between seeds.
    reset_hidden = getattr(policy, "_reset_hidden_state", None)
    if callable(reset_hidden):
        reset_hidden()


def play_seeded_episode(env, policy, seed: int) -> dict:
    """Play the episode of *seed*: its score, env steps and a hash of the actions."""
    digest = hashlib.sha256()
    steps = 0

    def _record(action) -> None:
        nonlocal steps
        steps += 1
        digest.update(np.asarray(action, dtype=np.float32).tobytes())

    _seed_policy(policy, seed)
    env.set_episode_seed(seed, 0)
    score = play_episode(env, policy, on_action=_record)
    return {"seed": seed, "score": score, "steps": steps, "action_hash": digest.hexdigest()[:16]}


def score_seeded(
    experiment_dir: str | Path,
    seeds: range,
    out: str | Path,
    model: str = "final",
    verify: int = 0,
) -> dict:
    """Play one episode per seed in *seeds* and write one JSON line each to *out*.

    Rows are written as they are played, to ``<out>.partial``; it becomes *out*
    only when every seed was played and, with *verify*, the first *verify*
    seeds replayed to the same score, steps and actions.  Neither file is ever
    overwritten.
    """
    from games.sc2.env import make_env

    experiment_dir = Path(experiment_dir)
    out = Path(out)
    partial = out.with_name(out.name + ".partial")
    for path in (out, partial):
        if path.exists():
            raise SystemExit(f"{path} exists; choose another --out (nothing is overwritten)")
    champion_file, weights_file = _weights_files(experiment_dir, model)
    params = _load_training_params(experiment_dir)
    settings = score_settings(params)

    with tempfile.TemporaryDirectory() as tmp:
        copy, record, policy_sha = _snapshot_weights(weights_file, champion_file, Path(tmp))
        policy = _load_champion(str(copy), params, record_file=str(record))
        action_note = start_evaluation(policy)
    if action_note:
        logger.info("actions: %s", action_note)
    common = {
        "game": "sc2",
        "run": experiment_dir.name,
        "map_name": params["map_name"],
        "policy_type": params.get("policy_type", "sc2_genetic"),
        "model": model,
        "policy_sha256": policy_sha,
        **({"action_selection": action_note} if action_note else {}),
        "code_version": code_version(),
        "settings": settings,
    }

    arguments = env_settings(params, champion_file)
    common["own_units_on_top"] = arguments["own_units_on_top"]
    env = make_env(experiment_dir=str(experiment_dir), **arguments)
    scores: list[float] = []  # bounded by len(seeds)
    first_rows: list[dict] = []  # bounded by `verify`
    try:
        env.check_episode_seed_support()
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(partial, "x", encoding="utf-8") as f:
            for i, seed in enumerate(seeds):
                row = play_seeded_episode(env, policy, seed)
                f.write(json.dumps({**row, **common}) + "\n")
                f.flush()
                scores.append(row["score"])
                if len(first_rows) < verify:
                    first_rows.append(row)
                logger.info("episode %d/%d seed=%d score=%.1f", i + 1, len(seeds), seed, row["score"])

        differences = []  # bounded by `verify`
        for expected in first_rows:
            again = play_seeded_episode(env, policy, expected["seed"])
            changed = [
                f"{k} {expected[k]} -> {again[k]}" for k in ("score", "steps", "action_hash") if again[k] != expected[k]
            ]
            if changed:
                differences.append(f"seed {expected['seed']}: {', '.join(changed)}")
            logger.info("verify seed=%d %s", expected["seed"], "DIFFERS" if changed else "same")
        if differences:
            raise SystemExit(
                f"Replay does not match, so these episodes are not reproducible (rows left in {partial}):\n  "
                + "\n  ".join(differences)
            )
    finally:
        env.close()

    if out.exists():
        raise SystemExit(f"{out} appeared while scoring; rows left in {partial}")
    os.rename(partial, out)
    result = summarise(scores)
    logger.info("mean=%.2f std=%.2f n=%d (seeded) -> %s", result["mean"], result["std"], len(scores), out)
    return {**result, **common, "verified": len(first_rows)}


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
    score = sub.add_parser("score", help="score saved champions on fresh or seeded episodes")
    score.add_argument("experiment_dirs", nargs="+")
    score.add_argument("--episodes", type=int, help=f"unseeded episodes (default {MIN_SCORE_EPISODES})")
    score.add_argument(
        "--eval-model",
        choices=("final", "mean"),
        default="final",
        help="final (default): the saved champion; mean: the search mean, policy_weights_mean.yaml",
    )
    score.add_argument("--seeds", type=int, metavar="N", help="play N fixed episode seeds instead")
    score.add_argument("--seed-start", type=int, help=f"first seed (default {DEFAULT_SEED_START})")
    score.add_argument("--out", help="per-episode JSON lines file of --seeds; never overwritten")
    score.add_argument("--verify", type=int, metavar="K", help="replay the first K seeds and fail on any difference")
    report = sub.add_parser("report", help="tabulate scores against published results")
    report.add_argument("roots", nargs="+")
    report.add_argument("--output", help="also write the table to this file")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.command == "score" and args.seeds is not None:
        _main_seeded(parser, args)
    elif args.command == "score":
        for flag in ("seed_start", "out", "verify"):
            if getattr(args, flag) is not None:
                parser.error(f"--{flag.replace('_', '-')} needs --seeds")
        episodes = MIN_SCORE_EPISODES if args.episodes is None else args.episodes
        if episodes < 1:
            parser.error("--episodes must be >= 1")
        failed = []  # bounded by the number of directories given
        for experiment_dir in args.experiment_dirs:
            try:
                score_experiment(experiment_dir, episodes, model=args.eval_model)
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


def _main_seeded(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    start = DEFAULT_SEED_START if args.seed_start is None else args.seed_start
    if args.episodes is not None:
        parser.error("--episodes is for unseeded scoring; --seeds N already says how many")
    if args.seeds < 1:
        parser.error("--seeds must be >= 1")
    if start < 0 or start + args.seeds > _SEED_LIMIT:
        parser.error(f"seeds must lie in 0..{_SEED_LIMIT - 1}")
    if not args.out:
        parser.error("--seeds needs --out")
    if len(args.experiment_dirs) != 1:
        parser.error("--seeds takes one experiment directory: one --out file holds one policy")
    verify = args.verify or 0
    if args.verify is not None and not 1 <= args.verify <= args.seeds:
        parser.error("--verify must be between 1 and --seeds")
    score_seeded(args.experiment_dirs[0], range(start, start + args.seeds), args.out, args.eval_model, verify)


if __name__ == "__main__":
    main()
