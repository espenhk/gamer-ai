"""Record what a saved SC2 policy does, step by step, on fixed episode seeds.

Usage::

    python -m games.sc2.tools.record_episodes <experiment | weights.yaml> --out policy.json.gz
    python -m games.sc2.tools.record_episodes <experiment> --seeds 100003 100017 --out policy.json.gz \\
        --check champion.jsonl

SC2 saves no replay of a quickloaded game, which is how episode seeds work, so
unit positions and orders are logged from the env while it plays.  The weights
are loaded and played as ``games.sc2.benchmark score --seeds`` does, so
a recording has the same score, step count and action hash as the scored
episode; ``--check`` compares against such a file and ``--verify`` plays every
seed a second time.  The settings are read as ``--eval`` reads them, so an old
grid folder that ``score`` accepts may be refused until ``settings_format`` is
settled as the message says.  The file format is in :mod:`games.sc2.tools.recording`,
the viewer in :mod:`games.sc2.tools.build_viewer`.

Single-agent minigames only.  One game process; nothing is written into the
experiment folder unless ``--out`` names a file there.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from framework.policies import start_evaluation
from framework.training import _mean_weights_path
from framework.version import code_version
from games.sc2 import benchmark
from games.sc2.tools.recording import FORMAT, MAX_EPISODES, MAX_STEPS, MAX_UNITS, SIDES, VERSION, dumps

logger = logging.getLogger(__name__)

# The first five seeds of ``benchmark score --seeds``.
DEFAULT_SEEDS = tuple(range(benchmark.DEFAULT_SEED_START, benchmark.DEFAULT_SEED_START + 5))

# pysc2 FeatureUnit columns.
_TYPE, _ALLIANCE, _HEALTH, _X, _Y = 0, 1, 2, 12, 13
_SIDE_OF_ALLIANCE = {1: "own", 3: "neutral", 4: "enemy"}


#: Recorded as the function of a per-unit step, which has none.
_PER_UNIT = -1


class EpisodeRecorder:
    """Taps one SC2Env and collects the frames of the episode being played.

    The client offers no hook for the raw observation, so this wraps its
    ``_timestep_to_obs_info`` and the env's ``step`` on these two objects only.
    Both wrappers pass everything through unchanged.  What is kept is bounded
    by ``max_steps`` and ``max_units`` and cleared by :meth:`start`.
    """

    def __init__(self, env: Any, screen_size: int, max_steps: int = MAX_STEPS, max_units: int = MAX_UNITS) -> None:
        self._client = env._client
        self._screen_size = screen_size
        self.max_steps = max_steps
        self.max_units = max_units
        self._state: dict | None = None
        self.unit_type_ids: set[int] = set()
        self.function_ids: set[int] = set()
        self.start()

        convert = self._client._timestep_to_obs_info
        step = env.step

        def _convert(timestep, *args, **kwargs):
            flat, info = convert(timestep, *args, **kwargs)
            self._state = self._read(timestep.observation, info)
            return flat, info

        def _step(action):
            if self._state is None:
                raise RuntimeError("the recorder saw no observation; SC2Client no longer reports through the tap")
            frame = dict(self._state)
            frame.update(self._chosen(action))
            result = step(action)
            self._add_order(frame)
            return result

        self._client._timestep_to_obs_info = _convert
        env.step = _step

    def start(self) -> None:
        """Forget the previous episode."""
        self.frames: list[dict] = []  # bounded by max_steps
        self.truncated = False
        self.units_dropped = 0
        self._previous_args: list[float] = [0.0, 0.0, 0]
        self._previous_action = 0

    def finish(self) -> list[dict]:
        """The episode's frames, with the end state appended if nothing was cut."""
        if self._state is not None and not self.truncated:
            self.frames.append(dict(self._state))
        return self.frames

    def _read(self, observation: Any, info: dict) -> dict:
        sides: dict[str, list[list[int]]] = {side: [] for side in SIDES}
        rows = self._client._safe_array(observation, "feature_units")
        for row in [] if rows is None else rows:
            side = _SIDE_OF_ALLIANCE.get(int(row[_ALLIANCE]), "neutral")  # 2: ally
            unit = [int(row[_TYPE]), int(row[_X]), int(row[_Y]), int(row[_HEALTH])]
            sides[side].append(unit)
        for side, units in sides.items():
            units.sort()
            if len(units) > self.max_units:
                self.units_dropped += len(units) - self.max_units
                del units[self.max_units :]
            self.unit_type_ids.update(u[0] for u in units)
        return {"score": float(info.get("score", 0.0)), "loop": int(info.get("game_loop", 0)), **sides}

    def _chosen(self, action: Any) -> dict:
        # Per-unit control sends one order per unit: no function to name.
        if np.ndim(action) == 2:
            return {"action": _PER_UNIT, "args": [0.0, 0.0, 0]}
        values = [float(v) for v in np.asarray(action, dtype=np.float32).ravel()]
        values += [0.0] * (4 - len(values))
        return {"action": int(values[0]), "args": [round(values[1], 4), round(values[2], 4), int(round(values[3]))]}

    def _add_order(self, frame: dict) -> None:
        sent = _PER_UNIT if frame["action"] == _PER_UNIT else int(self._client.last_fn_idx)
        deferred = bool(self._client.last_was_deferred)
        # A deferred step sends the previous step's choice, not this one's.
        ran, args = (self._previous_action, self._previous_args) if deferred else (frame["action"], frame["args"])
        self._previous_action, self._previous_args = frame["action"], frame["args"]
        frame["sent"] = sent
        frame["deferred"] = int(deferred)
        frame["target"] = self._target(ran, sent, args)
        self.function_ids.update((frame["action"], sent))
        if len(self.frames) < self.max_steps:
            self.frames.append(frame)
        else:
            self.truncated = True

    def _target(self, ran: int, sent: int, args: list) -> list[int] | None:
        from games.sc2.actions import ALL_FUNCTION_NAMES

        top = self._screen_size - 1
        xy = self._client.last_target_xy
        if xy is not None:
            return [int(round(float(v) * top)) for v in xy]
        name = ALL_FUNCTION_NAMES.get(sent, "")
        if ran == sent and name.endswith("_screen") and not name.startswith("select_"):
            return [int(float(np.clip(v, 0.0, 1.0)) * top) for v in args[:2]]
        return None


def _resolve_policy_files(source: str, map_name: str | None, params_file: str | None, model: str):
    """``(experiment_dir, champion_file, weights_file, training_params, run_name)``."""
    from framework.experiment import ExperimentLookupError, find_experiment, load_training_params
    from games.sc2.adapter import SC2Adapter

    adapter = SC2Adapter()
    # The master config is named relative to the repository root, like experiments/.
    base = "" if os.path.isdir(adapter.config_dir) else str(Path(__file__).resolve().parents[3])
    master = os.path.join(base, adapter.config_dir, "training_params.yaml")
    params = None
    if os.path.isfile(source):
        if model != "final":
            raise SystemExit("--eval-model applies to an experiment; name the search-mean file itself instead")
        weights = champion = Path(source)
        directory = weights.parent
        # The search mean has no record of its own: the champion's beside it applies.
        beside = directory / "policy_weights.yaml"
        if str(weights) == _mean_weights_path(str(beside)):
            champion = beside
        run = weights.stem
        params_file = params_file or str(directory / "training_params.yaml")
        if not os.path.isfile(params_file):
            raise SystemExit(f"{source}: no training_params.yaml beside it; pass --params <file>")
    else:
        try:
            found = find_experiment(adapter, source, map_name, must_exist=True, base=base)
        except ExperimentLookupError as exc:
            raise SystemExit(str(exc)) from exc
        directory = Path(found.path)
        champion, weights = benchmark._weights_files(directory, model)
        run, params = found.name, found.params
        map_name = map_name or found.track
        if params is None and params_file is None:
            raise SystemExit(f"{directory} has no training_params.yaml; pass --params <file>")
    if params_file is not None:
        import yaml

        with open(params_file) as f:
            loaded = yaml.safe_load(f) or {}
        # A long-run / grid config holds the settings one level down.
        if "training_params" in loaded:
            params = loaded["training_params"]
        else:
            try:
                params = load_training_params(params_file, master)
            except ExperimentLookupError as exc:
                raise SystemExit(str(exc)) from exc
    params = dict(params)
    if map_name:
        params["map_name"] = map_name
    if not params.get("map_name"):
        raise SystemExit("no map_name in the training parameters; pass --map")
    return directory, champion, weights, params, run


def _write_header(stream, header: dict) -> None:
    stream.write(dumps(header)[:-1] + ',"episodes":[')


def record(
    source: str,
    out: str | Path,
    seeds: list[int] | tuple[int, ...] = DEFAULT_SEEDS,
    *,
    map_name: str | None = None,
    params_file: str | None = None,
    model: str = "final",
    label: str | None = None,
    check: str | None = None,
    verify: bool = False,
) -> dict:
    """Play the policy of *source* on *seeds* and write the recording to *out*.

    Returns the recording's header with each episode's score (frames left out).
    *out* appears only once every seed was played and, with *check* or
    *verify*, matched; until then the data is in ``<out>.partial``.
    """
    from games.sc2.env import make_env

    out = Path(out)
    partial = out.with_name(out.name + ".partial")
    for path in (out, partial):
        if path.exists():
            raise SystemExit(f"{path} exists; choose another --out (nothing is overwritten)")
    if not 1 <= len(seeds) <= MAX_EPISODES:
        raise SystemExit(f"give 1 to {MAX_EPISODES} seeds")
    if len(set(seeds)) != len(seeds) or not all(0 <= s < benchmark._SEED_LIMIT for s in seeds):
        raise SystemExit("seeds must be distinct, from 0 to 2**31 - 1")

    directory, champion, weights, params, run = _resolve_policy_files(source, map_name, params_file, model)
    settings = benchmark.score_settings(params)
    expected = _scored_rows(check, seeds) if check else {}
    with tempfile.TemporaryDirectory() as tmp:
        copy, record_file, policy_sha = benchmark._snapshot_weights(weights, champion, Path(tmp))
        policy = benchmark._load_champion(str(copy), params, record_file=str(record_file))
        start_evaluation(policy)
    for seed, row in expected.items():
        different = [
            f"{key} is {mine!r} here and {row.get(key)!r} there"
            for key, mine in (("policy_sha256", policy_sha), ("settings", settings))
            if row.get(key) != mine
        ]
        if different:
            raise SystemExit(f"{check}: seed {seed} was scored differently: {'; '.join(different)}")

    policy_type = params.get("policy_type", "sc2_genetic")
    header = {
        "format": FORMAT,
        "version": VERSION,
        "label": label or f"{run} ({policy_type}{', search mean' if model == 'mean' else ''})",
        "run": run,
        "map_name": params["map_name"],
        "policy_type": policy_type,
        "model": model,
        "policy_sha256": policy_sha,
        "code_version": code_version(),
        "settings": settings,
        "screen_size": params.get("screen_size", 64),
        "limits": {"max_steps": MAX_STEPS, "max_units": MAX_UNITS},
    }

    env = make_env(experiment_dir=str(directory), **benchmark.env_settings(params, champion))
    episodes: list[dict] = []  # summaries only; bounded by len(seeds)
    differences: list[str] = []
    try:
        env.check_episode_seed_support()
        recorder = EpisodeRecorder(env, header["screen_size"])
        out.parent.mkdir(parents=True, exist_ok=True)
        # No name or time in the gzip header: equal episodes give equal bytes.
        with open(partial, "xb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as packed:
            stream = io.TextIOWrapper(packed, encoding="utf-8")
            _write_header(stream, header)
            for i, seed in enumerate(seeds):
                recorder.start()
                row = benchmark.play_seeded_episode(env, policy, seed)
                frames = recorder.finish()
                if frames:
                    frames[0]["warmup"] = 1
                episode = {
                    **row,
                    "truncated": recorder.truncated,
                    "units_dropped": recorder.units_dropped,
                    "frames": frames,
                }
                stream.write(("," if i else "") + dumps(episode))
                episodes.append(row)
                logger.info("seed=%d score=%.1f steps=%d", seed, row["score"], row["steps"])

                if seed in expected:
                    differences += _differences("scored", expected[seed], row)
                if verify:
                    recorder.start()
                    differences += _differences("replayed", row, benchmark.play_seeded_episode(env, policy, seed))
            stream.write(
                '],"functions":'
                + dumps(_function_names(recorder.function_ids))
                + ',"unit_types":'
                + dumps(_unit_type_names(env._client, recorder.unit_type_ids))
                + "}"
            )
            stream.flush()
            stream.detach()
    finally:
        env.close()

    if differences:
        raise SystemExit(
            f"The recording does not reproduce the episodes (left in {partial}):\n  " + "\n  ".join(differences)
        )
    if out.exists():
        raise SystemExit(f"{out} appeared while recording; the recording is in {partial}")
    os.rename(partial, out)
    logger.info("%d episodes -> %s (%d bytes)", len(episodes), out, out.stat().st_size)
    return {**header, "episodes": episodes}


def _differences(what: str, expected: dict, row: dict) -> list[str]:
    changed = [
        f"{key} {what} {expected.get(key)}, recorded {row[key]}"
        for key in ("score", "steps", "action_hash")
        if expected.get(key) != row[key]
    ]
    return [f"seed {row['seed']}: {', '.join(changed)}"] if changed else []


def _scored_rows(path: str, seeds) -> dict[int, dict]:
    """The rows of a ``benchmark score --seeds`` file for *seeds*."""
    wanted = set(seeds)
    rows: dict[int, dict] = {}  # bounded by len(seeds)
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row.get("seed") in wanted:
                    rows[row["seed"]] = row
    missing = sorted(wanted - rows.keys())
    if missing:
        raise SystemExit(f"{path} has no score for seed(s) {', '.join(map(str, missing))}")
    return rows


def _function_names(ids: set[int]) -> dict[str, str]:
    from games.sc2.actions import ALL_FUNCTION_NAMES

    names = {**ALL_FUNCTION_NAMES, _PER_UNIT: "per-unit orders"}
    return {str(i): names.get(i, f"function {i}") for i in sorted(ids)}


def _unit_type_names(client: Any, ids: set[int]) -> dict[str, str]:
    lookup = client._build_unit_type_lookup()
    return {str(i): lookup.get(i, f"unit {i}") for i in sorted(ids)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m games.sc2.tools.record_episodes", description=__doc__.split("\n")[0]
    )
    parser.add_argument("source", help="experiment name or directory, or a weights .yaml file")
    parser.add_argument("--out", required=True, help="recording to write (.json.gz); never overwritten")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help=f"episode seeds, at most {MAX_EPISODES} (default {DEFAULT_SEEDS[0]} to {DEFAULT_SEEDS[-1]})",
    )
    parser.add_argument("--map", dest="map_name", help="minigame map (default: the training parameters')")
    parser.add_argument(
        "--params", dest="params_file", help="training_params.yaml (or long-run config) for a weights file"
    )
    parser.add_argument(
        "--eval-model",
        choices=("final", "mean"),
        default="final",
        help="which saved weights of an experiment to play: the champion or the search mean",
    )
    parser.add_argument("--label", help="name shown in the viewer (default: run and policy type)")
    parser.add_argument("--check", help="a `benchmark score --seeds` file the episodes must reproduce")
    parser.add_argument("--verify", action="store_true", help="play every seed a second time and compare")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(message)s")
    record(
        args.source,
        args.out,
        args.seeds,
        map_name=args.map_name,
        params_file=args.params_file,
        model=args.eval_model,
        label=args.label,
        check=args.check,
        verify=args.verify,
    )


if __name__ == "__main__":
    main()
