"""Replay behaviour-cloning dataset builder and fitter for StarCraft II.

Issues #351 (dataset builder), #352 (validate_replay_dir), #353 (fit_bc + run).

Usage — build a dataset from replays::

    from games.sc2.obs_spec import get_spec
    from games.sc2.replay_bc import build_dataset, load_dataset

    spec = get_spec("MoveToBeacon")
    meta = build_dataset(
        "my_replays/",
        "demos.npz",
        obs_spec=spec,
        player_id="winner",
        race="terran",
        step_mul=1,
        screen_size=64,
        minimap_size=64,
    )

Usage — load a saved dataset::

    # Flat arrays (memoryless policies, random sampling)
    data = load_dataset("demos.npz")
    obs, actions = data["obs"], data["actions"]

    # Per-episode sequences (recurrent policies — ordered, hidden-state carry-over)
    episodes = load_dataset("demos.npz", as_episodes=True)
    for obs_seq, act_seq in episodes:
        ...  # obs_seq: [T, D], act_seq: [T, 4]

Usage — fit a BC policy from a dataset or replay directory::

    from games.sc2.replay_bc import fit_bc, run

    # Fit directly from a loaded dataset dict
    policy, loss = fit_bc(data, spec, target="sc2_reinforce", bc_epochs=20)

    # Full pipeline: replays → dataset → fit → save weights + summary
    summary = run(
        "my_replays/",
        "experiments/sc2/sc2_reinforce/MoveToBeacon/myrun/",
        obs_spec=spec,
        target="sc2_reinforce",
    )

PySC2 imports are lazy: this module can be imported without the SC2 binary or
PySC2 installed (matching the existing games/sc2 convention).
"""

from __future__ import annotations

import contextlib
import json
import logging
import pathlib
from collections import Counter
from collections.abc import Iterator
from typing import Any

import numpy as np

from framework.bc_io import load_dataset
from framework.obs_fingerprint import write_obs_fingerprint
from framework.obs_spec import ObsSpec
from framework.policies import DEFAULT_N_BINS
from games.sc2.own_units import sees_hidden_own

logger = logging.getLogger(__name__)

_WINNER_SENTINEL = "winner"

# How observations and actions are read from a replay, recorded in bc_summary.json.
# 2: fog of war and neutral targets as live, each action with the observation
# before it (issues #635 and #643).  Clones without it are version 1.
REPLAY_EXTRACTION_VERSION = 2


class _TimestepAdapter:
    """Wraps a raw obs dict so it satisfies ``extract_flat_obs``'s protocol.

    ``extract_flat_obs`` expects ``timestep.observation`` to be a dict-like
    object (the same form returned by ``features.transform_obs``).
    """

    __slots__ = ("observation",)

    def __init__(self, observation: Any) -> None:
        self.observation = observation


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def iter_replays(folder: str | pathlib.Path) -> list[pathlib.Path]:
    """Return all ``*.SC2Replay`` paths under *folder*, sorted for reproducibility."""
    return sorted(pathlib.Path(folder).glob("*.SC2Replay"))


def validate_replay_dir(
    folder: str | pathlib.Path,
    *,
    race: str | None = None,
    version: str | None = None,
) -> list[pathlib.Path]:
    """Validate *folder* for use as a behaviour-cloning replay source.

    Checks that the directory exists, is non-empty, and contains at least one
    ``.SC2Replay`` file.  Emits :mod:`logging` warnings when *race* or
    *version* hints suggest the replay set may not match the experiment config.

    Parameters
    ----------
    folder:
        Directory to validate.
    race:
        Race filter the caller intends to apply (e.g. ``"terran"``).  When
        set to a non-empty, non-``"any"`` value, a ``WARNING`` is emitted
        reminding the user that cross-race replays will be silently skipped
        by :func:`build_dataset`.
    version:
        SC2 build version string to cross-check against replay filenames
        (e.g. ``"4.9.3"``).  Blizzard packs encode the build in the filename
        (e.g. ``"4.9.3.77379"``); a ``WARNING`` is emitted when one or more
        filenames do not contain the supplied string.  Does **not** reject
        any files.

    Returns
    -------
    list[Path]
        Sorted list of ``.SC2Replay`` paths found in *folder*.

    Raises
    ------
    ValueError
        If *folder* does not exist, is not a directory, or contains no
        ``.SC2Replay`` files.
    """
    folder = pathlib.Path(folder)
    if not folder.exists():
        raise ValueError(f"Replay directory does not exist: {folder}")
    if not folder.is_dir():
        raise ValueError(f"Replay path is not a directory: {folder}")

    replays = sorted(folder.glob("*.SC2Replay"))
    if not replays:
        raise ValueError(
            f"No .SC2Replay files found in {folder!r}. "
            "Download Blizzard replay packs via the replay-api samples at "
            "https://github.com/Blizzard/s2client-proto and unzip them here."
        )

    logger.info("Found %d .SC2Replay file(s) in %s.", len(replays), folder)

    if race and race.lower() not in ("", "any"):
        logger.warning(
            "Race filter '%s' is active: replays whose cloned player is not "
            "%s will be silently skipped. Use race=None or race='any' to keep "
            "all races.",
            race,
            race,
        )

    if version:
        unmatched = [r for r in replays if version not in r.name]
        if unmatched:
            logger.warning(
                "%d/%d replay file(s) do not contain version string %r in "
                "their filename. Blizzard packs encode the SC2 build in the "
                "filename (e.g. '4.9.3.77379'). Replays from a different "
                "build may fail to load — ensure your SC2 binary version "
                "matches the replay pack.",
                len(unmatched),
                len(replays),
                version,
            )

    return replays


def _parse_replay_info(info: Any) -> tuple[int, dict[int, str]]:
    """Return ``(winner_player_id, {player_id: race_name})`` from a replay_info proto.

    *winner_player_id* is 0 when the result is undecided (tie / crash).
    Race strings are one of ``"terran"`` / ``"zerg"`` / ``"protoss"`` / ``"random"``.
    """
    _RACE_INT_TO_NAME: dict[int, str] = {
        1: "terran",
        2: "zerg",
        3: "protoss",
        4: "random",
    }
    winner_id = 0
    player_races: dict[int, str] = {}
    for pi in info.player_info:
        pid = int(pi.player_info.player_id)
        race = int(pi.player_info.race_actual)
        player_races[pid] = _RACE_INT_TO_NAME.get(race, "random")
        # result==1 → Victory
        if hasattr(pi, "player_result") and int(pi.player_result.result) == 1:
            winner_id = pid
    return winner_id, player_races


def _needs_unit_slots(obs_spec: ObsSpec) -> bool:
    """True for a spec with own-unit slots, which needs unit data and tags."""
    return "own_0_count" in obs_spec.names


def _has_neutral_targets(info: Any) -> bool:
    """True when a replay_info proto names a map whose objective is neutral."""
    from games.sc2.client import _NEUTRAL_TARGET_MAPS

    path = str(getattr(info, "local_map_path", "")).replace("\\", "/")
    return pathlib.PurePosixPath(path).stem in _NEUTRAL_TARGET_MAPS


def _resolve_player_id(player_id: int | str, winner_id: int) -> int:
    """Convert *player_id* (``"winner"`` or a positive integer) to a concrete integer."""
    if player_id == _WINNER_SENTINEL:
        return winner_id if winner_id != 0 else 1
    pid = int(player_id)
    if pid < 1:
        raise ValueError(f"player_id must be a positive integer, got {player_id!r}")
    return pid


_MOVE_CAMERA_ID = 1  # PySC2 function id; not in the action set


def _pick_best_action(function_calls: list[Any], strategy: str) -> Any | None:
    """Select one FunctionCall from a per-step list.

    Parameters
    ----------
    function_calls:
        Non-empty list of PySC2 ``FunctionCall`` objects for this step.
    strategy:
        ``"first_non_noop"`` — return the first call that maps to a function
        other than no_op, falling back to the first element.  If the camera
        moved before it and it takes screen coordinates, the camera move is
        returned instead, so the step is skipped: the observation shows the
        old camera.
        ``"first"`` — always return the first element regardless of type.

    Returns ``None`` when *function_calls* is empty.
    """
    if not function_calls:
        return None
    if strategy == "first":
        return function_calls[0]
    # "first_non_noop" (default)
    from games.sc2.actions import FUNCTION_IDS, SPATIAL_FN_IDS
    from games.sc2.client import _get_pysc2_id_to_fn_idx

    fn_idx_of = _get_pysc2_id_to_fn_idx()
    camera_move = None
    for fc in function_calls:
        fn_idx = fn_idx_of.get(int(fc.function))
        if fn_idx is None:
            if int(fc.function) == _MOVE_CAMERA_ID:
                camera_move = fc
            continue
        if fn_idx == 0:
            continue
        on_screen = fn_idx in SPATIAL_FN_IDS and not FUNCTION_IDS[fn_idx].endswith("_minimap")
        return camera_move if on_screen and camera_move is not None else fc
    return function_calls[0]


def stale_clone_warning(bc_dir: str | pathlib.Path) -> str | None:
    """A warning if *bc_dir* holds an SC2 clone fitted before this version's replay extraction, else None."""
    try:
        with open(pathlib.Path(bc_dir) / "bc_summary.json") as f:
            summary = json.load(f)
        version = summary.get("replay_extraction") or (summary.get("extras") or {}).get("replay_extraction")
        if summary.get("game", "sc2") != "sc2" or int(version or 1) >= REPLAY_EXTRACTION_VERSION:
            return None
    except (OSError, ValueError, TypeError, AttributeError):
        return None  # no clone here, or not a summary this code wrote
    return (
        f"The clone in {bc_dir} was fitted by an older version of --bc, on observations that differ from "
        "what the agent sees (fog of war off, each action paired with the state after it, no neutral targets). "
        "It is not equivalent to a new one: run --bc on the replays again."
    )


# ---------------------------------------------------------------------------
# Core replay reader
# ---------------------------------------------------------------------------


def _parse_absl_flags() -> None:
    """Parse absl flags with defaults; PySC2 reads them and fails if unparsed."""
    try:
        from absl import flags as _absl_flags  # type: ignore[import-untyped]

        if not _absl_flags.FLAGS.is_parsed():
            _absl_flags.FLAGS([""])
    except ImportError:
        pass


def _replay_data(run_config: Any, path: pathlib.Path) -> bytes:
    """Read the replay file; absolute, as PySC2 joins relative paths onto SC2's replay dir."""
    return run_config.replay_data(str(path.resolve()))


def _play_replay(
    run_config: Any,
    controller: Any,
    *,
    path: pathlib.Path,
    replay_data: bytes,
    info: Any,
    observed_player_id: int,
    obs_spec: ObsSpec,
    step_mul: int,
    screen_size: int,
    minimap_size: int,
    multi_action_strategy: str,
    stats: Counter[str] | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Start the replay on *controller* and yield its ``(obs_vec, action_vec)`` pairs.

    A replay observation lists the actions that led to it, so each action is
    paired with the observation before that one: what its player saw.  The
    observation itself carries the action as its last action, as live.

    Actions PySC2 cannot reverse are skipped, logged once per replay and added
    to ``stats["n_actions_unreversible"]``.
    """
    from pysc2.lib import features as sc2_features
    from s2clientprotocol import common_pb2 as sc2_common
    from s2clientprotocol import sc2api_pb2 as sc2_api

    from games.sc2.actions import function_call_to_action
    from games.sc2.client import DISABLE_FOG, _ObsExtractState, extract_flat_obs

    # ``raw`` and ``score`` mirror what PySC2's SC2Env requests for the live
    # agent: feature_units and the map size come from the raw interface.
    iface_options = sc2_api.InterfaceOptions(
        raw=True,
        score=True,
        feature_layer=sc2_api.SpatialCameraSetup(
            width=24,
            resolution=sc2_common.Size2DI(x=screen_size, y=screen_size),
            minimap_resolution=sc2_common.Size2DI(x=minimap_size, y=minimap_size),
        ),
    )

    # SC2 may be unable to open the replay's map itself, so send it along.
    map_data = None
    if info.local_map_path:
        try:
            map_data = run_config.map_data(info.local_map_path, len(info.player_info))
        except ValueError as exc:
            logger.warning("%s: %s; starting the replay without map data", path.name, exc)

    controller.start_replay(
        sc2_api.RequestStartReplay(
            replay_data=replay_data,
            map_data=map_data,
            options=iface_options,
            observed_player_id=observed_player_id,
            disable_fog=DISABLE_FOG,
        )
    )

    # The feature dimensions come from game_info; passing them again is an error.
    feat = sc2_features.features_from_game_info(
        game_info=controller.game_info(),
        use_feature_units=True,
        # Unit tags for the move_attack preset's own-unit slots, as in the live client.
        use_raw_units=_needs_unit_slots(obs_spec),
    )

    state = _ObsExtractState(
        neutral_targets=_has_neutral_targets(info),
        own_units_on_top=sees_hidden_own(obs_spec),
    )
    skipped_unknown = 0
    n_actions = 0
    unreversible = 0

    obs_vec: np.ndarray | None = None  # the previous observation
    while True:
        obs_proto = controller.observe()
        # player_result is a repeated field — truthy when the game is over.  The
        # last observation still lists the actions of the step before it.
        over = bool(obs_proto.player_result)

        # The actions issued since the previous observation.
        raw_actions = list(obs_proto.actions)
        function_calls = []
        n_actions += len(raw_actions)
        for raw_action in raw_actions:
            try:
                function_calls.append(feat.reverse_action(raw_action))
            except ValueError as exc:
                unreversible += 1
                logger.debug("Skipping unreversible action in %s: %s", path.name, exc)

        chosen_fc = _pick_best_action(function_calls, multi_action_strategy)
        action_vec = None
        if chosen_fc is not None:
            action_vec = function_call_to_action(chosen_fc, screen_size=screen_size, minimap_size=minimap_size)
            if action_vec is None:
                skipped_unknown += 1
                logger.debug("Skipping step in %s: unknown PySC2 fn_id %d", path.name, int(chosen_fc.function))

        if action_vec is not None and obs_vec is not None:
            yield obs_vec, action_vec
        if over:
            break

        if len(function_calls) != len(raw_actions):
            # transform_obs reverses every action itself and would raise again.
            del obs_proto.actions[:]
        # These actions led to this observation (none or unknown: no_op).
        state.last_fn_idx = 0 if action_vec is None else int(action_vec[0])
        # transform_obs takes the whole ResponseObservation.
        timestep = _TimestepAdapter(feat.transform_obs(obs_proto))
        obs_vec, _feats = extract_flat_obs(timestep, obs_spec.names, state=state)
        controller.step(step_mul)

    if unreversible:
        if stats is not None:
            stats["n_actions_unreversible"] += unreversible
        logger.warning(
            "%s: skipped %d of %d action(s) PySC2 cannot reverse",
            path.name,
            unreversible,
            n_actions,
        )

    if skipped_unknown:
        logger.info(
            "%s: skipped %d step(s) with unknown fn_idx",
            path.name,
            skipped_unknown,
        )


def replay_observations(
    path: str | pathlib.Path,
    *,
    player_id: int | str,
    obs_spec: ObsSpec,
    step_mul: int = 1,
    screen_size: int = 64,
    minimap_size: int = 64,
    multi_action_strategy: str = "first_non_noop",
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Open a single replay and yield ``(obs_vec, action_vec)`` pairs.

    Parameters
    ----------
    path:
        Path to a ``.SC2Replay`` file.
    player_id:
        Which player to observe: ``"winner"`` (resolved from ``replay_info``)
        or an explicit integer ``1`` / ``2``.
    obs_spec:
        Active observation spec — passed to :func:`extract_flat_obs`.
    step_mul:
        Game ticks advanced per loop step (coarsens replay playback).
    screen_size, minimap_size:
        Feature-layer resolutions; must match the experiment's config.
    multi_action_strategy:
        ``"first_non_noop"`` (default) keeps the first non-``no_op`` action
        when a step has multiple actions, falling back to the first action
        when all are ``no_op``.  ``"first"`` always returns the first action.

    Yields
    ------
    (obs_vec, action_vec):
        ``obs_vec`` is float32 of shape ``(obs_spec.n_dims,)``;
        ``action_vec`` is float32 of shape ``(4,)`` = ``[fn_idx, x, y, queue]``.
        The observation is the one before the action.  Steps with no actions or
        only unknown fn_idx values are skipped.

    Notes
    -----
    PySC2 imports are lazy — callers without PySC2 installed can still import
    this module.  Raises ``ImportError`` at call-time if PySC2 is absent.
    """
    from pysc2 import run_configs

    _parse_absl_flags()

    path = pathlib.Path(path)
    run_config = run_configs.get()

    with run_config.start(want_rgb=False) as controller:
        replay_data = _replay_data(run_config, path)
        info = controller.replay_info(replay_data)
        winner_id, _player_races = _parse_replay_info(info)

        yield from _play_replay(
            run_config,
            controller,
            path=path,
            replay_data=replay_data,
            info=info,
            observed_player_id=_resolve_player_id(player_id, winner_id),
            obs_spec=obs_spec,
            step_mul=step_mul,
            screen_size=screen_size,
            minimap_size=minimap_size,
            multi_action_strategy=multi_action_strategy,
        )


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------


def _read_one_replay(
    path: pathlib.Path,
    *,
    player_id: int | str,
    race_filter: str | None,
    obs_spec: ObsSpec,
    step_mul: int,
    screen_size: int,
    minimap_size: int,
    multi_action_strategy: str,
    _controller: Any = None,
    _run_config: Any = None,
    stats: Counter[str] | None = None,
) -> tuple[bool, str, list[tuple[np.ndarray, np.ndarray]]]:
    """Process one replay: race-check first, then collect (obs, action) pairs.

    When *_controller* and *_run_config* are provided (passed by
    :func:`build_dataset`) the already-running SC2 process is reused so the
    caller pays the binary-startup cost only once.  When they are ``None``
    (standalone use) a fresh SC2 process is started and closed per call.

    Returns
    -------
    (race_matched, player_race, pairs)
        *race_matched* is ``False`` (and *pairs* is empty) when the replay was
        dropped by the race filter.  *player_race* is the race string of the
        observed player regardless of filtering.
    """
    from pysc2 import run_configs

    _parse_absl_flags()

    def _process(run_config: Any, controller: Any) -> tuple[bool, str, list]:
        replay_data = _replay_data(run_config, path)
        info = controller.replay_info(replay_data)
        winner_id, player_races = _parse_replay_info(info)
        resolved_pid = _resolve_player_id(player_id, winner_id)
        player_race = player_races.get(resolved_pid, "random")

        if race_filter is not None and player_race != race_filter:
            return False, player_race, []

        pairs = list(
            _play_replay(
                run_config,
                controller,
                path=path,
                replay_data=replay_data,
                info=info,
                observed_player_id=resolved_pid,
                obs_spec=obs_spec,
                step_mul=step_mul,
                screen_size=screen_size,
                minimap_size=minimap_size,
                multi_action_strategy=multi_action_strategy,
                stats=stats,
            )
        )
        return True, player_race, pairs

    if _controller is not None:
        if _run_config is None:
            raise ValueError("_run_config must be provided together with _controller")
        return _process(_run_config, _controller)

    run_config = run_configs.get()
    with run_config.start(want_rgb=False) as controller:
        return _process(run_config, controller)


def build_dataset(
    folder: str | pathlib.Path,
    save_path: str | pathlib.Path,
    *,
    obs_spec: ObsSpec,
    player_id: int | str = _WINNER_SENTINEL,
    race: str | None = None,
    step_mul: int = 1,
    screen_size: int = 64,
    minimap_size: int = 64,
    multi_action_strategy: str = "first_non_noop",
    max_replays: int | None = None,
) -> dict:
    """Read replays in *folder*, optionally filter by race, and write ``demos.npz``.

    Parameters
    ----------
    folder:
        Directory containing ``.SC2Replay`` files.
    save_path:
        Output path for the compressed dataset (``demos.npz``).
    obs_spec:
        Active observation spec.  Determines the obs vector dimension.
    player_id:
        ``"winner"`` (default) or an explicit integer ``1`` / ``2``.
    race:
        When given (e.g. ``"terran"``), whole replays whose observed player
        is not that race are dropped.  ``None`` / ``"any"`` keeps all replays.
    step_mul, screen_size, minimap_size, multi_action_strategy:
        Forwarded to the per-replay collector.
    max_replays:
        When set, only the first *max_replays* files (sorted order) are
        processed.  ``None`` (default) processes all files.

    Returns
    -------
    dict
        Metadata dict; the same dict is embedded in the ``.npz`` as a JSON
        string under the ``meta`` key.

    Raises
    ------
    ValueError
        If no ``.SC2Replay`` files are found, or if the race filter removes
        every replay.
    """
    replay_paths = iter_replays(folder)
    if not replay_paths:
        raise ValueError(f"No .SC2Replay files found in {folder!r}")
    if max_replays is not None:
        if max_replays <= 0:
            raise ValueError(f"max_replays must be a positive integer, got {max_replays!r}")
        replay_paths = replay_paths[:max_replays]
        logger.info("max_replays=%d: processing first %d replay(s)", max_replays, len(replay_paths))

    race_filter: str | None = None
    if race and race.lower() not in ("", "any"):
        race_filter = race.lower()

    all_obs: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    episode_starts: list[int] = []
    episode_lengths: list[int] = []
    episode_id_chunks: list[np.ndarray] = []
    source_names: list[str] = []
    kept = 0
    skipped_race = 0
    failed = 0
    stats: Counter[str] = Counter()

    try:
        from pysc2 import run_configs as _run_configs

        _parse_absl_flags()

        _shared_run_config: Any = _run_configs.get()
        logger.info("Starting shared SC2 process for %d replay(s) ...", len(replay_paths))
        _sc2_ctx: Any = _shared_run_config.start(want_rgb=False)
    except ImportError:
        _shared_run_config = None
        _sc2_ctx = contextlib.nullcontext(None)

    with _sc2_ctx as controller:
        for replay_path in replay_paths:
            try:
                race_ok, player_race, pairs = _read_one_replay(
                    replay_path,
                    player_id=player_id,
                    race_filter=race_filter,
                    obs_spec=obs_spec,
                    step_mul=step_mul,
                    screen_size=screen_size,
                    minimap_size=minimap_size,
                    multi_action_strategy=multi_action_strategy,
                    _controller=controller,
                    _run_config=_shared_run_config,
                    stats=stats,
                )
            except Exception as exc:
                logger.warning("Failed to process %s: %s", replay_path.name, exc)
                failed += 1
                continue

            if not race_ok:
                skipped_race += 1
                logger.debug(
                    "Race filter '%s' dropped %s (player race: %s)",
                    race_filter,
                    replay_path.name,
                    player_race,
                )
                continue

            if not pairs:
                logger.debug("Replay %s yielded no steps; skipping.", replay_path.name)
                continue

            start_idx = len(all_obs)
            ep_len = len(pairs)
            episode_starts.append(start_idx)
            episode_lengths.append(ep_len)
            all_obs.extend(obs for obs, _ in pairs)
            all_actions.extend(act for _, act in pairs)
            episode_id_chunks.append(np.full(ep_len, kept, dtype=np.int64))
            source_names.append(replay_path.name)
            kept += 1
            logger.info("Loaded %s (%d steps)", replay_path.name, ep_len)

    if kept == 0:
        if skipped_race > 0:
            raise ValueError(f"Race filter '{race}' removed all {skipped_race} replay(s) in {folder!r}.")
        hint = ""
        if failed > 0:
            hint = (
                f" All {failed} replay(s) failed to process. "
                "A common cause is missing map archive (.s2ma) files in the Battle.net "
                "cache — SC2 needs the original map to parse a replay. "
                "Open Battle.net and play (or spectate) the relevant maps to download "
                "them, or use a replay set built from maps already in your SC2 installation."
            )
        raise ValueError(f"No usable replays found in {folder!r}.{hint}")

    obs_arr = np.stack(all_obs, axis=0).astype(np.float32)
    act_arr = np.stack(all_actions, axis=0).astype(np.float32)
    ep_starts_arr = np.array(episode_starts, dtype=np.int64)
    ep_lengths_arr = np.array(episode_lengths, dtype=np.int64)
    ep_id_arr = np.concatenate(episode_id_chunks).astype(np.int64)

    meta: dict = {
        "player_id": str(player_id),
        "race_filter": race_filter,
        "step_mul": step_mul,
        "screen_size": screen_size,
        "minimap_size": minimap_size,
        "source_filenames": source_names,
        "n_episodes": kept,
        "n_steps": int(obs_arr.shape[0]),
        "obs_dim": int(obs_arr.shape[1]),
        "n_replays_skipped_race": skipped_race,
        "n_actions_unreversible": stats["n_actions_unreversible"],
        "replay_extraction": REPLAY_EXTRACTION_VERSION,
    }

    logger.info(
        "Kept %d replay(s) (%d steps total; %d skipped by race filter).",
        kept,
        int(obs_arr.shape[0]),
        skipped_race,
    )

    save_path = pathlib.Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(save_path),
        obs=obs_arr,
        actions=act_arr,
        episode_starts=ep_starts_arr,
        episode_lengths=ep_lengths_arr,
        episode_id=ep_id_arr,
        meta=np.array(json.dumps(meta)),
    )
    logger.info("Saved dataset to %s", save_path)
    return meta


# ---------------------------------------------------------------------------
# Dataset loader
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# BC fitting — private helpers
# ---------------------------------------------------------------------------


def _fit_bc_mlp(
    obs_arr: np.ndarray,
    act_arr: np.ndarray,
    obs_spec: ObsSpec,
    *,
    race: str,
    hidden_sizes: list[int],
    lr: float,
    epochs: int,
    batch_size: int,
    seed: int | None,
) -> tuple[Any, float]:
    """Mini-batch gradient descent BC fit into an SC2REINFORCEPolicy.

    Loss = cross-entropy on the fn_idx softmax head
         + MSE on the sigmoid (x, y) spatial head for spatial actions only.

    Parameters are updated in-place on the policy via pure NumPy backward
    passes (no autograd dependency).

    Returns (policy, avg_loss_last_epoch).
    """
    from games.sc2.actions import SPATIAL_FN_IDS
    from games.sc2.sc2_policies import SC2REINFORCEPolicy

    policy = SC2REINFORCEPolicy(obs_spec, hidden_sizes=hidden_sizes, seed=seed, race=race)
    policy.bc_clone = True
    rng = np.random.default_rng(seed)

    fn_idx_arr = act_arr[:, 0].astype(int)
    xy_arr = act_arr[:, 1:3]
    n = len(obs_arr)
    scales = obs_spec.scales.astype(np.float64)
    spatial_mask_all = np.array([fi in SPATIAL_FN_IDS for fi in fn_idx_arr], dtype=bool)

    avg_loss = float("inf")
    for epoch in range(epochs):
        order = rng.permutation(n)
        total_loss = 0.0
        n_batches = 0

        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            obs_b = obs_arr[idx].astype(np.float64)
            fn_b = fn_idx_arr[idx]
            xy_b = xy_arr[idx].astype(np.float64)
            sp_mask = spatial_mask_all[idx]
            B = len(idx)

            # --- forward ---
            x = obs_b / scales  # (B, D)
            li: list[np.ndarray] = []  # layer inputs (for weight grads)
            pre: list[np.ndarray] = []  # pre-ReLU activations (for backprop)
            for w, b in zip(policy._trunk_w, policy._trunk_b):
                li.append(x.copy())
                z = x @ w.T.astype(np.float64) + b.astype(np.float64)
                pre.append(z.copy())
                x = np.maximum(0.0, z)
            h = x  # (B, H_last)

            # Capture pre-update weights for correct gradient computation.
            fn_w = policy._fn_w.astype(np.float64)
            sp_w = policy._sp_w.astype(np.float64)
            fn_b_vec = policy._fn_b.astype(np.float64)
            sp_b_vec = policy._sp_b.astype(np.float64)

            fn_logits = h @ fn_w.T + fn_b_vec  # (B, N_FN)
            sp_logits = h @ sp_w.T + sp_b_vec  # (B, 2)

            # --- fn cross-entropy ---
            fn_shift = fn_logits - fn_logits.max(axis=1, keepdims=True)
            exp_fn = np.exp(fn_shift)
            sm = exp_fn / exp_fn.sum(axis=1, keepdims=True)  # (B, N_FN)
            ce_loss = -float(np.mean(np.log(np.maximum(sm[np.arange(B), fn_b], 1e-10))))

            # --- sp MSE (spatial steps only) ---
            sp_sig = 1.0 / (1.0 + np.exp(-np.clip(sp_logits, -20.0, 20.0)))
            sp_loss = 0.0
            d_sp = np.zeros_like(sp_logits)
            if sp_mask.any():
                diff = sp_sig[sp_mask] - xy_b[sp_mask]  # (M, 2)
                sp_loss = float(np.mean(diff**2))
                M = int(sp_mask.sum())
                # Gradient: ∂MSE/∂sp_logit = (diff/M) * sig*(1-sig)
                d_sp_sig = diff / M
                d_sp[sp_mask] = d_sp_sig * sp_sig[sp_mask] * (1.0 - sp_sig[sp_mask])

            total_loss += ce_loss + sp_loss
            n_batches += 1

            # --- fn CE gradient: ∂CE/∂fn_logits = (softmax - one_hot) / B ---
            d_fn = sm.copy()
            d_fn[np.arange(B), fn_b] -= 1.0
            d_fn /= B  # (B, N_FN)

            # --- backprop to h_last using pre-update head weights ---
            g = d_fn @ fn_w + d_sp @ sp_w  # (B, H_last)

            # --- collect trunk gradients (pre-update pass) ---
            trunk_dw: list[np.ndarray] = []
            trunk_db: list[np.ndarray] = []
            for i in range(len(policy._trunk_w) - 1, -1, -1):
                g = g * (pre[i] > 0)  # backprop through ReLU
                trunk_dw.insert(0, g.T @ li[i])  # (H_i, H_{i-1})
                trunk_db.insert(0, g.sum(axis=0))  # (H_i,)
                if i > 0:
                    g = g @ policy._trunk_w[i].astype(np.float64)

            # --- apply all updates ---
            policy._fn_w = (fn_w - lr * (d_fn.T @ h)).astype(np.float32)
            policy._fn_b = (fn_b_vec - lr * d_fn.sum(axis=0)).astype(np.float32)
            policy._sp_w = (sp_w - lr * (d_sp.T @ h)).astype(np.float32)
            policy._sp_b = (sp_b_vec - lr * d_sp.sum(axis=0)).astype(np.float32)
            for i, (dw, db) in enumerate(zip(trunk_dw, trunk_db)):
                policy._trunk_w[i] = (policy._trunk_w[i].astype(np.float64) - lr * dw).astype(np.float32)
                policy._trunk_b[i] = (policy._trunk_b[i].astype(np.float64) - lr * db).astype(np.float32)

        avg_loss = total_loss / max(n_batches, 1)
        logger.info("BC epoch %d/%d: avg_loss=%.6f", epoch + 1, epochs, avg_loss)

    return policy, avg_loss


def _fit_bc_linear(
    obs_arr: np.ndarray,
    act_arr: np.ndarray,
    obs_spec: ObsSpec,
    fn_subset: Any = None,
) -> tuple[Any, float]:
    """Closed-form least-squares BC fit into an SC2MultiHeadLinearPolicy.

    fn head  : one-hot labels → lstsq over normalised obs.
    spatial head : logit-transformed (x, y) labels for spatial steps → lstsq.

    Returns (SC2MultiHeadLinearPolicy, normalised_residual).
    """
    from games.sc2.actions import SPATIAL_FN_IDS, resolve_fn_subset
    from games.sc2.sc2_policies import N_SPATIAL_ROWS, SC2MultiHeadLinearPolicy

    # Demonstration steps that use a function outside the subset cannot be cloned.
    fn_ids = resolve_fn_subset(fn_subset)
    keep = np.isin(act_arr[:, 0].astype(int), fn_ids)
    if not keep.any():
        raise ValueError("No demonstration step uses a function in fn_subset; nothing to clone.")
    if not keep.all():
        logger.info("BC: dropped %d / %d steps outside fn_subset", int((~keep).sum()), len(keep))
        obs_arr, act_arr = obs_arr[keep], act_arr[keep]

    scales = obs_spec.scales.astype(np.float64)
    X = obs_arr.astype(np.float64) / scales  # (N, D)
    fn_idx_arr = act_arr[:, 0].astype(int)
    xy_arr = act_arr[:, 1:3].astype(np.float64)
    N = len(X)

    # fn head: one-hot → lstsq → W_fn of shape (D, N_FN) → transpose to (N_FN, D)
    Y_fn = np.zeros((N, len(fn_ids)), dtype=np.float64)
    Y_fn[np.arange(N), np.searchsorted(fn_ids, fn_idx_arr)] = 1.0
    W_fn, resid_fn, _, _ = np.linalg.lstsq(X, Y_fn, rcond=None)
    fn_weights = W_fn.T.astype(np.float32)  # (N_FN, D)

    # sp head: logit-transformed coords for spatial steps → lstsq → (D, 2) → (2, D)
    sp_mask = np.array([fi in SPATIAL_FN_IDS for fi in fn_idx_arr], dtype=bool)
    sp_weights = np.zeros((N_SPATIAL_ROWS, obs_spec.dim), dtype=np.float32)
    sp_resid = 0.0
    if sp_mask.any():
        X_sp = X[sp_mask]
        Y_sp_raw = np.clip(xy_arr[sp_mask], 1e-6, 1.0 - 1e-6)
        Y_logit = np.log(Y_sp_raw / (1.0 - Y_sp_raw))  # logit: (M, 2)
        W_sp, resid_sp, _, _ = np.linalg.lstsq(X_sp, Y_logit, rcond=None)
        sp_weights = W_sp.T.astype(np.float32)  # (2, D)
        sp_resid = float(resid_sp.mean()) if resid_sp.size > 0 else 0.0

    fn_resid = float(resid_fn.mean()) if resid_fn.size > 0 else 0.0
    final_loss = fn_resid / max(N, 1) + sp_resid / max(sp_mask.sum(), 1)

    policy = SC2MultiHeadLinearPolicy(obs_spec, fn_weights=fn_weights, spatial_weights=sp_weights, fn_ids=fn_ids)
    return policy, final_loss


# ---------------------------------------------------------------------------
# BC fitting — new policy targets (issue #354)
# ---------------------------------------------------------------------------


def _fit_bc_cmaes(
    obs_arr: np.ndarray,
    act_arr: np.ndarray,
    obs_spec: ObsSpec,
    fn_subset: Any = None,
    covariance: str = "full",
) -> tuple[Any, float]:
    """BC warm-start for SC2CMAESPolicy via linear fit + champion seeding.

    Fits an SC2MultiHeadLinearPolicy via closed-form least squares (same as
    ``sc2_genetic``), then seeds an SC2CMAESPolicy's distribution mean and
    champion from the fitted linear policy.

    Returns (SC2CMAESPolicy, normalised_residual).
    """
    from games.sc2.sc2_policies import SC2CMAESPolicy

    linear_policy, bc_loss = _fit_bc_linear(obs_arr, act_arr, obs_spec, fn_subset)
    policy = SC2CMAESPolicy(obs_spec=obs_spec, fn_subset=fn_subset, covariance=covariance)
    policy.bc_clone = True
    policy.initialize_from_champion(linear_policy)
    return policy, bc_loss


def _fit_bc_neural_net(
    obs_arr: np.ndarray,
    act_arr: np.ndarray,
    obs_spec: ObsSpec,
    *,
    race: str,
    hidden_sizes: list[int],
    lr: float,
    epochs: int,
    batch_size: int,
    seed: int | None,
) -> tuple[Any, float]:
    """Mini-batch SGD regression BC fit into an SC2NeuralNetPolicy.

    Targets: logit-transformed ``fn_idx / (N_FUNCTION_IDS - 1)``, ``x``, ``y``
    for the first three output neurons (output[3] = queue, trained toward 0).
    Loss = MSE on all 4 outputs.

    Returns (SC2NeuralNetPolicy, avg_loss_last_epoch).
    """
    from games.sc2.sc2_policies import N_FUNCTION_IDS, SC2NeuralNetPolicy

    policy = SC2NeuralNetPolicy(obs_spec=obs_spec, hidden_sizes=hidden_sizes, race=race)
    policy.bc_clone = True
    rng = np.random.default_rng(seed)

    n = len(obs_arr)
    scales = obs_spec.scales.astype(np.float64)
    fn_idx_arr = act_arr[:, 0].astype(np.float64)
    x_arr = act_arr[:, 1].astype(np.float64)
    y_arr = act_arr[:, 2].astype(np.float64)

    def _logit(p: np.ndarray) -> np.ndarray:
        p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.log(p_clip / (1.0 - p_clip))

    # Build regression targets: logit-transform fn_idx/N and x/y
    fn_norm = np.clip(fn_idx_arr / max(N_FUNCTION_IDS - 1, 1), 1e-6, 1.0 - 1e-6)
    t0 = _logit(fn_norm)  # (N,) — logit of normalised fn_idx
    t1 = _logit(x_arr)  # (N,) — logit of x
    t2 = _logit(y_arr)  # (N,) — logit of y
    t3 = np.zeros(n, dtype=np.float64)  # queue target = 0
    targets = np.stack([t0, t1, t2, t3], axis=1)  # (N, 4)

    avg_loss = float("inf")
    for epoch in range(epochs):
        order = rng.permutation(n)
        total_loss = 0.0
        n_batches = 0

        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            obs_b = obs_arr[idx].astype(np.float64)
            tgt_b = targets[idx]  # (B, 4)
            B = len(idx)

            # --- forward ---
            x = obs_b / scales  # (B, D)
            layer_inputs: list[np.ndarray] = []
            pre_relus: list[np.ndarray] = []
            for i, (w, b) in enumerate(zip(policy._weights, policy._biases)):
                layer_inputs.append(x.copy())
                z = x @ w.T.astype(np.float64) + b.astype(np.float64)
                pre_relus.append(z.copy())
                if i < len(policy._weights) - 1:
                    x = np.maximum(0.0, z)
                else:
                    x = z  # final layer: no activation
            out = x  # (B, 4)

            # --- MSE loss on all 4 outputs ---
            diff = out - tgt_b  # (B, 4)
            mse = float(np.mean(diff**2))
            total_loss += mse
            n_batches += 1

            # --- backprop ---
            g = 2.0 * diff / B  # (B, 4) — dLoss/d_out

            # Backprop through layers (reverse order)
            for i in range(len(policy._weights) - 1, -1, -1):
                w_old = policy._weights[i].astype(np.float64)
                b_old = policy._biases[i].astype(np.float64)
                h_in = layer_inputs[i]  # (B, fan_in)

                dw = g.T @ h_in  # (fan_out, fan_in)
                db = g.sum(axis=0)  # (fan_out,)

                policy._weights[i] = (w_old - lr * dw).astype(np.float32)
                policy._biases[i] = (b_old - lr * db).astype(np.float32)

                if i > 0:
                    g = g @ w_old  # (B, fan_in)
                    g = g * (pre_relus[i - 1] > 0)  # backprop through ReLU

        avg_loss = total_loss / max(n_batches, 1)
        logger.info("BC neural_net epoch %d/%d: avg_loss=%.6f", epoch + 1, epochs, avg_loss)

    return policy, avg_loss


def _fit_bc_dqn(
    obs_arr: np.ndarray,
    act_arr: np.ndarray,
    obs_spec: ObsSpec,
    *,
    episode_starts: np.ndarray | None,
    hidden_sizes: list[int] | None = None,
    seed: int | None,
    race: str = "random",
    replay_buffer_size: int | None = None,
    dueling: bool = False,
) -> tuple[Any, float]:
    """Pre-fill an SC2NeuralDQNPolicy replay buffer with demonstration transitions.

    Each demo step is matched to the nearest row in DISCRETE_ACTIONS by L1
    distance and pushed into the policy's replay buffer.  The bc_loss returned
    is the fill fraction (transitions / capacity).

    Returns (SC2NeuralDQNPolicy, fill_fraction).
    """
    from games.sc2.actions import DISCRETE_ACTIONS
    from games.sc2.sc2_policies import SC2NeuralDQNPolicy

    size = {} if replay_buffer_size is None else {"replay_buffer_size": replay_buffer_size}
    policy = SC2NeuralDQNPolicy(
        obs_spec=obs_spec, hidden_sizes=hidden_sizes, seed=seed, race=race, dueling=dueling, **size
    )
    policy.bc_clone = True
    n = len(obs_arr)
    da = DISCRETE_ACTIONS  # (M, 4)

    # Build done flags: last step of each episode is done.
    done_flags = np.zeros(n, dtype=bool)
    if episode_starts is not None:
        ep_starts = np.asarray(episode_starts, dtype=int)
        for s in ep_starts[1:]:
            if 0 < s <= n:
                done_flags[s - 1] = True
    done_flags[n - 1] = True

    # Vectorised nearest-action matching: batch to keep memory reasonable.
    batch = 2048
    action_indices = np.empty(n, dtype=int)
    for start in range(0, n, batch):
        end = min(start + batch, n)
        acts_b = act_arr[start:end].astype(np.float32)  # (B, 4)
        diffs = np.abs(da[np.newaxis, :, :] - acts_b[:, np.newaxis, :]).sum(axis=2)  # (B, M)
        action_indices[start:end] = np.argmin(diffs, axis=1)

    for t in range(n - 1):
        done = bool(done_flags[t])
        next_obs = np.zeros_like(obs_arr[t]) if done else obs_arr[t + 1]
        policy._replay.push(
            obs_arr[t],
            int(action_indices[t]),
            1.0,
            next_obs,
            done,
        )
    # Last step: terminal — zero next_obs so the Bellman target is unaffected
    policy._replay.push(
        obs_arr[n - 1],
        int(action_indices[n - 1]),
        1.0,
        np.zeros_like(obs_arr[n - 1]),
        True,
    )

    bc_loss = float(len(policy._replay)) / max(policy._buf_maxlen, 1)
    return policy, bc_loss


def _iter_episodes_from_dataset(dataset: dict) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(obs_seq, act_seq)`` episode pairs from a dataset dict.

    Works with both file-loaded datasets (numpy arrays) and raw dict datasets
    (numpy arrays or lists).
    """
    obs_all = dataset["obs"]
    act_all = dataset["actions"]
    ep_starts = np.asarray(dataset["episode_starts"], dtype=int)
    ep_lengths = np.asarray(dataset["episode_lengths"], dtype=int)
    for start, length in zip(ep_starts.tolist(), ep_lengths.tolist()):
        yield obs_all[start : start + length], act_all[start : start + length]


def _fit_bc_lstm_supervised(
    episodes: list[tuple[np.ndarray, np.ndarray]],
    obs_spec: ObsSpec,
    *,
    hidden_size: int,
    lr: float,
    epochs: int,
    seed: int | None,
) -> tuple[Any, float]:
    """Supervised training of an SC2LSTMPolicy output head from episode sequences.

    Only the output head (W_out, b_out) is trained; LSTM gate weights are kept
    at their random initialisation.  Forward passes run through the LSTM to
    collect hidden states, which are then used as inputs to the output head.
    Loss = cross-entropy on fn_idx head + cross-entropy on spatial cell head.

    Returns (SC2LSTMEvolutionPolicy, avg_loss_last_epoch).
    """
    from games.sc2.sc2_policies import (
        _SPATIAL_GRID,
        N_FUNCTION_IDS,
        SC2LSTMEvolutionPolicy,
        SC2LSTMPolicy,
    )

    lstm = SC2LSTMPolicy(obs_spec=obs_spec, hidden_size=hidden_size, seed=seed)
    h_sz = hidden_size
    scales = obs_spec.scales.astype(np.float32)

    def _vsig(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))

    # Collect (h_t, fn_idx_t, cell_idx_t) across all episodes via forward pass.
    all_h: list[np.ndarray] = []
    all_fn: list[int] = []
    all_sp: list[int] = []

    grid = np.array(_SPATIAL_GRID, dtype=np.float64)  # (N_LSTM_SPATIAL_CELLS, 2)

    for obs_ep, act_ep in episodes:
        h_state = np.zeros(h_sz, dtype=np.float32)
        c_state = np.zeros(h_sz, dtype=np.float32)
        for t in range(len(obs_ep)):
            x = obs_ep[t].astype(np.float32) / scales
            hx = np.concatenate([h_state, x])
            f = _vsig(lstm._W_f @ hx + lstm._b_f)
            ig = _vsig(lstm._W_i @ hx + lstm._b_i)
            g = np.tanh(lstm._W_g @ hx + lstm._b_g)
            o = _vsig(lstm._W_o @ hx + lstm._b_o)
            c_state = f * c_state + ig * g
            h_state = o * np.tanh(c_state)
            all_h.append(h_state.copy())
            all_fn.append(int(act_ep[t, 0]))
            xy = act_ep[t, 1:3].astype(np.float64)
            cell_idx = int(np.argmin(np.sum((grid - xy) ** 2, axis=1)))
            all_sp.append(cell_idx)

    if not all_h:
        # No steps — return untrained policy
        evo = SC2LSTMEvolutionPolicy(obs_spec=obs_spec, hidden_size=hidden_size, seed=seed)
        evo.initialize_from_champion(lstm)
        evo.bc_clone = True
        return evo, float("inf")

    H_arr = np.array(all_h, dtype=np.float64)  # (N, h_sz)
    fn_arr = np.array(all_fn, dtype=int)
    sp_arr = np.array(all_sp, dtype=int)
    N_total = len(H_arr)

    rng = np.random.default_rng(seed)
    avg_loss = float("inf")
    for epoch in range(epochs):
        order = rng.permutation(N_total)
        total_loss = 0.0
        n_batches = 0
        for start in range(0, N_total, 256):
            idx = order[start : start + 256]
            h_b = H_arr[idx]  # (B, h_sz)
            fn_b = fn_arr[idx]
            sp_b = sp_arr[idx]
            B = len(idx)

            W_out = lstm._W_out.astype(np.float64)
            b_out = lstm._b_out.astype(np.float64)
            out = h_b @ W_out.T + b_out  # (B, N_OUTPUT)

            fn_logits = out[:, :N_FUNCTION_IDS]
            sp_logits = out[:, N_FUNCTION_IDS:]

            # --- CE on fn head ---
            fn_shift = fn_logits - fn_logits.max(axis=1, keepdims=True)
            exp_fn = np.exp(fn_shift)
            sm_fn = exp_fn / exp_fn.sum(axis=1, keepdims=True)
            ce_fn = -float(np.mean(np.log(np.maximum(sm_fn[np.arange(B), fn_b], 1e-10))))

            # --- CE on spatial head ---
            sp_shift = sp_logits - sp_logits.max(axis=1, keepdims=True)
            exp_sp = np.exp(sp_shift)
            sm_sp = exp_sp / exp_sp.sum(axis=1, keepdims=True)
            ce_sp = -float(np.mean(np.log(np.maximum(sm_sp[np.arange(B), sp_b], 1e-10))))

            total_loss += ce_fn + ce_sp
            n_batches += 1

            # --- gradients ---
            d_fn = sm_fn.copy()
            d_fn[np.arange(B), fn_b] -= 1.0
            d_fn /= B
            d_sp = sm_sp.copy()
            d_sp[np.arange(B), sp_b] -= 1.0
            d_sp /= B
            d_out = np.concatenate([d_fn, d_sp], axis=1)  # (B, N_OUTPUT)

            lstm._W_out = (W_out - lr * (d_out.T @ h_b)).astype(np.float32)
            lstm._b_out = (b_out - lr * d_out.sum(axis=0)).astype(np.float32)

        avg_loss = total_loss / max(n_batches, 1)
        logger.info("BC lstm epoch %d/%d: avg_loss=%.6f", epoch + 1, epochs, avg_loss)

    # Wrap in evolution policy
    evo = SC2LSTMEvolutionPolicy(obs_spec=obs_spec, hidden_size=hidden_size, seed=seed)
    evo.initialize_from_champion(lstm)
    evo.bc_clone = True
    return evo, avg_loss


def _fit_bc_cnn(
    obs_arr: np.ndarray,
    act_arr: np.ndarray,
    obs_spec: ObsSpec,
    *,
    n_channels: int,
    seed: int | None,
) -> tuple[Any, float]:
    """Random-projection warm-start for SC2CNNEvolutionPolicy.

    Since the CNN's conv layers cannot be meaningfully fitted from flat
    observations, the conv weights are zeroed and the FC layer is replaced by
    a random projection from obs_dim → FC_DIM.  The output heads (W_fn, W_sp)
    are then fitted via closed-form least squares on the projected features.

    Returns (SC2CNNEvolutionPolicy, mean_squared_residual_on_fn_head).
    """
    from games.sc2.cnn_policy import (
        _GRID_XY,
        _N_SPATIAL_CELLS,
        SC2CNNEvolutionPolicy,
    )
    from games.sc2.sc2_policies import N_FUNCTION_IDS

    policy = SC2CNNEvolutionPolicy(n_channels=n_channels, obs_spec=obs_spec, seed=seed)
    policy.bc_clone = True
    model = policy._template  # SC2CNNModel — source of architecture info

    rng = np.random.default_rng(seed)
    scales = obs_spec.scales.astype(np.float64)
    obs_dim = obs_spec.dim
    FC_DIM = model._FC_DIM  # 256
    pool_flat = model._pool_flat  # 1024

    N = len(obs_arr)

    # Random projection: obs_dim → FC_DIM (replaces conv + pool path with zeros)
    W3_flat = (rng.standard_normal((FC_DIM, obs_dim)) / np.sqrt(obs_dim)).astype(np.float32)
    b3 = np.zeros(FC_DIM, dtype=np.float32)

    # Compute projected features H = relu(norm_obs @ W3_flat.T)
    norm_obs = obs_arr.astype(np.float64) / scales
    H = np.maximum(0.0, norm_obs @ W3_flat.T.astype(np.float64))  # (N, FC_DIM)

    # --- fn head lstsq ---
    fn_idx_arr = act_arr[:, 0].astype(int)
    Y_fn = np.zeros((N, N_FUNCTION_IDS), dtype=np.float64)
    Y_fn[np.arange(N), fn_idx_arr] = 1.0
    W_fn_fit, _, _, _ = np.linalg.lstsq(H, Y_fn, rcond=None)  # (FC_DIM, N_FUNCTION_IDS)

    # --- spatial head lstsq ---
    # Use batched distance computation to avoid the (N, _N_SPATIAL_CELLS) OOM matrix.
    # Then solve H^T H W = H^T Y via scatter-add rather than materialising Y_sp.
    xy_arr = act_arr[:, 1:3].astype(np.float64)
    grid_xy = np.array(_GRID_XY, dtype=np.float64)  # (_N_SPATIAL_CELLS, 2)
    _DIST_BATCH = 4096
    sp_indices = np.empty(N, dtype=np.intp)
    for _s in range(0, N, _DIST_BATCH):
        _e = min(_s + _DIST_BATCH, N)
        _d = np.sum((xy_arr[_s:_e, np.newaxis, :] - grid_xy[np.newaxis, :, :]) ** 2, axis=2)
        sp_indices[_s:_e] = np.argmin(_d, axis=1)
    # Normal equations: (H^T H) W_sp = H^T Y_sp
    # H^T Y_sp[j, c] = sum_{t: sp_indices[t]==c} H[t, j]; use scatter-add on H^T Y_sp.T
    HtH = H.T @ H  # (FC_DIM, FC_DIM)
    HtY_sp = np.zeros((FC_DIM, _N_SPATIAL_CELLS), dtype=np.float64)
    np.add.at(HtY_sp.T, sp_indices, H)
    W_sp_fit, _, _, _ = np.linalg.lstsq(HtH, HtY_sp, rcond=None)  # (FC_DIM, _N_SPATIAL_CELLS)

    # Build champion model with warm weights
    champion = model.with_flat(model.to_flat())  # structural copy
    champion.W1 = np.zeros_like(champion.W1)
    champion.W2 = np.zeros_like(champion.W2)
    champion.b1 = np.zeros_like(champion.b1)
    champion.b2 = np.zeros_like(champion.b2)
    # W3: shape (FC_DIM, pool_flat + obs_dim) — zero the conv portion, use W3_flat for obs portion
    champion.W3 = np.zeros((FC_DIM, pool_flat + obs_dim), dtype=np.float32)
    champion.W3[:, pool_flat:] = W3_flat
    champion.b3 = b3.copy()
    champion.W_fn = W_fn_fit.T.astype(np.float32)  # (N_FUNCTION_IDS, FC_DIM)
    champion.b_fn = np.zeros(N_FUNCTION_IDS, dtype=np.float32)
    champion.W_sp = W_sp_fit.T.astype(np.float32)  # (_N_SPATIAL_CELLS, FC_DIM)
    champion.b_sp = np.zeros(_N_SPATIAL_CELLS, dtype=np.float32)

    # Seed policy champion and distribution mean
    policy._champion = champion
    policy._mean = champion.to_flat().astype(np.float64)

    # BC loss = mean squared residual on fn head predictions
    H_pred_fn = H @ W_fn_fit  # (N, N_FUNCTION_IDS)
    bc_loss = float(np.mean((H_pred_fn - Y_fn) ** 2))
    return policy, bc_loss


def _fit_bc_tabular(
    obs_arr: np.ndarray,
    act_arr: np.ndarray,
    obs_spec: ObsSpec,
    *,
    target: str,
    n_bins: int,
    seed: int | None,
    max_states: int | None = None,
) -> tuple[Any, float]:
    """Seed Q-table and visit-count tables from binned demo (state, action_idx) pairs.

    Each demonstration step is discretised into a state key and matched to
    the nearest row in DISCRETE_ACTIONS by L1 distance.  The Q-table is
    seeded with normalised visit counts (Q[s][a] = count(s,a)/count(s)) and
    the count tables are populated for UCB exploration.

    Returns (EpsilonGreedyPolicy or UCBQPolicy, 0.0).
    """
    from framework.policies import EpsilonGreedyPolicy, UCBQPolicy, _discretize_obs
    from games.sc2.actions import DISCRETE_ACTIONS

    da = DISCRETE_ACTIONS
    scales = obs_spec.scales

    if target == "epsilon_greedy":
        policy: Any = EpsilonGreedyPolicy(obs_spec, da, n_bins=n_bins, max_states=max_states)
        policy.bc_clone = True
    else:
        policy = UCBQPolicy(obs_spec, da, n_bins=n_bins, max_states=max_states)

    n = len(obs_arr)

    # Vectorised nearest-action matching
    batch = 2048
    action_indices = np.empty(n, dtype=int)
    for start in range(0, n, batch):
        end = min(start + batch, n)
        acts_b = act_arr[start:end].astype(np.float32)
        diffs = np.abs(da[np.newaxis, :, :] - acts_b[:, np.newaxis, :]).sum(axis=2)
        action_indices[start:end] = np.argmin(diffs, axis=1)

    for t in range(n):
        obs = obs_arr[t].astype(np.float32)
        state = _discretize_obs(obs, scales, n_bins)
        action_idx = int(action_indices[t])

        # Capped insert path: evicts least-recently-used states past max_states (#536).
        policy._q(state)[action_idx] += 1.0
        policy._n(state)[action_idx] += 1.0
        policy._n_s[state] = policy._n_s.get(state, 0) + 1
        policy._touch(state)

    # Normalise Q-values to action-frequency distribution: q[s,a] = count(s,a)/count(s)
    for state, q in policy._q_table.items():
        total = policy._n_s.get(state, 0)
        if total > 0:
            q /= total

    return policy, 0.0


# ---------------------------------------------------------------------------
# Public fit_bc entry point
# ---------------------------------------------------------------------------

_SB3_TARGETS: frozenset[str] = frozenset({"ppo", "a2c", "sac", "td3", "qr_dqn", "recurrent_ppo"})
_SUPPORTED_TARGETS: frozenset[str] = frozenset(
    {
        "sc2_reinforce",
        "sc2_genetic",
        "sc2_cmaes",
        "sc2_neural_net",
        "sc2_neural_dqn",
        "sc2_lstm",
        "sc2_cnn",
        "epsilon_greedy",
        "ucb_q",
    }
)


def fit_bc(
    dataset: dict | str | pathlib.Path,
    obs_spec: ObsSpec,
    *,
    target: str = "sc2_reinforce",
    hidden_sizes: list[int] | None = None,
    bc_epochs: int = 10,
    bc_learning_rate: float = 1e-3,
    bc_batch_size: int = 256,
    bc_ignore_noop: bool = True,
    seed: int | None = None,
    n_channels: int = 1,
    n_bins: int = DEFAULT_N_BINS,
    bc_lstm_hidden_size: int = 64,
    fn_subset: Any = None,
    covariance: str = "full",
    agent_race: str = "random",
    replay_buffer_size: int | None = None,
    dueling: bool = False,
) -> tuple[Any, float]:
    """Pre-train a policy on a demonstration dataset via behaviour cloning.

    Parameters
    ----------
    dataset :
        A dict returned by :func:`load_dataset`, or a path to a ``.npz``
        file written by :func:`build_dataset`.
    obs_spec :
        Observation spec used to normalise observations before fitting.
    target :
        Policy architecture to train.  Supported values:

        * ``"sc2_reinforce"`` (default) — two-head MLP trained via
          mini-batch gradient descent.
        * ``"sc2_genetic"`` — linear least-squares fit into
          ``SC2MultiHeadLinearPolicy``.
        * ``"sc2_cmaes"`` — same linear fit as ``sc2_genetic``, then seeds
          the CMA-ES distribution mean.
        * ``"sc2_neural_net"`` — MSE regression into ``SC2NeuralNetPolicy``
          via mini-batch SGD.
        * ``"sc2_neural_dqn"`` — pre-fills the DQN replay buffer with demo
          transitions matched to the nearest ``DISCRETE_ACTIONS`` row.
        * ``"sc2_lstm"`` — trains the LSTM output head (W_out/b_out) via
          cross-entropy SGD while keeping gate weights frozen.
        * ``"sc2_cnn"`` — random-projection warm-start: zeroes conv weights
          and fits the FC+head via least squares on projected obs.
        * ``"epsilon_greedy"`` / ``"ucb_q"`` — seeds the Q-table and visit
          counts from binned demo (state, action) pairs.

        SB3 policies (``"ppo"``, ``"a2c"``, ``"sac"``, ``"td3"``,
        ``"qr_dqn"``, ``"recurrent_ppo"``) are not supported for SC2 and
        raise ``ValueError``.

    hidden_sizes :
        Hidden-layer widths of ``"sc2_reinforce"`` and ``"sc2_neural_net"``
        (default ``[128, 64]``) and of ``"sc2_neural_dqn"`` (default: the
        policy's own).
    bc_epochs :
        Full passes over the dataset (gradient targets only).
    bc_learning_rate :
        Gradient step size (gradient targets only).
    bc_batch_size :
        Mini-batch size (gradient targets only).
    bc_ignore_noop :
        Drop steps where ``fn_idx == 0`` (no-op) before fitting.
        Not applied to ``"sc2_lstm"`` (which reconstructs per-episode
        sequences directly from the dataset).
    seed :
        Optional RNG seed for reproducibility.
    n_channels :
        Number of CNN spatial channels (``"sc2_cnn"`` only).
    n_bins :
        Observation bins per dimension for tabular discretisation
        (``"epsilon_greedy"`` / ``"ucb_q"`` only).
    bc_lstm_hidden_size :
        LSTM hidden state size (``"sc2_lstm"`` only).
    fn_subset :
        Function subset of the action head (``"sc2_genetic"`` / ``"sc2_cmaes"``
        only); demonstration steps outside it are dropped.
    covariance :
        CMA-ES covariance mode (``"sc2_cmaes"`` only), so that the trainer
        state written here loads in the training run.
    agent_race :
        ``agent_race`` of the training run, recorded in the champion of
        ``"sc2_reinforce"``, ``"sc2_neural_net"`` and ``"sc2_neural_dqn"`` and
        applied as its race mask.
    replay_buffer_size, dueling :
        Of the training run (``"sc2_neural_dqn"`` only); ``None`` keeps the
        policy's buffer size.

    Returns
    -------
    (policy, final_bc_loss)
        *policy* is the fitted policy object.  *final_bc_loss* is the
        average loss over the last epoch for gradient targets, the
        normalised residual for linear targets, the replay-buffer fill
        fraction for DQN, or ``0.0`` for tabular targets.

    Raises
    ------
    ValueError
        If *target* is an SB3 policy or unknown, or if the dataset is
        empty after the optional no-op filter.
    """
    if target in _SB3_TARGETS:
        raise ValueError(
            f"BC warm-start for target={target!r} is not supported: SB3 policies are "
            "gated off SC2 and cannot be seeded from a demonstration dataset."
        )
    if target not in _SUPPORTED_TARGETS:
        raise ValueError(f"Unknown BC target {target!r}. Supported: {sorted(_SUPPORTED_TARGETS)}.")

    if not isinstance(dataset, dict):
        dataset = load_dataset(str(dataset))

    # sc2_lstm needs episode sequences — handle before flat filtering
    if target == "sc2_lstm":
        missing = [k for k in ("episode_starts", "episode_lengths") if k not in dataset]
        if missing:
            raise ValueError(
                f"Dataset is missing keys required for sc2_lstm BC: {missing}. "
                "Re-extract the dataset with episode boundary tracking enabled."
            )
        episodes = list(_iter_episodes_from_dataset(dataset))
        return _fit_bc_lstm_supervised(
            episodes,
            obs_spec,
            hidden_size=bc_lstm_hidden_size,
            lr=bc_learning_rate,
            epochs=bc_epochs,
            seed=seed,
        )

    obs_arr = dataset["obs"].astype(np.float32)
    act_arr = dataset["actions"].astype(np.float32)

    if bc_ignore_noop:
        fn_idx_all = act_arr[:, 0].astype(int)
        keep = fn_idx_all != 0
        n_before = len(obs_arr)
        obs_arr = obs_arr[keep]
        act_arr = act_arr[keep]
        logger.info(
            "bc_ignore_noop: kept %d / %d steps (dropped %d no-ops)", len(obs_arr), n_before, n_before - len(obs_arr)
        )

    if len(obs_arr) == 0:
        raise ValueError("Empty dataset after filtering — no non-noop steps available for BC.")

    if target == "sc2_genetic":
        return _fit_bc_linear(obs_arr, act_arr, obs_spec, fn_subset)

    if target == "sc2_cmaes":
        return _fit_bc_cmaes(obs_arr, act_arr, obs_spec, fn_subset, covariance)

    if target == "sc2_neural_net":
        return _fit_bc_neural_net(
            obs_arr,
            act_arr,
            obs_spec,
            hidden_sizes=hidden_sizes if hidden_sizes is not None else [128, 64],
            lr=bc_learning_rate,
            epochs=bc_epochs,
            batch_size=bc_batch_size,
            seed=seed,
            race=agent_race,
        )

    if target == "sc2_neural_dqn":
        return _fit_bc_dqn(
            obs_arr,
            act_arr,
            obs_spec,
            episode_starts=dataset.get("episode_starts"),
            hidden_sizes=hidden_sizes,
            seed=seed,
            race=agent_race,
            replay_buffer_size=replay_buffer_size,
            dueling=dueling,
        )

    if target == "sc2_cnn":
        return _fit_bc_cnn(obs_arr, act_arr, obs_spec, n_channels=n_channels, seed=seed)

    if target in ("epsilon_greedy", "ucb_q"):
        return _fit_bc_tabular(obs_arr, act_arr, obs_spec, target=target, n_bins=n_bins, seed=seed)

    # sc2_reinforce (default)
    return _fit_bc_mlp(
        obs_arr,
        act_arr,
        obs_spec,
        hidden_sizes=hidden_sizes if hidden_sizes is not None else [128, 64],
        lr=bc_learning_rate,
        epochs=bc_epochs,
        batch_size=bc_batch_size,
        seed=seed,
        race=agent_race,
    )


# ---------------------------------------------------------------------------
# run — backward-compat shim
#
# The canonical orchestrator is now :func:`framework.bc.run`, driven by an
# :class:`games.sc2.bc_adapter.SC2BCAdapter`.  This shim preserves the old
# call signature for external scripts and the SC2 test suite.
# ---------------------------------------------------------------------------


def run(
    replay_dir: str | pathlib.Path,
    experiment_dir: str | pathlib.Path,
    obs_spec: ObsSpec,
    *,
    target: str = "sc2_reinforce",
    player_id: int | str = "winner",
    race: str | None = None,
    max_replays: int | None = None,
    step_mul: int = 1,
    screen_size: int = 64,
    minimap_size: int = 64,
    hidden_sizes: list[int] | None = None,
    bc_epochs: int = 10,
    bc_learning_rate: float = 1e-3,
    bc_batch_size: int = 256,
    bc_ignore_noop: bool = True,
    seed: int | None = None,
    n_channels: int = 1,
    n_bins: int = DEFAULT_N_BINS,
    bc_lstm_hidden_size: int = 64,
    fn_subset: Any = None,
    covariance: str = "full",
    agent_race: str = "random",
    replay_buffer_size: int | None = None,
    dueling: bool = False,
) -> dict:
    """Drive an SC2 BC run end to end.

    Implementation mirrors :func:`framework.bc.run`, but resolves
    ``validate_replay_dir``, ``build_dataset``, and ``load_dataset`` through
    this module's namespace so tests that ``patch.multiple("games.sc2.replay_bc",
    ...)`` continue to work after the canonical names moved to
    :mod:`framework`.
    """
    import tempfile

    from framework.bc_io import save_summary
    from framework.policies import BasePolicy, trainer_state_path

    experiment_dir = pathlib.Path(experiment_dir)
    experiment_dir.mkdir(parents=True, exist_ok=True)

    race_filter: str | None = None
    if race and race.lower() not in ("", "any"):
        race_filter = race.lower()

    validate_replay_dir(replay_dir, race=race_filter)

    with tempfile.TemporaryDirectory() as tmp:
        demos_path = pathlib.Path(tmp) / "demos.npz"
        meta = build_dataset(
            replay_dir,
            demos_path,
            obs_spec=obs_spec,
            player_id=player_id,
            race=race_filter,
            step_mul=step_mul,
            screen_size=screen_size,
            minimap_size=minimap_size,
            max_replays=max_replays,
        )
        dataset = load_dataset(demos_path)

    policy, bc_loss = fit_bc(
        dataset,
        obs_spec,
        target=target,
        hidden_sizes=hidden_sizes,
        bc_epochs=bc_epochs,
        bc_learning_rate=bc_learning_rate,
        bc_batch_size=bc_batch_size,
        bc_ignore_noop=bc_ignore_noop,
        seed=seed,
        n_channels=n_channels,
        n_bins=n_bins,
        bc_lstm_hidden_size=bc_lstm_hidden_size,
        fn_subset=fn_subset,
        covariance=covariance,
        agent_race=agent_race,
        replay_buffer_size=replay_buffer_size,
        dueling=dueling,
    )

    weights_path = str(experiment_dir / "policy_weights.yaml")
    champion = getattr(policy, "_champion", None)
    if champion is not None and hasattr(champion, "save") and callable(champion.save):
        champion.save(weights_path)
    else:
        policy.save(weights_path)
    write_obs_fingerprint(weights_path, obs_spec)
    _npz = weights_path.replace(".yaml", ".npz")
    _logged = _npz if not pathlib.Path(weights_path).exists() and pathlib.Path(_npz).exists() else weights_path
    logger.info("BC: saved weights → %s", _logged)

    if isinstance(policy, BasePolicy):
        ts_path = trainer_state_path(weights_path)
        policy.save_trainer_state(ts_path)
        logger.info("BC: saved trainer state → %s", ts_path)

    fn_idx_all = dataset["actions"][:, 0].astype(int)
    unique_fns, counts = np.unique(fn_idx_all, return_counts=True)
    fn_histogram = {int(k): int(v) for k, v in zip(unique_fns, counts)}

    summary = {
        "n_replays_kept": int(meta["n_episodes"]),
        "n_replays_skipped_race": int(meta.get("n_replays_skipped_race", 0)),
        "n_actions_unreversible": int(meta.get("n_actions_unreversible", 0)),
        "n_episodes": int(meta["n_episodes"]),
        "n_pairs": int(meta["n_steps"]),
        "fn_idx_histogram": fn_histogram,
        "bc_player_id": str(player_id),
        "bc_race": race if race else "any",
        "bc_target": target,
        "final_bc_loss": float(bc_loss),
        "replay_extraction": REPLAY_EXTRACTION_VERSION,
    }
    save_summary(experiment_dir, summary)
    logger.info("BC summary written → %s", experiment_dir / "bc_summary.json")
    return summary
