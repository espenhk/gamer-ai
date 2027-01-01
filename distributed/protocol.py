"""
Shared dataclasses and JSON serialisation for distributed grid search.

ComboSpec     — sent from coordinator to worker describing one work item
ResultPayload — sent from worker back to coordinator with the result

ExperimentData serialisation round-trips through dataclasses.asdict() + JSON.
Numpy arrays are converted to lists on the way out; reconstruction is done
via experiment_from_dict() which rebuilds the full dataclass tree.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

# ---------------------------------------------------------------------------
# Wire types
# ---------------------------------------------------------------------------

#: Default game name used when no game is specified in a ComboSpec or work
#: request.  Kept here so coordinator and worker reference the same value.
DEFAULT_GAME: str = "tmnf"


@dataclasses.dataclass
class ComboSpec:
    """One grid-search combination, ready for a worker to execute."""

    name: str
    # The track/map override of the grid (--track or the config's top-level track:),
    # "" when there is none and training_params names the track/map.
    track: str
    training_params: dict[str, Any]
    reward_params: dict[str, Any]
    game: str = DEFAULT_GAME
    # Set when the grid uses a BC warm start: file name -> SHA-256 of each BC file.
    # A worker must have the same files (--bc-warmstart-dir) or it refuses the combo.
    bc_files: dict[str, str] | None = None
    # Filled in by the coordinator on dispatch; 0 / "" when not dispatched.
    attempt: int = 0
    run_id: str = ""
    # What the coordinator's monitor shows as the track/map. Not sent to workers.
    label: str = ""


@dataclasses.dataclass
class ResultPayload:
    """Serialised experiment result posted by a worker to the coordinator."""

    name: str
    data_json: str  # ExperimentData serialised via experiment_to_json()


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------


def _default(obj: Any) -> Any:
    """Custom encoder: numpy arrays/scalars → plain Python, dataclasses → dict."""
    try:
        import numpy as np

        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
    except ImportError:
        pass
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")


def experiment_to_json(data: Any) -> str:
    """Serialise an ExperimentData instance to a JSON string."""
    return json.dumps(dataclasses.asdict(data), default=_default)


def experiment_from_dict(d: dict[str, Any]) -> Any:
    """Reconstruct an ExperimentData instance from a plain dict (e.g. from JSON)."""
    from framework.analytics import (
        ColdStartRestartResult,
        ColdStartSimResult,
        ExperimentData,
        GreedySimResult,
        ProbeResult,
        RunTrace,
    )

    def _trace(t: dict | None) -> RunTrace | None:
        if t is None:
            return None
        return RunTrace(
            pos_x=t.get("pos_x", []),
            pos_z=t.get("pos_z", []),
            throttle_state=t.get("throttle_state", []),
            total_reward=t.get("total_reward", 0.0),
            track_progress=t.get("track_progress"),
            finished=t.get("finished"),
            mean_lateral_offset_m=t.get("mean_lateral_offset_m"),
            canonical_score=t.get("canonical_score"),
            speed_trace=t.get("speed_trace", []),
            time_ms=t.get("time_ms", []),
            throttle_every=t.get("throttle_every", 1),
        )

    def _probe(p: dict) -> ProbeResult:
        return ProbeResult(
            action_idx=p["action_idx"],
            action_name=p["action_name"],
            reward=p["reward"],
            trace=_trace(p.get("trace")),
        )

    def _cs_sim(s: dict) -> ColdStartSimResult:
        return ColdStartSimResult(
            sim=s["sim"],
            reward=s["reward"],
            throttle_counts=s["throttle_counts"],
            total_steps=s["total_steps"],
            trace=_trace(s.get("trace")),
            termination_reason=s.get("termination_reason"),
        )

    def _cs_restart(r: dict) -> ColdStartRestartResult:
        return ColdStartRestartResult(
            restart=r["restart"],
            sims=[_cs_sim(s) for s in r.get("sims", [])],
            best_reward=r["best_reward"],
            beat_probe_floor=r["beat_probe_floor"],
        )

    def _greedy_sim(s: dict) -> GreedySimResult:
        # from_dict folds legacy top-level SC2 fields into ``game_extras`` and
        # restores int action_counts keys that JSON turned into strings.
        return GreedySimResult.from_dict({**s, "trace": _trace(s.get("trace"))})

    return ExperimentData(
        experiment_name=d["experiment_name"],
        probe_results=[_probe(p) for p in d.get("probe_results", [])],
        cold_start_restarts=[_cs_restart(r) for r in d.get("cold_start_restarts", [])],
        greedy_sims=[_greedy_sim(s) for s in d.get("greedy_sims", [])],
        probe_floor=d.get("probe_floor"),
        weights_file=d.get("weights_file", ""),
        reward_config_file=d.get("reward_config_file", ""),
        training_params=d.get("training_params", {}),
        timings=d.get("timings", {}),
        track=d.get("track", ""),
        early_stopped=d.get("early_stopped", False),
        early_stop_sim=d.get("early_stop_sim"),
        code_version=d.get("code_version", ""),
    )


def combo_to_dict(spec: ComboSpec) -> dict[str, Any]:
    d = dataclasses.asdict(spec)
    del d["label"]
    if spec.bc_files is None:
        del d["bc_files"]  # workers of an earlier version know no such field
    return d


def combo_from_dict(d: dict[str, Any]) -> ComboSpec:
    return ComboSpec(**d)


def result_to_dict(payload: ResultPayload) -> dict[str, Any]:
    return dataclasses.asdict(payload)


def result_from_dict(d: dict[str, Any]) -> ResultPayload:
    return ResultPayload(**d)
