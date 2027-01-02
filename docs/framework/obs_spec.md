# `ObsSpec` and `ObsDim`

**Source:** `framework/obs_spec.py` · **You implement:**
`games/<name>/obs_spec.py`

`ObsSpec` is the single source of truth for a game's flat observation
vector: feature **names**, **scales**, and **order**. All framework code
that needs feature names, normalisation scales, or dimensionality operates
on an `ObsSpec` rather than bare lists, so it never has to know what any
particular feature means.

You create one module-level `ObsSpec` constant per game and hand it to the
framework via `GameSpec.obs_spec` (see [`run_config.md`](run_config.md)).

## `ObsDim` — one feature

```python
@dataclass(frozen=True)
class ObsDim:
    name: str          # unique feature name, e.g. "speed_ms"
    scale: float       # divisor applied before the value reaches a policy
    description: str    # human-readable, shown in analytics labels
```

## `ObsSpec` — the ordered collection

```python
spec = ObsSpec([
    ObsDim("speed_ms",         50.0, "Vehicle speed in m/s"),
    ObsDim("lateral_offset_m",  5.0, "Metres from centreline"),
    ...
])
```

| Member | Returns | Use |
|---|---|---|
| `spec.dim` (also `len(spec)`) | `int` | Total feature count → your env's `observation_space` shape. |
| `spec.names` | `list[str]` | Ordered feature names → policy weight keys, analytics labels. |
| `spec.scales` | `np.ndarray` (float32) | Divisor array, shape `(dim,)`. |
| `spec.dims` | `list[ObsDim]` | The full ordered list. |
| `spec.with_lidar(n_rays)` | `ObsSpec` | Returns a new spec with `n_rays` extra `lidar_i` dims (scale `1.0`); returns `self` unchanged when `n_rays == 0`. |

## Normalisation convention

Policies normalise the raw observation by dividing by the scales:

```python
obs_normalised = raw_obs / spec.scales
```

Choose each `scale` so the normalised value lands roughly in `[-1, 1]`
across typical play. This matters because linear and tabular policies treat
all features on an equal footing — a feature with a 50× larger raw range
would otherwise dominate every dot product and every mutation step. Pick
the scale as the rough max magnitude of the raw feature (e.g. top speed
~50 m/s → `scale=50.0`).

## Ordering invariant

The order of `ObsDim` entries **is** the layout of the observation vector.
Your env's `_build_obs` (see [`base_env.md`](base_env.md)) must emit
values in exactly this order, and policy weight files key off the names in
this order. Append new features at the **end** — see auto-migration below.

## Changing a scale

Weights are only valid for the scales they were trained with. A game that
changes a scale, and nothing else about the feature, sets
`GameSpec.former_obs_scales` (feature name -> former scale; CarRacing does). A
saved policy is then continued (resume, `--eval`) with the scales in its record,
or with the former ones if it was saved without a record; a run that starts
over uses and records the current ones. `warm_start_from` across scales is
refused, and so is a saved policy whose record cannot be read
(`obs_spec_as_trained` in `framework/obs_fingerprint.py`). A record with a
scale that is not a positive number counts as unreadable. The rest of this
section is what happens otherwise.

## Changing how a feature is computed

A change that keeps names and scales (what a feature counts, say) is invisible in the record, so the game gives the
new computation a versioned name in `ObsSpec(dims, behaviours=("own_units_on_top_v1",))` (StarCraft II does). The
record lists the names; a saved policy is continued with those it was recorded with (none for one saved before), and a
run that starts over gets the current ones. A source of other behaviours is refused as a `warm_start_from` source; a
BC warm start is run with the clone's. The env computes the features, so the game also sets
`GameSpec.env_factory_for(obs_spec)`, which returns the env factory for those behaviours
(used only when they differ from `GameSpec.obs_spec`'s)
(`obs_spec_as_trained` and `recorded_behaviours` in `framework/obs_fingerprint.py`).

## Loading under another scale

For `--eval`, only the path in `framework/evaluate.py` applies
`former_obs_scales`. `games/tmnf/eval.py`, `games/atari/eval.py` and
`games/sc2/play.py` load saved policies without it, so one of those games must
route its loading through `obs_spec_as_trained` before it sets the field.

A run that
starts without saved weights (and BC pre-training) writes the names and scales
to `policy_weights_obs_scales.json` next to the weights
(`framework/obs_fingerprint.py`). Loading them, or an SB3 model, under other
names or scales logs a warning that lists the changes; it never blocks the
load. The record is not refreshed on resume, so the warning stays until you
train under a new experiment name. That works for every policy;
`--re-initialize` does not replace an SB3 run, which resumes its crash
checkpoint (unless the run is refused, see below). Weights saved before this record existed only get a one-line
notice.

The one exception: a game that sets `GameSpec.io_encoding` (MineRL, Rocket League, TORCS, and Atari for continuous-head policies)
records that tag too, and saved weights or models without it are refused with a
`ValueError`, including as a `warm_start_from` source.

With `--re-initialize`, the saved policy is moved to `discarded/<timestamp>/`
in the experiment directory (`framework/discard.py`, newest 5 kept; see
[Starting over](../../README.md#starting-over---re-initialize)), so that a run
which stops before saving cannot leave old weights next to a new record.

The record is one of the files that move. The new run writes one with the
current scales, and `--restore-discarded` brings the old record back with its
weights. `--re-initialize` (`main.py`, `grid_search.py` and distributed
workers) deletes none of the policy's files; the only thing removed is the
oldest `discarded/` set beyond the newest 5. An SB3 run that resumes its crash
checkpoint moves nothing, and keeps its record and its scales.

## The auto-migration story ("missing key → 0.0")

Because weight files key on feature **names**, you can extend an `ObsSpec`
without invalidating existing champions:

- **Adding a feature** (append a new `ObsDim` at the end): old weight files
  simply lack that key. `WeightedLinearPolicy` initialises any missing
  feature weight to `0.0`, logging a one-line warning that the loaded dim
  doesn't match the current obs dim. The old champion loads and behaves
  exactly as before (the new feature contributes nothing until trained).
- **LIDAR** is the canonical example: `spec.with_lidar(n_rays)` appends
  `lidar_0 … lidar_{n-1}`, and pre-LIDAR weight files migrate via the same
  missing-key path.

This is why you should only ever **append** features and never rename or
reorder existing ones — a rename looks like "drop the old feature, add a
new zero-initialised one". See [`policies.md`](policies.md) for the
weight-file format that makes this work.

## Worked example

```python
# games/mygame/obs_spec.py
from framework.obs_spec import ObsSpec, ObsDim

MYGAME_OBS_SPEC = ObsSpec([
    ObsDim("speed_ms",         50.0, "Vehicle speed in m/s"),
    ObsDim("lateral_offset_m",  5.0, "Metres from centreline (neg=left)"),
    ObsDim("yaw_error_rad",     3.14159, "Track heading minus car heading"),
    ObsDim("track_progress",    1.0, "Fraction of track completed [0,1]"),
])

# Optionally append n LIDAR rays at runtime:
#   spec = MYGAME_OBS_SPEC.with_lidar(training_params["n_lidar_rays"])
```
