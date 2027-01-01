# Distributed training and infrastructure

Moved from `CLAUDE.md` (#539).

## Distributed training (`distributed/`)

Scale grid search across multiple Windows VMs by splitting combinations over coordinator + worker pool.

- `distributed/coordinator.py` — HTTP work-queue server. Bearer-token auth; heartbeat-based re-queue of stalled jobs.
- `distributed/worker.py` — polls `/work`, runs `train_rl()` locally against its TMInterface session, posts `ExperimentData` back to `/result`.
- `distributed/protocol.py` — `ComboSpec` / `ResultPayload` dataclasses + JSON (de)serialization shared by both sides.

Entry point: `python grid_search.py <config> --distribute` (coordinator mode). Workers launched independently on each VM.

**Local multi-instance.** `python grid_search.py <config> --distribute
--local-workers N` runs the coordinator and spawns `N` worker
subprocesses on the same host (one experiment per worker — inter-run
parallelism, distinct from SC2's intra-run `n_workers`). Worker launches
are staggered to avoid startup races; tune with `--local-worker-stagger`
(seconds, default `5.0`; `0` to disable) or the
`distribute.local_worker_stagger` config key.

**LAN safety / multi-machine home networks.** Distributed mode now defaults to
LAN-only request filtering: the coordinator accepts only loopback/private/
link-local source IPs. Configure `--bind-host` (or `distribute.bind_host`) to
choose the listening interface, and pass `--allow-non-lan` only when you
explicitly want public/non-LAN clients. The coordinator also defaults to
`--local-workers 1`, so the driver node contributes one local worker while
remote workers run on other machines.

**BC warm start.** With `--bc-warmstart-dir` (or an inline `bc:` section) the
coordinator changes no experiment folder for it: each worker starts its run from
the BC weights. Local workers are given the directory. A worker that you start
yourself needs `--bc-warmstart-dir <dir>` as well; on another machine, first copy
the coordinator's BC directory there (its `policy_weights.yaml` / `.npz`,
`policy_weights_qtable.npz`, `trainer_state.npz` and
`policy_weights_obs_scales.json`, whichever exist; an inline `bc:` section writes
it to `<base_name>__bc_warmstart`). Copy `bc_summary.json` too. Workers do not
compare it, so nothing reports it missing, but an SC2 gradient clone
(`sc2_reinforce`, `sc2_neural_dqn`) made by an older version carries its
`bc_clone` mark only through that file: without it the worker trains the clone
with the clone's own hyperparameters (learning rate included) instead of the
combination's. A worker without the flag, or whose files
differ from the coordinator's, refuses the combination with that reason and exits.
A refusal does not use one of the combination's attempts: it is re-queued for
another worker (see "When the coordinator gives up").

**Failures, retries and lost results.** A worker whose `train_rl()` raises
reports it with `POST /fail` (carrying the dispatch's attempt number, so a late
report from a timed-out dispatch is ignored). The coordinator re-queues the
combo until it has been dispatched `--max-attempts` times (default `3`, or
`distribute.max_attempts`; heartbeat timeouts count too), then records it as
failed so the grid finishes without it; failed combos are logged and shown as
`failed` in `/status` and the monitor. Finished results are saved to
`experiments/_distributed_pending/` (tagged with the coordinator's `run_id`,
at most 50 files) and `POST /result` is retried with backoff
(`--post-retries`, default `5`); an undelivered result is re-posted later
instead of retraining, kept on any status but `400`, and discarded if it
belongs to a different coordinator run. A `401` or `403` stops the worker with
a non-zero exit. See the "Failures, retries and lost results" section of the
README for the same details.

**When the coordinator gives up.** It never gives up on a combination that a
worker is running. Otherwise:

| Situation | What happens |
|---|---|
| Local workers were started and one is still running | It waits (a worker that is still starting sends nothing). |
| Every local worker has exited and combinations are left | It stops once no worker has sent a request for 30 s (or `--worker-idle-timeout`), with each local worker's exit code and last 20 lines of stderr. A remote worker that is polling or running keeps it waiting. |
| No local worker was started (`--local-workers 0`) | It waits for workers to join, logging "Waiting for workers" every minute. `--worker-idle-timeout S` (`distribute.worker_idle_timeout`, default `0` = off) makes it stop when none has been connected for `S` seconds; use at least 15, as an idle worker polls every 5. |
| A worker refused the grid (BC warm-start files) and no worker has run anything since | After `--refusal-timeout` (`distribute.refusal_timeout`, default `600` s) with nothing running, every queued combination is recorded as failed, naming the workers that refused and why. A heartbeat, result or ordinary failure from any worker resets this. |

When it stops for lack of workers, the results that did arrive are saved in their
experiment folders, and `grid_search.py` exits non-zero without writing the grid
summary. Run the grid again to finish it.

**A worker without a coordinator.** A worker gives up after
`--max-failed-polls` consecutive polls of `GET /work` that got no answer or an
error status (default `60` polls 5 s apart, about five minutes, longer if requests
time out; `0` retries forever) and exits non-zero. A finished grid does not
end that way: the coordinator goes on answering for up to 7 s, until every worker
that is not local has seen it complete, so those exit 0. Results it had not delivered stay in
`experiments/_distributed_pending/`.
Give a worker that is started at boot (such as the Azure `GamerAI-Setup` task)
`--max-failed-polls 0`, so that it waits for a coordinator started later by hand.

**SC2 map-access gate.** When several PySC2 binaries boot on one host,
`SC2Env` construction is serialised through a cross-process gate enforcing
a minimum gap between map loads. Tunable via env vars:
`GAMER_AI_SC2_MAP_GAP_S` (gap seconds, default `5.0`; `0` disables) and
`GAMER_AI_SC2_MAP_LOCK_PATH` (custom timestamp-file path, mainly for tests).

## Infrastructure (Azure)

Three-stage Terraform stack under `infrastructure/` provisions distributed training fleet.

- `auth/` — service principal + role assignments.
- `remote_state/` — storage account for shared Terraform state.
- `environment/` — Windows 11 Pro VMs (1 coordinator + N workers), Key Vault for admin passwords, NSG allows RDP only from single configured IP.

See `infrastructure/README.md` for operational commands (plan/apply, start/stop/deallocate, worker scaling).
