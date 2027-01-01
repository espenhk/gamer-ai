# Infrastructure code for running Azure VMs as runner infrastructure for the project

## Deployment

First time deploying, deploy resources in the following order:

1. auth: copy `auth/terraform.tfvars.example` to `auth/terraform.tfvars` (untracked), fill it in, then terraform init, plan, apply
2. remote_state: terraform init, plan, apply
3. make a backend-config file based on backend.conf.example, place in environment/, fill in the values for your backend as deployed from remote_state
4. in environment/, run

```sh
 terraform init terraform init -backend-config=backend.conf
```

5. then terraform plan and apply

### Auth stage

`auth/` creates the project resource group (`resource_group_name`, must equal
`rg-<project_name>` of `environment/`) and a service principal with
`Contributor` on that resource group only. It has a single GitHub OIDC
federated credential, for `repo:<github_repo>:ref:refs/heads/main`; there is no
`pull_request` or feature-branch credential and no client secret, so workflows
must log in with `azure/login` using OIDC. The `repo:` subject does not follow a
repository rename: update `github_repo` and re-apply when the repo is renamed.
The Graph permission `Application.ReadWrite.All` is not requested.

Tag values (`common_tags`) are supplied from the untracked `terraform.tfvars`
in `auth/` and `environment/`, never committed.

An environment already applied with the old layout owns the resource group in
its state: run `terraform state rm azurerm_resource_group.main` in `environment/`
and `terraform import azurerm_resource_group.main <rg id>` in `auth/` before
applying either stage.

## Running/stopping VMs

To stop your VMs:

```sh
az vm deallocate --ids $(az vm list -g rg-tmnf --query "[].id" -o tsv)
```

To re-start them:

```sh
az vm start --ids $(az vm list -g rg-tmnf --query "[].id" -o tsv)
```

## Multi-game distributed training

All worker VMs automatically install every supported game on first boot.  To
run a distributed experiment for a specific game:

### 1. Choose your game and token

Edit `terraform.tfvars` (copy from `terraform.tfvars.example`):

```hcl
worker_game    = "tmnf"          # or sc2, torcs, beamng, car_racing
worker_command = ""              # leave empty for initial setup
grid_token     = "mysharedtoken"
coordinator_ip = ""              # fill in after coordinator is deployed
```

### 2. Deploy / re-apply

```sh
terraform apply
```

All worker VMs will install all games on their next boot and start runtime
services for the selected `worker_game`.

### 3. Start the coordinator (on the coordinator VM)

SSH/RDP into the coordinator VM and run:

```sh
cd C:\tmnf-ai
$env:TMNF_GRID_TOKEN = "mysharedtoken"
poetry run python grid_search.py config/my_grid.yaml --game tmnf --distribute
```

The worker VMs join only after step 4, which takes minutes. By default the
coordinator also starts one local worker, and if that one exits it stops 30 s
later, before any VM is back. When workers join later, add `--local-workers 0`
(the coordinator then waits without a limit), or keep the local worker and add a
larger `--worker-idle-timeout`, such as `1800`. See
[`docs/distributed.md`](../docs/distributed.md).

Note the coordinator's private IP address (visible in Azure Portal or
`terraform output`).

### 4. Configure workers to connect

Update `terraform.tfvars` with the coordinator's private IP and re-apply:

```hcl
coordinator_ip = "10.0.0.5"
worker_command = "python -m distributed.worker --coordinator http://10.0.0.5:5555 --token mysharedtoken --game tmnf --no-interrupt --max-failed-polls 0"
```

```sh
terraform apply
```

The boot task runs `worker_command` once per boot, so keep
`--max-failed-polls 0`: without it a worker that finds no coordinator exits after
about 5 minutes, and nothing starts it again until the next boot.

Workers will pick up the new startup command on their next boot.  To trigger
an immediate restart:

```sh
az vm restart --ids $(az vm list -g rg-tmnf --query "[].id" -o tsv)
```

### 5. Switching games

To switch from TMNF to SC2 (for example), update `terraform.tfvars`:

```hcl
worker_game    = "sc2"
worker_command = "python -m distributed.worker --coordinator http://10.0.0.5:5555 --token mysharedtoken --game sc2 --no-interrupt --max-failed-polls 0"
```

Then `terraform apply` and restart the VMs.  Because all games were installed
on first boot, no additional installation time is needed.

### Manually running setup_and_run.ps1 on a worker

```powershell
# Setup only (all games installed, SC2 runtime services started):
.\setup_and_run.ps1 -Game sc2

# Setup + start a distributed worker for SC2:
.\setup_and_run.ps1 -Game sc2 "python -m distributed.worker --coordinator http://10.0.0.5:5555 --token mytoken --game sc2 --no-interrupt --max-failed-polls 0"

# Dry run to inspect what would be installed:
.\setup_and_run.ps1 -Game torcs -DryRun
```

## Single-VM unattended long-horizon run (issue #489)

Some experiments — the TMNF long-horizon SAC run being the first — are a
single multi-day training job, not a grid search. Use one `environment/`
Windows VM directly, **not** the distributed coordinator/worker pool above:
there is no grid to split across workers, so the coordinator/worker HTTP
protocol and `--distribute` machinery in `grid_search.py` would only add
moving parts with nothing to coordinate.

This section documents the intended setup; it is **not** something this
repo's automation provisions or runs on your behalf — renting the VM hours
and kicking off the run are deliberate, human-approved actions (real Azure
spend, a real multi-day job against a live TMNF process).

### 1. Size and provision a single worker VM

In `terraform.tfvars`:

```hcl
worker_vm_count = 1                 # one experiment, not a grid search
worker_game     = "tmnf"
worker_command  = ""                # fill in after step 2 (see step 3)
```

Deploy with the usual `terraform init` / `plan` / `apply` sequence described
above. `worker_vm_count = 1` still deploys through the same `environment/`
module as the coordinator/worker pool — it's the same VM shape, just one of
them, driven directly rather than via the distributed protocol.

### 2. Prerequisites on the VM

RDP in once and install the deep-RL extras (the repo is already cloned to
`C:\tmnf-ai` by the Terraform extension):

```powershell
cd C:\tmnf-ai
poetry install --with deep_rl   # pulls stable-baselines3 + torch, needed for policy_type: sac
```

`gs_sac_long_horizon.yaml` (issues #489, #494) is a single-combo grid-search
template — see its header comment — pinning `n_lidar_rays: 16`,
`policy_type: sac`, a starting `policy_params` budget, `action_window_ticks: 5`
and `checkpoint_freq` sized for a multi-day run. **Do not run
`grid_search.py` on it by hand** (that trains the whole budget unsupervised),
and **do not point `main.py` at the experiment name**: `main.py` derives its
directory from the *master* `training_params.yaml` (`policy_type: genetic`), i.e.
`experiments/tmnf/genetic/...`, and would start an unrelated genetic run. The
supervisor below wraps `grid_search.py` so the run lands in
`experiments/tmnf/sac/a03_centerline/gs_sac_long_horizon/` and every restart
resumes that directory's SB3 checkpoint. (`grid_search.py` rewrites the
directory's `training_params.yaml`/`reward_config.yaml` from the YAML on each
start, so edit the YAML, not the copies, mid-run.)

### 3. Hand off to the crash-restart supervisor

In `terraform.tfvars`:

```hcl
worker_command = "powershell -File C:\\tmnf-ai\\infrastructure\\environment\\run_supervised.ps1 -DeallocateOnComplete"
```

`terraform apply` and restart the VM (or run the same command over RDP).
`run_supervised.ps1` is a thin wrapper around
[`scripts/run_supervised.py`](../scripts/run_supervised.py) with
`--grid-config games/tmnf/config/gs_sac_long_horizon.yaml`. It restarts the run
when it exits non-zero, with exponential backoff, and **gives up after 5
consecutive attempts that each fail within 10 minutes** (`--max-fast-failures`,
`--fast-failure-s`) so a deterministic crash (missing `deep_rl`, TMInterface not
running, bad config) cannot loop and bill forever; a run that occasionally
crashes after real progress keeps going. The supervisor stops once the run
exits cleanly. To verify which directory it will use without training:
`poetry run python -c "import sys; sys.path.insert(0,'scripts'); import run_supervised as r, pathlib; print(r.resolve_experiment_dir(game='tmnf', grid_config=pathlib.Path('games/tmnf/config/gs_sac_long_horizon.yaml')))"`.

### 4. Stop billing + alert when the run finishes

- **Deallocate.** With `-DeallocateOnComplete` (`--deallocate-azure-vm`), the VM
  deallocates *itself* after the final alert, on clean completion **and** when
  the supervisor gives up. It uses the VM's managed identity against the ARM
  `deallocate` endpoint. **This is opt-in in Terraform:** set
  `enable_self_deallocate = true`, which creates one resource-group-scoped custom
  role (VM read + deallocate only) and assigns it to each VM's identity at that
  VM's scope. Role definitions/assignments
  need Owner or User Access Administrator; the repo's own service principal
  (`infrastructure/auth`, Contributor on the resource group only, no User Access
  Administrator) cannot create them, so apply with a principal that can. With
  the variable off, the deallocate call fails: the supervisor then sends a
  **second alert, "deallocate FAILED ... VM is STILL RUNNING"**, and you must
  stop it yourself: `az vm deallocate -g rg-<project_name> -n vm-<project_name>-0`.
  Disks are kept; a deallocated VM still pays for disks and the static IP.
- **Alert.** Set `GAMER_AI_ALERT_WEBHOOK` (machine-wide env var on the VM, so
  the URL stays out of tfvars/state) or pass `-AlertWebhookUrl`. Slack/Discord-
  style webhooks get JSON with `text` and `content`; for
  [ntfy.sh](https://ntfy.sh) use the Python supervisor's `--alert-format plain`.
  Alerts: completion, giving up, deallocate failure; all also appended to
  `supervisor_alerts.log` in the experiment directory. The URL is never logged.
  Treat it as a secret. No heartbeat: silence longer than expected means check
  the VM.
- **Stall alert (opt-in).** `--stall-timeout-s 5400` (≈ a few checkpoint
  intervals) sends an alert if no `*_sb3_checkpoint.zip`/weights file in the
  experiment directory changes for that long — i.e. a hung process or one that
  crashes before reaching a checkpoint. It only alerts; it never kills the run
  or deallocates the VM. Pass it via the Python supervisor.
- **"FAILED" does not always mean lost.** If end-of-run analytics fails after
  training finished, restarts fail fast and the give-up alert says FAILED even
  though training completed. Before assuming the run was lost, check the
  experiment directory for the final `*_sb3_checkpoint.zip` / `*_sb3_model.zip`
  and `results/`.
- **Re-boot safety.** On completion a `RUN_COMPLETE` marker is written in the
  experiment directory (computed up front with the same adapter call
  `grid_search.py`/`main.py` use, so it is stable across reboots). The boot-time
  scheduled task re-runs the supervisor, which sees the marker and exits
  without alerting or deallocating again. Delete it (or `--ignore-marker`) to
  train further.

### 5. Run it locally instead (no VM)

No Azure needed. On a machine with TMNF + TMInterface:

```bash
poetry install --with deep_rl
poetry run python scripts/run_supervised.py \
    --grid-config games/tmnf/config/gs_sac_long_horizon.yaml \
    --alert-webhook https://ntfy.sh/my-topic --alert-format plain
```

This is the whole flow: it creates and resumes
`experiments/tmnf/sac/a03_centerline/gs_sac_long_horizon/`. Omit
`--alert-webhook` to only log to `supervisor_alerts.log`; never pass
`--deallocate-azure-vm` locally (it just logs a failure and sends a warning
alert).

### 6. Monitor

Progress is visible the same way as any other experiment: the `results/`
analytics output under the experiment directory, plus #481's canonical-score
tracking once that lands. No separate dashboard is provisioned for this.
