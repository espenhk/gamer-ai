<#
.SYNOPSIS
    Crash-restart supervisor for a single long-horizon TMNF training run (issue #489).

.DESCRIPTION
    Thin wrapper around scripts/run_supervised.py (the cross-platform
    supervisor, which can also be run locally with no VM at all). Repeatedly
    runs `main.py <Experiment> --game tmnf --no-interrupt` and restarts it
    whenever it exits non-zero (crash, TMInterface disconnect,
    transient game-process death, etc). Each restart resumes from the SB3
    checkpoint/replay-buffer files written by the crash-safe resume mechanism
    (issue #488, PR #488) instead of retraining from scratch — see
    CLAUDE.md's "Crash-safe resume" section for how `total_timesteps()` and
    `checkpoint_freq` make this safe.

    This script assumes the experiment directory already exists with the
    desired training_params.yaml / reward_config.yaml (e.g. materialized once
    via `grid_search.py games/tmnf/config/gs_sac_long_horizon.yaml --game tmnf`,
    or hand-created). It does not create or edit experiment config itself.

    Intended for a single Azure VM provisioned via infrastructure/environment/
    (not the distributed coordinator/worker pool — see infrastructure/README.md's
    "Single-VM unattended long-horizon run" section). Set worker_vm_count = 1
    and point worker_command at this script (see that section for the exact
    Terraform variable values).

.PARAMETER GridConfig
    Single-combo grid-search YAML to supervise (default: the SAC long-horizon
    config). The supervisor runs `grid_search.py <GridConfig> --no-interrupt`,
    so the experiment lands in experiments/tmnf/sac/<track>/<base_name>/ and
    every restart resumes its SB3 checkpoint.

.PARAMETER Experiment
    Alternative to -GridConfig: supervise `main.py <Experiment>` instead. Note
    main.py derives the experiment directory from the MASTER training_params
    policy_type (genetic), not from a SAC config.

.PARAMETER RepoDir
    Path to the cloned repo on the VM (setup_and_run.ps1's default clone
    target). Default: C:\tmnf-ai.

.PARAMETER AlertWebhookUrl
    Optional URL (Slack/Discord/ntfy-style) that receives a message when the
    run completes or the supervisor gives up. Falls back to the
    GAMER_AI_ALERT_WEBHOOK environment variable. Treat the URL as a secret.

.PARAMETER DeallocateOnComplete
    After the final alert, deallocate this Azure VM (via its managed identity)
    so compute billing stops. Disks are kept.

.PARAMETER MaxRestarts
    Give up after this many restarts (0 = unlimited, the default — appropriate
    for a genuinely unattended multi-day run).

.PARAMETER RestartDelaySeconds
    Wait this long before restarting after a crash, so a persistent failure
    (e.g. TMInterface never reconnecting) doesn't spin-loop.

.EXAMPLE
    powershell -File run_supervised.ps1 -DeallocateOnComplete

.EXAMPLE
    # As a Terraform worker_command (single quotes shown for clarity; use the
    # exact quoting your shell/terraform.tfvars requires):
    worker_command = "powershell -File C:\tmnf-ai\infrastructure\environment\run_supervised.ps1 -DeallocateOnComplete"
#>

param(
    [string]$GridConfig = "games/tmnf/config/gs_sac_long_horizon.yaml",

    [string]$Experiment = "",

    [string]$RepoDir = "C:\tmnf-ai",

    [int]$MaxRestarts = 0,

    [int]$RestartDelaySeconds = 30,

    [string]$AlertWebhookUrl = "",

    [switch]$DeallocateOnComplete
)

$ErrorActionPreference = "Stop"

Push-Location $RepoDir
try {
    $argList = @("run", "python", "scripts/run_supervised.py")
    if ($Experiment) { $argList += $Experiment } else { $argList += @("--grid-config", $GridConfig) }
    $argList += @(
        "--game", "tmnf",
        "--max-restarts", $MaxRestarts,
        "--restart-delay", $RestartDelaySeconds
    )
    if ($AlertWebhookUrl) { $argList += @("--alert-webhook", $AlertWebhookUrl) }
    if ($DeallocateOnComplete) { $argList += "--deallocate-azure-vm" }

    & poetry @argList
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
