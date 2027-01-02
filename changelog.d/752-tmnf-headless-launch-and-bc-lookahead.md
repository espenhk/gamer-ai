section: Fixed

- **Headless TMNF launches no longer stall in the map intro** (#752). The loader sent the `map` command
  again every 30 s, which started the load over, so an intro that ended later than that never ended. It is
  now not sent once the map is loaded, and `run.sh` presses Return to end the intro. A launch attempt ends
  with a race whose clock advances, or with an error naming the stage and the game killed. New:
  `TMNF_LOAD_TIMEOUT` (180) and `TMNF_LOAD_ATTEMPTS` (5) for `run.sh`.
- `run.sh` limits starting Wine to 60 s; a hung or failed start counts as a failed attempt, and SIGTERM
  is honoured meanwhile (#752).
- A TMNF client is deregistered only after its message thread has stopped, so that the game does not keep
  it and miss the next one (#752).
- Connecting to TMInterface waits up to 120 s instead of 15 s (`TMNF_CONNECT_TIMEOUT_S`), tries again if
  the game does not answer or refuses the client, and logs each failed attempt (#752).
- When `give_up()` never restarts the race, the reset's error now says so (#598).
- TMNF `--bc` uses the configured `n_lookahead_points` / `lookahead_step_spacing` for the demonstrations
  and the fit. Before, it always used the 3-point default. Clones made with another schedule: run `--bc`
  again (#630).
