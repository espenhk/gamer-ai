"""When ``_run_episode`` calls ``on_episode_start`` around a warm-up (#593)."""

import numpy as np
import pytest

from framework.training import _run_episode


class _Env:
    def __init__(self, length: int) -> None:
        self.length = length
        self.steps = 0

    def step(self, action):
        self.steps += 1
        return np.zeros(2), 0.0, self.steps >= self.length, False, {"step": self.steps}


class _Policy:
    def __init__(self) -> None:
        self.events: list[tuple] = []

    def on_episode_start(self, **kwargs) -> None:
        self.events.append(("start", kwargs["info"]))

    def __call__(self, obs):
        self.events.append(("call",))
        return np.zeros(3)

    def update(self, *args, **kwargs) -> None:
        pass


@pytest.mark.parametrize(
    "warmup_steps, length, start_info, calls",
    [
        (0, 3, {"step": 0}, 3),  # no warm-up: the reset info
        (2, 3, {"step": 2}, 1),  # the info of the last warm-up step
        (5, 3, {"step": 3}, 0),  # the episode ends inside the warm-up
    ],
)
def test_episode_starts_once_before_the_first_policy_action(warmup_steps, length, start_info, calls):
    policy = _Policy()
    _run_episode(
        _Env(length),
        policy,
        np.zeros(2),
        warmup_action=np.zeros(3),
        warmup_steps=warmup_steps,
        reset_info={"step": 0},
    )
    assert policy.events == [("start", start_info)] + [("call",)] * calls
