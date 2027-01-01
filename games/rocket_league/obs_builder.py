"""RLGym 1.2 observation builder for :data:`ROCKET_LEAGUE_OBS_SPEC`.

RLGym's ``DefaultObs`` returns values already divided by its own coefficients,
in another order, so it cannot be used: this builder returns the spec's 142
features, raw, in spec order.

It has the four methods ``rlgym.envs.Match`` calls on an
``rlgym.utils.obs_builders.ObsBuilder`` (``get_obs_space``, ``reset``,
``pre_step``, ``build_obs``) and reads ``GameState`` / ``PlayerData`` /
``PhysicsObject`` attributes as named in RLGym 1.2.0.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from games.rocket_league.obs_spec import BASE_OBS_DIM

_ORANGE_TEAM = 1  # rlgym.utils.common_values.ORANGE_TEAM
_BACK_WALL_Y = 5120.0  # common_values.BACK_WALL_Y
_GOAL_Z = 642.775 / 2  # common_values.GOAL_HEIGHT / 2
# Seen from a player's own side: the goal to score in is at +y.
_OPP_GOAL = np.array([0.0, _BACK_WALL_Y, _GOAL_Z])
_OWN_GOAL = np.array([0.0, -_BACK_WALL_Y, _GOAL_Z])

_CAR_DIM = 18
_MATES = 2
_OPPONENTS = 3
_NEAREST_PADS = 10

# (x, y) of the 34 boost pads, in the order of ``GameState.boost_pads``
# (``common_values.BOOST_LOCATIONS``).
_PAD_XY = np.array(
    [
        (0, -4240), (-1792, -4184), (1792, -4184), (-3072, -4096), (3072, -4096), (-940, -3308),
        (940, -3308), (0, -2816), (-3584, -2484), (3584, -2484), (-1788, -2300), (1788, -2300),
        (-2048, -1036), (0, -1024), (2048, -1036), (-3584, 0), (-1024, 0), (1024, 0),
        (3584, 0), (-2048, 1036), (0, 1024), (2048, 1036), (-1788, 2300), (1788, 2300),
        (-3584, 2484), (3584, 2484), (0, 2816), (-940, 3310), (940, 3308), (-3072, 4096),
        (3072, 4096), (-1792, 4184), (1792, 4184), (0, 4240),
    ],
    dtype=np.float64,
)  # fmt: skip


def _car(player: Any, inverted: bool) -> np.ndarray:
    car = player.inverted_car_data if inverted else player.car_data
    return np.concatenate(
        [
            car.position,
            car.linear_velocity,
            car.angular_velocity,
            car.forward(),
            car.up(),
            [float(player.on_ground), float(player.has_flip), player.boost_amount],
        ]
    )


class RocketLeagueObsBuilder:
    """Builds one player's raw observation.  Holds no per-episode state.

    Players are seen from their own side (the mirrored data for orange).  The
    slots of teammates and opponents who are not in the match stay zero.
    """

    def get_obs_space(self) -> None:
        return None  # Match then takes the shape from a build_obs call

    def reset(self, initial_state: Any) -> None:
        pass

    def pre_step(self, state: Any) -> None:
        pass

    def build_obs(self, player: Any, state: Any, previous_action: np.ndarray) -> np.ndarray:
        inverted = player.team_num == _ORANGE_TEAM
        ball = state.inverted_ball if inverted else state.ball
        pads = np.asarray(state.inverted_boost_pads if inverted else state.boost_pads)
        car = _car(player, inverted)
        car_pos, car_vel = car[0:3], car[3:6]

        others = [p for p in state.players if p.car_id != player.car_id]
        mates = [_car(p, inverted) for p in others if p.team_num == player.team_num][:_MATES]
        opps = [_car(p, inverted) for p in others if p.team_num != player.team_num][:_OPPONENTS]
        empty = np.zeros(_CAR_DIM)
        mates += [empty] * (_MATES - len(mates))
        rel_opp1 = opps[0][0:3] - car_pos if opps else np.zeros(3)
        opps += [empty] * (_OPPONENTS - len(opps))

        rel_ball_pos = ball.position - car_pos
        rel_ball_vel = ball.linear_velocity - car_vel
        dist = float(np.linalg.norm(rel_ball_pos))
        towards = float(np.dot(car_vel, rel_ball_pos)) / dist if dist > 1e-6 else 0.0
        goal_dists = [np.linalg.norm(goal - pos) for pos in (ball.position, car_pos) for goal in (_OPP_GOAL, _OWN_GOAL)]
        nearest = np.argsort(np.linalg.norm(_PAD_XY - car_pos[:2], axis=1), kind="stable")[:_NEAREST_PADS]

        obs = np.concatenate(
            [
                car,
                ball.position,
                ball.linear_velocity,
                ball.angular_velocity,
                *mates,
                *opps,
                rel_ball_pos,
                rel_ball_vel,
                [dist, towards],
                goal_dists,
                rel_opp1,
                pads[nearest],
            ]
        ).astype(np.float32)
        if obs.shape != (BASE_OBS_DIM,):
            raise ValueError(f"Rocket League observation has shape {obs.shape}, expected ({BASE_OBS_DIM},)")
        return obs
