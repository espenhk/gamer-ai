"""SC2 replay BC against the installed PySC2 and s2clientprotocol (issue #592).

``test_sc2_replay_bc.py`` replaces both libraries with stubs, which hid four
crashes. Here they are real: only the SC2 process (controller and run config) is
faked, and it answers with real protobuf messages. No SC2 binary is needed.

The scenario runs in a subprocess because other test modules leave their stubs in
``sys.modules``. It is skipped when PySC2 is not installed.
"""

from __future__ import annotations

import contextlib
import pathlib
import subprocess
import sys

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _python(code: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", code, *args],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_replays_to_weights_with_real_protocol_modules(tmp_path):
    # games.sc2 first: it patches random.shuffle, without which PySC2 does not import on 3.11.
    probe = _python("import games.sc2, pysc2.lib.features, s2clientprotocol.common_pb2")
    if probe.returncode != 0:
        pytest.skip("pysc2 / s2clientprotocol not installed")

    result = _python(
        "import sys; from tests.test_sc2_replay_bc_realmodules import _scenario; _scenario(sys.argv[1])",
        str(tmp_path),
    )

    assert result.returncode == 0, result.stderr


def _scenario(tmp: str) -> None:
    """Run ``--bc``'s replay pipeline end to end; executed in a fresh interpreter."""
    import json
    import logging
    import os

    # isort: off
    import games.sc2  # noqa: F401  (patches random.shuffle, so before pysc2 on Python 3.11)
    from pysc2 import run_configs
    from s2clientprotocol import common_pb2, raw_pb2, sc2api_pb2, score_pb2, spatial_pb2, ui_pb2
    # isort: on

    from pysc2.lib import features

    from games.sc2 import client, replay_bc
    from games.sc2.actions import FUNCTION_IDS
    from games.sc2.obs_spec import get_spec

    # Record what the replay path asks PySC2 for.
    interfaces = []
    real_features_from_game_info = features.features_from_game_info

    def features_from_game_info(*args, **kwargs):
        built = real_features_from_game_info(*args, **kwargs)
        transform = built.transform_obs

        def transform_obs(obs):
            out = transform(obs)
            interfaces.append("raw_units" in out)
            return out

        built.transform_obs = transform_obs
        return built

    features.features_from_game_info = features_from_game_info

    fn_idx = {name: idx for idx, name in FUNCTION_IDS.items()}

    select_army = sc2api_pb2.Action(action_ui=ui_pb2.ActionUI(select_army=ui_pb2.ActionSelectArmy()))
    move = sc2api_pb2.Action(
        action_feature_layer=spatial_pb2.ActionSpatial(
            unit_command=spatial_pb2.ActionSpatialUnitCommand(
                ability_id=16,  # Move
                target_screen_coord=common_pb2.PointI(x=63, y=0),
            )
        )
    )
    # PySC2 cannot reverse a raw-only action and raises ValueError for it.
    raw_only = sc2api_pb2.Action(
        action_raw=raw_pb2.ActionRaw(unit_command=raw_pb2.ActionRawUnitCommand(ability_id=16)),
    )

    def response(actions, *, minerals, over=False):
        obs = sc2api_pb2.ResponseObservation(
            actions=actions,
            observation=sc2api_pb2.Observation(
                game_loop=1,
                player_common=sc2api_pb2.PlayerCommon(player_id=1, minerals=minerals),
                score=score_pb2.Score(score=7),
            ),
        )
        if over:
            obs.player_result.add(player_id=1, result=sc2api_pb2.Victory)
        return obs

    replay_info = sc2api_pb2.ResponseReplayInfo(
        map_name="Simple64",
        local_map_path="Melee/Simple64.SC2Map",
        player_info=[
            sc2api_pb2.PlayerInfoExtra(
                player_info=sc2api_pb2.PlayerInfo(player_id=pid, race_actual=common_pb2.Terran),
                player_result=sc2api_pb2.PlayerResult(player_id=pid, result=outcome),
            )
            for pid, outcome in ((1, sc2api_pb2.Victory), (2, sc2api_pb2.Defeat))
        ],
    )

    class Controller:
        def replay_info(self, replay_data):
            return replay_info

        def start_replay(self, request):
            assert request.map_data == b"map"
            assert request.options.raw and request.options.score
            assert (request.options.feature_layer.resolution.x, request.options.feature_layer.width) == (64, 24)
            self.options = request.options
            assert request.disable_fog is False is client.DISABLE_FOG  # as the live agent (issue #635)
            # Each observation lists the actions that led to it.
            self.responses = iter(
                [
                    response([], minerals=50),
                    response([select_army], minerals=60),
                    response([raw_only], minerals=70),
                    response([move], minerals=80, over=True),
                ]
            )

        def game_info(self):
            return sc2api_pb2.ResponseGameInfo(
                map_name="Simple64",
                options=self.options,
                start_raw=raw_pb2.StartRaw(map_size=common_pb2.Size2DI(x=64, y=64)),
                player_info=[
                    sc2api_pb2.PlayerInfo(player_id=pid, type=sc2api_pb2.Participant, race_requested=common_pb2.Terran)
                    for pid in (1, 2)
                ],
            )

        def observe(self):
            return next(self.responses)

        def step(self, count):
            pass

    class RunConfig:
        def start(self, want_rgb):
            return contextlib.nullcontext(Controller())

        def replay_data(self, replay_path):
            # PySC2 joins relative paths onto the SC2 install's replay dir.
            assert os.path.isabs(replay_path), replay_path
            return pathlib.Path(replay_path).read_bytes()

        def map_data(self, map_name, players=None):
            assert (map_name, players) == ("Melee/Simple64.SC2Map", 2)
            return b"map"

    run_configs.get = RunConfig

    ids = {name: int(getattr(features.actions.FUNCTIONS, name).id) for name in ("move_camera", "select_control_group")}
    assert ids["move_camera"] == replay_bc._MOVE_CAMERA_ID
    calls = [features.actions.FunctionCall(ids["select_control_group"], []), features.actions.FunctionCall(7, [[0]])]
    assert replay_bc._pick_best_action(calls, "first_non_noop") is calls[1]

    os.chdir(tmp)
    pathlib.Path("replays").mkdir()
    pathlib.Path("replays/game.SC2Replay").write_bytes(b"replay")
    spec = get_spec("Simple64")

    pairs = list(replay_bc.replay_observations("replays/game.SC2Replay", player_id="winner", obs_spec=spec))
    assert [list(action) for _obs, action in pairs] == [
        [fn_idx["select_army"], 0.5, 0.5, 0.0],
        [fn_idx["Move_screen"], 1.0, 0.0, 0.0],
    ]
    # The observation before each action, and the last step's action is not lost.
    assert [obs[list(spec.names).index("minerals")] for obs, _action in pairs] == [50, 70]

    # Only move_attack needs raw_units (unit tags for its own-unit slots); without
    # them cloning would match slots by position while the live agent uses tags.
    for preset in ("minigame", "ladder", "rich", "move_attack"):
        interfaces.clear()
        preset_spec = get_spec("Simple64", preset=preset)
        list(replay_bc.replay_observations("replays/game.SC2Replay", player_id="winner", obs_spec=preset_spec))
        assert interfaces and all(seen == (preset == "move_attack") for seen in interfaces), preset

    # The skipped raw-only action is reported per replay and reaches the summary.
    warnings: list[str] = []
    handler = logging.Handler(logging.WARNING)
    handler.emit = lambda record: warnings.append(record.getMessage())
    replay_bc.logger.addHandler(handler)

    summary = replay_bc.run("replays", "experiment", obs_spec=spec, target="sc2_reinforce", bc_epochs=1)
    assert "game.SC2Replay: skipped 1 of 3 action(s) PySC2 cannot reverse" in warnings
    assert summary["n_actions_unreversible"] == 1
    interfaces.clear()
    replay_bc.run(
        "replays", "tagged", obs_spec=get_spec("Simple64", preset="move_attack"), target="sc2_reinforce", bc_epochs=1
    )
    assert interfaces and all(interfaces)
    assert json.loads(pathlib.Path("experiment/bc_summary.json").read_text())["n_actions_unreversible"] == 1
    assert pathlib.Path("experiment/policy_weights.yaml").is_file()
