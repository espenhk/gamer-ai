"""
Stage B: merge many single-ghost TMNF replays into one, coloured from red (start
of training) to green (end of training). Runs anywhere; no game needed.

Usage:
    python -m games.tmnf.tools.mega_replay path/to/ghost_replays --output mega_out
    python -m games.tmnf.tools.mega_replay experiments/<track>/<name> --output mega_out --cars 50 --select improvements

The output directory mirrors ``Documents\\TmForever``. Format notes, install and
manual check: ``docs/research/tmnf-mega-replay.md``.
"""

import argparse
import csv
import logging
import struct
from pathlib import Path

from games.tmnf.tools import skins
from games.tmnf.tools.episodes import (
    SELECT_MODES,
    Episode,
    collect_episodes,
    find_manifest,
    gradient_colour,
    load_manifest,
    select_episodes,
    with_time,
)
from games.tmnf.tools.gbx_replay import GbxError, Replay, parse_replay, read_replay_info

logger = logging.getLogger(__name__)

DEFAULT_CARS = 100
DEFAULT_COLOURS = 16


def find_replays(directory: Path) -> list[Path]:
    """Replay files in ``<directory>/ghosts``, ``<directory>/replays`` or *directory* itself."""
    for candidate in (directory / "ghosts", directory / "replays", directory):
        if candidate.is_dir():
            files = [
                p
                for p in candidate.iterdir()
                if p.name.lower().endswith(".gbx") and not p.name.lower().endswith(".challenge.gbx")
            ]
            if files:
                return files
    return []


def _read(reader, path: Path):
    """Call *reader*, naming *path* in the error when the file cannot be read."""
    try:
        return reader(path)
    except (ValueError, struct.error) as e:
        raise GbxError(f"{path.name}: {e}") from e


def _parse_file(path: Path) -> Replay:
    return parse_replay(path.read_bytes())


def merge(episodes: list[Episode], first: int, last: int, colours: int, use_skins: bool, rename: bool) -> tuple:
    """Build the merged replay from *episodes* (training order).

    *first* and *last* are the episode numbers at the two ends of the gradient.
    Returns ``(replay, rows)`` where *rows* describes each car.
    """
    if not episodes:
        raise GbxError("no episodes selected")
    merged: Replay | None = None
    base_rank = None
    ghosts = []
    rows = []
    for ep in episodes:
        replay = _read(_parse_file, ep.path)
        if merged is not None and replay.map_uid != merged.map_uid:
            raise GbxError(f"{ep.path.name} is on a different map ({replay.map_uid} != {merged.map_uid})")
        if len(replay.ghosts) != 1:
            raise GbxError(f"{ep.path.name} holds {len(replay.ghosts)} ghosts; expected one per episode")
        ghost = replay.ghosts[0]
        # The header and map come from the fastest finished run.
        rank = (ep.finished is False, replay.best_time_ms is None, replay.best_time_ms or 0)
        if merged is None or rank < base_rank:
            merged, base_rank = replay, rank
        rgb = gradient_colour(ep.episode, first, last, colours)
        ghost.set_trail_colour(tuple(c / 255 for c in rgb))
        if use_skins:
            ghost.set_skin(skins.skin_reference(rgb))
        nickname = None
        if rename:
            # "$rgb" is TrackMania's inline text colour, one hex digit per channel.
            nickname = "${:x}{:x}{:x}#{}".format(*(c >> 4 for c in rgb), ep.episode)
            ghost.set_nickname(nickname)
        ghosts.append(ghost)
        rows.append(
            {
                "episode": ep.episode,
                "file": ep.path.name,
                "colour": "#{:02X}{:02X}{:02X}".format(*rgb),
                "race_time_ms": ghost.race_time_ms,
                "finished": ep.finished,
                "reward": ep.reward,
                "nickname": nickname,
            }
        )
    merged.ghosts = ghosts
    return merged, rows


def build(
    source: Path,
    output: Path,
    name: str = "mega_replay",
    cars: int = DEFAULT_CARS,
    select: str = "evenly",
    colours: int = DEFAULT_COLOURS,
    manifest_path: Path | None = None,
    use_skins: bool = True,
    rename: bool = True,
) -> Path:
    """Select episodes under *source* and write the replay, skin pack and legend into *output*."""
    if colours < 2:
        raise ValueError("colours must be at least 2 (the red and green ends of the gradient)")
    files = find_replays(source)
    if not files:
        raise GbxError(f"no .Gbx replays found under {source}")
    manifest_path = manifest_path or find_manifest(files[0].parent, source)
    manifest = load_manifest(manifest_path) if manifest_path else {}
    episodes = collect_episodes(files, manifest)
    if select == "improvements":
        if not manifest:
            episodes = [with_time(e, _read(read_replay_info, e.path)[1]) for e in episodes]
        elif all(e.improved is None and e.reward is None for e in episodes):
            # Race times are no substitute here: a forced finish looks fast.
            raise ValueError(
                f"--select improvements needs 'improved' or 'reward' in {manifest_path}; "
                "rerun stage A with the recorder's manifest, or use --select evenly"
            )
    chosen = select_episodes(episodes, cars, select)
    replay, rows = merge(chosen, episodes[0].episode, episodes[-1].episode, colours, use_skins, rename)

    replay_path = output / "Tracks" / "Replays" / f"{name}.Replay.Gbx"
    replay_path.parent.mkdir(parents=True, exist_ok=True)
    replay_path.write_bytes(replay.to_bytes())
    if use_skins:
        skin_dir = output / "Skins" / "Vehicles" / "StadiumCar"
        skin_dir.mkdir(parents=True, exist_ok=True)
        for colour in sorted({r["colour"] for r in rows}):
            rgb = tuple(bytes.fromhex(colour[1:]))
            (skin_dir / skins.skin_file_name(rgb)).write_bytes(skins.skin_zip(rgb))
    with open(output / f"{name}_cars.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Wrote %d car(s) to %s", len(rows), replay_path)
    return replay_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Merge TMNF ghost replays into one red-to-green mega replay.")
    parser.add_argument("source", type=Path, help="Experiment directory or directory of single-ghost .Replay.Gbx files")
    parser.add_argument("--output", type=Path, required=True, help="Output directory (mirrors Documents\\TmForever)")
    parser.add_argument("--name", default="mega_replay", help="Replay file name without extension")
    parser.add_argument(
        "--cars", type=int, default=DEFAULT_CARS, help=f"Maximum cars, 0 = all (default: {DEFAULT_CARS})"
    )
    parser.add_argument(
        "--select", choices=SELECT_MODES, default="evenly", help="Evenly spaced over training, or improvements only"
    )
    parser.add_argument(
        "--colours", type=int, default=DEFAULT_COLOURS, help=f"Gradient steps, 2 or more (default: {DEFAULT_COLOURS})"
    )
    parser.add_argument("--manifest", type=Path, help="Episode manifest JSON (default: found next to the replays)")
    parser.add_argument("--no-skins", action="store_true", help="Keep each ghost's original car skin")
    parser.add_argument("--keep-nicknames", action="store_true", help="Do not rename ghosts to their episode number")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(levelname)-8s %(name)s: %(message)s")
    try:
        build(
            args.source,
            args.output,
            name=args.name,
            cars=args.cars,
            select=args.select,
            colours=args.colours,
            manifest_path=args.manifest,
            use_skins=not args.no_skins,
            rename=not args.keep_nicknames,
        )
    except (GbxError, OSError, ValueError) as e:
        logger.error("%s", e)
        raise SystemExit(1) from e


if __name__ == "__main__":
    main()
