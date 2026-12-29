"""Minimal reader/writer for TrackMania Forever ``.Replay.Gbx`` files.

Only what is needed to move ghosts between replays of one map: the file header,
the embedded-map chunk and the ghost nodes. Ghost chunks are carried over
byte-exactly except for lookback-string references (renumbered for the output
file) and the fields that are deliberately rewritten (skin, nickname, light
trail colour). Format notes: ``docs/research/tmnf-mega-replay.md``.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

from games.tmnf.tools import lzo1x

_SKIP = b"PIKS"
_END_OF_NODE = 0xFACADE01
_REPLAY_CLASSES = (0x03093000, 0x2407E000, 0x2403F000)
_GHOST_CLASSES = (0x03092000, 0x2401B000)
_MAP_CHUNKS = (0x03093002, 0x2403F002)
_GHOST_LIST_CHUNKS = (0x03093014, 0x2403F014)
_CLIP_CHUNKS = (0x03093015, 0x2403F015)
_HEADER_VERSION_CHUNK = 0x03093000

CHUNK_RACE_TIME = 0x03092005
CHUNK_TRAIL_COLOUR = 0x03092009
CHUNK_NICKNAME_ID = 0x03092015
CHUNK_SKIN = 0x03092017

# Skippable ghost chunks known to hold no lookback strings, so their bytes can be
# copied as they are. Any other one might define or use strings, which would
# silently shift every later index. 0x0304F001 is the TMF Competition Patch's
# chunk (a length-prefixed byte array).
_OPAQUE_GHOST_CHUNKS = frozenset(
    {0x03092005, 0x03092008, 0x03092009, 0x0309200A, 0x0309200B, 0x03092013, 0x03092014, CHUNK_SKIN, 0x0304F001}
)

_NEW_ID_FLAGS = (0x40000000, 0x80000000)
_EMPTY_ID = 0xFFFFFFFF


class GbxError(ValueError):
    """The file is not a replay this module understands."""


@dataclass(frozen=True)
class Id:
    """One lookback-string token: either a string (with its flag bits) or a raw number."""

    text: str | None
    raw: int = 0x40000000


@dataclass
class Chunk:
    chunk_id: int
    skippable: bool
    parts: list  # bytes and Id tokens, in file order


@dataclass
class Ghost:
    class_id: int
    chunks: list[Chunk]

    def chunk(self, chunk_id: int) -> Chunk | None:
        return next((c for c in self.chunks if c.chunk_id == chunk_id), None)

    @property
    def race_time_ms(self) -> int | None:
        c = self.chunk(CHUNK_RACE_TIME)
        return None if c is None else struct.unpack("<I", c.parts[0])[0]

    def _set(self, chunk_id: int, skippable: bool, parts: list) -> None:
        existing = self.chunk(chunk_id)
        if existing is not None:
            existing.parts = parts
            return
        # Chunks are stored in ascending id order; keep it that way.
        index = next((i for i, c in enumerate(self.chunks) if c.chunk_id > chunk_id), len(self.chunks))
        self.chunks.insert(index, Chunk(chunk_id, skippable, parts))

    def set_trail_colour(self, rgb: tuple[float, float, float]) -> None:
        self._set(CHUNK_TRAIL_COLOUR, True, [struct.pack("<fff", *rgb)])

    def skin(self) -> tuple[list[str], str, str]:
        """Return (skin file paths, nickname, avatar path) from chunk 0x03092017."""
        c = self.chunk(CHUNK_SKIN)
        if c is None:
            return [], "", ""
        r = _Reader(c.parts[0])
        paths = [_read_pack_desc(r)[0] for _ in range(r.u32())]
        return paths, r.string(), r.string()

    def set_skin(self, skin_path: str) -> None:
        """Point the ghost at one skin archive (path relative to the TmForever user folder)."""
        _, nickname, avatar = self.skin()
        desc = b"\x02" + _pack_string(skin_path) + _pack_string("")  # PackDesc v2, no locator URL
        self._set(CHUNK_SKIN, True, [struct.pack("<I", 1) + desc + _pack_string(nickname) + _pack_string(avatar)])

    def set_nickname(self, nickname: str) -> None:
        c = self.chunk(CHUNK_SKIN)
        if c is not None:
            r = _Reader(c.parts[0])
            for _ in range(r.u32()):
                _read_pack_desc(r)
            start = r.pos
            r.string()
            c.parts = [c.parts[0][:start] + _pack_string(nickname) + c.parts[0][r.pos :]]
        c = self.chunk(CHUNK_NICKNAME_ID)
        if c is not None:
            c.parts = [Id(nickname)]


@dataclass
class Replay:
    flags: bytes  # the "BUCR" format/compression bytes
    class_id: int
    user_data: bytes
    map_uid: str
    best_time_ms: int | None
    prefix: bytes  # body bytes before the ghost list (embedded map etc.)
    ghost_chunk_id: int
    ghosts: list[Ghost] = field(default_factory=list)
    tail: bytes = b""  # record duration + show-time array following the ghost list
    clip_chunk_id: int = 0x03093015

    def to_bytes(self) -> bytes:
        body = self.body()
        compressed = lzo1x.compress(body)
        return b"".join(
            (
                b"GBX",
                struct.pack("<H", 6),
                self.flags,
                struct.pack("<II", self.class_id, len(self.user_data)),
                self.user_data,
                struct.pack("<IIII", len(self.ghosts) + 1, 0, len(body), len(compressed)),
                compressed,
            )
        )

    def body(self) -> bytes:
        out = bytearray(self.prefix)
        out += struct.pack("<III", self.ghost_chunk_id, 10, len(self.ghosts))
        table: dict[str, int] = {}
        version_written = False
        for node_index, ghost in enumerate(self.ghosts, start=1):
            out += struct.pack("<iI", node_index, ghost.class_id)
            for chunk in ghost.chunks:
                payload = bytearray()
                for part in chunk.parts:
                    if not isinstance(part, Id):
                        payload += part
                        continue
                    if not version_written:
                        payload += struct.pack("<I", 3)
                        version_written = True
                    if part.text is None:
                        payload += struct.pack("<I", part.raw)
                    elif part.text in table:
                        payload += struct.pack("<I", part.raw | table[part.text])
                    else:
                        table[part.text] = len(table) + 1
                        payload += struct.pack("<I", part.raw) + _pack_string(part.text)
                out += struct.pack("<I", chunk.chunk_id)
                if chunk.skippable:
                    out += _SKIP + struct.pack("<I", len(payload))
                out += payload
            out += struct.pack("<I", _END_OF_NODE)
        out += self.tail
        # The MediaTracker clip is dropped (null reference): it would refer to
        # node indices and ghosts of the source replay.
        out += struct.pack("<IiI", self.clip_chunk_id, -1, _END_OF_NODE)
        return bytes(out)


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def take(self, n: int) -> bytes:
        if n < 0 or self.pos + n > len(self.data):
            raise GbxError("unexpected end of data")
        chunk = self.data[self.pos : self.pos + n]
        self.pos += n
        return chunk

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def string(self) -> str:
        return self.take(self.u32()).decode("utf-8", errors="surrogateescape")

    def peek_skip(self) -> bool:
        return self.data[self.pos : self.pos + 4] == _SKIP


class _IdReader:
    """Lookback-string state shared by every id in one Gbx body or header chunk."""

    def __init__(self, reader: _Reader) -> None:
        self.r = reader
        self.table: list[str] = []
        self.versioned = False

    def read(self) -> Id:
        if not self.versioned:
            if self.r.u32() != 3:
                raise GbxError("unsupported lookback-string version")
            self.versioned = True
        value = self.r.u32()
        flag = value & 0xC0000000
        if value == _EMPTY_ID or flag not in _NEW_ID_FLAGS:
            return Id(None, value)
        index = value & 0x3FFFFFFF
        if index == 0:
            text = self.r.string()
            self.table.append(text)
            return Id(text, flag)
        if index > len(self.table):
            raise GbxError("lookback-string index out of range")
        return Id(self.table[index - 1], flag)


def _pack_string(text: str) -> bytes:
    raw = text.encode("utf-8", errors="surrogateescape")
    return struct.pack("<I", len(raw)) + raw


def _read_pack_desc(r: _Reader) -> tuple[str, str]:
    version = r.take(1)[0]
    if version >= 3:
        r.take(32)  # checksum
    path = r.string()
    url = r.string() if (path and version >= 1) or version >= 3 else ""
    return path, url


def _read_ghost_chunk(chunk_id: int, r: _Reader, ids: _IdReader) -> list:
    """Parse one non-skippable ghost chunk into byte runs and id tokens."""
    parts: list = []
    mark = r.pos

    def read_id() -> None:
        nonlocal mark
        if r.pos > mark:
            parts.append(r.data[mark : r.pos])
        parts.append(ids.read())
        mark = r.pos

    kind = chunk_id & 0xFFF
    if chunk_id >> 12 == 0x0303F and kind in (5, 6):  # zlib-compressed samples
        if kind == 6:
            r.u32()
        r.u32()
        r.take(r.u32())
    elif kind == 0x00C:
        r.u32()
    elif kind in (0x00E, 0x010, 0x015):
        read_id()
    elif kind == 0x00F:
        r.string()
    elif kind == 0x012:
        r.take(4 + 16)
    elif kind == 0x018:
        for _ in range(3):
            read_id()
    elif kind in (0x011, 0x019):  # validation inputs
        if r.u32() != 0:  # events duration
            r.u32()
            for _ in range(r.u32()):
                read_id()
            n_events = r.u32()
            r.u32()
            r.take(9 * n_events)
            r.string()  # executable version
            r.take(12)  # checksum, OS, CPU
            r.string()  # race settings
            if kind == 0x019:
                r.u32()  # validation seed
    else:
        raise GbxError(f"unsupported ghost chunk 0x{chunk_id:08X}")
    if r.pos > mark:
        parts.append(r.data[mark : r.pos])
    return parts


def _read_ghost(class_id: int, r: _Reader, ids: _IdReader) -> Ghost:
    chunks: list[Chunk] = []
    while True:
        chunk_id = r.u32()
        if chunk_id == _END_OF_NODE:
            return Ghost(class_id, chunks)
        if r.peek_skip():
            if chunk_id not in _OPAQUE_GHOST_CHUNKS:
                raise GbxError(f"unsupported skippable ghost chunk 0x{chunk_id:08X}")
            r.take(4)
            chunks.append(Chunk(chunk_id, True, [r.take(r.u32())]))
        else:
            chunks.append(Chunk(chunk_id, False, _read_ghost_chunk(chunk_id, r, ids)))


def _read_header_info(user_data: bytes) -> tuple[str, int | None]:
    """Return (map uid, best time) from the uncompressed replay header."""
    r = _Reader(user_data)
    entries = [(r.u32(), r.u32() & 0x7FFFFFFF) for _ in range(r.u32())]
    for chunk_id, size in entries:
        data = r.take(size)
        if chunk_id != _HEADER_VERSION_CHUNK:
            continue
        chunk = _Reader(data)
        if chunk.u32() < 2:
            break
        ids = _IdReader(chunk)
        uid = ids.read()
        ids.read()  # collection
        ids.read()  # map author
        best = chunk.u32()
        if uid.text:
            return uid.text, None if best == _EMPTY_ID else best
    raise GbxError("replay header carries no map uid")


def read_replay_info(path: Path) -> tuple[str, int | None]:
    """Return (map uid, best time) of a replay file without decompressing its body."""
    with open(path, "rb") as f:
        head = f.read(17)
        if len(head) < 17 or head[:3] != b"GBX":
            raise GbxError(f"{path} is not a Gbx file")
        return _read_header_info(f.read(struct.unpack_from("<I", head, 13)[0]))


def parse_replay(data: bytes) -> Replay:
    """Parse a TMNF/TMUF replay, keeping only what :class:`Replay` can write back."""
    r = _Reader(data)
    if r.take(3) != b"GBX" or struct.unpack("<H", r.take(2))[0] != 6:
        raise GbxError("not a version-6 Gbx file")
    flags = r.take(4)
    if flags[0:1] != b"B" or flags[2:3] != b"C":
        raise GbxError("only binary Gbx files with a compressed body are supported")
    class_id = r.u32()
    if class_id not in _REPLAY_CLASSES:
        raise GbxError(f"not a replay (class 0x{class_id:08X})")
    user_data = r.take(r.u32())
    r.u32()  # node count
    if r.u32() != 0:
        raise GbxError("replays with external references are not supported")
    body_size = r.u32()
    body = lzo1x.decompress(r.take(r.u32()), body_size)
    map_uid, best_time = _read_header_info(user_data)

    b = _Reader(body)
    while True:
        start = b.pos
        chunk_id = b.u32()
        if chunk_id in _GHOST_LIST_CHUNKS:
            break
        if b.peek_skip():
            b.take(4)
            b.take(b.u32())
        elif chunk_id in _MAP_CHUNKS:
            b.take(b.u32())
        else:
            raise GbxError(f"unsupported replay chunk 0x{chunk_id:08X} before the ghost list")

    replay = Replay(flags, class_id, user_data, map_uid, best_time, body[:start], chunk_id)
    ids = _IdReader(b)
    b.u32()  # list version
    seen: set[int] = set()
    for _ in range(b.u32()):
        index = b.u32()
        if index in seen or index == _EMPTY_ID:
            raise GbxError("replay repeats or nulls a ghost reference")
        seen.add(index)
        ghost_class = b.u32()
        if ghost_class not in _GHOST_CLASSES:
            raise GbxError(f"unexpected class 0x{ghost_class:08X} in the ghost list")
        replay.ghosts.append(_read_ghost(ghost_class, b, ids))
    tail_start = b.pos
    b.u32()  # record duration
    b.take(8 * b.u32())  # old show times
    replay.tail = body[tail_start : b.pos]
    clip_chunk_id = b.u32()
    if clip_chunk_id in _CLIP_CHUNKS:
        replay.clip_chunk_id = clip_chunk_id
    return replay
