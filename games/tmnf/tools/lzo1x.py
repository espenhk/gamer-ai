"""LZO1X for Gbx bodies without a required native dependency.

``decompress`` is a pure-Python LZO1X decoder. ``compress`` uses ``python-lzo``
(installed with ``pygbx`` in the ``tmnf`` group) when it is importable and
otherwise emits a literal-only stream, which is valid LZO1X but not smaller
than its input.
"""

_END_MARKER = b"\x11\x00\x00"


def compress(data: bytes) -> bytes:
    """Return *data* as a raw LZO1X stream (no python-lzo length header)."""
    try:
        import lzo
    except ImportError:
        return compress_literal(data)
    return lzo.compress(data, 9, False)


def compress_literal(data: bytes) -> bytes:
    """Encode *data* as one LZO1X literal run followed by the end marker."""
    n = len(data)
    if n == 0:
        return _END_MARKER
    if n <= 238:
        return bytes([17 + n]) + data + _END_MARKER
    # Long run: 0x00, k zero bytes, then b in 1..255 encode n = 18 + 255 * k + b.
    k, b = divmod(n - 18 - 1, 255)
    return b"\x00" + b"\x00" * k + bytes([b + 1]) + data + _END_MARKER


def decompress(src: bytes, size: int) -> bytes:
    """Decode a raw LZO1X stream that expands to exactly *size* bytes."""
    out = bytearray()
    ip = 0

    def run_length(base: int) -> int:
        nonlocal ip
        total = 0
        while src[ip] == 0:
            total += 255
            ip += 1
        total += base + src[ip]
        ip += 1
        return total

    def literals(count: int) -> None:
        nonlocal ip
        if ip + count > len(src) or len(out) + count > size:
            raise ValueError("corrupt LZO stream: literal run out of bounds")
        out.extend(src[ip : ip + count])
        ip += count

    def match(distance: int, count: int) -> None:
        start = len(out) - distance
        if start < 0 or len(out) + count > size:
            raise ValueError("corrupt LZO stream: match out of bounds")
        if distance >= count:
            out.extend(out[start : start + count])
        else:  # overlapping copy repeats the last `distance` bytes
            chunk = bytes(out[start:])
            out.extend((chunk * (count // distance + 1))[:count])

    try:
        state = 0  # trailing literals of the previous instruction (4 = after a long run)
        if src and src[0] > 17:
            n = src[0] - 17
            ip = 1
            literals(n)
            state = n if n < 4 else 4
        while True:
            t = src[ip]
            ip += 1
            if t >= 64:
                distance = ((t >> 2) & 7) + (src[ip] << 3) + 1
                ip += 1
                count = (t >> 5) + 1
                trailing = t & 3
            elif t >= 32:
                count = (t & 31 or run_length(31)) + 2
                word = src[ip] | (src[ip + 1] << 8)
                ip += 2
                distance = (word >> 2) + 1
                trailing = word & 3
            elif t >= 16:
                count = (t & 7 or run_length(7)) + 2
                word = src[ip] | (src[ip + 1] << 8)
                ip += 2
                distance = ((t & 8) << 11) + (word >> 2)
                trailing = word & 3
                if distance == 0:
                    break
                distance += 0x4000
            elif state == 0:
                n = (t or run_length(15)) + 3
                literals(n)
                state = 4
                continue
            else:
                distance = (t >> 2) + (src[ip] << 2) + 1
                ip += 1
                if state == 4:
                    distance += 2048
                    count = 3
                else:
                    count = 2
                trailing = t & 3
            match(distance, count)
            literals(trailing)
            state = trailing
    except IndexError as exc:
        raise ValueError("corrupt LZO stream: truncated") from exc
    if len(out) != size:
        raise ValueError(f"corrupt LZO stream: got {len(out)} bytes, expected {size}")
    return bytes(out)
