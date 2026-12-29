"""Solid-colour StadiumCar skin archives (``Diffuse.dds`` + ``Icon.dds``)."""

import io
import struct
import zipfile

SKIN_DIR = "Skins\\Vehicles\\StadiumCar"
# DXT5 alpha of Diffuse.dds. Believed to drive the paint's gloss; kept low (matte).
_DIFFUSE_ALPHA = 64


def skin_file_name(rgb: tuple[int, int, int]) -> str:
    return "MegaReplay_{:02X}{:02X}{:02X}.zip".format(*rgb)


def skin_reference(rgb: tuple[int, int, int]) -> str:
    """Path a ghost stores to point at the skin (relative to ``Documents\\TmForever``)."""
    return f"{SKIN_DIR}\\{skin_file_name(rgb)}"


def solid_dds(rgb: tuple[int, int, int], size: int, alpha: int = 255) -> bytes:
    """A square, single-colour DXT5 texture with a full mipmap chain (*size* a power of two)."""
    r, g, b = rgb
    c565 = ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)
    block = bytes((alpha, alpha)) + bytes(6) + struct.pack("<HHI", c565, c565, 0)
    levels = size.bit_length()
    blocks = [max(1, (size >> i) // 4) ** 2 for i in range(levels)]
    header = struct.pack(
        "<4s7I44x2I4s5I5I",
        b"DDS ",
        124,
        0xA1007,  # caps, height, width, pixel format, mipmap count, linear size
        size,
        size,
        blocks[0] * 16,
        0,
        levels,
        32,
        0x4,  # pixel format: FourCC
        b"DXT5",
        *(0,) * 5,
        0x401008,  # complex, texture, mipmap
        *(0,) * 4,
    )
    return header + block * sum(blocks)


def skin_zip(rgb: tuple[int, int, int]) -> bytes:
    """A deterministic skin archive painting the car body in *rgb*."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in (("Diffuse.dds", solid_dds(rgb, 256, _DIFFUSE_ALPHA)), ("Icon.dds", solid_dds(rgb, 64))):
            info = zipfile.ZipInfo(name, date_time=(2008, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, data)
    return buf.getvalue()
