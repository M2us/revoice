"""CSMP: the game's sound container (Metroid Prime Trilogy) around DSP-ADPCM.

Layout (big-endian): "CSMP", u32 version, then chunks id(4) + u32 size + payload: INFO (12 bytes), PAD (20 x FF),
DATA (96-byte DSP header, 8-byte frames, FF filler). The declared DATA end may lie past the end of the file, so a
parsed file keeps its declared size, the bytes after the frames and any tail as they are, and rewrites byte for byte.
New files follow the size rules all four game samples obey: DATA size = align32(96 + frame bytes) + 4 and
file length = align32(prefix + 96 + frame bytes + 16), filled with FF.
"""
import struct
from dataclasses import dataclass

import numpy as np

from revoice.errors import RevoiceError
from revoice.formats.dsp_adpcm import HEADER_SIZE, DspHeader, build_header, decode, encode, frame_bytes, parse_header

DEFAULT_INFO = bytes.fromhex("010000000000000042c80000")
DEFAULT_PAD = b"\xff" * 20
_FILL = 0xFF


@dataclass(frozen=True)
class Csmp:
    """A parsed CSMP file with everything needed to write it back unchanged."""

    version: int
    info: bytes
    pad: bytes
    header: DspHeader
    frames: bytes
    data_size: int
    data_rest: bytes
    tail: bytes


def _align32(n: int) -> int:
    """n rounded up to a multiple of 32."""
    return (n + 31) // 32 * 32


def _chunk(raw: bytes, pos: int, cid: bytes) -> tuple[bytes, int, int]:
    """Payload, declared size and next position of the chunk expected at pos."""
    if raw[pos:pos + 4] != cid or pos + 8 > len(raw):
        raise RevoiceError(f"Не CSMP или файл повреждён: нет блока {cid.decode().strip()}")
    size = struct.unpack_from(">I", raw, pos + 4)[0]
    return raw[pos + 8:pos + 8 + size], size, pos + 8 + size


def read_csmp(raw: bytes) -> Csmp:
    """Parse CSMP bytes; a readable RevoiceError if the bytes are not a complete CSMP."""
    if len(raw) < 8 or raw[:4] != b"CSMP":
        raise RevoiceError("Не CSMP: нет подписи CSMP в начале файла")
    version = struct.unpack_from(">I", raw, 4)[0]
    info, _, pos = _chunk(raw, 8, b"INFO")
    pad, _, pos = _chunk(raw, pos, b"PAD ")
    data, data_size, end = _chunk(raw, pos, b"DATA")
    if len(data) < HEADER_SIZE:
        raise RevoiceError("CSMP обрезан: неполный заголовок DSP")
    header = parse_header(data)
    if header.sample_rate == 0:
        raise RevoiceError("CSMP повреждён: частота дискретизации 0")
    need = HEADER_SIZE + frame_bytes(header.num_samples)
    if len(data) < need:
        raise RevoiceError(f"CSMP обрезан: звука {len(data) - HEADER_SIZE} байт из {need - HEADER_SIZE}")
    if any(data[i] >> 4 > 7 for i in range(HEADER_SIZE, need, 8)):
        raise RevoiceError("CSMP повреждён: номер предсказателя в кадре больше 7")
    return Csmp(version=version, info=info, pad=pad, header=header, frames=data[HEADER_SIZE:need],
                data_size=data_size, data_rest=data[need:], tail=raw[end:] if end < len(raw) else b"")


def write_csmp(c: Csmp) -> bytes:
    """CSMP bytes of a parsed or built file."""
    out = bytearray(b"CSMP" + struct.pack(">I", c.version))
    for cid, payload in ((b"INFO", c.info), (b"PAD ", c.pad)):
        out += cid + struct.pack(">I", len(payload)) + payload
    out += b"DATA" + struct.pack(">I", c.data_size) + build_header(c.header) + c.frames + c.data_rest + c.tail
    return bytes(out)


def decode_csmp(raw: bytes) -> tuple[np.ndarray, int]:
    """int16 samples and sample rate of CSMP bytes."""
    c = read_csmp(raw)
    return decode(c.header, c.frames), c.header.sample_rate


def encode_csmp(pcm: np.ndarray, sample_rate: int, template: Csmp | None = None) -> bytes:
    """CSMP bytes for int16 samples; INFO/PAD/version come from the template (the original file) or the defaults."""
    header, frames = encode(pcm, sample_rate)
    info = template.info if template is not None else DEFAULT_INFO
    pad = template.pad if template is not None else DEFAULT_PAD
    version = template.version if template is not None else 1
    prefix = 8 + 8 + len(info) + 8 + len(pad) + 8
    data_size = _align32(HEADER_SIZE + len(frames)) + 4
    content_end = prefix + HEADER_SIZE + len(frames)
    file_len = _align32(content_end + 16)
    declared_end = prefix - 8 + 8 + data_size
    rest = min(file_len, declared_end) - content_end
    tail = max(0, file_len - declared_end)
    c = Csmp(version=version, info=info, pad=pad, header=header, frames=frames, data_size=data_size,
             data_rest=bytes([_FILL]) * rest, tail=bytes([_FILL]) * tail)
    return write_csmp(c)
