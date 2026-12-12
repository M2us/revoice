"""Nintendo GameCube/Wii DSP-ADPCM: the 96-byte header, decoding and encoding.

Frames are 8 bytes: one predictor/scale byte and 14 four-bit samples. A sample is predicted from the two previous
decoded samples with one of 8 coefficient pairs. The coefficient pairs come from a port of the public
DSPCorrelateCoefs algorithm and frames are encoded like DSPEncodeFrame (both as in jackoalan/gc-dspadpcm-encode):
per pair a scale search, the pair with the least squared error wins.
"""
import struct
from dataclasses import dataclass

import numpy as np

HEADER_SIZE = 96
_HEADER = struct.Struct(">IIIHHIII16hHHhhHhh")
_BLOCK = 0x3800


@dataclass(frozen=True)
class DspHeader:
    """Fields of the standard 96-byte DSP-ADPCM header (big-endian)."""

    num_samples: int
    num_nibbles: int
    sample_rate: int
    loop_flag: int = 0
    format: int = 0
    loop_start: int = 0
    loop_end: int = 0
    current_address: int = 0
    coefs: tuple[int, ...] = (0,) * 16
    gain: int = 0
    pred_scale: int = 0
    yn1: int = 0
    yn2: int = 0
    loop_pred_scale: int = 0
    loop_yn1: int = 0
    loop_yn2: int = 0


def parse_header(raw: bytes) -> DspHeader:
    """Header fields from the first 96 bytes."""
    v = _HEADER.unpack_from(raw, 0)
    return DspHeader(*v[:8], coefs=tuple(v[8:24]), gain=v[24], pred_scale=v[25], yn1=v[26], yn2=v[27],
                     loop_pred_scale=v[28], loop_yn1=v[29], loop_yn2=v[30])


def build_header(h: DspHeader) -> bytes:
    """96 header bytes, zero padded."""
    raw = _HEADER.pack(h.num_samples, h.num_nibbles, h.sample_rate, h.loop_flag, h.format, h.loop_start,
                       h.loop_end, h.current_address, *h.coefs, h.gain, h.pred_scale, h.yn1, h.yn2,
                       h.loop_pred_scale, h.loop_yn1, h.loop_yn2)
    return raw + bytes(HEADER_SIZE - len(raw))


def frame_bytes(num_samples: int) -> int:
    """Bytes of frame data for a sample count: 8 per started group of 14 samples."""
    return (num_samples + 13) // 14 * 8


def nibble_count(num_samples: int) -> int:
    """Nibble count as the header stores it: 16 per full frame plus the partial frame and its header nibbles."""
    rem = num_samples % 14
    return num_samples // 14 * 16 + (rem + 2 if rem else 0)


def decode(h: DspHeader, frames: bytes) -> np.ndarray:
    """Decode frames to int16 samples, num_samples long."""
    out = np.empty(h.num_samples, np.int16)
    coefs = h.coefs
    h1, h2, i = h.yn1, h.yn2, 0
    for f in range(0, frame_bytes(h.num_samples), 8):
        ps = frames[f]
        scale, ci = 1 << (ps & 0xF), ps >> 4
        c1, c2 = coefs[2 * ci], coefs[2 * ci + 1]
        for b in frames[f + 1:f + 8]:
            for nib in (b >> 4, b & 0xF):
                if i >= h.num_samples:
                    break
                n = nib - 16 if nib >= 8 else nib
                v = (((n * scale) << 11) + c1 * h1 + c2 * h2 + 1024) >> 11
                v = -32768 if v < -32768 else (32767 if v > 32767 else v)
                out[i] = v
                h2, h1 = h1, v
                i += 1
    return out


def encode(pcm: np.ndarray, sample_rate: int) -> tuple[DspHeader, bytes]:
    """Encode int16 samples; returns the header (first frame's predictor/scale, zero history) and frame bytes."""
    pcm = np.asarray(pcm, dtype=np.int16).ravel()
    coefs = correlate_coefs(pcm)
    frames = _encode_frames(pcm, coefs)
    flat = tuple(int(c) for pair in coefs for c in pair)
    header = DspHeader(num_samples=len(pcm), num_nibbles=nibble_count(len(pcm)), sample_rate=sample_rate,
                       coefs=flat, pred_scale=frames[0] if frames else 0)
    return header, frames


def _cdiv(a: int, b: int) -> int:
    """Integer division truncating toward zero, as in C."""
    q = abs(a) // b
    return q if a >= 0 else -q


def _clamp16(v: int) -> int:
    """Clamp to the int16 range."""
    return -32768 if v < -32768 else (32767 if v > 32767 else v)


def _encode_frame(pin: list[int], count: int, coefs: list[tuple[int, int]]) -> tuple[int, list[int], list[int]]:
    """One frame as Nintendo's DSPEncodeFrame does it: per pair a scale search, the least squared error wins.

    @param {list[int]} pin: two decoded history samples (older first) followed by the frame's samples.
    @returns (predictor/scale byte, 14 nibble values, decoded samples with the history in front).
    """
    best = None
    for i, (c1, c2) in enumerate(coefs):
        ins = pin[:2] + [0] * count
        distance = 0
        for s in range(count):
            v1 = _cdiv(pin[s] * c2 + pin[s + 1] * c1, 2048)
            ins[s + 2] = v1
            v3 = _clamp16(pin[s + 2] - v1)
            if abs(v3) > abs(distance):
                distance = v3
        scale = 0
        while scale <= 12 and (distance > 7 or distance < -8):
            scale += 1
            distance = _cdiv(distance, 2)
        scale = -1 if scale <= 1 else scale - 2
        while True:
            scale += 1
            acc = 0
            index = 0
            out = [0] * 14
            step = 1 << scale
            for s in range(count):
                v1 = ins[s] * c2 + ins[s + 1] * c1
                v2 = _cdiv((pin[s + 2] << 11) - v1, 2048)
                v3 = int(v2 / step + 0.4999999) if v2 > 0 else int(v2 / step - 0.4999999)
                if v3 < -8:
                    index = max(index, -8 - v3)
                    v3 = -8
                elif v3 > 7:
                    index = max(index, v3 - 7)
                    v3 = 7
                out[s] = v3
                dec = _clamp16((v1 + ((v3 * step) << 11) + 1024) >> 11)
                ins[s + 2] = dec
                d = pin[s + 2] - dec
                acc += d * d
            x = index + 8
            while x > 256:
                scale += 1
                if scale >= 12:
                    scale = 11
                x >>= 1
            if not (scale < 12 and index > 1):
                break
        if best is None or acc < best[0]:
            best = (acc, i, scale, out, ins)
    _, i, scale, out, ins = best
    return (i << 4) | (scale & 0xF), out, ins


def _encode_frames(pcm: np.ndarray, coefs: list[tuple[int, int]]) -> bytes:
    """Frame bytes for the samples, frame by frame with the decoded history carried over."""
    samples = pcm.astype(np.int64).tolist()
    out = bytearray()
    h2 = h1 = 0
    for start in range(0, len(samples), 14):
        chunk = samples[start:start + 14]
        ps, nibs, ins = _encode_frame([h2, h1] + chunk, len(chunk), coefs)
        out.append(ps)
        out.extend(((nibs[2 * k] & 0xF) << 4) | (nibs[2 * k + 1] & 0xF) for k in range(7))
        h2, h1 = ins[len(chunk)], ins[len(chunk) + 1]
    return bytes(out)


def correlate_coefs(pcm: np.ndarray) -> list[tuple[int, int]]:
    """Eight (coef1, coef2) pairs fitted to the signal (port of DSPCorrelateCoefs); zeros for silence."""
    records = []
    n_frames = frame_bytes(len(pcm)) // 8
    p = np.zeros(14 + n_frames * 14)
    p[14:14 + len(pcm)] = np.asarray(pcm, np.float64)
    lag = [p[14 - i:14 - i + n_frames * 14].reshape(n_frames, 14) for i in range(3)]
    vecs = -np.stack([(lag[i] * lag[0]).sum(1) for i in range(3)], 1)
    outer = {(a, b): (lag[a] * lag[b]).sum(1) for a in (1, 2) for b in (1, 2)}
    for k in np.flatnonzero(np.abs(vecs[:, 0]) > 10.0):
        vec = vecs[k].tolist()
        mtx = [[0.0] * 3 for _ in range(3)]
        for (a, b), values in outer.items():
            mtx[a][b] = float(values[k])
        idx = [0, 0, 0]
        if _analyze_ranges(mtx, idx):
            continue
        _bidirectional_filter(mtx, idx, vec)
        if _quadratic_merge(vec):
            continue
        rec = [0.0, 0.0, 0.0]
        _finish_record(vec, rec)
        records.append(rec)
    if not records:
        return [(0, 0)] * 8
    acc = [1.0, 0.0, 0.0]
    tmp = [0.0, 0.0, 0.0]
    for rec in records:
        _matrix_filter(rec, tmp)
        acc[1] += tmp[1]
        acc[2] += tmp[2]
    acc[1] /= len(records)
    acc[2] /= len(records)
    best = [[0.0, 0.0, 0.0] for _ in range(8)]
    _merge_finish_record(acc, best[0])
    exp = 1
    for w in range(3):
        for i in range(exp):
            best[exp + i] = [best[i][0], best[i][1] - 0.01, best[i][2]]
        exp = 1 << (w + 1)
        _filter_records(best, exp, records)
    return [(_coef(-b[1] * 2048.0), _coef(-b[2] * 2048.0)) for b in best]


def _coef(d: float) -> int:
    """Clamp and round a coefficient to int16."""
    return int(max(-32768, min(32767, round(d))))


def _analyze_ranges(mtx: list[list[float]], idx: list[int]) -> bool:
    """LU decomposition with pivoting of the 2x2 autocorrelation; True when ill-conditioned."""
    recips = [0.0, 0.0, 0.0]
    for x in (1, 2):
        val = max(abs(mtx[x][1]), abs(mtx[x][2]))
        if val < np.finfo(float).eps:
            return True
        recips[x] = 1.0 / val
    max_index = 0
    for i in (1, 2):
        for x in range(1, i):
            tmp = mtx[x][i]
            for y in range(1, x):
                tmp -= mtx[x][y] * mtx[y][i]
            mtx[x][i] = tmp
        val = 0.0
        for x in range(i, 3):
            tmp = mtx[x][i]
            for y in range(1, i):
                tmp -= mtx[x][y] * mtx[y][i]
            mtx[x][i] = tmp
            tmp = abs(tmp) * recips[x]
            if tmp >= val:
                val = tmp
                max_index = x
        if max_index != i:
            for y in (1, 2):
                mtx[max_index][y], mtx[i][y] = mtx[i][y], mtx[max_index][y]
            recips[max_index] = recips[i]
        idx[i] = max_index
        if mtx[i][i] == 0.0:
            return True
        if i != 2:
            tmp = 1.0 / mtx[i][i]
            for x in range(i + 1, 3):
                mtx[x][i] *= tmp
    lo = min(abs(mtx[1][1]), abs(mtx[2][2]))
    hi = max(abs(mtx[1][1]), abs(mtx[2][2]))
    return lo / hi < 1.0e-10


def _bidirectional_filter(mtx: list[list[float]], idx: list[int], vec: list[float]) -> bool:
    """Forward and back substitution of the decomposed system into vec."""
    x = 0
    for i in (1, 2):
        index = idx[i]
        tmp = vec[index]
        vec[index] = vec[i]
        if x != 0:
            for y in range(x, i):
                tmp -= vec[y] * mtx[i][y]
        elif tmp != 0.0:
            x = i
        vec[i] = tmp
    for i in (2, 1):
        tmp = vec[i]
        for y in range(i + 1, 3):
            tmp -= vec[y] * mtx[i][y]
        vec[i] = tmp / mtx[i][i]
    vec[0] = 1.0
    return True


def _quadratic_merge(vec: list[float]) -> bool:
    """Convert to reflection form; True when unstable."""
    v2 = vec[2]
    tmp = 1.0 - v2 * v2
    if tmp == 0.0:
        return True
    v0 = (vec[0] - v2 * v2) / tmp
    v1 = (vec[1] - vec[1] * v2) / tmp
    vec[0], vec[1] = v0, v1
    return abs(v1) > 1.0


def _finish_record(src: list[float], out: list[float]) -> bool:
    """Clamp reflection coefficients and convert to a predictor record."""
    for z in (1, 2):
        if src[z] >= 1.0:
            src[z] = 0.9999999999
        elif src[z] <= -1.0:
            src[z] = -0.9999999999
    out[0] = 1.0
    out[1] = src[2] * src[1] + src[1]
    out[2] = src[2]
    return True


def _matrix_filter(src: list[float], dst: list[float]) -> bool:
    """Predictor record to autocorrelation-like vector (Levinson step back)."""
    mtx = [[0.0] * 3 for _ in range(3)]
    mtx[2][0] = 1.0
    for i in (1, 2):
        mtx[2][i] = -src[i]
    for i in (2, 1):
        val = 1.0 - mtx[i][i] * mtx[i][i]
        for y in range(1, i + 1):
            mtx[i - 1][y] = (mtx[i][i] * mtx[i][y] + mtx[i][y]) / val
    dst[0] = 1.0
    for i in (1, 2):
        dst[i] = 0.0
        for y in range(1, i + 1):
            dst[i] += mtx[i][y] * dst[i - y]
    return True


def _merge_finish_record(src: list[float], dst: list[float]) -> bool:
    """Levinson-Durbin from an averaged vector to a predictor record."""
    tmp = [0.0, 0.0, 0.0]
    val = src[0]
    dst[0] = 1.0
    for i in (1, 2):
        v2 = 0.0
        for y in range(1, i):
            v2 += dst[y] * src[i - y]
        dst[i] = -(v2 + src[i]) / val if val > 0.0 else 0.0
        tmp[i] = dst[i]
        for y in range(1, i):
            dst[y] += dst[i] * dst[i - y]
        val *= 1.0 - dst[i] * dst[i]
    return _finish_record(tmp, dst)


def _contrast(a: list[float], b: list[float]) -> float:
    """Distance between a candidate predictor and a record."""
    val = (b[2] * b[1] - b[1]) / (1.0 - b[2] * b[2])
    v1 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2]
    v2 = a[0] * a[1] + a[1] * a[2]
    v3 = a[0] * a[2]
    return v1 + 2.0 * val * v2 + 2.0 * (-b[1] * val - b[2]) * v3


def _filter_records(best: list[list[float]], exp: int, records: list[list[float]]) -> bool:
    """Two rounds of clustering the records around the current candidates."""
    for _ in range(2):
        counts = [0] * exp
        sums = [[0.0, 0.0, 0.0] for _ in range(exp)]
        tmp = [0.0, 0.0, 0.0]
        for rec in records:
            index = min(range(exp), key=lambda i: _contrast(best[i], rec))
            counts[index] += 1
            _matrix_filter(rec, tmp)
            for k in range(3):
                sums[index][k] += tmp[k]
        for i in range(exp):
            if counts[i] > 0:
                sums[i] = [v / counts[i] for v in sums[i]]
        for i in range(exp):
            _merge_finish_record(sums[i], best[i])
    return True
