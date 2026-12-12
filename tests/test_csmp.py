"""CSMP: byte-identical rewrite, decoding equal to the WAVs, encoding with the original's layout.

The synthetic lines always run; real game files in tests/fixtures/game (decoded by another tool) join when present.
"""
import numpy as np
import pytest
import soundfile

from conftest import FIX, GAME, GAME_SAMPLES, SAMPLES
from revoice.errors import RevoiceError
from revoice.formats.csmp import DEFAULT_INFO, DEFAULT_PAD, decode_csmp, encode_csmp, read_csmp, write_csmp


FILES = [FIX / f"{n}.csmp" for n in SAMPLES] + [GAME / f"{n}.csmp" for n in GAME_SAMPLES]


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_write_read_is_byte_identical(path):
    """Parsing and writing a file gives the same bytes."""
    raw = path.read_bytes()
    assert write_csmp(read_csmp(raw)) == raw


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_decode_equals_wav(path):
    """Decoded samples equal the WAV next to the file."""
    pcm, sr = decode_csmp(path.read_bytes())
    wav, wsr = soundfile.read(path.with_suffix(".wav"), dtype="int16")
    assert sr == wsr == 11025 and np.array_equal(pcm, wav)


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_encode_sizes_match_and_quality(path):
    """Re-encoding keeps the file and DATA sizes and INFO/PAD, and sounds close."""
    raw = path.read_bytes()
    orig = read_csmp(raw)
    pcm, sr = decode_csmp(raw)
    new = encode_csmp(pcm, sr, template=orig)
    again = read_csmp(new)
    assert len(new) == len(raw) and again.data_size == orig.data_size
    assert again.info == orig.info and again.pad == orig.pad
    out, _ = decode_csmp(new)
    snr = 10 * np.log10(np.sum(pcm.astype(float) ** 2) / np.sum((pcm.astype(float) - out) ** 2))
    assert snr >= 20.0


def test_encode_without_template_uses_defaults():
    """Without a template INFO and PAD take the values seen in the game files."""
    pcm = (np.sin(np.arange(5000) / 8) * 8000).astype(np.int16)
    c = read_csmp(encode_csmp(pcm, 11025))
    assert c.info == DEFAULT_INFO and c.pad == DEFAULT_PAD and c.header.num_samples == 5000


def test_truncated_csmp_raises():
    """A cut file gives a readable error."""
    raw = (FIX / f"{SAMPLES[0]}.csmp").read_bytes()[:200]
    with pytest.raises(RevoiceError, match="CSMP"):
        read_csmp(raw)


def test_not_csmp_raises():
    """Another format gives a readable error."""
    with pytest.raises(RevoiceError, match="CSMP"):
        read_csmp(b"RIFF" + bytes(100))


def test_zero_sample_rate_raises():
    """A header with sample rate 0 is rejected as damaged."""
    raw = bytearray((FIX / f"{SAMPLES[0]}.csmp").read_bytes())
    raw[0x40 + 8:0x40 + 12] = bytes(4)
    with pytest.raises(RevoiceError, match="CSMP"):
        read_csmp(bytes(raw))


def test_bad_predictor_raises():
    """A frame with a predictor index above 7 is rejected as damaged."""
    raw = bytearray((FIX / f"{SAMPLES[0]}.csmp").read_bytes())
    raw[0x40 + 96 + 8] = 0xF0
    with pytest.raises(RevoiceError, match="CSMP"):
        read_csmp(bytes(raw))
