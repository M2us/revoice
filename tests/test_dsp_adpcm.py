"""DSP-ADPCM: header sizes, header round trip and encoder quality."""
import numpy as np

from revoice.formats.dsp_adpcm import HEADER_SIZE, build_header, decode, encode, frame_bytes, nibble_count, parse_header


def test_nibble_count_matches_header():
    """Nibble and frame counts follow the GameCube rules seen in the sample headers."""
    assert nibble_count(20596) == 0x5BF4
    assert nibble_count(28) == 32
    assert frame_bytes(20596) == 1472 * 8
    assert frame_bytes(14) == 8


def test_header_roundtrip():
    """build_header and parse_header are inverse and give 96 bytes."""
    pcm = (np.sin(np.arange(3000) / 5) * 12000).astype(np.int16)
    header, frames = encode(pcm, 11025)
    raw = build_header(header)
    assert len(raw) == HEADER_SIZE and parse_header(raw) == header
    assert header.num_samples == 3000 and header.sample_rate == 11025 and len(frames) == frame_bytes(3000)


def test_encode_decode_snr_tone():
    """A tone survives encoding with a high signal-to-noise ratio."""
    pcm = (np.sin(np.arange(11025) * 2 * np.pi * 440 / 11025) * 16000).astype(np.int16)
    header, frames = encode(pcm, 11025)
    out = decode(header, frames).astype(float)
    snr = 10 * np.log10(np.sum(pcm.astype(float) ** 2) / np.sum((pcm - out) ** 2))
    assert snr >= 30.0


def test_encode_silence_and_short():
    """Silence and a length that is not a multiple of 14 encode and decode exactly."""
    pcm = np.zeros(17, np.int16)
    header, frames = encode(pcm, 11025)
    assert np.array_equal(decode(header, frames), pcm)
