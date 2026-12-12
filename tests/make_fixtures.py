"""Write the shared test fixtures: four short radio-like «lines» as CSMP files with their decoded WAVs.

The voice is built from formants (a glottal pulse train through vowel resonators, noise bursts for consonants), so
no recorded speech is involved and the files can be shared freely. The lengths and the 11025 Hz rate follow typical
game radio lines. Run once after changing the synthesis or the CSMP encoder:

    uv run python tests/make_fixtures.py
"""
from pathlib import Path

import numpy as np
import soundfile
from scipy import signal

from revoice.formats.csmp import decode_csmp, encode_csmp

OUT = Path(__file__).parent / "fixtures" / "audio"
SR = 11025
LINES = {"A11CE00000000001": (20596, 1), "A11CE00000000002": (21013, 2), "A11CE00000000003": (20676, 3),
         "A11CE00000000004": (20805, 4)}
VOWELS = [(730, 1090, 2440), (570, 840, 2410), (530, 1840, 2480), (300, 870, 2240), (270, 2290, 3010)]


def _resonate(x: np.ndarray, freq: float, width: float) -> np.ndarray:
    """x through a two-pole resonator at freq Hz with the given bandwidth."""
    r = np.exp(-np.pi * width / SR)
    theta = 2 * np.pi * freq / SR
    return signal.lfilter([1 - r], [1, -2 * r * np.cos(theta), r * r], x)


def _syllable(rng: np.random.Generator, seconds: float, f0: float) -> np.ndarray:
    """One consonant-vowel syllable: a short noise burst, then a voiced vowel with a falling pitch."""
    n = int(seconds * SR)
    burst = int(0.04 * SR)
    pitch = np.linspace(f0 * 1.08, f0 * 0.92, n - burst)
    phase = np.cumsum(pitch / SR)
    pulses = np.diff(np.floor(phase), prepend=0.0)
    vowel = np.zeros(n - burst)
    for freq, width in zip(VOWELS[rng.integers(len(VOWELS))], (90, 110, 160)):
        vowel += _resonate(pulses, freq, width)
    vowel *= np.hanning(len(vowel)) ** 0.5
    noise = _resonate(rng.standard_normal(burst), 3500, 900) * np.hanning(burst) * 0.3
    return np.concatenate([noise, vowel / (np.abs(vowel).max() + 1e-9)])


def make_line(samples: int, seed: int) -> np.ndarray:
    """A radio-like phrase of exactly samples frames: two word groups with a pause, band-limited and driven."""
    rng = np.random.default_rng(seed)
    f0 = 105.0 + 12 * seed
    parts = [np.zeros(int(0.12 * SR))]
    for group in range(2):
        for _ in range(int(rng.integers(3, 5))):
            parts.append(_syllable(rng, float(rng.uniform(0.14, 0.22)), f0 * (1.1 if group == 0 else 0.95)))
        parts.append(np.zeros(int(0.3 * SR)))
    x = np.concatenate(parts)
    x = np.pad(x, (0, max(0, samples - len(x))))[:samples]
    b, a = signal.butter(4, [300, 3400], btype="bandpass", fs=SR)
    x = np.tanh(2.5 * signal.lfilter(b, a, x) / (np.abs(x).max() + 1e-9))
    return (x / np.abs(x).max() * 0.7 * 32767).astype(np.int16)


def main() -> int:
    """Write every fixture; returns the number of files written."""
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (samples, seed) in LINES.items():
        raw = encode_csmp(make_line(samples, seed), SR)
        (OUT / f"{name}.csmp").write_bytes(raw)
        pcm, rate = decode_csmp(raw)
        soundfile.write(OUT / f"{name}.wav", pcm, rate, subtype="PCM_16")
    return 2 * len(LINES)


if __name__ == "__main__":
    print(main(), "files in", OUT)
