"""Analysis: character error rate, pitch contour and its similarity, speaker similarity."""
import numpy as np
import pytest
import soundfile

from conftest import speech_sample
from revoice.analysis import SpeakerEncoder, cer, contour_similarity, pitch_contour, similarity

SR = 16000


def _glide(seconds, f0, f1, sr=SR):
    """A tone gliding from f0 to f1 Hz with a few harmonics, voice-like enough for a pitch tracker."""
    t = np.arange(int(seconds * sr)) / sr
    freq = np.linspace(f0, f1, len(t))
    phase = 2 * np.pi * np.cumsum(freq) / sr
    return (0.3 * (np.sin(phase) + 0.5 * np.sin(2 * phase) + 0.25 * np.sin(3 * phase))).astype(np.float32)


def test_cer_values():
    """Markup and punctuation do not count; a wrong letter does."""
    assert cer("привет мир", "привет мир") == 0
    assert cer("Прив+ет, мир!", "привет мир") == 0
    assert cer("абв", "абг") == pytest.approx(1 / 3)


def test_pitch_contour_semitones():
    """A steady 200 Hz tone gives a contour around 0 semitones."""
    c = pitch_contour(_glide(1.0, 200, 200), SR)
    assert len(c) > 50 and abs(np.median(c)) < 0.5


def test_contour_similarity():
    """The same rise at another tempo is similar; a fall is the opposite."""
    rise = pitch_contour(_glide(1.5, 150, 300), SR)
    rise_fast = pitch_contour(_glide(1.0, 150, 300), SR)
    fall = pitch_contour(_glide(1.5, 300, 150), SR)
    assert contour_similarity(rise, rise_fast) > 0.9
    assert contour_similarity(rise, fall) < 0


def test_contour_similarity_too_short():
    """Too few voiced frames give 0."""
    assert contour_similarity(np.array([1.0]), np.array([1.0, 2.0])) == 0.0


@pytest.mark.slow
def test_speaker_similarity_self():
    """A recording is identical to itself and unlike a tone."""
    enc = SpeakerEncoder("ecapa")
    x, sr = soundfile.read(speech_sample(), dtype="float32")
    a = enc.embed(x, sr)
    assert similarity(a, enc.embed(x, sr)) == pytest.approx(1.0, abs=1e-5)
    assert similarity(a, enc.embed(_glide(2.0, 200, 200), SR)) < 0.5


def test_roughness_higher_for_jittery_voice():
    """A pulse train with random period jitter is rougher than a steady one."""
    from revoice.analysis import roughness
    rng = np.random.default_rng(0)

    def pulses(jitter):
        """Glottal-like pulse train at ~150 Hz with relative period jitter."""
        x = np.zeros(SR)
        t = 0.0
        while t < 0.95:
            x[int(t * SR)] = 1.0
            t += (1 / 150) * (1 + jitter * rng.standard_normal())
        return np.convolve(x, np.hanning(40), mode="same").astype(np.float32)

    assert roughness(pulses(0.08), SR) > roughness(pulses(0.0), SR) + 0.02
