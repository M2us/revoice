"""Sound tools: pause trimming, time stretch, resampling and matching the original's sound."""
import numpy as np
import pytest
from scipy import signal

from revoice.sound import crest_db, match_sound, resample, speech_rms, time_stretch, trim_pauses

SR = 24000


def _tone(seconds, freq=440.0, sr=SR, amp=0.5):
    """A sine tone."""
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_trim_pauses_shortens_long_silence():
    """A 1 s pause between sounds becomes 0.25 s."""
    x = np.concatenate([_tone(0.5), np.zeros(SR, np.float32), _tone(0.5)])
    assert len(trim_pauses(x, SR)) / SR == pytest.approx(1.25, abs=0.02)


def test_trim_pauses_keeps_short_pause():
    """A 0.2 s pause stays."""
    x = np.concatenate([_tone(0.5), np.zeros(int(0.2 * SR), np.float32), _tone(0.5)])
    assert len(trim_pauses(x, SR)) / SR == pytest.approx(1.2, abs=0.02)


def test_trim_pauses_edges():
    """Silence at the ends is cut to 0.05 s each."""
    x = np.concatenate([np.zeros(SR, np.float32), _tone(0.5), np.zeros(SR, np.float32)])
    assert len(trim_pauses(x, SR)) / SR == pytest.approx(0.6, abs=0.02)


def test_time_stretch_length_and_pitch():
    """Stretching by 1.1 shortens by 1.1 and keeps the pitch."""
    y = time_stretch(_tone(2.0), SR, 1.1)
    assert len(y) / SR == pytest.approx(2.0 / 1.1, rel=0.01)
    f, p = signal.welch(y, SR, nperseg=8192)
    assert f[np.argmax(p)] == pytest.approx(440.0, rel=0.02)


def test_time_stretch_identity():
    """A factor of 1 returns the same samples."""
    x = _tone(0.3)
    assert np.array_equal(time_stretch(x, SR, 1.0), x)


def test_resample_length():
    """24 kHz to 11025 Hz scales the length."""
    assert len(resample(_tone(1.0), SR, 11025)) == pytest.approx(11025, abs=1)


def _ltas_db(x, sr):
    """Long-term spectrum in dB."""
    f, p = signal.welch(x, sr, nperseg=1024)
    return f, 10 * np.log10(p + 1e-12)


def test_match_sound_rate_level_spectrum():
    """A full-band take gets the reference's rate, speech level and narrow-band spectrum."""
    rng = np.random.default_rng(0)
    b, a = signal.butter(4, [300, 3000], btype="band", fs=11025)
    ref = (signal.lfilter(b, a, rng.standard_normal(3 * 11025)) * 0.2).astype(np.float32)
    take = (rng.standard_normal(3 * SR) * 0.05).astype(np.float32)
    y = match_sound(take, SR, ref, 11025)
    assert len(y) == pytest.approx(3 * 11025, abs=2)
    assert 20 * np.log10(speech_rms(y) / speech_rms(ref)) == pytest.approx(0.0, abs=1.0)
    f, before = _ltas_db(resample(take, SR, 11025), 11025)
    _, after = _ltas_db(y, 11025)
    _, target = _ltas_db(ref, 11025)
    band = (f > 300) & (f < 3000)
    lo = (f > 4000)
    assert np.abs((after - target)[band] - np.mean((after - target)[band])).mean() < 3.0
    assert np.mean(after[lo]) < np.mean(before[lo]) - 10


def test_match_sound_step_not_doubled():
    """A +10 dB step in the reference spectrum comes out as about +10 dB, not +20."""
    rng = np.random.default_rng(1)
    noise = rng.standard_normal(4 * 11025)
    b, a = signal.butter(2, 1500, btype="high", fs=11025)
    ref = noise + (10 ** (10 / 20) - 1) * signal.filtfilt(b, a, noise)
    y = match_sound(rng.standard_normal(4 * 11025) * 0.1, 11025, ref * 0.1, 11025)
    f, p = signal.welch(y, 11025, nperseg=1024)
    low = 10 * np.log10(p[(f > 300) & (f < 800)].mean())
    high = 10 * np.log10(p[(f > 3000) & (f < 4500)].mean())
    assert high - low == pytest.approx(10.0, abs=2.0)


def test_match_sound_radio_density():
    """Against a radio line a speech-like take gets its compression: crest within 2.5 dB."""
    import soundfile

    from conftest import FIX, SAMPLES
    ref, rsr = soundfile.read(FIX / f"{SAMPLES[1]}.wav", dtype="float64")
    rng = np.random.default_rng(2)
    t = np.arange(3 * SR) / SR
    syllables = 0.1 + 0.9 * (np.sin(2 * np.pi * 4 * t) > 0.3) * np.abs(np.sin(2 * np.pi * 0.7 * t))
    take = (rng.standard_normal(3 * SR) * 0.2 * syllables).astype(np.float32)
    y = match_sound(take, SR, ref, rsr)
    assert abs(crest_db(y) - crest_db(ref)) < 2.5 and len(y) == pytest.approx(3 * rsr, abs=2)


def test_compression_always_applied():
    """Even an already dense take is compressed at least gently (ratio 2), as in the approved recipe."""
    from revoice.sound import _compress_to
    rng = np.random.default_rng(3)
    x = rng.standard_normal(11025) * 0.1
    y = _compress_to(x, 11025, target_crest=40.0)
    assert not np.allclose(y, x)


def test_whisper_keeps_level_drops_voicing_and_repeats():
    """Whisper resynthesis: same level, almost no voiced frames, the same every time."""
    from revoice.prosody import f0_track
    from revoice.sound import whisper
    x = _vowel(1.0)
    y = whisper(x, SR)
    assert np.array_equal(y, whisper(x, SR)) and len(y) == len(x)
    assert abs(20 * np.log10(np.std(y) / np.std(x))) < 3
    _, f0 = f0_track(y, SR)
    assert (f0 > 0).mean() < 0.2


def test_breath_shape_and_band():
    """A breath: 0.35 s, loudest before its last fifth, energy in 500–3000 Hz."""
    from revoice.sound import breath
    b = breath(SR)
    assert len(b) == int(0.35 * SR) and np.argmax(np.abs(b)) < 0.8 * len(b) and np.abs(b).max() == pytest.approx(1.0)
    f, p = signal.welch(b, SR)
    assert p[(f >= 500) & (f <= 3000)].sum() / p.sum() > 0.8


def test_gain_zero_identity_and_minus_six():
    """No points: the very same samples; -6 dB halves them."""
    from revoice.sound import apply_gain, gain_curve
    x = _tone(0.5)
    assert np.array_equal(apply_gain(x, gain_curve([], len(x), SR)), x)
    assert np.allclose(apply_gain(x, np.full(len(x), -6.0)), x * 10 ** (-6 / 20))


def test_gain_curve_ramps_between_points():
    """Linear between points in dB, 0 outside them."""
    from revoice.sound import gain_curve
    g = gain_curve([(0.1, 0.0), (0.2, -8.0), (0.3, -8.0), (0.4, 0.0)], SR // 2, SR)
    assert g[int(0.05 * SR)] == 0.0 and g[int(0.25 * SR)] == pytest.approx(-8.0)
    assert g[int(0.15 * SR)] == pytest.approx(-4.0, abs=0.01) and g[int(0.45 * SR)] == 0.0


def test_gain_limits_only_boosted_part():
    """A boost past the ceiling is limited there; the rest of the line is untouched."""
    from revoice.sound import apply_gain
    x = np.concatenate([0.3 * np.ones(1000), 0.9 * np.ones(1000)])
    g = np.concatenate([np.zeros(1000), np.full(1000, 6.0)])
    y = apply_gain(x, g)
    assert np.array_equal(y[:1000], x[:1000]) and y.max() <= 0.99


def test_whisper_from_the_first_sample_has_no_click():
    """Speech starting at sample 0 is whispered without a burst in the first 10 ms."""
    from fakes import tone
    from revoice.sound import whisper
    y = whisper(tone(1.0), SR)
    head = y[:int(0.01 * SR)]
    assert np.sqrt(np.mean(head ** 2)) < 2 * np.sqrt(np.mean(y ** 2))


def _vowel(seconds=2.0, f0=150.0, formants=(700, 1200, 2600)):
    """A steady synthetic vowel: a pulse train through three formant resonators (a voice with its natural tilt)."""
    n = int(seconds * SR)
    pulses = np.zeros(n)
    pulses[::int(SR / f0)] = 1.0
    y = pulses
    for fc in formants:
        r = np.exp(-np.pi * 100 / SR)
        y = signal.lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * fc / SR), r * r], y)
    return (0.3 * y / np.abs(y).max()).astype(np.float32)


def _centroid(y):
    """Spectral centroid in Hz."""
    f, p = signal.welch(y, SR, nperseg=2048)
    return float((f * p).sum() / p.sum())


def test_whisper_is_brighter_without_rumble():
    """A whisper has no voice source: no rumble under 300 Hz and a brighter spectrum than the voiced vowel."""
    from revoice.sound import whisper
    x = _vowel()
    y = whisper(x, SR)
    f, p = signal.welch(y, SR, nperseg=2048)
    assert p[f < 300].sum() / p.sum() < 0.03
    assert _centroid(y) > 1.1 * _centroid(x)


def test_whisper_has_no_frame_flutter():
    """The noise is built without a loudness ripple at the frame rate (heard as a growl)."""
    from revoice.sound import whisper
    y = whisper(_vowel(), SR).astype(np.float64)
    env = signal.sosfiltfilt(signal.butter(2, 400, fs=SR, output="sos"), y ** 2)[SR // 4:-SR // 4]
    f, p = signal.welch(env - env.mean(), SR, nperseg=8192)
    band = (f > 40) & (f < 300)
    assert p[band].max() / np.median(p[band]) < 8


def test_full_rate_sound_is_not_made_a_radio():
    """A full-rate original (a film, 44.1 kHz) keeps the take's highs and gets no overdrive: only its level and a
    gentle tone match; the radio chain is for low-rate game sound."""
    from revoice.sound import match_sound
    sr = 44100
    t = np.arange(2 * sr) / sr
    voice = signal.lfilter([1, -0.9], [1], np.sign(np.sin(2 * np.pi * 150 * t)) * 0.2)
    ref = 0.5 * voice
    y = match_sound(voice.astype(np.float32), sr, ref, sr)
    f, p = signal.welch(y, sr, nperseg=2048)
    fv, pv = signal.welch(voice, sr, nperseg=2048)
    assert p[f > 3000].sum() / p.sum() > 0.5 * pv[fv > 3000].sum() / pv.sum()
    assert speech_rms(y) == pytest.approx(speech_rms(ref), rel=0.1)
    assert abs(crest_db(y) - crest_db(voice)) < 3
