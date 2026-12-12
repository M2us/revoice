"""Measures of pitch and level, Praat PSOLA for pitch and duration, and the time map that follows changes of time."""
import numpy as np
import pytest

from fakes import SR, tone
from revoice.prosody import TimeMap, f0_track, psola, span_db, span_semitones


def test_psola_pitch_shift_three_semitones():
    """A pitch function raising every point by 3 semitones raises the tone by 3 semitones."""
    y = psola(tone(1.0, 220.0), SR, lambda t, f: f * 2 ** (3 / 12), [])
    _, f0 = f0_track(y, SR)
    assert np.median(f0[f0 > 0]) == pytest.approx(220 * 2 ** (3 / 12), rel=0.02)


def test_psola_duration_and_timemap_agree():
    """The second half made 1.5 times longer: the output length is what the time map predicts."""
    pts = [(0.0, 1.0), (0.49, 1.0), (0.51, 1.5), (1.0, 1.5)]
    y = psola(tone(1.0), SR, None, pts)
    m = TimeMap.from_duration(pts, 1.0)
    assert len(y) / SR == pytest.approx(m(1.0), abs=0.02) and m(0.25) == pytest.approx(0.25, abs=0.01)
    assert m(1.0) == pytest.approx(1.25, abs=0.01)


def test_psola_identity_is_exact_copy():
    """Nothing to change: the samples come back untouched, Praat is not run."""
    x = tone(0.5)
    y = psola(x, SR, None, [])
    assert np.array_equal(y, x) and y is not x


def test_span_measures():
    """A fifth up reads as 7 semitones, half the amplitude as -6 dB."""
    x = np.concatenate([tone(0.5, 200.0), 0.5 * tone(0.5, 300.0)])
    times, f0 = f0_track(x, SR)
    assert span_semitones(times, f0, 0.5, 1.0) - span_semitones(times, f0, 0.0, 0.5) == pytest.approx(7.02, abs=0.3)
    assert span_db(x, SR, 0.5, 1.0) - span_db(x, SR, 0.0, 0.5) == pytest.approx(-6.02, abs=0.3)


def test_span_first_last_and_unvoiced():
    """first and last average the edges of a glide; a silent span has no pitch."""
    t = np.arange(int(1.0 * SR)) / SR
    glide = (0.3 * np.sin(2 * np.pi * np.cumsum(np.linspace(200, 300, len(t))) / SR)).astype(np.float32)
    times, f0 = f0_track(glide, SR)
    assert span_semitones(times, f0, 0, 1, "last") - span_semitones(times, f0, 0, 1, "first") > 4
    assert span_semitones(times, f0, 0, 1, "max") >= span_semitones(times, f0, 0, 1, "median")
    times, f0 = f0_track(np.zeros(SR // 2, np.float32), SR)
    assert span_semitones(times, f0, 0, 0.5) is None


def test_timemap_compose_and_jump():
    """Maps compose in order; a steep segment is an inserted gap."""
    gap = TimeMap([(0.0, 0.0), (1.0, 1.0), (1.2, 1.5), (2.0, 2.3)])
    assert TimeMap.scale(2.0, 2.0).then(gap)(1.0) == pytest.approx(0.5)
    assert gap(1.2) == pytest.approx(1.5) and gap(3.0) == pytest.approx(3.3)
    assert gap.then(TimeMap.scale(2.0, 3.0))(2.0) == pytest.approx(1.15)
    assert TimeMap.identity(1.0)(0.7) == pytest.approx(0.7)
