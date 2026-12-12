"""Words bound to time: matching the text's words to Whisper's, interpolating the missing ones, snapping to silence."""
import numpy as np
import pytest

from fakes import SR, FakeWordASR, FakeWordTTS, tone
from revoice.align import WordTime, align_words, snap_boundaries
from revoice.sound import trim_pauses


def test_align_exact_words_copied():
    """Heard words that match keep Whisper's times."""
    t = align_words(["Не", "дайте", "им"], [("не", 0.1, 0.2), ("дайте", 0.25, 0.6), ("им", 0.65, 0.8)], 1.0)
    assert [(w.start, w.end, w.matched) for w in t] == [(0.1, 0.2, True), (0.25, 0.6, True), (0.65, 0.8, True)]


def test_align_misheard_word_still_matched():
    """One wrong letter is still the same word."""
    t = align_words(["с", "фланга!"], [("с", 0.0, 0.1), ("флага", 0.15, 0.5)], 0.6)
    assert t[1].matched and t[1].start == 0.15


def test_align_missing_word_interpolated_by_syllables():
    """A word Whisper skipped gets the time between its matched neighbours."""
    t = align_words(["раз", "подождите", "три"], [("раз", 0.0, 0.2), ("три", 1.0, 1.2)], 1.3)
    assert not t[1].matched and t[1].start == pytest.approx(0.2) and t[1].end == pytest.approx(1.0)


def test_align_splits_gap_by_syllables():
    """Two skipped words share the gap by their syllables."""
    t = align_words(["раз", "да", "подожди", "три"], [("раз", 0.0, 0.2), ("три", 1.0, 1.2)], 1.3)
    assert t[1].end == pytest.approx(0.4) and t[2].start == pytest.approx(0.4)


def test_align_fails_below_half():
    """Fewer than half of the words found: no binding at all."""
    assert align_words(["раз", "два", "три"], [("пять", 0.0, 0.2)], 1.0) is None


def test_snap_moves_boundary_into_silence():
    """A word end and the next start move into the silence between the words."""
    x = np.concatenate([tone(0.5), np.zeros(int(0.05 * SR), np.float32), tone(0.5)])
    w = snap_boundaries([WordTime(0.0, 0.48, True), WordTime(0.57, 1.05, True)], x, SR)
    assert 0.5 <= w[0].end <= 0.55 and 0.5 <= w[1].start <= 0.55 and w[1].matched


def test_fake_word_engines_find_every_word():
    """The test fakes: each word a tone burst, the fake recogniser finds them in order."""
    tts = FakeWordTTS()
    x = trim_pauses(*tts.synthesize("Раз два. Три", None, None, 1))
    heard = FakeWordASR(tts).transcribe(x, SR)
    assert [w[0] for w in heard.words] == ["Раз", "два.", "Три"]
    t = align_words(["Раз", "два.", "Три"], heard.words, len(x) / SR)
    assert all(w.matched for w in t) and t[1].end < t[2].start
    assert [w[0] for w in FakeWordASR(tts, drop=(1,)).transcribe(x, SR).words] == ["Раз", "Три"]
