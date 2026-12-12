"""Plain text from markup, normalisation and syllable estimates."""
import pytest

from revoice.text import count_syllables, estimate_seconds, normalize, plain_text


def test_plain_text_pause_stress_span():
    """Stress marks, pauses and spans are removed, span content stays."""
    assert plain_text("Прив+ет! [пауза 2с] Это {медленнее: я}.") == "Привет! Это я."


def test_plain_text_mood_line_and_arrow():
    """Mood lines and intonation arrows are removed."""
    marked = "Мы {громче: не успеем}, {в шёпот: нам пора уходить} ↘\n@настроение: устало"
    assert plain_text(marked) == "Мы не успеем, нам пора уходить"


def test_plain_text_nested_and_emphasis():
    """Nested spans and *emphasis* keep only the words."""
    assert plain_text("{тише: {медленнее 20%: Ты *точно* уверен?}} ↗") == "Ты точно уверен?"


def test_plain_text_keeps_plus_between_digits():
    """A plus that is not a stress mark stays."""
    assert plain_text("счёт 1+1") == "счёт 1+1"


def test_normalize():
    """Lower case, yo as ye, punctuation off, hyphen inside a word kept."""
    assert normalize("Ёмкость  Луча-Света!") == "емкость луча-света"


def test_syllables_and_estimate():
    """Syllables are vowels of the plain text, 6 per second."""
    assert count_syllables("Привет, это я") == 5
    assert count_syllables("Прив+ет, [пауза 2с] это я") == 5
    assert estimate_seconds("Привет, это я") == pytest.approx(5 / 6)


def test_normalize_acute_and_nfd():
    """An acute stress mark and decomposed letters do not change the normalised word."""
    import unicodedata
    assert normalize("энергоконте́йнер") == "энергоконтейнер"
    assert normalize(unicodedata.normalize("NFD", "Ёлка Йод")) == "елка йод"


def test_plain_text_keep_stress():
    """keep_stress leaves the stress marks in place."""
    assert plain_text("Прив+ет, {тише: я}", keep_stress=True) == "Прив+ет, я"
