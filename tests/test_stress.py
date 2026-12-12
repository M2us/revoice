"""Stress marks: the user's marks win, the accentizer fills the rest."""
import pytest

from revoice.stress import Accentizer, add_stress


class FirstVowel:
    """Fake accentizer: stresses the first vowel of every word without a mark."""

    def process(self, text):
        """Mark the first vowel of each word."""
        import re
        return re.sub(r"\b(\w*?)([аеёиоуыэюя])", r"\1+\2", text, flags=re.IGNORECASE)


def test_add_stress_user_marks_win():
    """A word the user marked keeps its mark; other words get the accentizer's."""
    assert add_stress("зам+ок висит", FirstVowel()) == "зам+ок в+исит"


def test_add_stress_keeps_punctuation():
    """Punctuation and spacing stay as written."""
    assert add_stress("Привет, мир!", FirstVowel()) == "Пр+ивет, мир!"


@pytest.mark.slow
def test_add_stress_real():
    """The real model separates the castle from the lock."""
    out = add_stress("В замке сломался замок.", Accentizer("ruaccent-turbo3.1"))
    assert "з+амке" in out and "зам+ок" in out


class FirstLetter:
    """Fake accentizer that stresses a word-initial vowel when there is one."""

    def process(self, text):
        """Mark word-initial vowels."""
        import re
        return re.sub(r"\b([аеёиоуыэюя])", r"+\1", text, flags=re.IGNORECASE)


def test_add_stress_keeps_first_letter_marks():
    """A stress on a word's first letter survives."""
    assert add_stress("он открыл атлас", FirstLetter()) == "он +открыл +атлас"


def test_add_stress_user_first_letter_mark_wins():
    """The user's mark on the first letter is kept and not doubled."""
    assert add_stress("+орган играл", FirstLetter()) == "+орган +играл"


def test_no_auto_stress_on_one_syllable_words():
    """Automatic marks on one-vowel words are dropped; they made F5 emphasise pronouns such as "im" and "on"."""
    assert add_stress("он открыл атлас", FirstLetter()) == "он +открыл +атлас"


def test_user_mark_on_one_syllable_word_kept():
    """A mark the user put on a one-syllable word stays."""
    assert add_stress("не дайте +им уйти", FirstVowel()) == "не д+айте +им +уйти"
