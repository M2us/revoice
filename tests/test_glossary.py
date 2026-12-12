"""Glossary: finding terms in the source and checking their translation."""
from revoice.glossary import GlossaryEntry, check_translation, find_conflicts, find_terms

TANK = GlossaryEntry("Energy Tank", "Энергоконтейнер")
BEAM = GlossaryEntry("Light Beam", "Луч света")


def test_find_terms_whole_word():
    """A term is found as whole words only."""
    assert find_terms("Switch to the Light Beam now", [BEAM]) == [BEAM]
    assert find_terms("Lightbeams everywhere", [BEAM]) == []


def test_check_inflected_forms_pass():
    """Case endings and capitalisation of the target still count."""
    assert check_translation("Energy Tank found", "Найден новый энергоконтейнер!", [TANK]) == []
    assert check_translation("No Energy Tank", "Энергоконтейнера нет", [TANK]) == []
    assert check_translation("Use the Light Beam", "Используй Луча Света", [BEAM]) == []


def test_check_violation():
    """A different word for the term is reported with the expected target."""
    v = check_translation("Energy Tank found", "Найден бак энергии", [TANK])
    assert len(v) == 1 and v[0].source == "Energy Tank" and "Энергоконтейнер" in v[0].expected


def test_check_listed_form_passes():
    """An irregular form listed in forms counts as the target."""
    e = GlossaryEntry("Mother", "Мать", forms=("Матери",))
    assert check_translation("Mother is here", "Матери здесь нет", [e]) == []


def test_check_ignores_markup():
    """Stress marks and spans around the term do not break the check."""
    assert check_translation("Use the Light Beam", "Включи {тише: Л+уч св+ета}", [BEAM]) == []


def test_no_translate():
    """A no-translate term must stay as it is in the translation."""
    e = GlossaryEntry("Phazon", "Phazon", no_translate=True)
    assert check_translation("Phazon levels rising", "Уровень Phazon растёт", [e]) == []
    assert len(check_translation("Phazon levels rising", "Уровень фазона растёт", [e])) == 1


def test_character_scoped():
    """A character-only entry applies to that character only."""
    e = GlossaryEntry("Sir", "Командир", character="trooper")
    assert find_terms("Yes Sir", [e], character="samus") == []
    assert find_terms("Yes Sir", [e], character="trooper") == [e]


def test_yo_insensitive():
    """The letters yo and ye (U+0451, U+0435) are the same for the check."""
    e = GlossaryEntry("Tank", "Ёмкость")
    assert check_translation("Tank", "емкость", [e]) == []


def test_conflicts():
    """The same source with different targets in two glossaries is a conflict."""
    c = find_conflicts({"a": [BEAM], "b": [GlossaryEntry("Light Beam", "Световой луч")]})
    assert len(c) == 1 and c[0].source == "Light Beam"
    assert find_conflicts({"a": [BEAM], "b": [GlossaryEntry("light beam", "луч света")]}) == []
