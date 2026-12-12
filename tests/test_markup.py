"""Performance markup: words, operations bound to word numbers, moods, and errors with their places."""
import pytest

from revoice.markup import MarkupError, parse
from revoice.text import plain_text

DESIGN = "Прив+ет! [пауза 2с] Это {медленнее: я}."
SPANS = "Мы {громче: не успеем}, {в шёпот: нам пора уходить} ↘\nТы *точно* уверен? ↗"
VALUES = "[pause 300ms] {быстрее 20%: раз} {louder 6dB: два} {ниже 3: три} [пауза 1,5 с] [вдох]"
NESTED = "{тише: {выше 3: з+амок} два}"
MOOD = "Раз.\n@настроение: устало, задумчиво"
EDGES = "[пауза] Раз — *два* [вдох]"
VALID = [DESIGN, SPANS, VALUES, NESTED, MOOD, EDGES, "Раз.\n@mood: tired"]


def test_parse_design_example_words_and_ops():
    """The design's example: a pause before the second sentence and a slower last word at the default 15%."""
    m = parse(DESIGN)
    assert m.words == ["Привет!", "Это", "я."] and m.synth == "Прив+ет! Это я."
    assert [(o.kind, o.first, o.last, o.value) for o in m.ops] == [("pause", 1, 0, 2.0), ("tempo", 2, 2, 1.15)]


def test_parse_spans_arrows_and_emphasis():
    """Spans cover their words, arrows the last word of their phrase, emphasis its word; louder is +4 dB."""
    m = parse(SPANS)
    kinds = {(o.kind, o.first, o.last) for o in m.ops}
    assert {("volume", 1, 2), ("to_whisper", 3, 5), ("fall", 5, 5), ("emphasis", 7, 7), ("rise", 8, 8)} <= kinds
    assert next(o for o in m.ops if o.kind == "volume").value == 4.0


def test_parse_values_units_and_synonyms():
    """Numbers with units, a comma decimal and English names."""
    m = parse(VALUES)
    v = {o.kind: o.value for o in m.ops}
    assert v["tempo"] == pytest.approx(1 / 1.2) and v["volume"] == 6.0 and v["pitch"] == -3.0
    assert [o.value for o in m.ops if o.kind == "pause"] == [0.3, 1.5]
    assert [o.first for o in m.ops if o.kind == "breath"] == [3]


def test_parse_nested_and_stress_inside():
    """Nested spans each cover their own words; the user's stress mark stays in the text for synthesis."""
    m = parse(NESTED)
    assert m.synth == "з+амок два" and m.plain == "замок два"
    assert {(o.kind, o.first, o.last) for o in m.ops} == {("pitch", 0, 0), ("volume", 0, 1)}


def test_parse_moods_known_unknown_english():
    """Known moods are kept, an unknown one is reported apart, English names map to Russian."""
    m = parse(MOOD)
    assert m.moods == ["устало"] and m.unknown_moods == ["задумчиво"] and m.words == ["Раз."]
    assert parse("Раз.\n@mood: tired").moods == ["устало"]


def test_parse_edges_and_punctuation_tokens():
    """A dash is not a word; marks at the very start and end bind to the edges."""
    m = parse(EDGES)
    assert m.words == ["Раз —", "два"]
    assert [(o.kind, o.first) for o in m.ops] == [("pause", 0), ("emphasis", 1), ("breath", 2)]
    assert m.ops[0].value == 0.5


@pytest.mark.parametrize("text, fragment", [
    ("{громко: раз}", "неизвестная команда «громко»"), ("{тише раз}", "двоеточие"), ("раз {тише: два", "не закрыт"),
    ("*раз", "без пары"), ("{выше 13: раз}", "12"), ("{шёпот: {в шёпот: раз}}", "шёпот внутри шёпота"),
    ("раз ↗ два", "после фразы"), ("{тише: }", "пуст"), ("*раз {тише: два* три}", "пересекает"),
    ("@что-то: да\nраз", "неизвестная строка"), ("[пауза 2ч] раз", "единиц")])
def test_parse_errors_with_position(text, fragment):
    """Every kind of mistake is named with its place."""
    with pytest.raises(MarkupError) as e:
        parse(text)
    assert fragment in str(e.value) and "символ" in str(e.value)


def test_parse_error_place_counts_from_one():
    """The place is the 1-based character number of the mark."""
    with pytest.raises(MarkupError) as e:
        parse("Раз {громко: два}")
    assert e.value.problems[0][0] == 5 and "символ 5" in str(e.value)


def test_parse_reports_all_errors():
    """All mistakes are reported at once."""
    with pytest.raises(MarkupError) as e:
        parse("{громко: раз} *два")
    assert len(e.value.problems) == 2


@pytest.mark.parametrize("text", VALID)
def test_plain_matches_text_plain_text(text):
    """For valid markup the parser's plain text is the light strip's."""
    assert parse(text).plain == plain_text(text)


def test_arrow_may_be_followed_by_point_marks():
    """A pause or breath after the arrow does not count as more of the phrase."""
    m = parse("*Раз* ↗ [вдох]")
    assert [(o.kind, o.first) for o in m.ops] == [("emphasis", 0), ("rise", 0), ("breath", 1)]
