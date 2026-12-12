"""Voicing a line: takes, length fitting by mode, scoring and choice, attention flags."""
from pathlib import Path

import numpy as np
import pytest
import soundfile

from conftest import FIX, GAME, GAME_LINE, SAMPLES, needs_game
from fakes import FakeASR, FakeAccentizer, FakeEncoder, FakeTTS, FakeWordASR, FakeWordTTS, FixedTTS
from revoice import engines
from revoice.brief import apply_translation
from revoice.errors import RevoiceError
from revoice.library import Library
from revoice.project import Project
from revoice.voice import _score, voice_line
from revoice.yamlio import load_yaml

LINE = f"{SAMPLES[0]}-01"
TEXT = "Привет, это я"


@pytest.fixture
def proj(tmp_path):
    """A translated game line."""
    p = Project.init(tmp_path / "proj", library=Library(tmp_path / "lib"))
    p.add_file(FIX / f"{SAMPLES[0]}.csmp")
    p.set_text(LINE, "Hello, it's me")
    apply_translation(p, LINE, TEXT)
    return p


def _engines(k=1.0, heard=None):
    """Install fakes for the quality set; returns the fake TTS."""
    engines.reset()
    tts = FakeTTS(k)
    engines.override("f5-ru-v2", tts)
    engines.override("whisper-large-v3-turbo", FakeASR(heard, tts))
    engines.override("ruaccent-turbo3.1", FakeAccentizer())
    engines.override("ecapa", FakeEncoder())
    return tts


@pytest.fixture(autouse=True)
def _cleanup():
    """No fakes leak into other tests."""
    yield
    engines.reset()


def test_voice_creates_takes_and_picks_best(proj):
    """Three takes are written and one is chosen; the line is voiced."""
    _engines()
    r = voice_line(proj, LINE, takes=3)
    line = proj.line(LINE)
    assert [t["n"] for t in r["takes"]] == [1, 2, 3] and line["status"] == "voiced"
    assert line["take"] in (1, 2, 3) and r["take"] == line["take"]
    assert all((proj.root / "lines" / LINE / "takes" / f"{n}.wav").is_file() for n in (1, 2, 3))


def test_recommend_fits_within_target(proj):
    """A natural take 1.1× the target is sped up to fit; the model is never asked for a fixed length."""
    tts = _engines(k=(1.1 - 0.25) / (5 / 6))
    proj.set_length("recommend", LINE, target=1.0)
    r = voice_line(proj, LINE, takes=1)
    assert r["takes"][0]["length"] == pytest.approx(1.0, abs=0.03) and r["over_by"] is None
    assert all(c["duration"] is None for c in tts.calls)


def test_recommend_overrun_reported_not_squeezed(proj):
    """A natural take 1.6× the target is sped up by at most 1.15 and the overrun is reported, not flagged."""
    _engines(k=(1.6 - 0.25) / (5 / 6))
    proj.set_length("recommend", LINE, target=1.0)
    r = voice_line(proj, LINE, takes=1)
    assert r["takes"][0]["length"] == pytest.approx(1.6 / 1.15, abs=0.05)
    assert r["over_by"] == pytest.approx(1.6 / 1.15 - 1.0, abs=0.05)
    assert "too-long" not in [a["code"] for a in proj.line(LINE)["attention"]]


def test_strict_too_long_flags_not_cuts(proj):
    """A take that cannot fit stays whole and the line is flagged with the overrun."""
    _engines(k=3.0 * 1.0 / (5 / 6))
    proj.set_length("strict", LINE, target=1.0)
    r = voice_line(proj, LINE, takes=1)
    assert r["takes"][0]["length"] > 1.5
    codes = {a["code"]: a["message"] for a in proj.line(LINE)["attention"]}
    assert "too-long" in codes and "с" in codes["too-long"]


def test_mode_none_keeps_natural(proj):
    """Without a limit the take keeps its natural length minus long pauses."""
    tts = _engines(k=2.0)
    proj.set_length("none", LINE)
    r = voice_line(proj, LINE, takes=1)
    natural = 5 / 6 * 2.0 + 0.25
    assert r["takes"][0]["length"] == pytest.approx(natural, abs=0.05)
    assert all(c["duration"] is None for c in tts.calls)


def test_all_takes_bad_flags_asr_mismatch(proj):
    """When no take sounds like the text the line is flagged but a take is still chosen."""
    _engines(heard="совсем другое")
    r = voice_line(proj, LINE, takes=2)
    assert not any(t["ok"] for t in r["takes"]) and r["take"] in (1, 2)
    assert "asr-mismatch" in [a["code"] for a in proj.line(LINE)["attention"]]


def test_revoice_keeps_old_takes(proj):
    """A second voicing adds takes 4–6 and keeps 1–3."""
    _engines()
    voice_line(proj, LINE, takes=3)
    r = voice_line(proj, LINE, takes=3)
    assert [t["n"] for t in r["takes"]] == [4, 5, 6]
    assert all((proj.root / "lines" / LINE / "takes" / f"{n}.wav").is_file() for n in range(1, 7))


def test_voice_requires_translation(tmp_path):
    """An untranslated line cannot be voiced."""
    p = Project.init(tmp_path / "p", library=Library(tmp_path / "lib"))
    p.add_file(FIX / f"{SAMPLES[1]}.csmp")
    _engines()
    with pytest.raises(RevoiceError, match="перев"):
        voice_line(p, f"{SAMPLES[1]}-01")


def test_take_files_are_24k(proj):
    """Takes are stored at the synthesis rate."""
    _engines()
    voice_line(proj, LINE, takes=1)
    assert soundfile.info(proj.root / "lines" / LINE / "takes" / "1.wav").samplerate == 24000


def test_one_synthesis_per_take(proj):
    """Each take is one natural synthesis: the delivery is never squeezed by a fixed length."""
    tts = _engines(k=3.0)
    proj.set_length("strict", LINE, target=1.0)
    voice_line(proj, LINE, takes=2)
    assert len(tts.calls) == 2 and all(c["duration"] is None for c in tts.calls)


def test_takes_must_be_positive(proj):
    """Zero takes is a readable error."""
    _engines()
    with pytest.raises(RevoiceError, match="дубл"):
        voice_line(proj, LINE, takes=0)


def test_revoice_drops_old_render(proj):
    """Choosing a new take in a later voicing removes the stale render record."""
    from revoice.export import render_line
    _engines()
    voice_line(proj, LINE, takes=1)
    render_line(proj, LINE)
    apply_translation(proj, LINE, "Привет, это снова я")
    voice_line(proj, LINE, takes=1)
    assert "render" not in proj.line(LINE)


def test_rough_take_loses(proj, monkeypatch):
    """With equal text and fit, a hoarse (jittery) take is not chosen."""
    from revoice import voice as voice_module
    _engines()
    calls = []

    def fake_roughness(x, sr):
        """Take 1 is hoarse, the others smooth."""
        calls.append(1)
        return 0.12 if len(calls) == 1 else 0.02

    monkeypatch.setattr(voice_module, "roughness", fake_roughness)
    assert voice_line(proj, LINE, takes=3)["take"] != 1


GOLD = GAME / "golden81"


def _pcm(path):
    """Samples of a 16-bit file as integers."""
    return soundfile.read(path, dtype="int16")[0]


def _word_engines(drop=(), boost=(), boost_seeds=None, drop_seeds=None):
    """Install word-burst fakes: every word a tone, the recogniser times them (minus the dropped ones)."""
    engines.reset()
    tts = FakeWordTTS(boost=boost, boost_seeds=boost_seeds)
    engines.override("f5-ru-v2", tts)
    engines.override("whisper-large-v3-turbo", FakeWordASR(tts, drop=drop, drop_seeds=drop_seeds))
    engines.override("ruaccent-turbo3.1", FakeAccentizer())
    engines.override("ecapa", FakeEncoder())
    return tts


@needs_game
def test_unmarked_line_matches_main_golden(tmp_path):
    """The F5 output of take 81 gives the very take and render main gave (tests/make_golden.py)."""
    from revoice.export import render_line
    meta = load_yaml(GOLD / "meta.yaml")
    raw, sr = soundfile.read(GOLD / "raw.wav", dtype="float32")
    p = Project.init(tmp_path / "proj", library=Library(tmp_path / "lib"))
    p.add_file(GAME / f"{GAME_LINE}.csmp")
    line = f"{GAME_LINE}-01"
    p.set_text(line, str(meta["source_text"]))
    apply_translation(p, line, str(meta["translation"]))
    engines.reset()
    engines.override("f5-ru-v2", FixedTTS(raw, sr))
    engines.override("whisper-large-v3-turbo", FakeASR(text="Не дайте им зайти с фланга! Держать строй!"))
    engines.override("ruaccent-turbo3.1", FakeAccentizer())
    engines.override("ecapa", FakeEncoder())
    voice_line(p, line, takes=1)
    assert np.array_equal(_pcm(p.root / "lines" / line / "takes" / "1.wav"), _pcm(GOLD / "take.wav"))
    assert np.array_equal(_pcm(render_line(p, line)), _pcm(GOLD / "render.wav"))


def test_take_keeps_raw_words_and_marks(proj):
    """A take keeps F5's raw output, the bound words, its marks and its markup fit."""
    _word_engines()
    apply_translation(proj, LINE, "Привет, *это* я")
    voice_line(proj, LINE, takes=1)
    folder = proj.root / "lines" / LINE / "takes"
    meta = load_yaml(folder / "1.yaml")
    assert (folder / "1.raw.wav").is_file() and soundfile.info(folder / "1.raw.wav").subtype == "FLOAT"
    assert len(meta["words"]) == 3 and meta["marks"][0]["kind"] == "emphasis" and meta["markup_fit"] is not None
    assert meta["synth_source"] == "Привет, это я" and meta["markup"] == "Привет, *это* я"
    assert (folder / "1.dry.wav").is_file() and meta["gain"]


def test_marked_score_blends_fit():
    """With intonation marks the score is 0.8 of the approved one plus 0.2 of the markup fit."""
    parts = {"cer": 0.1, "smooth": 0.8, "contour_sim": 0.5, "length_fit": 0.9, "speaker_sim": 0.7}
    assert _score(parts, None) == pytest.approx(0.5 * 0.9 + 0.15 * 0.8 + 0.15 * 0.5 + 0.1 * 0.9 + 0.1 * 0.7)
    assert _score(parts, 1.0) == pytest.approx(0.8 * _score(parts, None) + 0.2)


def test_dropped_marked_word_still_applied(proj):
    """Whisper missing the marked word: it is placed between its neighbours and the mark still runs."""
    _word_engines(drop=(1,))
    apply_translation(proj, LINE, "Привет, *это* я")
    r = voice_line(proj, LINE, takes=1)
    assert "markup-not-applied" not in [a["code"] for a in r["attention"]]


def test_alignment_failure_flags_marks(proj):
    """Fewer than half of the words found: the word marks are reported as not applied, by name."""
    _word_engines(drop=(0, 1))
    apply_translation(proj, LINE, "Привет, *это* я")
    att = {a["code"]: a["message"] for a in voice_line(proj, LINE, takes=1)["attention"]}
    assert "это" in att["markup-not-applied"]


def test_strict_reports_markup_addition(proj):
    """In strict mode an overrun caused by a manual pause says how much the markup added."""
    _word_engines()
    proj.set_length("strict", LINE, target=0.5)
    apply_translation(proj, LINE, "Привет, [пауза 2с] это я")
    att = {a["code"]: a["message"] for a in voice_line(proj, LINE, takes=1)["attention"]}
    assert "разметка добавила" in att["too-long"]


def test_unknown_mood_flagged(proj):
    """A mood the tool does not know is flagged on the line."""
    _word_engines()
    apply_translation(proj, LINE, "Привет, это я\n@настроение: задумчиво")
    att = {a["code"]: a["message"] for a in voice_line(proj, LINE, takes=1)["attention"]}
    assert "задумчиво" in att["unknown-mood"]


def test_voice_clears_manual_choice(proj):
    """New takes end a manual choice: the program picks among them."""
    _engines()
    line = proj.line(LINE)
    line["take_manual"] = True
    proj.save_line(line)
    voice_line(proj, LINE, takes=1)
    assert proj.line(LINE)["take_manual"] is False


def test_take_that_stresses_the_word_needs_less_and_fits_better(proj):
    """Among three takes the one that stresses the marked word on its own gets nothing added and the best fit."""
    _word_engines(boost=(1,), boost_seeds=(2,))
    apply_translation(proj, LINE, "Привет, *это* я")
    r = voice_line(proj, LINE, takes=3)
    metas = {n: load_yaml(proj.root / "lines" / LINE / "takes" / f"{n}.yaml") for n in (1, 2, 3)}
    assert metas[2]["marks"][0]["added"]["pitch"] == 0 and metas[1]["marks"][0]["added"]["pitch"] == pytest.approx(2.0)
    assert metas[2]["markup_fit"] > metas[1]["markup_fit"] and r["take"] == 2


def test_take_that_performs_its_marks_beats_one_that_cannot(proj):
    """A take whose words were not found cannot perform the marks: it must not win over takes that do."""
    _word_engines(boost=(1,), boost_seeds=(1,), drop=(0, 1, 2), drop_seeds=(3,))
    apply_translation(proj, LINE, "Привет, *это* я")
    r = voice_line(proj, LINE, takes=3)
    assert r["take"] == 1 and "markup-not-applied" not in [a["code"] for a in r["attention"]]
