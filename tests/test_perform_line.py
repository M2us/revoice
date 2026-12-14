"""Performing markup on existing takes: a markup-only edit needs no new synthesis, the user's choice stays, loudness
marks survive the radio chain."""
from pathlib import Path

import numpy as np
import pytest
import soundfile

from conftest import FIX, SAMPLES
from fakes import FakeAccentizer, FakeEncoder, FakeWordASR, FakeWordTTS
from revoice import engines, ops
from revoice.cli import main

LINE = f"{SAMPLES[0]}-01"


@pytest.fixture
def proj(tmp_path):
    """A line voiced with two word-burst takes; returns (project path, fake TTS)."""
    engines.reset()
    tts = FakeWordTTS()
    engines.override("f5-ru-v4", tts)
    engines.override("whisper-large-v3-turbo", FakeWordASR(tts))
    engines.override("ruaccent-turbo3.1", FakeAccentizer())
    engines.override("ecapa", FakeEncoder())
    p = str(tmp_path / "proj")
    ops.init(p)
    ops.add(p, [str(FIX / f"{SAMPLES[0]}.csmp")])
    ops.text_set(p, LINE, "Hello, it's me")
    ops.translate(p, LINE, "Привет, это я")
    ops.voice(p, [LINE], takes=2)
    yield p, tts
    engines.reset()


def _status(p):
    """Status of the line."""
    return ops.status(p)["lines"][0]["status"]


def _render(p):
    """Samples and rate of the line's render."""
    y, sr = soundfile.read(Path(p) / "lines" / LINE / "render" / "final.wav", dtype="float32")
    return y, sr


def _word_db(y, sr, word):
    """Level of the middle half of a word burst in dB."""
    hop = int(0.005 * sr)
    e = np.sqrt((y[:len(y) // hop * hop].reshape(-1, hop) ** 2).mean(1)) + 1e-12
    loud = e > e.max() * 10 ** (-40 / 20)
    runs, i = [], 0
    while i < len(loud):
        if not loud[i]:
            i += 1
            continue
        j = i
        while j < len(loud) and (loud[j] or loud[j:j + 6].any()):
            j += 1
        runs.append((i * hop, j * hop))
        i = j
    a, b = runs[word]
    seg = y[a + (b - a) // 4:b - (b - a) // 4]
    return 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-12)


def test_markup_only_edit_performs_without_synthesis(proj):
    """Adding a pause to the same words performs it on the existing takes, without F5."""
    p, tts = proj
    calls = len(tts.calls)
    r = ops.translate(p, LINE, "Привет, [пауза 500мс] это я")
    assert len(tts.calls) == calls and r["performed"]["take"] in (1, 2) and _status(p) == "voiced"


def test_manual_choice_survives_perform(proj):
    """A take the user chose stays chosen after a markup edit."""
    p, _ = proj
    ops.choose(p, LINE, 2)
    r = ops.translate(p, LINE, "Привет, *это* я")
    assert r["performed"]["take"] == 2 and r["performed"]["manual"] is True


def test_approved_line_back_to_voiced_after_markup_edit(proj):
    """An accepted line whose sound changed waits for the user again."""
    p, _ = proj
    ops.approve(p, LINE)
    ops.translate(p, LINE, "Привет, {тише: это я}")
    assert _status(p) == "voiced"


def test_text_change_does_not_perform(proj):
    """New words need a new synthesis: the line just waits for voicing."""
    p, _ = proj
    r = ops.translate(p, LINE, "Здравствуй, это я")
    assert "performed" not in r and _status(p) == "translated"


def test_old_takes_skipped_with_reason(proj):
    """Takes made before plan 3 (no raw file) cannot be performed; everything else still works."""
    p, _ = proj
    for f in (Path(p) / "lines" / LINE / "takes").glob("*.raw.wav"):
        f.unlink()
    assert "нужен новый синтез" in ops.perform(p, [LINE])["failed"][0]["error"]
    assert ops.export(p)["failed"] == []
    r = ops.translate(p, LINE, "Привет, *это* я")
    assert "performed" not in r and _status(p) == "translated"


def test_quieter_span_survives_radio(proj):
    """A quieter-by-10-dB span is 10 dB down in the render, after the radio's compressor."""
    p, _ = proj
    ops.choose(p, LINE, 2)
    plain, sr = _render(p)
    ops.translate(p, LINE, "{тише 10дБ: Привет,} это я")
    ops.render(p, [LINE])
    quiet, _ = _render(p)
    assert _word_db(quiet, sr, 0) - _word_db(plain, sr, 0) == pytest.approx(-10, abs=2.5)
    assert _word_db(quiet, sr, 2) == pytest.approx(_word_db(plain, sr, 2), abs=0.5)


def test_louder_span_limited_only_there(proj):
    """A louder-by-10-dB span is limited below full scale and leaves the other words as they were."""
    p, _ = proj
    ops.choose(p, LINE, 2)
    plain, sr = _render(p)
    ops.translate(p, LINE, "Привет, {громче 10дБ: это я}")
    ops.render(p, [LINE])
    loud, _ = _render(p)
    assert np.abs(loud).max() <= 0.99 + 1 / 32768 and _word_db(loud, sr, 0) == pytest.approx(_word_db(plain, sr, 0), abs=0.5)
    assert _word_db(loud, sr, 1) > _word_db(plain, sr, 1) + 3


def test_cli_perform_json(proj, capsys):
    """revoice perform answers in JSON."""
    p, _ = proj
    assert main(["--json", "-p", p, "perform", "--line", LINE]) == 0
    assert '"done"' in capsys.readouterr().out


def test_todo_notes_heavy_processing(proj):
    """When processing had to add a lot to the chosen take, todo says so and suggests more takes."""
    p, _ = proj
    ops.translate(p, LINE, "Привет, {выше 5: это} я")
    item = ops.todo(p)["lines"][0]
    assert "обработка добавила много" in item["note"] and "voice --line" in item["note"]


def test_new_voice_takes_are_not_performed(proj):
    """After the character changes, takes in the old voice are not brought back by a markup edit."""
    p, _ = proj
    character = ops.character_create("Солдат")["character"]
    ops.connect(p, characters=[character])
    ops.character_assign(p, LINE, character)
    r = ops.translate(p, LINE, "Привет, *это* я")
    assert "performed" not in r and _status(p) == "translated"
    assert "голосом" in ops.perform(p, [LINE])["failed"][0]["error"] or ops.perform(p, [LINE])["failed"]


def test_perform_failed_clears_after_voicing(proj, monkeypatch):
    """A failed automatic performance is flagged, and the flag goes once the line is voiced again."""
    p, _ = proj

    def broken(*args, **kwargs):
        """Fail like a broken performance."""
        raise RuntimeError("boom")

    monkeypatch.setattr(ops, "perform_line", broken)
    r = ops.translate(p, LINE, "Привет, *это* я")
    codes = [a["code"] for a in ops.status(p)["lines"][0]["attention"]]
    assert "perform-failed" in codes and "boom" in r["perform_error"]
    monkeypatch.undo()
    ops.voice(p, [LINE], takes=1)
    assert "perform-failed" not in [a["code"] for a in ops.status(p)["lines"][0]["attention"]]


def test_takes_from_another_voice_track_are_not_performed(proj):
    """After the source's voice track changes (separation turned on), old takes made from the mix are not reused."""
    from revoice.separate import separate_source
    from fakes import FakeSeparator
    p, _ = proj
    from revoice.library import Library
    from revoice.project import Project
    from revoice.settings import load_settings
    proj_ = Project.open(Path(p), library=Library(load_settings().library))
    engines.override("htdemucs", FakeSeparator(lambda y, s: 0.9 * y))
    separate_source(proj_, SAMPLES[0], mode="on")
    assert _status(p) == "translated"
    r = ops.translate(p, LINE, "Привет, *это* я")
    assert "performed" not in r
    assert "другой" in ops.perform(p, [LINE])["failed"][0]["error"]


def test_takes_of_old_bounds_are_not_performed(proj):
    """After the line's bounds change, takes of its old extent are not reused."""
    p, _ = proj
    ops.line_bounds(p, LINE, 0.0, 1.5)
    ops.text_set(p, LINE, "Hello")
    r = ops.translate(p, LINE, "Привет, *это* я")
    assert "performed" not in r
