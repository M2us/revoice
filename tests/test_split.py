"""Long recordings split into lines by Whisper's words, and speech no line covers."""
import numpy as np
import pytest
import soundfile

from fakes import SR, FakeAccentizer, FakeEncoder, FakeSeparator, FakeWordASR, FakeWordTTS
from revoice import engines, ops
from revoice.errors import RevoiceError
from revoice.split import plan_lines, unheard


def test_plan_lines_splits_on_sentences_and_long_pauses():
    """A sentence end or a long pause ends a line; a lone short word far from others stays a line."""
    w = [("Hello.", 0.0, 0.7), ("Who", 0.8, 1.0), ("is", 1.05, 1.15), ("there?", 1.2, 1.6), ("Me", 3.4, 3.7)]
    spans = plan_lines(w, 4.0)
    assert [[x[0] for x in s["words"]] for s in spans] == [["Hello."], ["Who", "is", "there?"], ["Me"]]


def test_plan_lines_pads_without_crossing():
    """Edges get 0.15 s of air but meet in the middle of a short gap."""
    a, b = plan_lines([("One.", 0.0, 1.0), ("Two.", 1.2, 2.0)], 3.0)
    assert a["start"] == 0.0 and a["end"] == pytest.approx(1.1) and b["start"] == pytest.approx(1.1)
    assert b["end"] == pytest.approx(2.15)


def test_plan_lines_glues_short_and_cuts_long():
    """«Hey!» right before the next phrase joins it; a 14 s run without punctuation is cut under 10 s."""
    spans = plan_lines([("Hey!", 0.0, 0.4), ("Over", 0.7, 0.9), ("here.", 0.95, 1.3)], 2.0)
    assert len(spans) == 1
    words, t = [], 0.0
    for i in range(40):
        words.append((f"w{i}", t, t + 0.3))
        t += 0.3 + (0.3 if i == 19 else 0.05)
    spans = plan_lines(words, t + 1)
    assert len(spans) == 2 and all(s["end"] - s["start"] <= 10.0 for s in spans)


def test_unheard_finds_loud_voice_outside_lines():
    """A loud stretch of voice no line covers is reported; quiet noise and covered speech are not."""
    x = np.zeros(3 * SR)
    x[int(0.2 * SR):int(0.8 * SR)] = 0.5
    x[int(1.5 * SR):int(2.0 * SR)] = 0.5
    x[int(2.5 * SR):] = 0.001
    assert unheard(x, SR, [(0.1, 0.9)]) == [(1.5, 2.0)]


@pytest.fixture
def recording(tmp_path):
    """A project with one recording of three phrases made by the word-burst fakes; returns (path, sid, tts)."""
    engines.reset()
    tts = FakeWordTTS()
    x, sr = tts.synthesize("Раз два три четыре. Пять шесть семь восемь! Подождите пожалуйста. Девять десять.",
                          None, None, 1)
    path = tmp_path / "rec.wav"
    soundfile.write(path, x, sr, subtype="FLOAT")
    engines.override("htdemucs", FakeSeparator(lambda y, s: y))
    engines.override("whisper-large-v3-turbo", FakeWordASR(tts))
    engines.override("ruaccent-turbo3.1", FakeAccentizer())
    engines.override("ecapa", FakeEncoder())
    p = str(tmp_path / "proj")
    ops.init(p)
    sid = ops.add(p, [str(path)])["added"][0].rpartition("-")[0]
    yield p, sid, tts
    engines.reset()


def test_split_replaces_whole_line_with_lines(recording):
    """The whole-file line becomes one line per phrase, recognised and numbered in order."""
    p, sid, _ = recording
    r = ops.split(p)
    assert r["failed"] == [] and r["done"][0]["lines"] == [f"{sid}-0{i}" for i in range(1, 5)]
    lines = ops.status(p)["lines"]
    assert [x["status"] for x in lines] == ["transcribed"] * 4 and lines[1]["text"] == "Пять шесть семь восемь!"


def test_split_refuses_over_translated_lines(recording):
    """Lines with a translation are not thrown away silently: the error names them; --force goes on."""
    p, sid, _ = recording
    ops.split(p)
    ops.translate(p, f"{sid}-02", "Three four")
    assert f"{sid}-02" in ops.split(p, [sid])["failed"][0]["error"]
    assert ops.split(p, [sid], force=True)["failed"] == []


def test_unheard_speech_reported_in_split_and_todo(recording):
    """A phrase Whisper missed is reported with its time in split and in todo."""
    p, sid, tts = recording
    engines.override("whisper-large-v3-turbo", FakeWordASR(tts, drop=(8, 9)))
    r = ops.split(p)["done"][0]
    assert len(r["unheard"]) == 1 and r["unheard"][0][1] - r["unheard"][0][0] > 0.5
    assert ops.todo(p)["unheard"][0]["source"] == sid


@pytest.fixture
def three(tmp_path):
    """A project whose 6 s recording has three 2 s lines; line -03 has a take."""
    from conftest import make_tone
    from revoice.library import Library
    from revoice.project import Project
    p = Project.init(tmp_path / "edit", library=Library(tmp_path / "lib"))
    sid = p.add_file(make_tone(tmp_path / "six.wav", seconds=6.0))[0].rpartition("-")[0]
    p.replace_lines(sid, [{"start": a, "end": a + 2.0, "text": f"line {i}", "words": [], "language": "en"}
                          for i, a in enumerate((0.0, 2.0, 4.0), 1)])
    takes = p.root / "lines" / f"{sid}-03" / "takes"
    takes.mkdir(parents=True)
    (takes / "1.wav").write_bytes(b"take")
    return p, sid


def test_cut_makes_two_lines_and_renumbers(three):
    """Cutting -02 gives -02 and -03; the old -03 becomes -04 with its take; numbers stay contiguous."""
    p, sid = three
    assert p.cut_line(f"{sid}-02", 3.0) == [f"{sid}-02", f"{sid}-03"]
    assert p.line_ids(source=sid) == [f"{sid}-0{i}" for i in range(1, 5)]
    assert [(p.line(i)["start"], p.line(i)["end"]) for i in p.line_ids(source=sid)] == [(0, 2), (2, 3), (3, 4),
                                                                                       (4, 6)]
    assert (p.root / "lines" / f"{sid}-04" / "takes" / "1.wav").is_file()
    assert p.line(f"{sid}-02")["status"] == "imported" and p.line(f"{sid}-02")["text"]["asr"] is None


def test_join_refuses_over_voiced_next_line(three):
    """Joining into a line with takes is refused by name; force joins and renumbers."""
    p, sid = three
    with pytest.raises(RevoiceError, match=f"{sid}-03"):
        p.join_line(f"{sid}-02")
    assert p.join_line(f"{sid}-02", force=True) == f"{sid}-02"
    assert [(p.line(i)["start"], p.line(i)["end"]) for i in p.line_ids(source=sid)] == [(0, 2), (2, 6)]


def test_bounds_refuse_overlap_and_outside(three):
    """New bounds may not cross a neighbour or the recording's end."""
    p, sid = three
    with pytest.raises(RevoiceError, match=f"{sid}-01"):
        p.set_bounds(f"{sid}-02", 1.5, 4.0)
    with pytest.raises(RevoiceError):
        p.set_bounds(f"{sid}-03", 4.0, 7.0)
    p.set_bounds(f"{sid}-02", 2.1, 3.9)
    assert (p.line(f"{sid}-02")["start"], p.line(f"{sid}-02")["end"]) == (2.1, 3.9)


def test_edits_keep_history_and_flag_translation(three):
    """A cut keeps the history, marks a kept translation stale and records renumbering."""
    p, sid = three
    line = p.line(f"{sid}-02")
    line["translation"] = "Вторая"
    p.save_line(line)
    p.cut_line(f"{sid}-02", 3.0)
    first = p.line(f"{sid}-02")
    assert {h["field"] for h in first["history"]} >= {"end", "cut"}
    assert "stale-translation" in [a["code"] for a in first["attention"]]
    assert "id" in {h["field"] for h in p.line(f"{sid}-04")["history"]}


def test_ops_line_edits_registered():
    """The edits are operations of the CLI and MCP."""
    assert {"line_cut", "line_join", "line_bounds"} <= set(ops.OPS)


def test_voice_change_inside_a_phrase_is_cut(tmp_path):
    """Two voices in one phrase (no sentence end, short turn gap) are cut apart at the gap between them."""
    from fakes import PitchEncoder, tone
    from revoice.split import voice_cuts
    x = np.concatenate([tone(1.5, 150.0, SR), np.zeros(int(0.3 * SR), np.float32), tone(1.5, 300.0, SR)])
    words = [("one", 0.0, 0.7), ("two", 0.75, 1.5), ("three", 1.8, 2.5), ("four", 2.55, 3.3)]
    assert voice_cuts(x, SR, words, PitchEncoder()) == [2]
    assert voice_cuts(x[:int(1.5 * SR)], SR, words[:2], PitchEncoder()) == []


def test_quiet_lines_flagged_no_speech(tmp_path):
    """A line whose voice track is far quieter than the others (recognition heard words in the music) is flagged."""
    engines.reset()
    tts = FakeWordTTS()
    x, sr = tts.synthesize("Раз два три четыре. Пять шесть семь восемь! Подождите пожалуйста. Девять десять.",
                           None, None, 1)
    asr = FakeWordASR(tts)
    words = asr.transcribe(trim := x, sr).words
    a, b = words[8][1], words[9][2]
    x = x.copy()
    x[int(a * sr):int(b * sr)] *= 0.05
    path = tmp_path / "quiet.wav"
    soundfile.write(path, x, sr, subtype="FLOAT")
    engines.override("htdemucs", FakeSeparator(lambda y, s: y))
    engines.override("whisper-large-v3-turbo", _FixedWords(words, tts))
    engines.override("ecapa", FakeEncoder())
    p = str(tmp_path / "proj")
    ops.init(p)
    ops.add(p, [str(path)])
    ops.split(p)
    codes = {x["line"]: [a["code"] for a in x["attention"]] for x in ops.status(p)["lines"]}
    assert codes["quiet-03"] == ["no-speech"] and codes["quiet-01"] == []
    engines.reset()


class _FixedWords:
    """Recognises the given words whatever it hears (the quiet phrase stays «heard», as Whisper does in music)."""

    def __init__(self, words, tts):
        """words: (word, start, end) to return; tts: its last text is the transcript."""
        self.words, self.tts = words, tts

    def transcribe(self, x, sr, language=None, long_form=False):
        """The fixed words."""
        from revoice.engines.asr import Transcript
        return Transcript(" ".join(w for w, _, _ in self.words), list(self.words), "ru")


def test_gate_silences_music_between_speech():
    """Between loud speech the voice track's quiet leftovers (music bleed) become silence, speech stays."""
    from revoice.split import gate
    x = np.concatenate([0.5 * np.ones(SR), 0.005 * np.ones(2 * SR), 0.5 * np.ones(SR)])
    y = gate(x, SR)
    assert np.all(y[int(1.5 * SR):int(2.5 * SR)] == 0) and np.allclose(y[int(0.2 * SR):int(0.8 * SR)], 0.5)


def test_split_recognises_gated_voice_long_form(recording):
    """split hands Whisper the gated voice track and asks for long-form settings."""
    p, sid, tts = recording

    class Spy(FakeWordASR):
        """Remembers what it was asked."""

        def transcribe(self, x, sr, language=None, long_form=False):
            """Record and answer like the word fake."""
            self.seen = (np.asarray(x).copy(), long_form)
            return super().transcribe(x, sr, language, long_form)

    spy = Spy(tts)
    engines.override("whisper-large-v3-turbo", spy)
    ops.split(p)
    assert spy.seen[1] is True and spy.seen[0][:int(0.05 * SR)].max() == 0


def test_whisper_long_form_options():
    """Long-form recognition turns off conditioning on previous text and skips hallucinated silences."""
    from revoice.engines.asr import WhisperEngine
    seen = {}

    class FakeMlx:
        """Captures the call."""

        @staticmethod
        def transcribe(audio, **kwargs):
            """Remember the options, return nothing heard."""
            seen.update(kwargs)
            return {"text": "", "segments": [], "language": "en"}

    engine = object.__new__(WhisperEngine)
    engine.mlx, engine._mlx, engine.repo = True, FakeMlx, "repo"
    engine.transcribe(np.zeros(16000, np.float32), 16000, long_form=True)
    assert seen["condition_on_previous_text"] is False and seen["hallucination_silence_threshold"] == 2.0
    seen.clear()
    engine.transcribe(np.zeros(16000, np.float32), 16000)
    assert "hallucination_silence_threshold" not in seen and "condition_on_previous_text" not in seen


def test_default_split_leaves_split_sources_alone(recording):
    """split with no source picks only sources never split: a second run keeps the user's corrections."""
    p, sid, _ = recording
    ops.split(p)
    ops.text_set(p, f"{sid}-02", "Пять шесть семь восемь!!")
    r = ops.split(p)
    assert r["done"] == [] and r["skipped"][0]["source"] == sid
    assert ops.status(p)["lines"][1]["text"] == "Пять шесть семь восемь!!"


def test_explicit_resplit_counts_edited_text(recording):
    """Re-splitting a named source is refused when a line's text was corrected by hand."""
    p, sid, _ = recording
    ops.split(p)
    ops.text_set(p, f"{sid}-02", "Пять шесть семь восемь!!")
    assert f"{sid}-02" in ops.split(p, [sid])["failed"][0]["error"]


def test_refused_split_changes_nothing(tmp_path):
    """A split refused for a translated line neither separates the source nor lowers the line."""
    engines.reset()
    tts = FakeWordTTS()
    x, sr = tts.synthesize("Раз два три четыре. Пять шесть семь восемь!", None, None, 1)
    path = tmp_path / "rec.wav"
    soundfile.write(path, x, sr, subtype="FLOAT")
    noise = 0.05 * np.random.default_rng(4).standard_normal(len(x)).astype(np.float32)
    engines.override("htdemucs", FakeSeparator(lambda y, s: y - noise[:len(y), None]))
    engines.override("whisper-large-v3-turbo", FakeWordASR(tts))
    p = str(tmp_path / "proj")
    ops.init(p)
    line = ops.add(p, [str(path)])["added"][0]
    ops.text_set(p, line, "One two")
    ops.translate(p, line, "Раз два")
    from pathlib import Path
    from revoice.yamlio import load_yaml, save_yaml
    yaml = Path(p) / "lines" / line / "line.yaml"
    data = load_yaml(yaml)
    data["status"] = "approved"
    save_yaml(yaml, data)
    assert ops.split(p)["failed"]
    assert ops.status(p)["lines"][0]["status"] == "approved"
    assert "separation" not in load_yaml(Path(p) / "sources" / "rec" / "source.yaml")
    engines.reset()


def test_bounds_edit_clears_line_flags_and_unheard(recording):
    """After the bounds change, two-voices and no-speech are gone, and unheard speech the line now covers leaves todo."""
    p, sid, tts = recording
    engines.override("whisper-large-v3-turbo", FakeWordASR(tts, drop=(8, 9)))
    gap = ops.split(p)["done"][0]["unheard"][0]
    from pathlib import Path
    from revoice.library import Library
    from revoice.project import Project
    from revoice.settings import load_settings
    proj = Project.open(Path(p), library=Library(load_settings().library))
    line = proj.line(f"{sid}-02")
    proj.add_attention(line, "two-voices", "x")
    proj.add_attention(line, "no-speech", "y")
    proj.save_line(line)
    nxt = proj.line(f"{sid}-03")
    proj.set_bounds(f"{sid}-02", float(line["start"]), min(gap[1] + 0.05, float(nxt["start"])))
    assert {a["code"] for a in proj.line(f"{sid}-02")["attention"]}.isdisjoint({"two-voices", "no-speech"})
    assert ops.todo(p)["unheard"] == []
