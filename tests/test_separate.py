"""Voice and background tracks of a source: modes, the automatic choice, guards, and where voice reads come from."""
import numpy as np
import pytest
import soundfile

from fakes import FakeSeparator, tone
from revoice import engines, ops
from revoice.errors import RevoiceError
from revoice.library import Library
from revoice.project import Project
from revoice.reference import line_audio, source_voice_path
from revoice.separate import separate_source
from revoice.sound import speech_rms

SR = 22050


def _mix(tmp_path, background_db):
    """A WAV of a 2 s voice-like tone in bursts over noise background_db under it; returns (path, voice)."""
    voice = np.concatenate([tone(0.6, 180.0, SR), np.zeros(int(0.4 * SR), np.float32)] * 2)
    noise = np.random.default_rng(1).standard_normal(len(voice)).astype(np.float32)
    back = noise * speech_rms(voice) * 10 ** (background_db / 20)
    path = tmp_path / "mix.wav"
    soundfile.write(path, voice + back, SR, subtype="FLOAT")
    return path, voice


@pytest.fixture
def make(tmp_path):
    """Factory: a project with the mix as its only source and the fake separator knowing the voice."""
    made = []

    def build(background_db=-10.0):
        """Project, source id, line id, true voice, fake separator."""
        path, voice = _mix(tmp_path, background_db)
        p = Project.init(tmp_path / f"proj{len(made)}", library=Library(tmp_path / "lib"))
        line = p.add_file(path)[0]
        fake = FakeSeparator(lambda x, sr: voice[:len(x), None])
        engines.reset()
        engines.override("htdemucs", fake)
        made.append(p)
        return p, line.rpartition("-")[0], line, voice, fake

    yield build
    engines.reset()


def test_separate_on_writes_tracks_and_voice_path(make):
    """Mode on: both tracks are written and voice reads come from the voice track."""
    p, sid, line, voice, _ = make()
    r = separate_source(p, sid, mode="on")
    assert r["used"] is True and (p.root / "sources" / sid / "vocals.wav").is_file()
    assert (p.root / "sources" / sid / "background.wav").is_file() and source_voice_path(p, sid).name == "vocals.wav"
    x, _ = line_audio(p, p.line(line))
    assert np.allclose(x, voice, atol=1e-4)


def test_auto_keeps_quiet_background_unused(make):
    """A background 60 dB under the voice is not worth separating: reads stay on the original."""
    p, sid, _, _, _ = make(background_db=-60.0)
    assert separate_source(p, sid, mode="auto")["used"] is False
    assert source_voice_path(p, sid).name.startswith("original")


def test_auto_uses_a_loud_background(make):
    """A background 10 dB under the voice is separated."""
    p, sid, _, _, _ = make(background_db=-10.0)
    r = separate_source(p, sid)
    assert r["mode"] == "auto" and r["used"] is True and r["background_db"] == pytest.approx(-10.0, abs=1.5)


def test_off_and_old_projects_read_the_original(make):
    """Without separation data (projects before plan 5) and in mode off the original is read."""
    p, sid, _, _, fake = make()
    assert source_voice_path(p, sid).name.startswith("original")
    assert separate_source(p, sid, mode="off")["used"] is False and fake.calls == 0


def test_second_call_reuses_the_tracks(make):
    """Asking again in the same mode does not separate again; force does."""
    p, sid, _, _, fake = make()
    separate_source(p, sid, mode="on")
    separate_source(p, sid, mode="on")
    assert fake.calls == 1
    separate_source(p, sid, mode="on", force=True)
    assert fake.calls == 2


def test_guards_long_and_multichannel(make):
    """Over 20 minutes or over two channels is refused with a hint, in any mode."""
    p, sid, _, _, _ = make()
    meta = p.source(sid)
    meta["duration"] = 1201.0
    p.save_source(meta)
    with pytest.raises(RevoiceError, match="20 минут"):
        separate_source(p, sid, mode="off")
    meta["duration"], meta["channels"] = 2.0, 6
    p.save_source(meta)
    with pytest.raises(RevoiceError, match="стерео"):
        separate_source(p, sid)


def test_used_change_lowers_voiced_lines(make):
    """When the voice reads change, voiced lines of the source go back to translated."""
    p, sid, line, _, _ = make()
    data = p.line(line)
    data["status"], data["translation"] = "voiced", "Привет"
    p.save_line(data)
    separate_source(p, sid, mode="on")
    assert p.line(line)["status"] == "translated"


def test_character_ref_cuts_from_voice_track(make):
    """A character sample taken from a separated line is the clean voice, not the mix."""
    p, sid, line, voice, _ = make()
    separate_source(p, sid, mode="on")
    ops.text_set(str(p.root), line, "hello")
    character = ops.character_create("Тест")["character"]
    ref, _ = soundfile.read(ops.character_ref(character, str(p.root), line)["file"], dtype="float32")
    assert np.allclose(ref, voice[:len(ref)], atol=2e-4)


def test_ops_separate_batch_and_registry(make):
    """The operation runs per source and is in the registry for the CLI and MCP."""
    p, sid, _, _, _ = make()
    r = ops.separate(str(p.root), mode="on")
    assert r["done"][0]["source"] == sid and r["failed"] == [] and "separate" in ops.OPS


def test_auto_ignores_background_only_under_speech(tmp_path):
    """A «background» that sounds only while the voice speaks (radio distortion the model splits off) is not a
    background worth separating: the measure looks at the pauses."""
    from revoice.separate import background_db
    voice = np.concatenate([tone(0.6, 180.0, SR), np.zeros(int(0.4 * SR), np.float32)] * 3)
    back = np.where(np.abs(voice) > 0, 0.3 * np.random.default_rng(2).standard_normal(len(voice)), 0.0)
    assert background_db(voice, back, SR) < -30
