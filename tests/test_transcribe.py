"""Recognising the lines of a project."""
import pytest

from conftest import FIX, SAMPLES
from revoice import engines
from revoice.engines.asr import Transcript
from revoice.library import Library
from revoice.project import Project
from revoice.transcribe import transcribe_line

LINE = f"{SAMPLES[0]}-01"


class EchoASR:
    """Returns a fixed transcript with two words."""

    def __init__(self, text):
        """What to hear."""
        self.text = text

    def transcribe(self, x, sr, language=None):
        """Fixed transcript."""
        return Transcript(self.text, [("Hello", 0.1, 0.4), ("me", 0.5, 0.7)], "en")


@pytest.fixture
def proj(tmp_path):
    """A project with one game line and a fake recogniser."""
    p = Project.init(tmp_path / "proj", library=Library(tmp_path / "lib"))
    p.add_file(FIX / f"{SAMPLES[0]}.csmp")
    engines.reset()
    engines.override("whisper-large-v3-turbo", EchoASR("Hello me"))
    yield p
    engines.reset()


def test_transcribe_sets_text_words_status(proj):
    """Text, words and language are stored and the line becomes recognised."""
    r = transcribe_line(proj, LINE)
    line = proj.line(LINE)
    assert r["text"] == "Hello me" and line["text"]["asr"] == "Hello me" and line["status"] == "transcribed"
    assert [list(w) for w in line["words"]] == [["Hello", 0.1, 0.4], ["me", 0.5, 0.7]] and line["language"] == "en"


def test_transcribe_skips_existing_unless_forced(proj):
    """A second run keeps the text; force replaces it."""
    transcribe_line(proj, LINE)
    engines.override("whisper-large-v3-turbo", EchoASR("Other"))
    assert transcribe_line(proj, LINE)["skipped"] is True and proj.line(LINE)["text"]["asr"] == "Hello me"
    transcribe_line(proj, LINE, force=True)
    assert proj.line(LINE)["text"]["asr"] == "Other"


def test_transcribe_keeps_higher_status(proj):
    """Recognising a checked line again does not lower its status."""
    proj.set_text(LINE, "Hello, it is me")
    transcribe_line(proj, LINE, force=True)
    assert proj.line(LINE)["status"] == "text-checked"
