"""Voicing operations end to end with fake engines: recognise, translate, voice, render, export, approve."""
import json

import pytest

from conftest import FIX, SAMPLES
from fakes import FakeAccentizer, FakeEncoder, FakeTTS
from revoice import engines, ops
from revoice.cli import main
from revoice.engines.asr import Transcript
from revoice.text import plain_text

LINE = f"{SAMPLES[0]}-01"


class StageASR:
    """English before anything is synthesised, then echoes the last synthesised text."""

    def __init__(self, tts):
        """Follow this fake TTS."""
        self.tts = tts

    def transcribe(self, x, sr, language=None):
        """Fixed English or the echo."""
        if not self.tts.calls:
            return Transcript("Hello, it's me", [("Hello", 0.0, 0.3)], "en")
        return Transcript(plain_text(self.tts.calls[-1]["text"]), [], "ru")


@pytest.fixture(autouse=True)
def _fakes():
    """Fake engines for the quality set."""
    engines.reset()
    tts = FakeTTS()
    engines.override("f5-ru-v4", tts)
    engines.override("whisper-large-v3-turbo", StageASR(tts))
    engines.override("ruaccent-turbo3.1", FakeAccentizer())
    engines.override("ecapa", FakeEncoder())
    yield
    engines.reset()


def test_full_voicing_flow(tmp_path):
    """From a game file to an approved Russian CSMP."""
    proj = str(tmp_path / "proj")
    ops.init(proj)
    ops.add(proj, [str(FIX / f"{SAMPLES[0]}.csmp")])
    assert ops.transcribe(proj)["done"][0]["text"] == "Hello, it's me"
    ops.text_accept(proj, LINE)
    ops.translate(proj, LINE, "Привет, это я")
    v = ops.voice(proj, takes=2)
    assert v["failed"] == [] and v["done"][0]["take"] in (1, 2)
    assert ops.todo(proj)["lines"][0]["next"] == "прослушать и принять"
    assert len(ops.takes(proj, LINE)["takes"]) == 2
    assert ops.choose(proj, LINE, 2)["take"] == 2
    ops.render(proj)
    e = ops.export(proj)
    assert e["done"][0]["file"].endswith(".csmp")
    assert ops.approve(proj, LINE)["status"] == "approved"


def test_batch_errors_do_not_stop(tmp_path):
    """A line that cannot be voiced is reported; the others are voiced."""
    proj = str(tmp_path / "proj")
    ops.init(proj)
    ops.add(proj, [str(FIX / f"{SAMPLES[0]}.csmp"), str(FIX / f"{SAMPLES[1]}.csmp")])
    ops.text_set(proj, LINE, "Hello")
    ops.translate(proj, LINE, "Привет")
    r = ops.voice(proj, lines=[LINE, f"{SAMPLES[1]}-01"], takes=1)
    assert [d["line"] for d in r["done"]] == [LINE] and r["failed"][0]["line"] == f"{SAMPLES[1]}-01"


def test_cli_voice_json(tmp_path, capsys):
    """revoice --json voice prints the batch result."""
    proj = tmp_path / "proj"
    main(["init", str(proj)])
    main(["-p", str(proj), "add", str(FIX / f"{SAMPLES[0]}.csmp")])
    main(["-p", str(proj), "text", "set", LINE, "Hello"])
    main(["-p", str(proj), "translate", "set", LINE, "Привет"])
    capsys.readouterr()
    assert main(["-p", str(proj), "--json", "voice", "--takes", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["done"][0]["line"] == LINE


def test_default_five_takes_and_todo_hint(tmp_path):
    """Voicing makes 5 takes by default and todo names the best ones to listen to."""
    proj = str(tmp_path / "proj")
    ops.init(proj)
    ops.add(proj, [str(FIX / f"{SAMPLES[0]}.csmp")])
    ops.text_set(proj, LINE, "Hello")
    ops.translate(proj, LINE, "Привет")
    assert len(ops.voice(proj)["done"][0]["takes"]) == 5
    item = ops.todo(proj)["lines"][0]
    assert item["next"] == "прослушать и принять" and len(item["listen"]) == 3
    assert item["listen"][0] == ops.takes(proj, LINE)["chosen"]


def test_cli_batch_reports_progress_to_stderr(tmp_path, capsys):
    """A long batch from the command line says how far it is on stderr; stdout stays clean JSON."""
    from revoice import progress
    proj = tmp_path / "proj"
    main(["init", str(proj)])
    main(["-p", str(proj), "add", str(FIX / f"{SAMPLES[0]}.csmp")])
    main(["-p", str(proj), "text", "set", LINE, "Hello"])
    main(["-p", str(proj), "translate", "set", LINE, "Привет"])
    capsys.readouterr()
    try:
        assert main(["-p", str(proj), "--json", "voice", "--takes", "1"]) == 0
    finally:
        progress.ENABLED = False
    out = capsys.readouterr()
    assert "voice: 1 из 1" in out.err and json.loads(out.out)["done"][0]["line"] == LINE
