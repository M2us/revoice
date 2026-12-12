"""The whole pipeline on real speech with real models (slow): a radio-like CSMP in, a Russian CSMP out."""
import numpy as np
import pytest
import soundfile

from conftest import SPEECH_TEXT, speech_sample
from revoice import ops
from revoice.formats.csmp import decode_csmp, encode_csmp
from revoice.sound import resample

NAME = "5BEEC0000000F00D"
LINE = f"{NAME}-01"


@pytest.mark.slow
def test_speech_line_end_to_end(tmp_path):
    """CSMP in, recognised, translated, voiced with 2 takes, exported as a Russian CSMP at the source's rate."""
    x, sr = soundfile.read(speech_sample(), dtype="float64")
    y = resample(x, sr, 11025)
    csmp = tmp_path / f"{NAME}.csmp"
    csmp.write_bytes(encode_csmp((y / np.abs(y).max() * 0.7 * 32767).astype(np.int16), 11025))
    proj = str(tmp_path / "proj")
    ops.init(proj)
    ops.add(proj, [str(csmp)])
    assert "nature" in ops.transcribe(proj)["done"][0]["text"].lower()
    ops.text_set(proj, LINE, SPEECH_TEXT)
    ops.translate(proj, LINE, "Одни зовут меня природой, другие матерью-природой.")
    v = ops.voice(proj, takes=2)
    assert v["failed"] == []
    best = next(t for t in v["done"][0]["takes"] if t["n"] == v["done"][0]["take"])
    assert best["cer"] <= 0.15
    e = ops.export(proj)
    pcm, rate = decode_csmp(open(e["done"][0]["file"], "rb").read())
    assert rate == 11025 and 1.5 < len(pcm) / rate < 8.0
