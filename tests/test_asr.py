"""Speech recognition with word timings (real model, slow)."""
import pytest
import soundfile

from conftest import speech_sample
from revoice.engines.asr import WhisperEngine


@pytest.mark.slow
def test_transcribe_speech():
    """Real English speech is recognised with ordered word timings."""
    x, sr = soundfile.read(speech_sample(), dtype="float32")
    t = WhisperEngine("whisper-large-v3-turbo").transcribe(x, sr)
    assert "nature" in t.text.lower() and "mother" in t.text.lower() and t.language == "en"
    starts = [w[1] for w in t.words]
    assert len(t.words) >= 8 and starts == sorted(starts)
