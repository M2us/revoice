"""F5-TTS synthesis (real model, slow)."""
import numpy as np
import pytest

from conftest import SPEECH_TEXT, speech_sample
from revoice.engines.f5 import F5Engine


@pytest.mark.slow
def test_f5_synthesizes():
    """A short phrase is spoken at 24 kHz; a given duration is kept."""
    eng = F5Engine("f5-ru-v4")
    x, sr = eng.synthesize("Пр+оверка св+язи.", speech_sample(), SPEECH_TEXT, seed=1)
    assert sr == 24000 and 0.5 < len(x) / sr < 3.0 and np.abs(x).max() > 0.05
    y, _ = eng.synthesize("Пр+оверка св+язи.", speech_sample(), SPEECH_TEXT, seed=1, duration=1.0)
    assert len(y) / sr == pytest.approx(1.0, abs=0.1)
