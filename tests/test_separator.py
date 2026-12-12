"""The Demucs separation engine: voice apart from music, same shape and rate as the input."""
from collections.abc import Callable

import numpy as np
import pytest
from scipy import signal

from revoice import engines

SR = 22050


def _voice(seconds=4.0, f0=140.0):
    """A vowel-like voice: a gliding pulse train through two formants, in syllable-like bursts."""
    n = int(seconds * SR)
    t = np.arange(n) / SR
    phase = np.cumsum((f0 + 20 * np.sin(2 * np.pi * 0.7 * t)) / SR)
    pulses = (np.diff(np.floor(phase), prepend=0) > 0).astype(float)
    y = pulses
    for fc in (650, 1150, 2500):
        r = np.exp(-np.pi * 120 / SR)
        y = signal.lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * fc / SR), r * r], y)
    gate = (np.sin(2 * np.pi * 2.5 * t) > -0.3).astype(float)
    return (0.3 * y * gate / np.abs(y).max()).astype(np.float32)


def _pad(seconds=4.0):
    """A sustained chord of sawtooth notes, low-passed: plain music."""
    t = np.arange(int(seconds * SR)) / SR
    y = sum(signal.sawtooth(2 * np.pi * f * t) for f in (220.0, 277.2, 329.6, 110.0))
    y = signal.sosfilt(signal.butter(2, 1800, fs=SR, output="sos"), y)
    return (0.12 * y / np.abs(y).max()).astype(np.float32)


def _corr(a, b):
    """Correlation of two signals."""
    return float(np.corrcoef(a, b)[0, 1])


def test_factory_knows_separator():
    """The separation model is registered: asking for it no longer says it comes in a later plan."""
    assert isinstance(engines._factory("htdemucs"), Callable)


@pytest.mark.slow
def test_demucs_splits_voice_from_music():
    """The voice track is closer to the clean voice than the mix is; shapes and rate stay."""
    voice, pad = _voice(), _pad()
    mix = voice + pad
    est_voice, est_back = engines.get("htdemucs").separate(mix[:, None], SR)
    assert est_voice.shape == est_back.shape == mix[:, None].shape
    assert _corr(est_voice[:, 0], voice) > _corr(mix, voice) + 0.1
    assert _corr(est_back[:, 0], pad) > _corr(mix, pad)


def test_random_shift_is_the_same_every_time(monkeypatch):
    """Demucs shifts the input by a random amount; the engine fixes that draw, so the same input always gives the same
    tracks, and leaves the caller's random state as it was."""
    import random

    import demucs.apply
    import torch

    from revoice.engines.separator import DemucsEngine

    def fake_apply(model, mix, **kwargs):
        """Output depends on the random shift, as the real one does."""
        return torch.full((1, 4, 2, 8), float(random.randint(0, 10 ** 6)))

    monkeypatch.setattr(demucs.apply, "apply_model", fake_apply)
    engine = DemucsEngine.__new__(DemucsEngine)
    engine.model = None
    random.seed(123)
    expected_next = random.random()
    random.seed(123)
    a = engine._apply(torch.zeros(2, 8), "cpu")
    b = engine._apply(torch.zeros(2, 8), "cpu")
    assert torch.equal(a, b) and random.random() == expected_next
