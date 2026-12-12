"""Shared test fixtures and helpers.

FIX holds synthetic radio-like lines (tests/make_fixtures.py) that ship with the code. GAME and SCENE are optional
local folders that are never committed: real game lines (with the golden take) and the macOS test scene
(tests/make_scene.py). Tests that need them are skipped when they are absent.
"""
from pathlib import Path

import pytest

HERE = Path(__file__).parent
FIX = HERE / "fixtures" / "audio"
SAMPLES = ["A11CE00000000001", "A11CE00000000002", "A11CE00000000003", "A11CE00000000004"]
GAME = HERE / "fixtures" / "game"
GAME_LINE = "7A192FBEAD68E36D"
GAME_SAMPLES = sorted(p.stem for p in GAME.glob("*.csmp"))
SCENE = HERE / "fixtures" / "scene"
needs_game = pytest.mark.skipif(not (GAME / f"{GAME_LINE}.csmp").is_file(),
                                reason="no local game lines in tests/fixtures/game")
needs_scene = pytest.mark.skipif(not (SCENE / "scene.wav").is_file(),
                                 reason="no test scene: build it with tests/make_scene.py (macOS)")
SPEECH_TEXT = "Some call me nature, others call me mother nature."


def speech_sample() -> Path:
    """Real English speech that ships with f5-tts (its example reference voice); its words are SPEECH_TEXT."""
    import f5_tts
    return Path(list(f5_tts.__path__)[0]) / "infer" / "examples" / "basic" / "basic_ref_en.wav"


def make_tone(path, seconds=1.5, rate=22050, freq=440.0):
    """Write a mono 16-bit tone WAV and return the path."""
    import numpy as np
    import soundfile
    t = np.arange(int(seconds * rate)) / rate
    soundfile.write(path, (0.4 * np.sin(2 * np.pi * freq * t)).astype(np.float32), rate, subtype="PCM_16")
    return path


def make_video(path, seconds=2):
    """Make a tiny test video with a tone track through ffmpeg and return the path."""
    import subprocess
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size=64x48:rate=10:duration={seconds}",
                    "-f", "lavfi", "-i", f"sine=frequency=300:duration={seconds}", "-c:v", "mpeg4", "-c:a", "aac",
                    "-shortest", str(path)], check=True)
    return path


@pytest.fixture(autouse=True)
def _isolated_user_files(tmp_path, monkeypatch):
    """Keep every test away from the real ~/revoice-library and the user's settings file."""
    monkeypatch.setenv("REVOICE_LIBRARY", str(tmp_path / "user-lib"))
    monkeypatch.setenv("REVOICE_CONFIG", str(tmp_path / "user-settings.yaml"))


def pytest_collection_modifyitems(config, items):
    """Skip tests marked slow (real models) unless REVOICE_SLOW=1."""
    import os
    if os.environ.get("REVOICE_SLOW") == "1":
        return None
    skip = pytest.mark.skip(reason="real models: set REVOICE_SLOW=1")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
    return None
