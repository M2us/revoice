"""doctor: environment report and the model set advice."""
import shutil

import pytest

from revoice.doctor import advise, doctor


def test_advise():
    """16 GB of memory or 8 GB of video memory suggest the quality set."""
    assert advise(18, None) == "quality"
    assert advise(8, 4) == "light"
    assert advise(8, 8) == "quality"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_doctor_ok_with_ffmpeg():
    """With ffmpeg present the report is ok and knows the memory size."""
    report = doctor()
    assert report["ok"] is True and report["memory_gb"] > 0 and report["advice"] in ("quality", "light")


def test_doctor_says_which_models_are_missing(monkeypatch):
    """doctor names the models still to download, so an agent knows to offer the download."""
    from revoice import downloads
    monkeypatch.setattr(downloads, "is_cached", lambda model_id: model_id != "htdemucs")
    report = doctor()
    assert report["models_ready"] is False and report["missing_models"] == ["htdemucs"]
