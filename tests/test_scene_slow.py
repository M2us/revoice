"""The test scene with the real models (slow): separation, splitting, voice groups and the dub mixed back."""
from pathlib import Path

import numpy as np
import pytest
import soundfile

from conftest import SCENE, needs_scene
from revoice import ops
from revoice.yamlio import load_yaml

pytestmark = needs_scene


@pytest.fixture(scope="module")
def split_scene(tmp_path_factory):
    """The scene added, separated (auto) and split; returns the project path and the truth."""
    p = str(tmp_path_factory.mktemp("scene") / "proj")
    ops.init(p, length_mode="none")
    ops.add(p, [str(SCENE / "scene.wav")])
    r = ops.split(p)
    assert r["failed"] == [], r
    return p, load_yaml(SCENE / "truth.yaml")


def _speaker_of(truth, line) -> str | None:
    """The truth speaker of the phrase whose middle is inside the line."""
    for t in truth["lines"]:
        if line["start"] <= (t["start"] + t["end"]) / 2 <= line["end"]:
            return t["speaker"]
    return None


@pytest.mark.slow
def test_scene_voices_grouped(split_scene):
    """Lines of one say voice share a group and different voices do not (radio lines are not checked)."""
    p, truth = split_scene
    ops.speakers(p)
    from revoice.library import Library
    from revoice.project import Project
    from revoice.settings import load_settings
    proj = Project.open(Path(p), library=Library(load_settings().library))
    by_speaker: dict[str, set] = {}
    for line_id in proj.line_ids():
        line = proj.line(line_id)
        who = _speaker_of(truth, line)
        print(line_id, line["start"], line["end"], who, line.get("group"), line["text"]["asr"])
        if who and who != "radio":
            by_speaker.setdefault(who, set()).add(line.get("group"))
    assert all(len(groups) == 1 for groups in by_speaker.values()), by_speaker
    assert len({next(iter(g)) for g in by_speaker.values()}) == len(by_speaker), by_speaker


@pytest.mark.slow
def test_scene_separation_improves_voice(split_scene):
    """The voice track is much closer to the true voice than the mix: its error is at most half of the mix's."""
    p, truth = split_scene
    sid = Path(p) / "sources" / "scene"
    est, _ = soundfile.read(sid / "vocals.wav", dtype="float64")
    voice, _ = soundfile.read(SCENE / "voice.wav", dtype="float64")
    mix, _ = soundfile.read(SCENE / "scene.wav", dtype="float64")
    est = est if est.ndim == 1 else est.mean(axis=1)
    err_est = np.sqrt(np.mean((est[:len(voice)] - voice) ** 2))
    err_mix = np.sqrt(np.mean((mix - voice) ** 2))
    print("error voice track / mix", round(err_est / err_mix, 3))
    assert err_est < 0.5 * err_mix


@pytest.mark.slow
def test_scene_split_covers_speech_one_speaker_per_line(split_scene):
    """Every phrase of the script lies inside lines, and no line holds two speakers."""
    p, truth = split_scene
    lines = ops.status(p)["lines"]
    from revoice.library import Library
    from revoice.project import Project
    from revoice.settings import load_settings
    proj = Project.open(Path(p), library=Library(load_settings().library))
    spans = [(float(proj.line(x["line"])["start"]), float(proj.line(x["line"])["end"])) for x in lines]
    for t in truth["lines"]:
        for s in np.arange(t["start"] + 0.05, t["end"] - 0.05, 0.05):
            assert any(a <= s <= b for a, b in spans), (t, s)
    for a, b in spans:
        inside = {t["speaker"] for t in truth["lines"] if t["start"] < b - 0.05 and t["end"] > a + 0.05}
        assert len(inside) == 1, (a, b, inside)


@pytest.mark.slow
def test_scene_end_to_end_export(split_scene, tmp_path):
    """Every line translated and voiced once; the export is as long as the scene (longer only by overlaps) and has
    no clicks at the edges of the dubbed stretches."""
    p, truth = split_scene
    lines = ops.status(p)["lines"]
    for x in lines:
        ops.translate(p, x["line"], "Проверка связи.")
    r = ops.voice(p, takes=1)
    assert r["failed"] == [], r["failed"]
    out = ops.export(p, format="wav", out=str(tmp_path / "out"))
    assert out["failed"] == []
    y, sr = soundfile.read(out["done"][0]["file"], dtype="float64")
    y = y if y.ndim == 1 else y.mean(axis=1)
    mix, _ = soundfile.read(SCENE / "scene.wav", dtype="float64")
    print("export", len(y) / sr, "overlaps", out["done"][0]["overlaps"])
    assert len(y) >= len(mix) and (len(y) == len(mix) or out["done"][0]["overlaps"])
    jumps = np.abs(np.diff(y))
    limit = np.abs(np.diff(mix)).max() + 0.05
    from revoice.library import Library
    from revoice.project import Project
    from revoice.settings import load_settings
    proj = Project.open(Path(p), library=Library(load_settings().library))
    for x in lines:
        a = int(float(proj.line(x["line"])["start"]) * sr)
        assert jumps[max(0, a - 300):a + 300].max() <= limit, x["line"]
