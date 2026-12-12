"""Separation with the real model (slow): radio lines keep their sound, the scene gets its tracks."""
import pytest

from conftest import FIX, GAME, GAME_SAMPLES, SAMPLES, SCENE, needs_scene
from revoice.library import Library
from revoice.project import Project
from revoice.separate import AUTO_DB, separate_source

RADIO = [FIX / f"{n}.csmp" for n in SAMPLES] + [GAME / f"{n}.csmp" for n in GAME_SAMPLES]


@pytest.mark.slow
@pytest.mark.parametrize("path", RADIO, ids=lambda p: p.stem)
def test_radio_lines_stay_unseparated(tmp_path, path):
    """auto finds no background worth separating in a clean radio line (its distortion is the voice)."""
    p = Project.init(tmp_path / "p", library=Library(tmp_path / "lib"))
    sid = p.add_file(path)[0].rpartition("-")[0]
    r = separate_source(p, sid)
    print(path.stem, r["background_db"], r["bleed_db"])
    assert r["used"] is False and r["background_db"] < AUTO_DB - 6


@pytest.mark.slow
@needs_scene
def test_scene_is_separated(tmp_path):
    """auto separates the scene with music: its background is well above the threshold."""
    p = Project.init(tmp_path / "p", library=Library(tmp_path / "lib"))
    sid = p.add_file(SCENE / "scene.wav")[0].rpartition("-")[0]
    r = separate_source(p, sid)
    print("scene", r["background_db"], r["bleed_db"])
    assert r["used"] is True and r["background_db"] > AUTO_DB + 6
