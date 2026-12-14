"""Settings: library location, model sets and per-stage overrides."""
from pathlib import Path

import pytest

from revoice.errors import RevoiceError
from revoice.settings import (MODEL_SETS, Settings, active_models, load_settings, save_settings, set_model,
                              use_model_set)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Tests see no user overrides from the environment."""
    monkeypatch.delenv("REVOICE_LIBRARY", raising=False)
    monkeypatch.delenv("REVOICE_CONFIG", raising=False)


def test_defaults(tmp_path):
    """No settings file gives the quality set and ~/revoice-library."""
    s = load_settings(tmp_path / "none.yaml")
    assert s.model_set == "quality"
    assert s.library == Path.home() / "revoice-library"
    assert active_models(s) == MODEL_SETS["quality"]


def test_env_library(tmp_path, monkeypatch):
    """REVOICE_LIBRARY moves the library."""
    monkeypatch.setenv("REVOICE_LIBRARY", str(tmp_path / "lib"))
    assert load_settings(tmp_path / "none.yaml").library == tmp_path / "lib"


def test_env_config_path(tmp_path, monkeypatch):
    """REVOICE_CONFIG points load and save at another file."""
    monkeypatch.setenv("REVOICE_CONFIG", str(tmp_path / "cfg.yaml"))
    save_settings(use_model_set(load_settings(), "light"))
    assert (tmp_path / "cfg.yaml").is_file()
    assert load_settings().model_set == "light"


def test_override_wins(tmp_path):
    """A per-stage model replaces the set's model for that stage only."""
    s = set_model(load_settings(tmp_path / "none.yaml"), "tts", "chatterbox-multilingual")
    assert active_models(s)["tts"] == "chatterbox-multilingual"
    assert active_models(s)["asr"] == MODEL_SETS["quality"]["asr"]


def test_switch_set_clears_overrides(tmp_path):
    """Switching the set gives exactly that set's models."""
    s = set_model(load_settings(tmp_path / "none.yaml"), "tts", "x")
    s = use_model_set(s, "light")
    assert active_models(s) == MODEL_SETS["light"]


def test_unknown_set_lists_known(tmp_path):
    """An unknown set name lists the known ones."""
    with pytest.raises(RevoiceError) as info:
        use_model_set(load_settings(tmp_path / "none.yaml"), "turbo")
    assert "quality" in str(info.value) and "light" in str(info.value)


def test_unknown_stage(tmp_path):
    """An unknown stage is refused."""
    with pytest.raises(RevoiceError):
        set_model(load_settings(tmp_path / "none.yaml"), "lipsync", "x")


def test_save_load_roundtrip(tmp_path):
    """Set, override and library survive a save and load."""
    path = tmp_path / "s.yaml"
    s = set_model(use_model_set(Settings(library=tmp_path / "lib"), "light"), "vc", "other-vc")
    save_settings(s, path)
    assert load_settings(path) == s


def test_env_library_not_persisted(tmp_path, monkeypatch):
    """Saving while REVOICE_LIBRARY is set keeps the file's own library."""
    path = tmp_path / "s.yaml"
    path.write_text("# my settings\nlibrary: /real/lib\nmodel_set: quality\n", encoding="utf-8")
    monkeypatch.setenv("REVOICE_LIBRARY", str(tmp_path / "throwaway"))
    save_settings(use_model_set(load_settings(path), "light"), path)
    text = path.read_text(encoding="utf-8")
    assert "library: /real/lib" in text and "# my settings" in text and "model_set: light" in text


def test_sets_cover_all_stages():
    """Both sets name a model for every stage, the Russian F5 v4_winter for synthesis."""
    from revoice.settings import STAGES
    for name in ("quality", "light"):
        assert set(MODEL_SETS[name]) == set(STAGES)
    assert MODEL_SETS["quality"]["tts"] == "f5-ru-v4" and MODEL_SETS["light"]["tts"] == "f5-ru-v4-fast"
