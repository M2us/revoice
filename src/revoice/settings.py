"""User settings outside projects: where the shared library lives and which models each stage uses.

Models are switched by named sets ("quality", "light") plus optional per-stage overrides; nothing is tied to a
machine or an OS, so a new GPU or computer only needs another set or override.
"""
import os
from dataclasses import dataclass, field, replace
from pathlib import Path

import platformdirs

from revoice.errors import RevoiceError
from revoice.yamlio import load_yaml, save_yaml

STAGES = ("asr", "tts", "stress", "vc", "separate")
MODEL_SETS: dict[str, dict[str, str]] = {
    "quality": {"asr": "whisper-large-v3-turbo", "tts": "f5-ru-v4", "stress": "ruaccent-turbo3.1", "vc": "seed-vc",
                "separate": "htdemucs"},
    "light": {"asr": "whisper-small", "tts": "f5-ru-v4-fast", "stress": "ruaccent-tiny2.1", "vc": "seed-vc",
              "separate": "htdemucs"},
}


@dataclass
class Settings:
    """Library location, the chosen model set and per-stage model overrides.

    persist_library is False when the library came from REVOICE_LIBRARY: such a temporary location is never saved.
    """

    library: Path
    model_set: str = "quality"
    overrides: dict[str, str] = field(default_factory=dict)
    persist_library: bool = True


def settings_path() -> Path:
    """Settings file: REVOICE_CONFIG, else settings.yaml in the user's config folder."""
    env = os.environ.get("REVOICE_CONFIG")
    if env:
        return Path(env).expanduser()
    return Path(platformdirs.user_config_dir("revoice")) / "settings.yaml"


def load_settings(path: Path | None = None) -> Settings:
    """Load settings; a missing file gives the defaults.

    @param {Path | None} path: settings file, default settings_path().
    @returns Settings with the library from REVOICE_LIBRARY, else the file, else ~/revoice-library.
    """
    path = Path(path) if path is not None else settings_path()
    data = load_yaml(path) if path.is_file() else {}
    data = data or {}
    env = os.environ.get("REVOICE_LIBRARY")
    library = env or data.get("library") or Path.home() / "revoice-library"
    settings = Settings(library=Path(library).expanduser(), model_set=str(data.get("model_set", "quality")),
                        overrides={str(k): str(v) for k, v in (data.get("overrides") or {}).items()},
                        persist_library=not env)
    if settings.model_set not in MODEL_SETS:
        raise RevoiceError(f"Неизвестный набор моделей «{settings.model_set}» в {path}; есть: {', '.join(MODEL_SETS)}")
    return settings


def save_settings(settings: Settings, path: Path | None = None) -> bool:
    """Update the settings file (default settings_path()), keeping its comments and other keys.

    The library is written only when it did not come from REVOICE_LIBRARY.
    @returns True when written.
    """
    path = Path(path) if path is not None else settings_path()
    data = (load_yaml(path) if path.is_file() else None) or {}
    data["model_set"] = settings.model_set
    data["overrides"] = dict(settings.overrides)
    if settings.persist_library:
        data["library"] = str(settings.library)
    return save_yaml(path, data)


def active_models(settings: Settings) -> dict[str, str]:
    """Model id per stage: the set's models with the overrides on top."""
    return {**MODEL_SETS[settings.model_set], **settings.overrides}


def use_model_set(settings: Settings, name: str) -> Settings:
    """Switch to a named set; overrides are cleared so the set applies as a whole.

    @returns new Settings; RevoiceError listing the known sets for an unknown name.
    """
    if name not in MODEL_SETS:
        raise RevoiceError(f"Неизвестный набор моделей «{name}»; есть: {', '.join(MODEL_SETS)}")
    return replace(settings, model_set=name, overrides={})


def set_model(settings: Settings, stage: str, model_id: str) -> Settings:
    """Use a specific model for one stage on top of the current set.

    @returns new Settings; RevoiceError for an unknown stage.
    """
    if stage not in STAGES:
        raise RevoiceError(f"Неизвестный шаг «{stage}»; есть: {', '.join(STAGES)}")
    return replace(settings, overrides={**settings.overrides, stage: model_id})
