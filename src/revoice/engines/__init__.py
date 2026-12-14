"""Model registry: what each model id is, and one lazily loaded, cached engine instance per id per process.

Heavy libraries are imported only when an engine is first used, so commands that need no model stay fast.
"""
import contextlib
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import platformdirs

from revoice.errors import RevoiceError

MODELS: dict[str, dict[str, Any]] = {
    "whisper-large-v3-turbo": {"kind": "asr", "mlx": "mlx-community/whisper-large-v3-turbo",
                               "ct2": "large-v3-turbo"},
    "whisper-small": {"kind": "asr", "mlx": "mlx-community/whisper-small-mlx", "ct2": "small"},
    "f5-ru-v2": {"kind": "tts", "repo": "Misha24-10/F5-TTS_RUSSIAN",
                 "ckpt": "F5TTS_v1_Base_v2/model_last_inference.safetensors", "vocab": "F5TTS_v1_Base/vocab.txt",
                 "arch": "F5TTS_v1_Base", "nfe": 32},
    "f5-ru-v2-fast": {"kind": "tts", "repo": "Misha24-10/F5-TTS_RUSSIAN",
                      "ckpt": "F5TTS_v1_Base_v2/model_last_inference.safetensors",
                      "vocab": "F5TTS_v1_Base/vocab.txt", "arch": "F5TTS_v1_Base", "nfe": 16},
    "f5-ru-v4": {"kind": "tts", "repo": "Misha24-10/F5-TTS_RUSSIAN",
                 "ckpt": "F5TTS_v1_Base_v4_winter/model_212000.safetensors", "vocab": "F5TTS_v1_Base/vocab.txt",
                 "arch": "F5TTS_v1_Base", "nfe": 32},
    "f5-ru-v4-fast": {"kind": "tts", "repo": "Misha24-10/F5-TTS_RUSSIAN",
                      "ckpt": "F5TTS_v1_Base_v4_winter/model_212000.safetensors",
                      "vocab": "F5TTS_v1_Base/vocab.txt", "arch": "F5TTS_v1_Base", "nfe": 16},
    "ruaccent-turbo3.1": {"kind": "stress", "size": "turbo3.1"},
    "ruaccent-tiny2.1": {"kind": "stress", "size": "tiny2.1"},
    "ecapa": {"kind": "speaker", "repo": "speechbrain/spkrec-ecapa-voxceleb"},
    "seed-vc": {"kind": "vc"},
    "htdemucs": {"kind": "separate", "name": "htdemucs"},
}
_CACHE: dict[str, Any] = {}
_LOCK = threading.Lock()


def cache_dir() -> Path:
    """Folder for revoice's own model caches (RUAccent, ECAPA)."""
    path = Path(platformdirs.user_cache_dir("revoice"))
    path.mkdir(parents=True, exist_ok=True)
    return path


@contextlib.contextmanager
def load_guard(model_id: str) -> Iterator[bool]:
    """Turn any failure while loading a model into a readable RevoiceError."""
    try:
        yield True
    except RevoiceError:
        raise
    except Exception as error:
        raise RevoiceError(f"Не удалось загрузить модель {model_id}: {type(error).__name__}: {error}. Проверьте "
                           f"интернет (он нужен только при первой загрузке) и свободное место на диске") from None


def _factory(model_id: str) -> Callable[[], Any]:
    """Constructor of the engine for a registered model id."""
    kind = MODELS[model_id]["kind"]
    if kind == "asr":
        from revoice.engines.asr import WhisperEngine
        return lambda: WhisperEngine(model_id)
    if kind == "tts":
        from revoice.engines.f5 import F5Engine
        return lambda: F5Engine(model_id)
    if kind == "stress":
        from revoice.stress import Accentizer
        return lambda: Accentizer(model_id)
    if kind == "speaker":
        from revoice.analysis import SpeakerEncoder
        return lambda: SpeakerEncoder(model_id)
    if kind == "separate":
        from revoice.engines.separator import DemucsEngine
        return lambda: DemucsEngine(model_id)
    raise RevoiceError(f"Модель {model_id} ({kind}) появится в следующих планах")


def get(model_id: str) -> Any:
    """The engine for a model id, created on first use and kept for the process."""
    if model_id in _CACHE:
        return _CACHE[model_id]
    with _LOCK:
        if model_id in _CACHE:
            return _CACHE[model_id]
        if model_id not in MODELS:
            raise RevoiceError(f"Неизвестная модель «{model_id}»; есть: {', '.join(MODELS)}")
        make = _factory(model_id)
        with load_guard(model_id):
            _CACHE[model_id] = make()
        return _CACHE[model_id]


def override(model_id: str, engine: Any) -> bool:
    """Use a given engine object for a model id (tests, experiments)."""
    _CACHE[model_id] = engine
    return True


def forget(model_id: str) -> bool:
    """Drop one cached engine so its memory can be freed; True when it was loaded."""
    return _CACHE.pop(model_id, None) is not None


def reset() -> bool:
    """Forget all cached engines."""
    _CACHE.clear()
    return True
