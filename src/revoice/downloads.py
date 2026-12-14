"""Which models this computer still has to download, how big they are, where they come from and under which
license, and fetching them.

Nothing is downloaded behind the person's back: an agent shows check() to the person, asks, and only then calls
fetch(). Models come from Hugging Face; once cached, revoice works without a network.
"""
import gc
import platform
import sys
from pathlib import Path

from revoice import engines, progress
from revoice.engines import MODELS
from revoice.errors import RevoiceError
from revoice.settings import active_models, load_settings

STAGES = ("asr", "tts", "stress", "speaker", "separate")
VOCOS = "charactr/vocos-mel-24khz"
RUACCENT_PACKAGE_MB = 190
FASTER_WHISPER = {"large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo", "small": "Systran/faster-whisper-small"}
ABOUT: dict[str, dict] = {
    "whisper-large-v3-turbo": {"what": "распознавание речи, Whisper large-v3 turbo", "size_mb": 1620, "license": "MIT"},
    "whisper-small": {"what": "распознавание речи, Whisper small (облегчённый набор)", "size_mb": 490,
                      "license": "MIT"},
    "f5-ru-v2": {"what": "русский синтез речи F5-TTS (русское дообучение v2) и вокодер Vocos "
                         "(huggingface.co/charactr/vocos-mel-24khz)", "size_mb": 1400,
                 "license": "CC-BY-NC-4.0 (только некоммерческое использование); вокодер MIT",
                 "source": "https://huggingface.co/Misha24-10/F5-TTS_RUSSIAN"},
    "f5-ru-v2-fast": {"what": "русский синтез речи F5-TTS v2 (те же веса, меньше шагов) и вокодер Vocos "
                              "(huggingface.co/charactr/vocos-mel-24khz)",
                      "size_mb": 1400, "license": "CC-BY-NC-4.0 (только некоммерческое использование); вокодер MIT",
                      "source": "https://huggingface.co/Misha24-10/F5-TTS_RUSSIAN"},
    "f5-ru-v4": {"what": "русский синтез речи F5-TTS (русское дообучение v4_winter) и вокодер Vocos "
                         "(huggingface.co/charactr/vocos-mel-24khz)", "size_mb": 1400,
                 "license": "CC-BY-NC-4.0 (только некоммерческое использование); вокодер MIT",
                 "source": "https://huggingface.co/Misha24-10/F5-TTS_RUSSIAN"},
    "f5-ru-v4-fast": {"what": "русский синтез речи F5-TTS v4_winter (те же веса, меньше шагов) и вокодер Vocos "
                              "(huggingface.co/charactr/vocos-mel-24khz)", "size_mb": 1400,
                      "license": "CC-BY-NC-4.0 (только некоммерческое использование); вокодер MIT",
                      "source": "https://huggingface.co/Misha24-10/F5-TTS_RUSSIAN"},
    "ruaccent-turbo3.1": {"what": "ударения RUAccent (turbo3.1)", "size_mb": 700, "license": "MIT",
                          "source": "https://huggingface.co/ruaccent/accentuator"},
    "ruaccent-tiny2.1": {"what": "ударения RUAccent (tiny2.1, облегчённый набор)", "size_mb": 400, "license": "MIT",
                         "source": "https://huggingface.co/ruaccent/accentuator"},
    "ecapa": {"what": "отпечаток голоса SpeechBrain ECAPA (оценка дублей, группы голосов)", "size_mb": 90,
              "license": "Apache-2.0", "source": "https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb"},
    "htdemucs": {"what": "отделение голоса от фона, Demucs htdemucs", "size_mb": 85, "license": "MIT",
                 "source": "https://huggingface.co/adefossez/HTDemucs"},
}
NOTES = ["Веса русской F5-TTS распространяются по лицензии CC-BY-NC-4.0: только некоммерческое использование.",
         "Озвучивать чужим голосом можно только с правом на этот голос и запись.",
         "Сеть нужна только для загрузки; потом всё работает без интернета."]


def _apple_silicon() -> bool:
    """True on an Apple Silicon Mac, where Whisper runs through MLX."""
    return sys.platform == "darwin" and platform.machine() == "arm64"


def _whisper_repo(model_id: str) -> str:
    """Hugging Face repo of a Whisper model for this computer: MLX weights on Apple Silicon, CTranslate2 elsewhere."""
    spec = MODELS[model_id]
    if _apple_silicon():
        return spec["mlx"]
    try:
        from faster_whisper.utils import _MODELS
        return _MODELS.get(spec["ct2"], FASTER_WHISPER.get(spec["ct2"], spec["ct2"]))
    except ImportError:
        return FASTER_WHISPER.get(spec["ct2"], spec["ct2"])


def _hf_files(model_id: str) -> list[list[tuple[str, str]]]:
    """Files a model needs in the Hugging Face cache: groups of (repo, file), any one file of a group will do."""
    spec = MODELS[model_id]
    kind = spec["kind"]
    if kind == "asr":
        repo = _whisper_repo(model_id)
        if _apple_silicon():
            return [[(repo, "weights.safetensors"), (repo, "weights.npz")], [(repo, "config.json")]]
        return [[(repo, "model.bin")]]
    if kind == "tts":
        return [[(spec["repo"], spec["ckpt"])], [(spec["repo"], spec["vocab"])], [(VOCOS, "pytorch_model.bin")]]
    if kind == "speaker":
        return [[(spec["repo"], "embedding_model.ckpt")]]
    if kind == "separate":
        return [[("adefossez/HTDemucs", "htdemucs.yaml")], [("adefossez/HTDemucs", "955717e8.safetensors")]]
    return []


def _in_hf_cache(repo: str, name: str) -> bool:
    """True when the file of the repo is in the local Hugging Face cache."""
    from huggingface_hub import try_to_load_from_cache
    found = try_to_load_from_cache(repo, name)
    return isinstance(found, str)


def _ruaccent_package_part() -> bool:
    """True when RUAccent's part that lives inside its own package (koziev) is there; a new .venv lacks it."""
    import importlib.util
    spec = importlib.util.find_spec("ruaccent")
    return bool(spec and spec.origin and (Path(spec.origin).parent / "koziev").is_dir())


def _ruaccent_main_part(model_id: str) -> bool:
    """True when RUAccent's dictionary and the model of this size are in revoice's cache folder."""
    workdir = engines.cache_dir() / "ruaccent"
    return (workdir / "dictionary").is_dir() and (workdir / "nn" / "nn_omograph" / MODELS[model_id]["size"]).is_dir()


def _ruaccent_cached(model_id: str) -> bool:
    """RUAccent keeps its dictionary and models in revoice's cache folder and a small part inside its package."""
    return _ruaccent_main_part(model_id) and _ruaccent_package_part()


def is_cached(model_id: str) -> bool:
    """True when the model is already on this computer and needs no network."""
    if MODELS[model_id]["kind"] == "stress":
        return _ruaccent_cached(model_id)
    groups = _hf_files(model_id)
    return bool(groups) and all(any(_in_hf_cache(repo, name) for repo, name in group) for group in groups)


def needed() -> list[tuple[str, str]]:
    """(stage, model id) of every model the current set uses, in pipeline order."""
    models = {**active_models(load_settings()), "speaker": "ecapa"}
    return [(stage, models[stage]) for stage in STAGES if models.get(stage) in ABOUT]


def _source(model_id: str) -> str:
    """Web page of the model."""
    about = ABOUT[model_id]
    if "source" in about:
        return about["source"]
    return f"https://huggingface.co/{_whisper_repo(model_id)}"


def _size_mb(model_id: str) -> int:
    """Approximate download in MB; for RUAccent with only its in-package part missing, just that part."""
    if MODELS[model_id]["kind"] == "stress" and _ruaccent_main_part(model_id) and not _ruaccent_package_part():
        return RUACCENT_PACKAGE_MB
    return int(ABOUT[model_id]["size_mb"])


def locations() -> dict:
    """Folders the models go to: the Hugging Face cache and revoice's own cache (RUAccent, ECAPA)."""
    from huggingface_hub import constants
    return {"huggingface": str(constants.HF_HUB_CACHE), "revoice": str(engines.cache_dir())}


def check() -> dict:
    """Every model the current set needs: what it does, size, source, license and whether it is already here.

    @returns {"models": [...], "missing_mb", "ready", "locations", "notes"}; sizes are approximate downloads in MB.
    """
    models = []
    for stage, model_id in needed():
        about = ABOUT[model_id]
        models.append({"stage": stage, "model": model_id, "what": about["what"], "size_mb": _size_mb(model_id),
                       "source": _source(model_id), "license": about["license"], "cached": is_cached(model_id)})
    missing = sum(m["size_mb"] for m in models if not m["cached"])
    return {"models": models, "missing_mb": missing, "ready": missing == 0, "locations": locations(), "notes": NOTES}


def _download(model_id: str) -> bool:
    """Download a model by loading it once, then free it unless it was already loaded in this process."""
    loaded = model_id in engines._CACHE
    engines.get(model_id)
    if not loaded:
        engines.forget(model_id)
        gc.collect()
    return True


def fetch(models: list[str] | None = None) -> dict:
    """Download the given models (default: every missing one of the current set); one failure does not stop the rest.

    @returns {"done": [...], "failed": [...]} plus the check() report after the downloads.
    """
    if models:
        unknown = [m for m in models if m not in ABOUT]
        if unknown:
            raise RevoiceError(f"Неизвестная модель «{unknown[0]}»; есть: {', '.join(ABOUT)}")
        todo = list(models)
    else:
        todo = [model_id for _, model_id in needed() if not is_cached(model_id)]
    done, failed = [], []
    for n, model_id in enumerate(todo, 1):
        progress.report("download", n, len(todo), model_id)
        try:
            _download(model_id)
            done.append({"model": model_id, "size_mb": ABOUT[model_id]["size_mb"]})
        except Exception as error:
            failed.append({"model": model_id, "error": str(error) if isinstance(error, RevoiceError)
                           else f"{type(error).__name__}: {error}"})
    return {"done": done, "failed": failed, **check()}
