"""Speech recognition with word timings: mlx-whisper on Apple Silicon, faster-whisper elsewhere."""
import platform
import sys
from dataclasses import dataclass

import numpy as np

from revoice.engines import MODELS
from revoice.sound import resample

LONG_FORM = {"condition_on_previous_text": False, "hallucination_silence_threshold": 2.0}


@dataclass
class Transcript:
    """Recognised text, its words with start and end seconds, and the detected language code."""

    text: str
    words: list[tuple[str, float, float]]
    language: str


def _apple_silicon() -> bool:
    """True on macOS with an Apple chip."""
    return sys.platform == "darwin" and platform.machine() == "arm64"


class WhisperEngine:
    """A Whisper model loaded once; transcribe() takes samples at any rate."""

    def __init__(self, model_id: str) -> None:
        """Pick the backend and prepare the model."""
        spec = MODELS[model_id]
        self.mlx = _apple_silicon()
        if self.mlx:
            import mlx.core as mx
            import mlx_whisper
            from mlx_whisper.transcribe import ModelHolder
            self._mlx = mlx_whisper
            self.repo = spec["mlx"]
            ModelHolder.get_model(self.repo, mx.float16)
        else:
            from faster_whisper import WhisperModel
            self.model = WhisperModel(spec["ct2"], device="auto", compute_type="int8")

    def transcribe(self, x: np.ndarray, sr: int, language: str | None = None, long_form: bool = False) -> Transcript:
        """Text, word timings and language of the samples; language None lets the model detect it.

        @param long_form: a whole recording rather than a line: no conditioning on the previous text and hallucinated
            silences skipped (LONG_FORM), since over music Whisper otherwise repeats a phrase again and again.
        """
        audio = resample(x, sr, 16000).astype(np.float32)
        extra = dict(LONG_FORM) if long_form else {}
        if self.mlx:
            r = self._mlx.transcribe(audio, path_or_hf_repo=self.repo, word_timestamps=True, language=language,
                                     **extra)
            words = [(w["word"].strip(), float(w["start"]), float(w["end"])) for s in r["segments"]
                     for w in s.get("words", [])]
            return Transcript(r["text"].strip(), words, r.get("language") or language or "")
        segments, info = self.model.transcribe(audio, word_timestamps=True, language=language, **extra)
        segments = list(segments)
        words = [(w.word.strip(), float(w.start), float(w.end)) for s in segments for w in (s.words or [])]
        return Transcript(" ".join(s.text.strip() for s in segments), words, info.language)
