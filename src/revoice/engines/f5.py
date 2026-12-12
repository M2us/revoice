"""Russian F5-TTS: zero-shot voice cloning from a reference recording and its text, with `+` stress marks and an
optional fixed length of the new speech."""
import os

import numpy as np
import soundfile

from revoice.engines import MODELS


def _device() -> str:
    """mps, cuda or cpu, whichever this machine has."""
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


class F5Engine:
    """The F5 model with its vocoder, loaded once."""

    def __init__(self, model_id: str) -> None:
        """Download (first time) and load the checkpoint and vocabulary."""
        from f5_tts.api import F5TTS
        from huggingface_hub import hf_hub_download
        spec = MODELS[model_id]
        ckpt = hf_hub_download(spec["repo"], spec["ckpt"])
        vocab = hf_hub_download(spec["repo"], spec["vocab"])
        self.nfe = int(spec["nfe"])
        self.tts = F5TTS(model=spec["arch"], ckpt_file=ckpt, vocab_file=vocab, device=_device())

    @staticmethod
    def _reference_seconds(ref_audio: os.PathLike, ref_text: str) -> float:
        """Length of the reference as F5 uses it: silent edges trimmed and 50 ms added (cached by F5 itself)."""
        from f5_tts.infer.utils_infer import preprocess_ref_audio_text
        used, _ = preprocess_ref_audio_text(str(ref_audio), ref_text, show_info=lambda *a, **k: None)
        return soundfile.info(used).duration

    def synthesize(self, text: str, ref_audio: os.PathLike, ref_text: str, seed: int,
                   duration: float | None = None) -> tuple[np.ndarray, int]:
        """Speech for text in the reference voice; duration (seconds of new speech) fixes the length when given.

        @returns mono float32 samples and their rate (24000).
        """
        fix = self._reference_seconds(ref_audio, ref_text) + duration if duration else None
        wav, sr, _ = self.tts.infer(ref_file=str(ref_audio), ref_text=ref_text, gen_text=text, seed=int(seed),
                                    fix_duration=fix, nfe_step=self.nfe, show_info=lambda *a, **k: None)
        return np.asarray(wav, np.float32).ravel(), int(sr)
