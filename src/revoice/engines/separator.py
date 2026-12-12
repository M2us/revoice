"""Voice apart from everything else with Demucs: the «vocals» source against the sum of the others (drums, bass,
other), at the input's rate and channel count."""
import numpy as np

from revoice.engines import MODELS
from revoice.sound import resample

SHIFT_SEED = 0


def _device() -> str:
    """mps, cuda or cpu, whichever this machine has."""
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


class DemucsEngine:
    """A pretrained Demucs model, loaded once."""

    def __init__(self, model_id: str) -> None:
        """Download (first time) and load the model."""
        from demucs.pretrained import get_model
        self.model = get_model(MODELS[model_id].get("name", model_id))
        self.model.eval()
        self.device = _device()

    def _apply(self, wav, device: str):
        """Run the model on a normalised (channels, samples) tensor; returns (sources, channels, samples).

        Demucs shifts the input by a random fraction of a second; the draw comes from SHIFT_SEED, so the same input
        always gives the same tracks (and the auto decision cannot flip between runs). The caller's random state is
        restored afterwards.
        """
        import random

        import demucs.apply
        state = random.getstate()
        random.seed(SHIFT_SEED)
        try:
            return demucs.apply.apply_model(self.model, wav[None], device=device, split=True, overlap=0.25,
                                            progress=False)[0]
        finally:
            random.setstate(state)

    def separate(self, x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
        """Voice and background of (frames, channels) samples with 1 or 2 channels, both shaped like the input.

        The mix is made stereo at the model's rate and normalised like demucs.separate does; a failure on the GPU
        of a Mac is retried on the CPU. Everything stays float32 and the four-source output is freed early, so a
        20-minute stereo source fits the memory budget.
        """
        import torch
        x = np.asarray(x, np.float32)
        x = x[:, None] if x.ndim == 1 else x
        channels = x.shape[1]
        pair = np.repeat(x, 2, axis=1) if channels == 1 else x[:, :2]
        rate = int(self.model.samplerate)
        wav = torch.from_numpy(np.stack([resample(pair[:, c], sr, rate) for c in range(2)]).astype(np.float32))
        ref = wav.mean(0)
        mean, std = float(ref.mean()), float(ref.std()) + 1e-8
        wav = (wav - mean) / std
        with torch.no_grad():
            try:
                out = self._apply(wav, self.device)
            except RuntimeError:
                out = self._apply(wav, "cpu")
        vocals_at = list(self.model.sources).index("vocals")
        voice_t = out[vocals_at] * std
        back_t = out.sum(dim=0) * std - voice_t
        del out, wav
        voice, back = voice_t.cpu().numpy(), back_t.cpu().numpy()
        del voice_t, back_t
        result = []
        for part in (voice, back):
            y = np.stack([resample(part[c], rate, sr) for c in range(2)], axis=1)
            y = y.mean(axis=1, keepdims=True) if channels == 1 else y
            y = np.concatenate([y, np.zeros((max(0, len(x) - len(y)), y.shape[1]))])[:len(x)]
            result.append(y.astype(np.float32))
        return result[0], result[1]
