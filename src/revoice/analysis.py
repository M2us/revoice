"""Take analysis: character error rate against the intended text, pitch contour and its similarity to the original,
and speaker similarity with an ECAPA embedding."""
import numpy as np

from revoice.text import normalize, plain_text


def cer(reference: str, hypothesis: str) -> float:
    """Levenshtein distance of the normalised plain texts divided by the reference length."""
    a, b = normalize(plain_text(reference)), normalize(plain_text(hypothesis))
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[len(b)] / max(len(a), 1)


def pitch_contour(x: np.ndarray, sr: int) -> np.ndarray:
    """F0 of the voiced 10 ms frames in semitones relative to their median (Praat through parselmouth)."""
    import parselmouth
    x = np.asarray(x, np.float64)
    x = x.mean(axis=1) if x.ndim > 1 else x
    pitch = parselmouth.Sound(x, sampling_frequency=sr).to_pitch(time_step=0.01, pitch_floor=60, pitch_ceiling=600)
    f0 = pitch.selected_array["frequency"]
    f0 = f0[f0 > 0]
    if len(f0) == 0:
        return np.zeros(0)
    st = 12 * np.log2(f0)
    return st - np.median(st)


def contour_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Correlation of two contours resampled to 100 points; 0.0 when either has fewer than 3 points or no spread."""
    if len(a) < 3 or len(b) < 3:
        return 0.0
    grid = np.linspace(0, 1, 100)
    ra = np.interp(grid, np.linspace(0, 1, len(a)), a)
    rb = np.interp(grid, np.linspace(0, 1, len(b)), b)
    if ra.std() < 1e-9 or rb.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def roughness(x: np.ndarray, sr: int) -> float:
    """Local jitter of the voiced periods (0.01 = 1%): high values are the creaky, hoarse spots listeners notice."""
    import parselmouth
    from parselmouth.praat import call
    x = np.asarray(x, np.float64)
    x = x.mean(axis=1) if x.ndim > 1 else x
    snd = parselmouth.Sound(x, sampling_frequency=sr)
    points = call(snd, "To PointProcess (periodic, cc)", 75, 600)
    value = call(points, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    return 0.0 if value != value else float(value)


class SpeakerEncoder:
    """ECAPA speaker embeddings (speechbrain), unit length, computed at 16 kHz."""

    def __init__(self, model_id: str = "ecapa") -> None:
        """Load the encoder into revoice's cache folder."""
        from speechbrain.inference.speaker import EncoderClassifier

        from revoice.engines import MODELS, cache_dir
        self.model = EncoderClassifier.from_hparams(source=MODELS[model_id]["repo"],
                                                    savedir=str(cache_dir() / "ecapa"), run_opts={"device": "cpu"})

    def embed(self, x: np.ndarray, sr: int) -> np.ndarray:
        """Unit-length embedding of mono or multi-channel samples."""
        import torch

        from revoice.sound import resample
        y = resample(x, sr, 16000).astype(np.float32)
        e = self.model.encode_batch(torch.from_numpy(y)[None]).squeeze().detach().cpu().numpy()
        return e / max(np.linalg.norm(e), 1e-12)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two unit embeddings."""
    return float(np.dot(a, b))
