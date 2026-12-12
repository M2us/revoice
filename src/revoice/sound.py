"""Sound tools for takes: pause trimming, time stretch without pitch change, resampling, matching a take to the
original's sound (rate, long-term spectrum, speech level), and the markup's whisper, breath and gain curves. All work
on mono float arrays."""
import numpy as np
from scipy import signal

from revoice import media

MAX_STRETCH = 0.15
RADIO_DRIVE = 2.5
LOW_RATE = 16000
CLEAN_EQ_DB = 6.0
WHISPER_LIFTER = 0.0015
WHISPER_LOW = 500.0
_FRAME = 0.01
_FADE = 0.01


def _mono(x: np.ndarray) -> np.ndarray:
    """Mono float64 1-D view of samples shaped (n,) or (n, channels)."""
    x = np.asarray(x, np.float64)
    return x.mean(axis=1) if x.ndim > 1 else x


def resample(x: np.ndarray, sr: int, to: int) -> np.ndarray:
    """Polyphase resampling of mono samples from sr to to."""
    x = _mono(x)
    if sr == to:
        return x.copy()
    g = np.gcd(int(sr), int(to))
    return signal.resample_poly(x, int(to) // g, int(sr) // g)


def speech_rms(x: np.ndarray) -> float:
    """RMS of the 256-sample frames within 30 dB of the loudest frame (the speech, not the pauses)."""
    x = _mono(x)
    n = len(x) // 256 * 256
    if n == 0:
        return float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
    e = np.sqrt((x[:n].reshape(-1, 256) ** 2).mean(1)) + 1e-12
    keep = e[e > e.max() * 10 ** (-30 / 20)]
    return float(np.sqrt((keep ** 2).mean()))


def trim_pauses(x: np.ndarray, sr: int, max_pause: float = 0.25, threshold_db: float = -40.0) -> np.ndarray:
    """Shorten inner silences longer than max_pause to max_pause and edge silences to 0.05 s, with short fades.

    Silence is a run of 10 ms frames quieter than the loudest frame by more than threshold_db.
    """
    x = _mono(x)
    hop = max(1, int(_FRAME * sr))
    n = len(x) // hop
    if n == 0:
        return x.copy()
    e = np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-12
    silent = e < e.max() * 10 ** (threshold_db / 20)
    keep = []
    i = 0
    while i < n:
        j = i
        while j < n and silent[j] == silent[i]:
            j += 1
        a, b = i * hop, (j * hop if j < n else len(x))
        if not silent[i]:
            keep.append((a, b))
        elif i == 0 or j == n:
            edge = int(0.05 * sr)
            keep.append((b - edge, b) if i == 0 else (a, a + edge))
        elif (b - a) > max_pause * sr:
            half = int(max_pause * sr / 2)
            keep.append((a, a + half))
            keep.append((b - (int(max_pause * sr) - half), b))
        else:
            keep.append((a, b))
        i = j
    fade = max(1, int(_FADE * sr))
    parts = []
    for a, b in keep:
        seg = x[max(a, 0):min(b, len(x))].copy()
        if len(seg) > 2 * fade:
            seg[:fade] *= np.linspace(0, 1, fade)
            seg[-fade:] *= np.linspace(1, 0, fade)
        parts.append(seg)
    return np.concatenate(parts) if parts else x.copy()


def time_stretch(x: np.ndarray, sr: int, factor: float) -> np.ndarray:
    """Change speed by factor (> 1 shorter) keeping the pitch (ffmpeg atempo); near 1 returns a copy."""
    x = np.asarray(x, np.float32).ravel()
    if abs(factor - 1.0) < 0.005:
        return x.copy()
    return media.filter_audio(x, sr, f"atempo={factor:.6f}")


def crest_db(x: np.ndarray) -> float:
    """Peak over RMS in dB (how compressed a sound is: radio is dense, studio speech is not)."""
    x = _mono(x)
    rms = float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
    return 20 * np.log10(max(np.abs(x).max(), 1e-12) / max(rms, 1e-12)) if rms > 0 else 0.0


def band_edges(ref: np.ndarray, sr: int) -> tuple[float, float]:
    """Where the reference's smoothed long-term spectrum stays within 12 dB of its peak (Hz)."""
    f, p = signal.welch(_mono(ref), sr, nperseg=min(1024, len(_mono(ref))))
    db = 10 * np.log10(np.convolve(p, np.ones(9) / 9, mode="same") + 1e-12)
    keep = f[db > db.max() - 12]
    return float(max(keep.min(), 80.0)), float(min(keep.max(), sr / 2 - 100))


def _third_octave_smooth(f: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Geometric mean of a gain curve over a 1/3-octave window around each frequency."""
    out = np.empty_like(g)
    for i, fi in enumerate(f):
        sel = (f >= fi / 2 ** (1 / 6)) & (f <= fi * 2 ** (1 / 6)) if fi > 0 else (f <= f[1])
        out[i] = np.exp(np.log(g[sel]).mean())
    return out


def _eq_to(y: np.ndarray, ref: np.ndarray, sr: int, cut_db: float = 30.0, boost_db: float = 20.0) -> np.ndarray:
    """One pass of a linear-phase FIR that gives y the reference's long-term spectrum (at most -cut_db/+boost_db)."""
    n = min(1024, len(y), len(ref))
    f, pt = signal.welch(ref, sr, nperseg=n)
    _, pc = signal.welch(y, sr, nperseg=n)
    gain = np.clip(_third_octave_smooth(f, np.sqrt((pt + 1e-12) / (pc + 1e-12))), 10 ** (-cut_db / 20),
                   10 ** (boost_db / 20))
    return signal.oaconvolve(y, signal.firwin2(513, f / (sr / 2), gain), mode="same")


def _compress_to(y: np.ndarray, sr: int, target_crest: float) -> np.ndarray:
    """Compress (ffmpeg acompressor, rising ratios from 2) until the crest factor is within 1 dB of the target.

    At least ratio 2 is always applied: that gentle density is part of the delivery the user approved by ear.
    """
    base = y / max(np.abs(y).max(), 1e-12) * 0.5
    z = base
    for ratio in (2, 4, 8, 12, 20):
        z = media.filter_audio(base, sr, f"acompressor=threshold=-30dB:ratio={ratio}:attack=2:release=40:makeup=6")
        z = z.astype(np.float64)
        if crest_db(z) <= target_crest + 1.0:
            break
    return z


def _match_clean(x: np.ndarray, sr: int, ref: np.ndarray, ref_sr: int) -> np.ndarray:
    """The full-rate chain: the take at the reference's rate with its highs kept, rumble under 60 Hz removed, a
    gentle EQ pass (±CLEAN_EQ_DB) towards the reference's long-term spectrum, its speech level, peak ≤ 0.99."""
    y = resample(x, sr, ref_sr)
    if len(y) > 64:
        y = signal.sosfiltfilt(signal.butter(2, 60, btype="high", fs=ref_sr, output="sos"), y)
        y = _eq_to(y, ref, ref_sr, CLEAN_EQ_DB, CLEAN_EQ_DB)
    y = y * (speech_rms(ref) / max(speech_rms(y), 1e-12))
    peak = np.abs(y).max() if len(y) else 0.0
    return (y / peak * 0.99 if peak > 0.99 else y).astype(np.float32)


def match_sound(x: np.ndarray, sr: int, ref: np.ndarray, ref_sr: int, radio: bool | None = None) -> np.ndarray:
    """Bring a take to the reference's sound and return mono samples at ref_sr.

    A low-rate reference (LOW_RATE or less, such as the game's 11 kHz radio lines) gets the approved radio chain:
    band-pass to the reference's band, compression to its crest factor, for a narrow-band reference a soft tanh
    overdrive, then one EQ pass to its long-term spectrum, its speech level, peak ≤ 0.99; radio None decides the
    overdrive by the band (upper edge under 5 kHz). A full-rate reference (a film, a video) gets _match_clean: its
    natural speech falls off towards the highs, which the band rule read as a radio, and the band-pass and
    overdrive made film voices sound like one.
    """
    ref = _mono(ref)
    if ref_sr > LOW_RATE:
        return _match_clean(x, sr, ref, ref_sr)
    y = resample(x, sr, ref_sr)
    lo, hi = band_edges(ref, ref_sr)
    radio = hi < 5000 if radio is None else radio
    if len(y) > 64:
        y = signal.sosfiltfilt(signal.butter(4, [lo, hi], btype="band", fs=ref_sr, output="sos"), y)
    y = _compress_to(y, ref_sr, crest_db(ref))
    if radio:
        y = np.tanh(RADIO_DRIVE * y / max(np.abs(y).max(), 1e-12)) / np.tanh(RADIO_DRIVE)
    y = _eq_to(y, ref, ref_sr)
    y = y * (speech_rms(ref) / max(speech_rms(y), 1e-12))
    peak = np.abs(y).max() if len(y) else 0.0
    return (y / peak * 0.99 if peak > 0.99 else y).astype(np.float32)



def whisper(x: np.ndarray, sr: int, seed: int = 0) -> np.ndarray:
    """Whispered version of speech, at the input's overall level.

    A whisper has no voice source: its spectrum is the shape of the mouth over noise, with no rumble and brighter
    than a voice. So the voice source's tilt is taken off first (pre-emphasis), each 21 ms frame keeps only its
    smooth envelope (cepstrum cut at WHISPER_LIFTER, no harmonics), lows under WHISPER_LOW are cut, and the envelope
    is given random phases (seeded: the same input always gives the same whisper) and overlap-added at 75%, which
    keeps the noise level steady. Driving the voice's own envelope with noise sounded like a growl, «a demon».
    """
    x = _mono(x)
    if len(x) == 0:
        return x.copy()
    n = 2 ** int(np.ceil(np.log2(0.021 * sr)))
    hop = n // 4
    emphasised = signal.lfilter([1.0, -0.97], [1.0], x)
    f, _, spec = signal.stft(emphasised, sr, window="hann", nperseg=n, noverlap=n - hop)
    cep = np.fft.irfft(np.log(np.abs(spec) + 1e-9), n=n, axis=0)
    cut = max(1, int(WHISPER_LIFTER * sr))
    cep[cut:n - cut + 1] = 0.0
    envelope = np.exp(np.fft.rfft(cep, n=n, axis=0).real)
    with np.errstate(divide="ignore"):
        lows = 1.0 / np.sqrt(1.0 + (WHISPER_LOW / np.maximum(f, 1e-9)) ** 4)
    phases = np.exp(2j * np.pi * np.random.default_rng(seed).random(envelope.shape))
    _, y = signal.istft(envelope * lows[:, None] * phases, sr, window="hann", nperseg=n, noverlap=n - hop)
    y = np.concatenate([y, np.zeros(max(0, len(x) - len(y)))])[:len(x)]
    level = np.sqrt(np.mean(y ** 2))
    return y * (np.sqrt(np.mean(x ** 2)) / level) if level > 0 else y


def breath(sr: int, seconds: float = 0.35, seed: int = 0) -> np.ndarray:
    """An in-breath: seeded noise band-passed to 500–3000 Hz, rising for 70% of its length and falling for the rest,
    peak 1.0 (the caller sets the level)."""
    n = int(seconds * sr)
    noise = np.random.default_rng(seed).standard_normal(n + sr // 10)
    y = signal.sosfilt(signal.butter(4, [500, 3000], btype="band", fs=sr, output="sos"), noise)[sr // 10:]
    rise = int(0.7 * n)
    env = np.concatenate([np.sin(np.linspace(0, np.pi / 2, rise)) ** 2,
                          np.cos(np.linspace(0, np.pi / 2, n - rise)) ** 2])
    y = y * env
    return y / max(np.abs(y).max(), 1e-12)


def gain_curve(points: list[tuple[float, float]], n: int, sr: int) -> np.ndarray:
    """Gain in dB for n samples from (second, dB) points: linear between them, 0 outside."""
    if not points:
        return np.zeros(n)
    ts, dbs = zip(*sorted(points))
    return np.interp(np.arange(n) / sr, ts, dbs, left=0.0, right=0.0)


def apply_gain(x: np.ndarray, gain_db: np.ndarray, ceiling: float = 0.99) -> np.ndarray:
    """Samples times a dB curve; where the curve boosts and a sample passes 0.9·ceiling it is softly limited below
    the ceiling. An all-zero curve returns x itself."""
    gain_db = np.asarray(gain_db, np.float64)
    if not gain_db.any():
        return x
    y = np.asarray(x, np.float64) * 10 ** (gain_db / 20)
    knee = 0.9 * ceiling
    over = (gain_db > 0) & (np.abs(y) > knee)
    y[over] = np.sign(y[over]) * (knee + (ceiling - knee) * np.tanh((np.abs(y[over]) - knee) / (ceiling - knee)))
    return y
