"""Voice apart from the background for a source: the separation model's two tracks stored next to the original,
and whether the voice reads (recognition, the F5 sample, the melody, matching the sound) use them.

Modes: on (always use the tracks), off (never separate), auto (separate, use the tracks only when the background is
loud enough to matter, so clean lines such as the game's radio lines keep their approved sound).
"""
import numpy as np
import soundfile
from scipy import signal

from revoice import engines, media
from revoice.errors import RevoiceError
from revoice.library import now
from revoice.project import Project
from revoice.reference import source_audio_path
from revoice.settings import active_models, load_settings
from revoice.sound import speech_rms
from revoice.status import Stage, lower_to

MAX_SECONDS = 1200
MAX_CHANNELS = 2
AUTO_DB = -30.0
MODES = ("auto", "on", "off")
_FRAME = 0.01


def _mono(x: np.ndarray) -> np.ndarray:
    """Mono float64 samples."""
    x = np.asarray(x, np.float64)
    return x.mean(axis=1) if x.ndim > 1 else x


def background_db(voice: np.ndarray, background: np.ndarray, sr: int) -> float:
    """Level of the background in the voice's pauses (10 ms frames more than 30 dB under the voice's loudest)
    against the speech level of the voice track, in dB; the whole track when there are hardly any pauses.

    Pauses, not the whole track: the model splits part of a radio voice's distortion off as «background», but that
    sounds only while the voice speaks, while music and room sound go on between the words.
    """
    v, b = _mono(voice), _mono(background)
    hop = max(1, int(_FRAME * sr))
    n = min(len(v), len(b)) // hop
    speech = max(speech_rms(v), 1e-12)
    if n == 0:
        return -120.0
    ev = np.sqrt((v[:n * hop].reshape(n, hop) ** 2).mean(1))
    eb = np.sqrt((b[:n * hop].reshape(n, hop) ** 2).mean(1))
    pauses = ev < ev.max() * 10 ** (-30 / 20)
    frames = eb[pauses] if pauses.sum() >= 10 else eb
    return 20 * np.log10(max(float(np.sqrt(np.mean(frames ** 2))), 1e-12) / speech)


def bleed_db(voice: np.ndarray, background: np.ndarray, sr: int) -> float:
    """How much voice is left in the background: its 300–3400 Hz level where the voice is loud (within 20 dB of its
    loudest 10 ms) against the voice there, in dB."""
    v, b = _mono(voice), _mono(background)
    b = signal.sosfiltfilt(signal.butter(4, [300, 3400], btype="band", fs=sr, output="sos"), b) if len(b) > 64 else b
    hop = max(1, int(_FRAME * sr))
    n = min(len(v), len(b)) // hop
    if n == 0:
        return -120.0
    ev = np.sqrt((v[:n * hop].reshape(n, hop) ** 2).mean(1))
    eb = np.sqrt((b[:n * hop].reshape(n, hop) ** 2).mean(1))
    loud = ev > ev.max() * 10 ** (-20 / 20)
    return 20 * np.log10(max(float(np.sqrt(np.mean(eb[loud] ** 2))), 1e-12) /
                         max(float(np.sqrt(np.mean(ev[loud] ** 2))), 1e-12))


def _guard(meta) -> bool:
    """Refuse sources too long or with too many channels for separation and splitting."""
    if float(meta.get("duration") or 0) > MAX_SECONDS:
        raise RevoiceError(f"Источник {meta['id']} длиннее 20 минут: разрежьте запись "
                           f"(ffmpeg -i файл -ss начало -t длина часть.wav) и добавьте части")
    if int(meta.get("channels") or 1) > MAX_CHANNELS:
        raise RevoiceError(f"У источника {meta['id']} {meta['channels']} каналов: сведите в стерео "
                           f"(ffmpeg -i файл -ac 2 стерео.wav) и добавьте его")
    return True


def _lower_voiced(project: Project, sid: str) -> list[str]:
    """Voiced or accepted lines of a source back to translated (their voice reads changed); returns their ids."""
    lowered = []
    for line_id in project.line_ids(source=sid):
        line = project.line(line_id)
        if lower_to(line, Stage.TRANSLATED):
            line.pop("render", None)
            project.save_line(line)
            lowered.append(line_id)
    return lowered


def separate_source(project: Project, sid: str, mode: str | None = None, force: bool = False) -> dict:
    """Separate a source's voice from its background by mode (default: the source's last mode, else auto).

    The same mode asked again reuses the stored tracks unless force. When the voice reads switch between the original
    and the voice track, voiced lines of the source go back to translated.
    @returns {"source", "mode", "used", "model", "background_db", "bleed_db", "lowered", "cached"}.
    """
    meta = project.source(sid)
    _guard(meta)
    before = dict(meta.get("separation") or {})
    mode = mode or before.get("mode") or "auto"
    if mode not in MODES:
        raise RevoiceError(f"Неизвестный режим отделения «{mode}»; есть: {', '.join(MODES)}")
    folder = project.root / "sources" / sid
    tracks = (folder / "vocals.wav").is_file() and (folder / "background.wav").is_file()
    if not force and before.get("mode") == mode and (mode == "off" or tracks):
        return {"source": sid, **before, "lowered": [], "cached": True}
    if mode == "off":
        after = {"mode": "off", "used": False}
    else:
        model = active_models(load_settings())["separate"]
        x, sr = media.decode(source_audio_path(project, sid))
        voice, back = engines.get(model).separate(x, sr)
        soundfile.write(folder / "vocals.wav", voice, sr, subtype="FLOAT")
        soundfile.write(folder / "background.wav", back, sr, subtype="FLOAT")
        level = float(background_db(voice, back, sr))
        after = {"mode": mode, "used": bool(mode == "on" or level > AUTO_DB), "model": model,
                 "background_db": round(level, 2), "bleed_db": round(float(bleed_db(voice, back, sr)), 2),
                 "done": now()}
    meta["separation"] = after
    project.save_source(meta)
    lowered = _lower_voiced(project, sid) if bool(before.get("used")) != bool(after["used"]) else []
    return {"source": sid, **after, "lowered": lowered, "cached": False}
