"""Audio and video input/output through ffmpeg, plus the game's CSMP handled in-house.

Samples move around as float32 arrays shaped (frames, channels) at the file's own rate.
"""
import functools
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from revoice.errors import RevoiceError
from revoice.formats.csmp import decode_csmp, encode_csmp, read_csmp

_CODECS = {".wav": ["-c:a", "pcm_s16le"], ".flac": ["-c:a", "flac"], ".ogg": ["-c:a", "libvorbis", "-q:a", "6"],
           ".mp3": ["-c:a", "libmp3lame", "-q:a", "2"], ".m4a": ["-c:a", "aac", "-b:a", "192k"],
           ".aac": ["-c:a", "aac", "-b:a", "192k"], ".opus": ["-c:a", "libopus", "-b:a", "128k"]}
_VIDEO_AUDIO = {".mp4": ["aac", "-b:a", "192k"], ".m4v": ["aac", "-b:a", "192k"], ".mov": ["aac", "-b:a", "192k"],
                ".mkv": ["flac"], ".webm": ["libopus", "-b:a", "128k"], ".avi": ["libmp3lame", "-q:a", "2"]}
_SUBTITLES = {".mp4": "mov_text", ".m4v": "mov_text", ".mov": "mov_text", ".webm": "webvtt"}


@dataclass(frozen=True)
class MediaInfo:
    """What a media file holds: audio only or video, length and the first audio stream's format."""

    kind: str
    duration: float
    sample_rate: int
    channels: int
    codec: str


def require_ffmpeg() -> tuple[Path, Path]:
    """Paths of ffmpeg and ffprobe; a RevoiceError with install hints when missing."""
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RevoiceError("Не найден ffmpeg (и ffprobe). Установите: macOS — brew install ffmpeg, "
                           "Windows — winget install Gyan.FFmpeg")
    return Path(ffmpeg), Path(ffprobe)


@functools.lru_cache(maxsize=1)
def _encoders() -> frozenset[str]:
    """Names of the audio encoders this ffmpeg build has."""
    ffmpeg, _ = require_ffmpeg()
    out = subprocess.run([str(ffmpeg), "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    return frozenset(line.split()[1] for line in out.splitlines() if line.strip().startswith("A"))


def _codec_args(suffix: str) -> list[str]:
    """Encoder arguments for an audio suffix; Ogg falls back to Opus when this ffmpeg has no libvorbis."""
    args = _CODECS[suffix]
    if suffix == ".ogg" and "libvorbis" not in _encoders():
        return ["-c:a", "libopus", "-b:a", "128k"]
    return args


def _run(args: list[str], data: bytes | None = None) -> bytes:
    """Run a tool and return its stdout; a RevoiceError with the end of stderr on failure."""
    if data is None:
        result = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True)
    else:
        result = subprocess.run(args, input=data, capture_output=True)
    if result.returncode != 0:
        tail = result.stderr.decode("utf-8", "replace").strip().splitlines()[-3:]
        raise RevoiceError(f"{Path(args[0]).name} не справился: {' '.join(tail)}")
    return result.stdout


def _existing(path: Path) -> Path:
    """The path itself, or a RevoiceError when there is no such file."""
    path = Path(path)
    if not path.is_file():
        raise RevoiceError(f"Файл не найден: {path}")
    return path


def probe(path: Path) -> MediaInfo:
    """Kind, length and audio format of a file; RevoiceError when it is missing or has no audio."""
    path = _existing(path)
    if path.suffix.lower() == ".csmp":
        h = read_csmp(path.read_bytes()).header
        return MediaInfo("audio", h.num_samples / h.sample_rate, h.sample_rate, 1, "dsp-adpcm")
    _, ffprobe = require_ffmpeg()
    out = _run([str(ffprobe), "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)])
    meta = json.loads(out)
    streams = meta.get("streams", [])
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    if not audio:
        raise RevoiceError(f"В файле нет звуковой дорожки: {path}")
    video = [s for s in streams if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")]
    a = audio[0]
    duration = float(a.get("duration") or meta.get("format", {}).get("duration") or 0.0)
    return MediaInfo("video" if video else "audio", duration, int(a["sample_rate"]), int(a["channels"]),
                     a.get("codec_name", ""))


def decode(path: Path) -> tuple[np.ndarray, int]:
    """Samples of the first audio stream as float32 (frames, channels) and its sample rate."""
    path = _existing(path)
    if path.suffix.lower() == ".csmp":
        pcm, sr = decode_csmp(path.read_bytes())
        return (pcm.astype(np.float32) / 32768.0)[:, None], sr
    info = probe(path)
    ffmpeg, _ = require_ffmpeg()
    raw = _run([str(ffmpeg), "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0", "-f", "f32le", "-acodec", "pcm_f32le",
                "-ac", str(info.channels), "-"])
    return np.frombuffer(raw, np.float32).reshape(-1, info.channels).copy(), info.sample_rate


def encode(samples: np.ndarray, sample_rate: int, path: Path, template: Path | None = None) -> Path:
    """Write samples in the format the suffix names (.wav .flac .ogg .mp3 .m4a .aac .opus .csmp).

    @param {Path | None} template: for .csmp, the original game file whose INFO/PAD are kept.
    @returns the written path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(samples, np.float32)
    x = x[:, None] if x.ndim == 1 else x
    suffix = path.suffix.lower()
    if suffix == ".csmp":
        mono = x.mean(axis=1)
        pcm = np.clip(np.rint(mono * 32768.0), -32768, 32767).astype(np.int16)
        tpl = read_csmp(_existing(template).read_bytes()) if template is not None else None
        path.write_bytes(encode_csmp(pcm, sample_rate, tpl))
        return path
    if suffix not in _CODECS:
        raise RevoiceError(f"Неизвестный формат вывода «{suffix}»; есть: {', '.join(sorted(_CODECS))}, .csmp")
    ffmpeg, _ = require_ffmpeg()
    _run([str(ffmpeg), "-v", "error", "-y", "-f", "f32le", "-ar", str(sample_rate), "-ac", str(x.shape[1]), "-i", "-",
          *_codec_args(suffix), str(path)], data=np.ascontiguousarray(x).tobytes())
    return path


def replace_audio(video: Path, audio: Path, out: Path, keep_original: bool = False) -> Path:
    """Video with the picture, subtitles and attachments copied untouched and the audio file as its first track.

    @param {bool} keep_original: keep every original audio track, copied, after the Russian one.
    @returns the written path.
    """
    video, audio, out = _existing(video), _existing(audio), Path(out)
    codec = _VIDEO_AUDIO.get(out.suffix.lower())
    if codec is None:
        raise RevoiceError(f"Неизвестный контейнер видео «{out.suffix}»; есть: {', '.join(sorted(_VIDEO_AUDIO))}")
    ffmpeg, _ = require_ffmpeg()
    out.parent.mkdir(parents=True, exist_ok=True)
    suffix = out.suffix.lower()
    args = [str(ffmpeg), "-nostdin", "-v", "error", "-y", "-i", str(video), "-i", str(audio), "-map", "0:v",
            "-map", "1:a:0"]
    if keep_original:
        args += ["-map", "0:a?"]
    if suffix != ".avi":
        args += ["-map", "0:s?", "-c:s", _SUBTITLES.get(suffix, "copy")]
    if suffix == ".mkv":
        args += ["-map", "0:t?"]
    args += ["-c", "copy", "-c:a:0", codec[0], *[f"{a}" if i % 2 else f"{a}:0" for i, a in enumerate(codec[1:])],
             "-metadata:s:a:0", "language=rus", "-disposition:a", "0", "-disposition:a:0", "default", str(out)]
    _run(args)
    return out


def filter_audio(samples: np.ndarray, sample_rate: int, audio_filter: str) -> np.ndarray:
    """Run mono float samples through an ffmpeg audio filter (e.g. "atempo=1.1"); returns float32 mono."""
    ffmpeg, _ = require_ffmpeg()
    x = np.ascontiguousarray(np.asarray(samples, np.float32).ravel())
    raw = _run([str(ffmpeg), "-v", "error", "-f", "f32le", "-ar", str(sample_rate), "-ac", "1", "-i", "-",
                "-af", audio_filter, "-f", "f32le", "-ar", str(sample_rate), "-ac", "1", "-"], data=x.tobytes())
    return np.frombuffer(raw, np.float32).copy()
