"""Media through ffmpeg: probing, decoding, encoding and replacing a video's audio."""
import json
import shutil
import subprocess

import numpy as np
import pytest
import soundfile

from conftest import FIX, SAMPLES
from revoice import media
from revoice.errors import RevoiceError
from revoice.media import decode, encode, probe, replace_audio

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def _tone(path, seconds=1.5, rate=22050):
    """Write a mono 440 Hz tone and return its samples."""
    t = np.arange(int(seconds * rate)) / rate
    x = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    soundfile.write(path, x, rate, subtype="PCM_16")
    return x


def _video(path, seconds=2):
    """Make a tiny test video with a tone track."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size=64x48:rate=10:duration={seconds}",
                    "-f", "lavfi", "-i", f"sine=frequency=300:duration={seconds}", "-c:v", "mpeg4", "-c:a", "aac",
                    "-shortest", str(path)], check=True)
    return path


def _video_md5(path):
    """md5 of the copied video stream packets."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v", "-c", "copy", "-f", "md5", "-"],
                       capture_output=True, text=True, check=True)
    return r.stdout.strip()


@needs_ffmpeg
def test_probe_and_decode_wav(tmp_path):
    """A WAV probes as audio and decodes to float32 frames x channels."""
    p = tmp_path / "tone.wav"
    _tone(p)
    info = probe(p)
    assert info.kind == "audio" and info.sample_rate == 22050 and info.channels == 1
    assert info.duration == pytest.approx(1.5, abs=0.01)
    x, sr = decode(p)
    assert sr == 22050 and x.shape == (33075, 1) and x.dtype == np.float32


@needs_ffmpeg
@pytest.mark.parametrize("suffix", [".flac", ".ogg", ".mp3"])
def test_encode_roundtrip_formats(tmp_path, suffix):
    """Encoding to common formats keeps duration and rate (Ogg Opus always decodes at 48 kHz)."""
    x = _tone(tmp_path / "tone.wav")
    out = encode(x[:, None], 22050, tmp_path / f"o{suffix}")
    y, sr = decode(out)
    assert sr == (48000 if probe(out).codec == "opus" else 22050) and abs(len(y) / sr - 1.5) <= 0.05


@needs_ffmpeg
def test_encode_wav_exact(tmp_path):
    """WAV output is 16-bit PCM with the same samples."""
    x = _tone(tmp_path / "tone.wav")
    y, _ = decode(encode(x[:, None], 22050, tmp_path / "o.wav"))
    assert np.max(np.abs(y[:, 0] - x)) < 1 / 32768 + 1e-7


def test_csmp_decode_matches_wav():
    """A CSMP decodes to exactly the WAV next to it."""
    a, sra = decode(FIX / f"{SAMPLES[0]}.csmp")
    b, srb = decode(FIX / f"{SAMPLES[0]}.wav")
    assert sra == srb == 11025 and np.array_equal(np.rint(a * 32768), np.rint(b * 32768))


def test_probe_csmp():
    """A CSMP probes as audio with its length and rate."""
    info = probe(FIX / f"{SAMPLES[0]}.csmp")
    assert info.kind == "audio" and info.sample_rate == 11025 and info.codec == "dsp-adpcm"
    assert info.duration == pytest.approx(20596 / 11025, abs=1e-6)


def test_encode_csmp_with_template(tmp_path):
    """Encoding to .csmp with the original as template gives a CSMP of the same length."""
    x, sr = decode(FIX / f"{SAMPLES[0]}.wav")
    out = encode(x, sr, tmp_path / "o.csmp", template=FIX / f"{SAMPLES[0]}.csmp")
    assert probe(out).duration == pytest.approx(1.868, abs=0.001)
    assert out.stat().st_size == (FIX / f"{SAMPLES[0]}.csmp").stat().st_size


@needs_ffmpeg
def test_replace_audio_keeps_video_stream(tmp_path):
    """The picture is copied untouched and the new track replaces the old one."""
    v = _video(tmp_path / "v.mp4")
    a = tmp_path / "ru.wav"
    _tone(a, seconds=2.0, rate=44100)
    out = replace_audio(v, a, tmp_path / "out.mp4")
    assert _video_md5(out) == _video_md5(v)
    assert probe(out).kind == "video"


@needs_ffmpeg
def test_replace_audio_keep_original(tmp_path):
    """With keep_original the Russian track comes first and the original stays second."""
    v = _video(tmp_path / "v.mp4")
    a = tmp_path / "ru.wav"
    _tone(a, seconds=2.0, rate=44100)
    out = replace_audio(v, a, tmp_path / "out.mkv", keep_original=True)
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream_tags=language",
                        "-of", "json", str(out)], capture_output=True, text=True, check=True)
    streams = json.loads(r.stdout)["streams"]
    assert len(streams) == 2 and streams[0]["tags"]["language"] == "rus"


def test_missing_ffmpeg(monkeypatch):
    """Without ffmpeg the error says so."""
    monkeypatch.setattr(media.shutil, "which", lambda name: None)
    with pytest.raises(RevoiceError, match="ffmpeg"):
        media.require_ffmpeg()


def test_probe_missing_file(tmp_path):
    """A missing file gives a readable error."""
    with pytest.raises(RevoiceError, match="nope.wav"):
        probe(tmp_path / "nope.wav")


@needs_ffmpeg
def test_decode_ignores_stdin(tmp_path):
    """A «q» waiting on stdin does not cut ffmpeg's decoding short."""
    import sys
    src = tmp_path / "long.flac"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=300:duration=900:sample_rate=8000",
                    str(src)], check=True)
    code = f"from revoice.media import decode; x, sr = decode(r'{src}'); print(len(x) / sr)"
    r = subprocess.run([sys.executable, "-c", code], input="q\n", capture_output=True, text=True, check=True)
    assert float(r.stdout.strip()) == pytest.approx(900.0, abs=0.1)


@needs_ffmpeg
def test_replace_audio_keeps_subtitles_and_tracks(tmp_path):
    """Subtitles and the original audio tracks survive, copied as they were."""
    v = tmp_path / "v.mkv"
    srt = tmp_path / "s.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=10:duration=2",
                    "-f", "lavfi", "-i", "sine=frequency=300:duration=2", "-f", "lavfi", "-i",
                    "sine=frequency=500:duration=2", "-i", str(srt), "-map", "0", "-map", "1", "-map", "2", "-map", "3",
                    "-c:v", "mpeg4", "-c:a", "aac", "-c:s", "srt", str(v)], check=True)
    a = tmp_path / "ru.wav"
    _tone(a, seconds=2.0, rate=44100)
    out = replace_audio(v, a, tmp_path / "out.mkv", keep_original=True)
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name", "-of", "json",
                        str(out)], capture_output=True, text=True, check=True)
    kinds = [(s["codec_type"], s["codec_name"]) for s in json.loads(r.stdout)["streams"]]
    assert kinds.count(("audio", "aac")) == 2 and ("subtitle", "subrip") in kinds
