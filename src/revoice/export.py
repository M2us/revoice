"""Rendering and export: a chosen take brought to the original's sound, sources rebuilt with their Russian lines and
written in the original's format (CSMP with the original as template, video with the picture copied), plus a file
to compare by ear (original, pause, Russian)."""
import tempfile
from pathlib import Path

import numpy as np
import soundfile

from revoice import media
from revoice.errors import RevoiceError
from revoice.project import Project
from revoice.reference import line_audio, source_audio_path
from revoice.sound import apply_gain, gain_curve, match_sound
from revoice.status import Stage
from revoice.yamlio import load_yaml

COMPARE_GAP = 0.6
FADE = 0.03
RENDER_FADE = 0.005


def render_line(project: Project, line_id: str, take: int | None = None) -> Path:
    """Bring the chosen (or given) take to the sound of the line's original stretch; returns the rendered file.

    A take with a gain curve (loudness marks) goes through the radio chain dry and gets the curve afterwards, since
    the chain's compressor would flatten it.
    """
    line = project.line(line_id)
    n = take or line.get("take")
    if not n:
        raise RevoiceError(f"У реплики {line_id} нет выбранного дубля: сначала озвучьте её")
    src = project.root / "lines" / line_id / "takes" / f"{n}.wav"
    if not src.is_file():
        raise RevoiceError(f"Нет дубля {n} у реплики {line_id}")
    meta_path = src.with_suffix(".yaml")
    gain = (load_yaml(meta_path).get("gain") or []) if meta_path.is_file() else []
    dry = src.with_name(f"{n}.dry.wav")
    orig, orig_sr = line_audio(project, line)
    if gain and dry.is_file():
        x, sr = soundfile.read(dry, dtype="float32")
        y = match_sound(x, sr, orig, orig_sr)
        y = apply_gain(y, gain_curve([(float(t), float(db)) for t, db in gain], len(y), orig_sr))
    else:
        x, sr = soundfile.read(src, dtype="float32")
        y = match_sound(x, sr, orig, orig_sr)
    out = project.root / "lines" / line_id / "render" / "final.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(out, y, orig_sr, subtype="PCM_16")
    line["render"] = {"take": int(n), "file": "render/final.wav"}
    project.save_line(line)
    return out


def _renders(project: Project, sid: str, sr: int) -> list[tuple[str, int, int, np.ndarray]]:
    """(line id, start sample, end sample, render) of every voiced line of a source, rendering the stale ones."""
    placed = []
    for line_id in project.line_ids(source=sid):
        line = project.line(line_id)
        if line["status"] not in (str(Stage.VOICED), str(Stage.APPROVED)):
            continue
        path = project.root / "lines" / line_id / "render" / "final.wav"
        take = project.root / "lines" / line_id / "takes" / f"{line.get('take')}.wav"
        stale = (not line.get("render") or not path.is_file() or line["render"].get("take") != line.get("take")
                 or (take.is_file() and take.stat().st_mtime > path.stat().st_mtime))
        if stale:
            path = render_line(project, line_id)
        r, _ = soundfile.read(path, dtype="float32")
        placed.append((line_id, int(round(float(line["start"]) * sr)), int(round(float(line["end"]) * sr)), r))
    return placed


def _overlaps(project: Project, sid: str, placed: list, sr: int) -> list[str]:
    """An overlap message (line, next line, seconds, in Russian) for every Russian line that runs past the start of
    the next line."""
    order = sorted((float(project.line(i)["start"]), i) for i in project.line_ids(source=sid))
    ids = [i for _, i in order]
    out = []
    for line_id, a, _, r in placed:
        pos = ids.index(line_id)
        if pos + 1 < len(ids) and (a + len(r)) / sr > order[pos + 1][0] + 1e-3:
            over = (a + len(r)) / sr - order[pos + 1][0]
            out.append(f"{line_id} налезает на {ids[pos + 1]} на {over:.2f} с".replace(".", ","))
    return out


def _pad(x: np.ndarray, n: int) -> np.ndarray:
    """(frames, channels) samples padded with silence to n frames."""
    return np.concatenate([x, np.zeros((max(0, n - len(x)), x.shape[1]), x.dtype)])[:max(n, len(x))]


def _over_background(x: np.ndarray, back: np.ndarray, sr: int, placed: list) -> np.ndarray:
    """The original outside the dubbed stretches and the background inside them, with FADE linear crossfades (the
    background is in both, so only the original voice fades), plus the renders with RENDER_FADE edges."""
    end = max([len(x)] + [a + len(r) for _, a, _, r in placed])
    track = _pad(np.asarray(x, np.float32), end)
    bg = _pad(np.asarray(back, np.float32)[:, :x.shape[1]], end)
    w = np.zeros(end, np.float32)
    fade = max(1, int(FADE * sr))
    for _, a, b, r in placed:
        lo, hi = a, max(b, a + len(r))
        w[lo:hi] = 1.0
        head = np.arange(max(0, lo - fade), lo)
        w[head] = np.maximum(w[head], (head - (lo - fade)) / fade)
        tail = np.arange(hi, min(end, hi + fade))
        w[tail] = np.maximum(w[tail], 1 - (tail - hi + 1) / fade)
    track *= (1 - w)[:, None]
    bg *= w[:, None]
    track += bg
    del bg
    for _, a, _, r in placed:
        r = _faded(r, sr)
        track[a:a + len(r)] += r[:, None]
    return track


def _faded(r: np.ndarray, sr: int) -> np.ndarray:
    """A render with RENDER_FADE ramps at both ends (a render ending mid-wave would click)."""
    r = np.asarray(r, np.float32).copy()
    edge = max(1, int(RENDER_FADE * sr))
    if len(r) > 2 * edge:
        r[:edge] *= np.linspace(0, 1, edge)
        r[-edge:] *= np.linspace(1, 0, edge)
    return r


def _over_silence(x: np.ndarray, sr: int, placed: list) -> np.ndarray:
    """An unseparated recording with several lines: the original fades out over FADE into each dubbed stretch (the
    line and its render, whichever is longer) and back in after it, and every render is added whole, so a Russian
    line running into the next keeps its tail."""
    end = max([len(x)] + [a + len(r) for _, a, _, r in placed])
    track = _pad(np.asarray(x, np.float32), end)
    w = np.ones(end, np.float32)
    fade = max(1, int(FADE * sr))
    for _, a, b, r in placed:
        lo, hi = a, max(b, a + len(r))
        w[lo:hi] = 0.0
        head = np.arange(max(0, lo - fade), lo)
        w[head] = np.minimum(w[head], 1 - (head - (lo - fade)) / fade)
        tail = np.arange(hi, min(end, hi + fade))
        w[tail] = np.minimum(w[tail], (tail - hi + 1) / fade)
    track *= w[:, None]
    for _, a, _, r in placed:
        r = _faded(r, sr)
        track[a:a + len(r)] += r[:, None]
    return track


def _track(project: Project, sid: str) -> tuple[np.ndarray, int, list, np.ndarray | None]:
    """The source's audio with every voiced line's render in its place (rendering voiced lines that lack one).

    A separated source keeps its background under the Russian lines; an unseparated one with several lines fades its
    original around them and keeps overlapping tails; a one-line source is mixed exactly as before plan 5.
    @returns the track, its rate, the placed renders and the background track (None without separation).
    """
    x, sr = media.decode(source_audio_path(project, sid))
    placed = _renders(project, sid, sr)
    separation = project.source(sid).get("separation") or {}
    background = project.root / "sources" / sid / "background.wav"
    if separation.get("used") and background.is_file():
        back, _ = soundfile.read(background, dtype="float32", always_2d=True)
        return _over_background(x, back, sr, placed), sr, placed, back
    if len(project.line_ids(source=sid)) > 1:
        return _over_silence(x, sr, placed), sr, placed, None
    track = x.copy()
    for _, a, b, r in placed:
        if a + len(r) > len(track):
            track = np.concatenate([track, np.zeros((a + len(r) - len(track), track.shape[1]), np.float32)])
        track[a:b] = 0.0
        track[a:a + len(r)] = r[:, None]
    return track, sr, placed, None


def _stems(folder: Path, sid: str, track: np.ndarray, sr: int, placed: list, back: np.ndarray | None) -> dict:
    """The Russian voices alone and the background alone, as long as the track."""
    voice = np.zeros_like(track)
    for _, a, _, r in placed:
        voice[a:a + len(r)] += r[:, None]
    out = {"voice": str(folder / f"{sid}-ru-voice.wav"), "background": None, "note": None}
    soundfile.write(out["voice"], voice, sr, subtype="PCM_16")
    if back is None:
        out["note"] = "фон не отделялся: у источника нет дорожки фона"
    else:
        out["background"] = str(folder / f"{sid}-background.wav")
        soundfile.write(out["background"], _pad(back[:, :track.shape[1]], len(track))[:len(track)], sr,
                        subtype="PCM_16")
    return out


def export_source(project: Project, sid: str, fmt: str | None = None, out_dir: Path | None = None,
                  keep_original: bool = False, compare: bool = False, stems: bool = False) -> dict:
    """Write a source with its Russian lines: same format as the original unless fmt names another.

    Files are named by the source id (unique in the project), so X.wav and X.csmp never overwrite each other.
    @param {bool} compare: also write «original, pause, Russian» for listening (off by default).
    @param {bool} stems: also write the Russian voices and the background apart.
    @returns {"source", "file", "compare", "lines", "overlaps", "stems"}; compare and stems are None when not
    written.
    """
    meta = project.source(sid)
    original = next((project.root / "sources" / sid).glob("original.*"))
    fmt = fmt or project.config["output"]["format"]
    ext = original.suffix.lower() if fmt in (None, "same") else "." + str(fmt).lower().lstrip(".")
    folder = Path(out_dir) if out_dir else project.root / "out"
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{sid}-ru{ext}"
    track, sr, placed, back = _track(project, sid)
    if meta["kind"] == "video" and ext == original.suffix.lower():
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "ru.wav"
            soundfile.write(wav, track, sr, subtype="PCM_16")
            media.replace_audio(original, wav, out, keep_original=keep_original)
    else:
        template = original if ext == ".csmp" and original.suffix.lower() == ".csmp" else None
        media.encode(track, sr, out, template=template)
    compare_path = None
    if compare:
        x, _ = media.decode(source_audio_path(project, sid))
        compare_path = folder / f"{sid}.compare.wav"
        soundfile.write(compare_path, np.concatenate([x.mean(axis=1), np.zeros(int(COMPARE_GAP * sr)),
                                                      track.mean(axis=1)]), sr, subtype="PCM_16")
    return {"source": sid, "file": str(out), "compare": str(compare_path) if compare_path else None,
            "lines": [p[0] for p in placed], "overlaps": _overlaps(project, sid, placed, sr),
            "stems": _stems(folder, sid, track, sr, placed, back) if stems else None}


def approve(project: Project, line_id: str) -> dict:
    """Mark a voiced line as accepted by the user."""
    line = project.line(line_id)
    if line["status"] != str(Stage.VOICED):
        raise RevoiceError(f"Принять можно только озвученную реплику, а {line_id} — «{line['status']}»")
    project.record(line, "status", line["status"], str(Stage.APPROVED))
    line["status"] = str(Stage.APPROVED)
    project.save_line(line)
    return {"line": line_id, "status": line["status"]}
