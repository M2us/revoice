"""Voice references for synthesis: a recording and the text it says.

A line with a character uses the character's samples joined with 0.3 s gaps (whole samples, at most
MAX_REF_SECONDS; samples without text or longer than the cap are skipped), cached per character, so its voice is the
same in every line. Otherwise the line's own stretch of its voice is the reference, cut at a word boundary when it is
longer than the cap. F5 clips
references over ~12 s and then speaks the leftover reference text, so the cap stays at 10 s.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile

from revoice import media
from revoice.errors import RevoiceError
from revoice.project import Project
from revoice.sound import resample
from revoice.yamlio import load_yaml, save_yaml

MAX_REF_SECONDS = 10.0
GAP = 0.3


def source_audio_path(project: Project, sid: str) -> Path:
    """The audio file of a source: the extracted track for video, else the original file."""
    folder = project.root / "sources" / sid
    if (folder / "audio.wav").is_file():
        return folder / "audio.wav"
    return next(folder.glob("original.*"))


def source_voice_path(project: Project, sid: str) -> Path:
    """Where a source's voice is read from: its separated voice track when the separation is in use, else the
    source's audio (as before plan 5)."""
    separation = project.source(sid).get("separation") or {}
    vocals = project.root / "sources" / sid / "vocals.wav"
    if separation.get("used") and vocals.is_file():
        return vocals
    return source_audio_path(project, sid)


def line_audio(project: Project, line) -> tuple[np.ndarray, int]:
    """Mono samples of a line's stretch of its source's voice and their rate."""
    x, sr = media.decode(source_voice_path(project, str(line["source"])))
    a, b = int(round(float(line["start"]) * sr)), int(round(float(line["end"]) * sr))
    return x[a:b].mean(axis=1), sr


def _line_text(line) -> str:
    """Corrected or recognised text of a line; RevoiceError without one."""
    text = line["text"]["edited"] or line["text"]["asr"]
    if not text:
        raise RevoiceError(f"У реплики {line['id']} нет текста для образца: сначала распознайте или задайте текст")
    return str(text)


def _character_reference(project: Project, character_id: str) -> tuple[Path, str] | None:
    """The joined, cached reference of a character, or None when no sample has text."""
    folder = project.library.character_dir(character_id)
    refs = [r for r in project.library.character(character_id)["refs"]
            if r.get("text") and soundfile.info(folder / r["file"]).duration <= MAX_REF_SECONDS]
    if not refs:
        return None
    key = hashlib.sha256(json.dumps([[r["file"], r["text"]] for r in refs], ensure_ascii=False).encode()).hexdigest()
    wav, meta = folder / "ref_cache.wav", folder / "ref_cache.yaml"
    if wav.is_file() and meta.is_file() and load_yaml(meta).get("key") == key:
        return wav, str(load_yaml(meta)["text"])
    parts, texts, rate, total = [], [], None, 0.0
    for r in refs:
        x, sr = soundfile.read(folder / r["file"], dtype="float32", always_2d=True)
        rate = rate or sr
        y = resample(x, sr, rate)
        extra = len(y) / rate + (GAP if parts else 0.0)
        if parts and total + extra > MAX_REF_SECONDS:
            break
        if parts:
            parts.append(np.zeros(int(GAP * rate)))
        parts.append(y)
        texts.append(str(r["text"]))
        total += extra
    soundfile.write(wav, np.concatenate(parts), rate, subtype="PCM_16")
    save_yaml(meta, {"key": key, "text": " ".join(texts)})
    return wav, " ".join(texts)


def reference_for(project: Project, line) -> tuple[Path, str]:
    """Reference recording and its text for voicing a line: its character's joined samples when there are any, so
    every line of a character has the same voice (with each line's own stretch a film character's voice was heard
    changing from line to line), else the line's own stretch."""
    if line["character"]:
        found = _character_reference(project, str(line["character"]))
        if found is not None:
            return found
    text = _line_text(line)
    x, sr = line_audio(project, line)
    if len(x) / sr > MAX_REF_SECONDS:
        words = [w for w in (line.get("words") or []) if float(w[2]) <= MAX_REF_SECONDS]
        if not words:
            raise RevoiceError(f"Реплика {line['id']} длиннее {MAX_REF_SECONDS:.0f} с: распознайте её "
                               f"(revoice transcribe), чтобы взять образец по границе слова")
        x = x[:int(round(float(words[-1][2]) * sr))]
        text = " ".join(str(w[0]) for w in words)
    path = project.root / "lines" / str(line["id"]) / "ref.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(path, x, sr, subtype="PCM_16")
    return path, text
