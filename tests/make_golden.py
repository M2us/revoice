"""Write the reference of take 81 as main voices it, for the regression check of plan 3 (run by hand, real F5).

Saves tests/fixtures/game/golden81/ (local, never committed): raw.wav (F5 output, float), take.wav (pauses trimmed and sped up as voicing does),
render.wav (the take brought to the line's radio sound) and meta.yaml. The fitting repeats voicing's recipe with the
sound helpers directly, so the script keeps working after voice.py changes; on main it is also checked against
voice_line itself.
"""
import tempfile
from pathlib import Path

import numpy as np
import soundfile

from revoice import engines
from revoice.brief import apply_translation
from revoice.library import Library
from revoice.project import Project
from revoice.reference import line_audio, reference_for
from revoice.settings import active_models, load_settings
from revoice.sound import MAX_STRETCH, match_sound, time_stretch, trim_pauses
from revoice.stress import add_stress
from revoice.text import plain_text
from revoice.yamlio import save_yaml

HERE = Path(__file__).parent
NAME = "7A192FBEAD68E36D"
LINE = f"{NAME}-01"
SOURCE_TEXT = "Don't let them flank us! Keep it tight!"
TRANSLATION = "Не д+айте им зайт+и с фл+анга! Держ+ать стр+ой!"
SEED = 2
TOLERANCE = 1.02
OUT = HERE / "fixtures" / "game" / "golden81"


class FixedTTS:
    """Gives back one recorded F5 output whatever it is asked."""

    def __init__(self, raw: np.ndarray, sr: int) -> None:
        """Keep the samples."""
        self.raw, self.sr = raw, sr

    def synthesize(self, text, ref_audio, ref_text, seed, duration=None) -> tuple[np.ndarray, int]:
        """The recorded samples."""
        return self.raw.copy(), self.sr


def fit(raw: np.ndarray, sr: int, target: float) -> tuple[np.ndarray, float]:
    """Voicing's length fitting: pauses trimmed, then sped up by at most 1 + MAX_STRETCH when over the target.

    @returns float32 samples and the speed-up factor.
    """
    y = trim_pauses(raw, sr)
    length = len(y) / sr
    factor = 1.0
    if length > target * TOLERANCE:
        factor = min(1 + MAX_STRETCH, length / target)
        y = time_stretch(y, sr, factor)
    return np.asarray(y, np.float32), factor


def check_against_voice_line(project: Project, raw: np.ndarray, sr: int, take: Path) -> bool:
    """On main: voice_line with the recorded F5 output must write the same take; False when voice_line is gone."""
    try:
        from revoice.voice import voice_line
    except ImportError:
        return False
    from fakes import FakeAccentizer, FakeASR, FakeEncoder
    models = active_models(load_settings())
    engines.override(models["tts"], FixedTTS(raw, sr))
    engines.override(models["asr"], FakeASR(text=plain_text(TRANSLATION)))
    engines.override(models["stress"], FakeAccentizer())
    engines.override("ecapa", FakeEncoder())
    try:
        voice_line(project, LINE, takes=1)
    finally:
        engines.reset()
    written, _ = soundfile.read(project.root / "lines" / LINE / "takes" / "1.wav", dtype="int16")
    expected, _ = soundfile.read(take, dtype="int16")
    if not np.array_equal(written, expected):
        raise SystemExit("voice_line wrote a different take than the reference: the recipe in fit() is off")
    return True


def main() -> bool:
    """Synthesise take 81 with the real models and write the reference files."""
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        project = Project.init(Path(tmp) / "proj", library=Library(Path(tmp) / "lib"))
        project.add_file(HERE / "fixtures" / "game" / f"{NAME}.csmp")
        project.set_text(LINE, SOURCE_TEXT)
        apply_translation(project, LINE, TRANSLATION)
        line = project.line(LINE)
        ref, ref_text = reference_for(project, line)
        models = active_models(load_settings())
        text = add_stress(plain_text(TRANSLATION, keep_stress=True), engines.get(models["stress"]))
        raw, sr = engines.get(models["tts"]).synthesize(text, ref, ref_text, seed=SEED)
        target = float(line["end"]) - float(line["start"])
        take, factor = fit(raw, sr, target)
        soundfile.write(OUT / "raw.wav", raw, sr, subtype="FLOAT")
        soundfile.write(OUT / "take.wav", take, sr, subtype="PCM_16")
        x, _ = soundfile.read(OUT / "take.wav", dtype="float32")
        orig, orig_sr = line_audio(project, line)
        soundfile.write(OUT / "render.wav", match_sound(x, sr, orig, orig_sr), orig_sr, subtype="PCM_16")
        save_yaml(OUT / "meta.yaml", {"line": LINE, "source_text": SOURCE_TEXT, "translation": TRANSLATION,
                                      "text": text, "seed": SEED, "target": round(target, 6),
                                      "factor": round(factor, 6), "sr": sr, "model": models["tts"]})
        checked = check_against_voice_line(project, raw, sr, OUT / "take.wav")
    print(f"golden81: take {len(take) / sr:.3f} s, factor {factor:.4f}, checked against voice_line: {checked}")
    return True


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(HERE))
    main()
