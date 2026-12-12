"""Build the test scene (run by hand on a Mac): an English dialogue in macOS `say` voices with two game radio lines,
over synthesised music and two sound effects, with the truth of who says what and when.

Writes tests/fixtures/scene/: scene.wav (the mix), voice.wav and background.wav (its parts), truth.yaml. Mono,
22050 Hz, 16-bit. Everything but the `say` voices is generated from a fixed seed.
"""
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile
from scipy import signal

from revoice import media
from revoice.sound import resample, speech_rms
from revoice.yamlio import save_yaml

HERE = Path(__file__).parent
OUT = HERE / "fixtures" / "scene"
SR = 22050
PREFERRED = ["Daniel", "Fred", "Samantha", "Karen", "Moira", "Rishi", "Tessa", "Albert"]
SPEECH_DBFS = -20.0
BACKGROUND_DB = -12.0
# (speaker slot or radio file, text or None, pause after in seconds)
SCRIPT = [
    (0, "Captain, the reactor is losing pressure.", 0.9),
    (1, "How much time do we have?", 0.6),
    (0, "Ten minutes. Maybe less.", 1.2),
    (2, "Hey!", 0.3),
    (2, "Over here, the hatch is open.", 1.0),
    ("5D52CB0C4F705B2B", None, 0.8),
    (1, "Seal the corridor behind us and keep moving.", 2.0),
    (0, "The door won't hold for long.", 0.2),
    (1, "It doesn't have to.", 1.1),
    ("7A192FBEAD68E36D", None, 0.9),
    (2, "Everyone stay together. We go on my signal.", 0.7),
    (0, "Ready when you are.", 0.5),
]
RADIO_TEXT = {"5D52CB0C4F705B2B": None, "7A192FBEAD68E36D": "Don't let them flank us! Keep it tight!"}


def voices() -> list[str]:
    """Three installed English `say` voices, the preferred ones first."""
    out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, check=True).stdout
    names = [m.group(1) for m in re.finditer(r"^(\S+)\s+en_\w+", out, re.M)]
    picked = [v for v in PREFERRED if v in names]
    if len(picked) < 3:
        raise SystemExit(f"Нужно три английских голоса say, есть: {picked}")
    return picked[:3]


def speak(voice: str, text: str) -> np.ndarray:
    """One phrase in a `say` voice at SR, edge silence trimmed, at SPEECH_DBFS speech level."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "phrase.aiff"
        subprocess.run(["say", "-v", voice, "-o", str(path), text], check=True)
        x, sr = media.decode(path)
    return level(trim(resample(x.mean(axis=1), sr, SR)))


def radio(name: str) -> np.ndarray:
    """A game radio line at SR and SPEECH_DBFS speech level."""
    x, sr = media.decode(HERE / "fixtures" / "game" / f"{name}.wav")
    return level(trim(resample(x.mean(axis=1), sr, SR)))


def trim(x: np.ndarray) -> np.ndarray:
    """Samples without the quiet (−45 dB) lead-in and tail."""
    loud = np.flatnonzero(np.abs(x) > np.abs(x).max() * 10 ** (-45 / 20))
    return x[loud[0]:loud[-1] + 1] if len(loud) else x


def level(x: np.ndarray) -> np.ndarray:
    """Samples scaled to SPEECH_DBFS speech level."""
    return x * (10 ** (SPEECH_DBFS / 20) / max(speech_rms(x), 1e-9))


def music(n: int, rng: np.random.Generator) -> np.ndarray:
    """Am–F–C–G pads, a bass line, kick and hi-hat at 100 bpm, two seconds a chord."""
    t = np.arange(n) / SR
    chords = [(220.0, 261.6, 329.6), (174.6, 220.0, 261.6), (130.8, 164.8, 196.0), (196.0, 246.9, 293.7)]
    y = np.zeros(n)
    for i, start in enumerate(range(0, n, 2 * SR)):
        seg = slice(start, min(n, start + 2 * SR))
        notes = chords[i % 4]
        y[seg] += sum(signal.sawtooth(2 * np.pi * f * t[seg]) for f in notes) / 3
        y[seg] += 1.5 * np.sin(2 * np.pi * notes[0] / 2 * t[seg])
    y = signal.sosfilt(signal.butter(2, 1500, fs=SR, output="sos"), y)
    beat = int(SR * 60 / 100)
    for k in range(0, n, beat):
        m = min(int(0.25 * SR), n - k)
        tt = np.arange(m) / SR
        y[k:k + m] += 2.0 * np.sin(2 * np.pi * (50 + 70 * np.exp(-tt * 30)) * tt) * np.exp(-tt * 12)
        h = min(int(0.05 * SR), n - k - beat // 2)
        if h > 0:
            hat = signal.sosfilt(signal.butter(2, 6000, "high", fs=SR, output="sos"), rng.standard_normal(h))
            y[k + beat // 2:k + beat // 2 + h] += 0.6 * hat * np.exp(-np.arange(h) / SR * 60)
    return y


def effects(n: int, rng: np.random.Generator, at: list[float]) -> np.ndarray:
    """A door slam and a whoosh at the given seconds."""
    y = np.zeros(n)
    a, b = int(at[0] * SR), int(at[1] * SR)
    slam = signal.sosfilt(signal.butter(2, 400, fs=SR, output="sos"), rng.standard_normal(int(0.4 * SR)))
    y[a:a + len(slam)] += 6 * slam * np.exp(-np.arange(len(slam)) / SR * 14)
    m = int(1.2 * SR)
    noise = rng.standard_normal(m)
    sweep = signal.sosfilt(signal.butter(2, [800, 4000], "band", fs=SR, output="sos"), noise)
    y[b:b + m] += 2 * sweep * np.sin(np.linspace(0, np.pi, m)) ** 2
    return y


def main() -> bool:
    """Speak the script, lay it over the music and write the scene with its truth."""
    rng = np.random.default_rng(5)
    names = voices()
    parts, lines, cursor = [], [], 1.0
    for who, text, pause in SCRIPT:
        x = radio(who) if isinstance(who, str) else speak(names[who], text)
        speaker = "radio" if isinstance(who, str) else names[who]
        said = RADIO_TEXT.get(who) if isinstance(who, str) else text
        lines.append({"start": round(cursor, 3), "end": round(cursor + len(x) / SR, 3), "speaker": speaker,
                      "text": said})
        parts.append((int(cursor * SR), x))
        cursor += len(x) / SR + pause
    n = int((cursor + 1.0) * SR)
    voice = np.zeros(n)
    for start, x in parts:
        voice[start:start + len(x)] += x
    back = music(n, rng) + effects(n, rng, [lines[6]["end"] + 0.6, lines[9]["end"] + 0.3])
    back *= speech_rms(voice) * 10 ** (BACKGROUND_DB / 20) / max(float(np.sqrt(np.mean(back ** 2))), 1e-9)
    peak = max(np.abs(voice + back).max(), 1e-9)
    scale = 0.9 / peak if peak > 0.9 else 1.0
    voice, back = voice * scale, back * scale
    voice16 = np.round(voice * 32767) / 32767
    back16 = np.round(back * 32767) / 32767
    OUT.mkdir(parents=True, exist_ok=True)
    soundfile.write(OUT / "voice.wav", voice16, SR, subtype="PCM_16")
    soundfile.write(OUT / "background.wav", back16, SR, subtype="PCM_16")
    soundfile.write(OUT / "scene.wav", np.clip(voice16 + back16, -1, 32767 / 32768), SR, subtype="PCM_16")
    save_yaml(OUT / "truth.yaml", {"sr": SR, "duration": round(n / SR, 3), "speakers": names[:3] + ["radio"],
                                    "lines": lines})
    print(f"scene: {n / SR:.1f} s, {len(lines)} phrases, voices {', '.join(names[:3])} + radio")
    return True


if __name__ == "__main__":
    main()
