"""Listening set for plan 3 (run by hand, real models): every markup operation on the reference game line.

The line is voiced with two takes and take 2 is chosen by hand (seed 2, the delivery of the approved take 81); each
variant is then a markup-only edit performed on that take and rendered with the radio sound. One more file shows a
take chosen by the program among five for an emphasised word, and a question without and with ↗ (the arrow
adds the rise on top of what F5 already does in a question), plus the whole-line whisper before the radio chain.
Results go to the listening folder (OUT) next to the
original; no compare files. Projects and the library live in spike/, never in the user's own library.
"""
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile

ROOT = Path(__file__).resolve().parent.parent
SPIKE = ROOT / "spike"
os.environ["REVOICE_LIBRARY"] = str(SPIKE / "demo-library")
os.environ["REVOICE_CONFIG"] = str(SPIKE / "demo-settings.yaml")

from revoice import ops  # noqa: E402
from revoice.prosody import f0_track  # noqa: E402

NAME = "7A192FBEAD68E36D"
LINE = f"{NAME}-01"
SOURCE_TEXT = "Don't let them flank us! Keep it tight!"
TEXT = "Не д+айте им зайт+и с фл+анга! Держ+ать стр+ой!"
OUT = SPIKE / "слушать-разметка"
VARIANTS = [
    ("02_пауза", "Не д+айте им зайт+и с фл+анга! [пауза 500мс] Держ+ать стр+ой!"),
    ("03_вдох", "Не д+айте им зайт+и с фл+анга! [вдох] Держ+ать стр+ой!"),
    ("04_выделение", "Не д+айте им зайт+и с *фл+анга*! Держ+ать стр+ой!"),
    ("05_быстрее", "{быстрее 20%: Не д+айте им зайт+и с фл+анга!} Держ+ать стр+ой!"),
    ("06_медленнее", "Не д+айте им зайт+и с фл+анга! {медленнее 20%: Держ+ать стр+ой!}"),
    ("07_громче", "Не д+айте им зайт+и с фл+анга! {громче: Держ+ать стр+ой!}"),
    ("08_тише", "{тише: Не д+айте им зайт+и с фл+анга!} Держ+ать стр+ой!"),
    ("09_выше", "Не д+айте им зайт+и с фл+анга! {выше 3: Держ+ать стр+ой!}"),
    ("10_ниже", "{ниже 3: Не д+айте им} зайт+и с фл+анга! Держ+ать стр+ой!"),
    ("11_шёпот", "{шёпот: Не д+айте им зайт+и с фл+анга!} Держ+ать стр+ой!"),
    ("12_в-шёпот", "{в шёпот: Не д+айте им зайт+и с фл+анга! Держ+ать стр+ой!}"),
    ("13_подъём", "Не д+айте им зайт+и с фл+анга! Держ+ать стр+ой! ↗"),
    ("14_спад", "Не д+айте им зайт+и с фл+анга! Держ+ать стр+ой! ↘"),
    ("15_устало", TEXT + "\n@настроение: устало"),
    ("16_тревожно", TEXT + "\n@настроение: тревожно"),
    ("18_шёпот-вся-реплика", "{шёпот: Не д+айте им зайт+и с фл+анга! Держ+ать стр+ой!}"),
]
QUESTION = "Не д+айте им зайт+и с фл+анга! Держ+ать стр+ой?"


def project(name: str, translation: str) -> str:
    """A fresh project in spike/ with the reference line, its text and a translation."""
    path = SPIKE / name
    shutil.rmtree(path, ignore_errors=True)
    ops.init(str(path))
    ops.add(str(path), [str(ROOT / "tests" / "fixtures" / "game" / f"{NAME}.csmp")])
    ops.text_set(str(path), LINE, SOURCE_TEXT)
    ops.translate(str(path), LINE, translation)
    return str(path)


def keep(p: str, name: str) -> Path:
    """Render the line and copy the result into the listening folder."""
    ops.render(p, [LINE])
    out = OUT / f"{name}.wav"
    shutil.copy2(Path(p) / "lines" / LINE / "render" / "final.wav", out)
    return out


def describe(path: Path) -> str:
    """Length, longest silence and share of voiced frames, to check the files without listening."""
    y, sr = soundfile.read(path, dtype="float32")
    hop = int(0.005 * sr)
    e = np.sqrt((y[:len(y) // hop * hop].reshape(-1, hop) ** 2).mean(1)) + 1e-12
    quiet = e < e.max() * 10 ** (-40 / 20)
    longest, run = 0, 0
    for q in quiet[10:-10]:
        run = run + 1 if q else 0
        longest = max(longest, run)
    _, f0 = f0_track(y, sr)
    half = f0[:len(f0) // 2]
    return (f"{path.name}: {len(y) / sr:.2f} с, самая длинная тишина {longest * hop / sr:.2f} с, "
            f"голос в первой половине {(half > 0).mean():.0%}")


def main() -> bool:
    """Write the whole listening set and print a short description of every file."""
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    shutil.copy2(ROOT / "tests" / "fixtures" / "game" / f"{NAME}.wav", OUT / "00_оригинал.wav")
    p = project("demo-markup", TEXT)
    ops.voice(p, [LINE], takes=2)
    ops.choose(p, LINE, 2)
    files = [OUT / "00_оригинал.wav", keep(p, "01_без-разметки")]
    for name, text in VARIANTS:
        r = ops.translate(p, LINE, text)
        if "performed" not in r or r["performed"]["take"] != 2:
            raise SystemExit(f"{name}: разметка не исполнена на дубле 2: {r}")
        files.append(keep(p, name))
        if name == "18_шёпот-вся-реплика":
            files.append(OUT / "18б_шёпот-без-рации.wav")
            shutil.copy2(Path(p) / "lines" / LINE / "takes" / "2.wav", files[-1])
    auto = project("demo-markup-auto", VARIANTS[2][1])
    ops.voice(auto, [LINE], takes=5)
    files.append(keep(auto, "17_выделение_выбор-дубля"))
    question = project("demo-markup-question", QUESTION)
    ops.voice(question, [LINE], takes=2)
    ops.choose(question, LINE, 2)
    files.append(keep(question, "19_вопрос"))
    ops.translate(question, LINE, QUESTION + " ↗")
    files.append(keep(question, "20_вопрос_подъём"))
    for f in files:
        print(describe(f))
    return True


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "tests"))
    main()
