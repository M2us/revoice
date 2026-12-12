"""Markup with the real models (slow): F5 still gives the golden take, word boundaries are precise enough to put
pauses between all words, and a marked game line goes through to export."""
from pathlib import Path

import numpy as np
import pytest
import soundfile

from conftest import GAME, GAME_LINE, needs_game
from revoice import engines, ops
from revoice.analysis import cer
from revoice.library import Library
from revoice.project import Project
from revoice.reference import reference_for
from revoice.settings import active_models, load_settings
from revoice.yamlio import load_yaml

GOLD = GAME / "golden81"
NAME = GAME_LINE
LINE = f"{NAME}-01"
TEXT = "Не д+айте им зайт+и с фл+анга! Держ+ать стр+ой!"


def _project(tmp_path, translation: str) -> str:
    """A project with the reference game line, its text and a translation."""
    p = str(tmp_path / "proj")
    ops.init(p)
    ops.add(p, [str(GAME / f"{NAME}.csmp")])
    ops.text_set(p, LINE, "Don't let them flank us! Keep it tight!")
    ops.translate(p, LINE, translation)
    return p


def _chosen_meta(p: str) -> dict:
    """YAML of the chosen take."""
    take = ops.status(p)["lines"][0]
    n = ops.takes(p, LINE)["chosen"]
    return load_yaml(Path(p) / "lines" / take["line"] / "takes" / f"{n}.yaml")


@pytest.mark.slow
@needs_game
def test_f5_reproduces_golden_raw(tmp_path):
    """The real F5 at seed 2 still gives the golden raw output (within 1e-3)."""
    meta = load_yaml(GOLD / "meta.yaml")
    proj = Project.init(tmp_path / "p", library=Library(tmp_path / "lib"))
    proj.add_file(GAME / f"{NAME}.csmp")
    proj.set_text(LINE, str(meta["source_text"]))
    ref, ref_text = reference_for(proj, proj.line(LINE))
    raw, _ = engines.get(active_models(load_settings())["tts"]).synthesize(str(meta["text"]), ref, ref_text,
                                                                           seed=int(meta["seed"]))
    gold, _ = soundfile.read(GOLD / "raw.wav", dtype="float32")
    assert raw.shape == gold.shape and np.allclose(raw, gold, atol=1e-3)


@pytest.mark.slow
@needs_game
def test_pauses_at_every_boundary_keep_the_words(tmp_path):
    """300 ms between every two words cuts no syllable: Whisper still hears the whole text."""
    p = _project(tmp_path, TEXT)
    ops.voice(p, [LINE], takes=2)
    words = TEXT.split()
    r = ops.translate(p, LINE, " [пауза 300мс] ".join(words))
    assert "performed" in r and all(m["applied"] for m in _chosen_meta(p)["marks"])
    y, sr = soundfile.read(Path(p) / "lines" / LINE / "takes" / f"{r['performed']['take']}.wav", dtype="float32")
    heard = engines.get(active_models(load_settings())["asr"]).transcribe(y, sr, language="ru")
    print("HEARD", heard.text)
    assert cer(TEXT, heard.text) <= 0.10


@pytest.mark.slow
@needs_game
def test_marked_line_end_to_end(tmp_path):
    """A marked game line is voiced with every mark applied and exported."""
    p = _project(tmp_path, "Не д+айте им зайт+и с *фл+анга*! Держ+ать стр+ой! ↘")
    r = ops.voice(p, takes=2)
    assert r["failed"] == [] and all(m["applied"] for m in _chosen_meta(p)["marks"])
    assert ops.export(p)["failed"] == []
