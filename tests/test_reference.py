"""Voice references with their text: the character's samples joined, or the line's own stretch of the original."""
import numpy as np
import pytest
import soundfile

from conftest import FIX, SAMPLES, make_tone
from revoice import ops
from revoice.errors import RevoiceError
from revoice.library import Library
from revoice.project import Project
from revoice.reference import MAX_REF_SECONDS, reference_for

LINE = f"{SAMPLES[0]}-01"


@pytest.fixture
def proj(tmp_path):
    """A project with the first game sample."""
    p = Project.init(tmp_path / "proj", library=Library(tmp_path / "lib"))
    p.add_file(FIX / f"{SAMPLES[0]}.csmp")
    return p


def _character(proj, tmp_path, lengths):
    """A connected character with tone samples of the given lengths, texts «s0», «s1», …; assigned to LINE."""
    cid = proj.library.create_character("Голос")
    for i, sec in enumerate(lengths):
        proj.library.add_reference(cid, make_tone(tmp_path / f"r{i}.wav", seconds=sec, rate=11025), source=f"r{i}",
                                   text=f"s{i}")
    proj.connect(characters=[cid])
    proj.assign_character(LINE, cid)
    return cid


def test_character_reference_concatenates(proj, tmp_path):
    """Two 1 s samples become one ~2.3 s reference with both texts."""
    _character(proj, tmp_path, [1.0, 1.0])
    path, text = reference_for(proj, proj.line(LINE))
    assert soundfile.info(path).duration == pytest.approx(2.3, abs=0.02) and text == "s0 s1"


def test_character_reference_caps_length(proj, tmp_path):
    """Five 4 s samples are capped to whole samples within the 10 s cap."""
    _character(proj, tmp_path, [4.0] * 5)
    path, text = reference_for(proj, proj.line(LINE))
    duration = soundfile.info(path).duration
    assert duration == pytest.approx(8.3, abs=0.02) and duration <= MAX_REF_SECONDS
    assert text == "s0 s1"


def test_character_reference_cache_rebuilt(proj, tmp_path):
    """Adding a sample rebuilds the cached reference."""
    cid = _character(proj, tmp_path, [1.0])
    first = soundfile.info(reference_for(proj, proj.line(LINE))[0]).duration
    proj.library.add_reference(cid, make_tone(tmp_path / "x.wav", seconds=1.0, rate=11025), source="x", text="x")
    assert soundfile.info(reference_for(proj, proj.line(LINE))[0]).duration > first + 1.0


def test_reference_falls_back_to_own_line(proj):
    """Without a character the line's own stretch of the original and its text are used."""
    proj.set_text(LINE, "Don't let them flag us")
    path, text = reference_for(proj, proj.line(LINE))
    x, sr = soundfile.read(path)
    assert sr == 11025 and len(x) / sr == pytest.approx(1.868, abs=0.001) and text == "Don't let them flag us"


def test_reference_needs_text(proj):
    """No text for the reference is a readable error."""
    with pytest.raises(RevoiceError, match="текст"):
        reference_for(proj, proj.line(LINE))


def test_character_ref_stores_text(tmp_path):
    """Taking a line as a sample stores its text; without text it is refused."""
    proj = str(tmp_path / "proj")
    ops.init(proj)
    ops.add(proj, [str(FIX / f"{SAMPLES[0]}.csmp")])
    cid = ops.character_create("Голос")["character"]
    with pytest.raises(RevoiceError, match="текст"):
        ops.character_ref(cid, proj, LINE)
    ops.text_set(proj, LINE, "Hello there")
    ops.character_ref(cid, proj, LINE)
    assert Library(tmp_path / "user-lib").character(cid)["refs"][0]["text"] == "Hello there"


# --- review fixes ---------------------------------------------------------------------------------------------


def test_first_sample_over_cap_is_cut(proj, tmp_path):
    """A sample longer than the cap is never passed to F5: it is skipped and the line's own stretch is used."""
    _character(proj, tmp_path, [14.0])
    proj.set_text(LINE, "Don't let them flag us")
    path, text = reference_for(proj, proj.line(LINE))
    assert text == "Don't let them flag us"
    assert soundfile.info(path).duration <= MAX_REF_SECONDS + 0.01


def test_reference_cap_is_ten_seconds():
    """F5 clips references over ~12 s, so the cap stays below that."""
    assert MAX_REF_SECONDS <= 10.0


def test_own_line_reference_capped_at_word(tmp_path):
    """A long own line is cut at a word boundary within the cap, with its text trimmed to those words."""
    p = Project.init(tmp_path / "proj", library=Library(tmp_path / "lib"))
    p.add_file(make_tone(tmp_path / "long.wav", seconds=20.0, rate=16000))
    line = p.line("long-01")
    line["text"]["asr"] = " ".join(f"w{i}" for i in range(20))
    line["words"] = [[f"w{i}", float(i), float(i) + 0.8] for i in range(20)]
    p.save_line(line)
    path, text = reference_for(p, p.line("long-01"))
    assert soundfile.info(path).duration <= MAX_REF_SECONDS + 0.01 and text == " ".join(f"w{i}" for i in range(10))


def test_line_with_character_uses_the_character_samples(tmp_path):
    """Every line of a character, long or short, is voiced from the same joined samples, so the voice does not change
    from line to line (on a film one character's voice was heard changing when lines used their own stretch)."""
    p = Project.init(tmp_path / "proj", library=Library(tmp_path / "lib"))
    line = p.add_file(make_tone(tmp_path / "long.wav", seconds=3.0, rate=11025))[0]
    p.set_text(line, "a long line")
    cid = p.library.create_character("Голос")
    p.library.add_reference(cid, make_tone(tmp_path / "r.wav", seconds=1.0, rate=11025), source="r", text="sample")
    p.connect(characters=[cid])
    p.assign_character(line, cid)
    path, text = reference_for(p, p.line(line))
    assert path.name == "ref_cache.wav" and text == "sample"


def test_short_line_falls_back_to_character_samples(proj, tmp_path):
    """A line under 2 s with a character that has samples uses the samples (F5 copies a voice badly from less)."""
    _character(proj, tmp_path, [1.0])
    path, text = reference_for(proj, proj.line(LINE))
    assert path.name == "ref_cache.wav" and text == "s0"
