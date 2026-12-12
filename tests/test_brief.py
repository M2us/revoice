"""Translation brief for the agent and storing its translation with checks."""
from pathlib import Path

import pytest

from conftest import FIX, SAMPLES
from revoice.brief import apply_translation, translation_brief
from revoice.errors import RevoiceError
from revoice.glossary import GlossaryEntry
from revoice.library import Library
from revoice.project import Project
from revoice.yamlio import save_yaml

LINE = f"{SAMPLES[0]}-01"


@pytest.fixture
def proj(tmp_path):
    """A project with the first game sample and its text set."""
    lib = Library(tmp_path / "lib")
    p = Project.init(tmp_path / "proj", library=lib)
    p.add_file(FIX / f"{SAMPLES[0]}.csmp")
    p.set_text(LINE, "Hello, this is me")
    return p


def _extra_line(p, num, text, start):
    """Write another line of the same source directly (splitting comes in a later plan)."""
    line = p.line(LINE)
    line["id"] = f"{SAMPLES[0]}-{num:02d}"
    line["start"], line["end"] = start, start + 0.5
    line["text"] = {"asr": None, "edited": text}
    line["history"] = []
    save_yaml(p.root / "lines" / line["id"] / "line.yaml", line)
    return line["id"]


def test_brief_length_for_sample(proj):
    """The brief gives the original length and a syllable target at 6 per second."""
    b = translation_brief(proj, LINE)
    assert b["line"] == LINE and b["text"] == "Hello, this is me" and b["character"] is None
    assert b["length"]["mode"] == "recommend"
    assert b["length"]["target_seconds"] == pytest.approx(1.868, abs=0.001)
    assert b["length"]["target_syllables"] == 11


def test_brief_uses_line_target(proj):
    """A line's own target replaces the original length."""
    proj.set_length("strict", LINE, target=1.0)
    b = translation_brief(proj, LINE)
    assert b["length"] == {"mode": "strict", "target_seconds": 1.0, "target_syllables": 6}


def test_brief_mode_none(proj):
    """Without a length limit there is no target."""
    proj.set_length("none", LINE)
    b = translation_brief(proj, LINE)
    assert b["length"]["target_seconds"] is None and b["length"]["target_syllables"] is None


def test_brief_neighbors(proj):
    """Neighbouring lines of the same source are given as context."""
    second = _extra_line(proj, 2, "Second line", 2.0)
    _extra_line(proj, 3, "Third line", 3.0)
    b = translation_brief(proj, second)
    assert b["neighbors"] == {"prev": "Hello, this is me", "next": "Third line"}
    assert translation_brief(proj, LINE)["neighbors"]["prev"] is None


def test_brief_glossary_terms(proj):
    """Glossary entries found in the text are listed for the agent."""
    proj.library.create_glossary("m", "M")
    proj.library.add_entry("m", GlossaryEntry("Energy Tank", "Энергоконтейнер", note="как в игре"))
    proj.connect(glossaries=["m"])
    proj.set_text(LINE, "Energy Tank found")
    g = translation_brief(proj, LINE)["glossary"]
    assert g == [{"source": "Energy Tank", "target": "Энергоконтейнер", "forms": [], "no_translate": False,
                  "note": "как в игре"}]


def test_apply_requires_text(tmp_path):
    """No source text, no translation."""
    p = Project.init(tmp_path / "p", library=Library(tmp_path / "lib"))
    p.add_file(FIX / f"{SAMPLES[1]}.csmp")
    with pytest.raises(RevoiceError):
        apply_translation(p, f"{SAMPLES[1]}-01", "Привет")


def test_apply_sets_status_and_history(proj):
    """The translation is stored, recorded and moves the line to translated."""
    r = apply_translation(proj, LINE, "Привет, это я")
    line = proj.line(LINE)
    assert r["status"] == "translated" and line["status"] == "translated" and line["translation"] == "Привет, это я"
    assert line["history"][-1]["field"] == "translation"


def test_apply_glossary_attention_set_and_cleared(proj):
    """A glossary violation is flagged and cleared by a correct translation."""
    proj.library.create_glossary("m", "M")
    proj.library.add_entry("m", GlossaryEntry("Energy Tank", "Энергоконтейнер"))
    proj.connect(glossaries=["m"])
    proj.set_text(LINE, "Energy Tank found")
    r = apply_translation(proj, LINE, "Найден бак энергии")
    assert r["violations"][0]["source"] == "Energy Tank"
    assert [a["code"] for a in proj.line(LINE)["attention"]] == ["glossary"]
    r = apply_translation(proj, LINE, "Найден энергоконтейнер")
    assert r["violations"] == [] and list(proj.line(LINE)["attention"]) == []


def test_apply_clears_stale_translation(proj):
    """A new translation clears the stale-translation flag."""
    apply_translation(proj, LINE, "Привет")
    proj.set_text(LINE, "Hello, it is me")
    apply_translation(proj, LINE, "Привет, это я")
    assert list(proj.line(LINE)["attention"]) == []


def test_apply_translation_estimate_ignores_markup(proj):
    """Markup does not count toward the length estimate."""
    r = apply_translation(proj, LINE, "Прив+ет, {тише: это я}")
    assert r["estimate_seconds"] == pytest.approx(5 / 6)


def test_apply_over_by_strict(proj):
    """In strict mode the overrun is reported but the line still counts as translated."""
    proj.set_length("strict", LINE, target=0.5)
    r = apply_translation(proj, LINE, "Привет, это я")
    assert r["over_by"] == pytest.approx(5 / 6 - 0.5) and r["target_seconds"] == 0.5
    assert r["status"] == "translated"


def test_apply_under_target_no_overrun(proj):
    """A short translation has no overrun."""
    assert apply_translation(proj, LINE, "Я")["over_by"] is None


def test_brief_loads_only_same_source_lines(proj, monkeypatch):
    """Neighbours come from the line's own source without reading other sources' lines."""
    from revoice import project as project_module
    proj.add_file(FIX / f"{SAMPLES[1]}.csmp")
    reads = []
    real = project_module.load_yaml

    def counting(path):
        """Record line.yaml reads."""
        if Path(path).name == "line.yaml":
            reads.append(Path(path).parent.name)
        return real(path)

    monkeypatch.setattr(project_module, "load_yaml", counting)
    translation_brief(proj, LINE)
    assert f"{SAMPLES[1]}-01" not in reads


def test_translation_with_markup_error_keeps_line(proj):
    """Broken markup is refused with its place; the old translation, status and history stay."""
    from revoice.markup import MarkupError
    apply_translation(proj, LINE, "Старый перевод")
    before = len(proj.line(LINE)["history"])
    with pytest.raises(MarkupError) as e:
        apply_translation(proj, LINE, "Раз {громко: два}")
    assert "символ 5" in str(e.value)
    line = proj.line(LINE)
    assert line["translation"] == "Старый перевод" and line["status"] == "translated"
    assert len(line["history"]) == before


def test_translation_unknown_mood_reported(proj):
    """A mood the tool does not know is named in the answer."""
    r = apply_translation(proj, LINE, "Раз.\n@настроение: задумчиво")
    assert r["unknown_moods"] == ["задумчиво"]
