"""Project: init, adding files, lines, statuses, history and library connections."""
import shutil
from pathlib import Path

import pytest

from conftest import FIX, SAMPLES, make_tone, make_video
from revoice.errors import RevoiceError
from revoice.glossary import GlossaryEntry
from revoice.library import Library
from revoice.project import Project
from revoice.status import Stage, lower_to

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
LINE = f"{SAMPLES[0]}-01"


@pytest.fixture
def lib(tmp_path):
    """An empty library in the test folder."""
    return Library(tmp_path / "lib")


@pytest.fixture
def proj(tmp_path, lib):
    """A fresh project with the first game sample added."""
    p = Project.init(tmp_path / "proj", library=lib)
    p.add_file(FIX / f"{SAMPLES[0]}.csmp")
    return p


def test_init_defaults_and_twice(tmp_path, lib):
    """Defaults are written and a second init is refused."""
    p = Project.init(tmp_path / "p", library=lib)
    c = p.config
    assert c["revoice"] == 1 and c["source_language"] == "auto" and c["target_language"] == "ru"
    assert c["length"]["mode"] == "recommend" and c["output"]["format"] == "same"
    assert list(c["library"]["characters"]) == [] and list(c["library"]["glossaries"]) == []
    with pytest.raises(RevoiceError):
        Project.init(tmp_path / "p", library=lib)


def test_open_from_subfolder(tmp_path, lib):
    """Opening from a folder inside the project finds its root."""
    Project.init(tmp_path / "p", library=lib)
    (tmp_path / "p" / "sub" / "deeper").mkdir(parents=True)
    assert Project.open(tmp_path / "p" / "sub" / "deeper", library=lib).root == tmp_path / "p"


def test_open_without_project_raises(tmp_path, lib):
    """No project.yaml up the tree gives a readable error."""
    with pytest.raises(RevoiceError, match="project.yaml"):
        Project.open(tmp_path, library=lib)


def test_add_csmp_line(proj):
    """A game file becomes one line spanning it, status imported."""
    assert proj.line_ids() == [LINE]
    line = proj.line(LINE)
    assert line["source"] == SAMPLES[0] and line["start"] == 0.0
    assert line["end"] == pytest.approx(1.868, abs=0.001) and line["status"] == "imported"
    assert line["text"]["asr"] is None and line["translation"] is None and list(line["attention"]) == []
    assert (proj.root / "sources" / SAMPLES[0] / "original.csmp").is_file()


@needs_ffmpeg
def test_add_paths_cyrillic_and_spaces(tmp_path, lib):
    """A folder with spaces and Cyrillic names is added, the text file skipped with its reason."""
    p = Project.init(tmp_path / "proj", library=lib)
    folder = tmp_path / "мои файлы"
    folder.mkdir()
    make_tone(folder / "a.wav")
    make_tone(folder / "Привет мир.wav", freq=550.0)
    (folder / "note.txt").write_text("x", encoding="utf-8")
    result = p.add_paths([folder])
    assert len(result["added"]) == 2 and len(result["skipped"]) == 1
    assert ".txt" in result["skipped"][0]["reason"]
    assert "Привет-мир-01" in p.line_ids() or any(i.startswith("Привет") for i in p.line_ids())


def test_add_paths_skips_unsupported(tmp_path, lib):
    """An unsupported file in a batch is skipped, the game file is added."""
    p = Project.init(tmp_path / "proj", library=lib)
    (tmp_path / "readme.txt").write_text("x", encoding="utf-8")
    result = p.add_paths([tmp_path / "readme.txt", FIX / f"{SAMPLES[1]}.csmp"])
    assert result["added"] == [f"{SAMPLES[1]}-01"] and ".txt" in result["skipped"][0]["reason"]


def test_add_paths_skips_broken_csmp(tmp_path, lib):
    """A cut CSMP is skipped with a CSMP reason, its neighbour is added."""
    p = Project.init(tmp_path / "proj", library=lib)
    broken = tmp_path / "broken.csmp"
    broken.write_bytes((FIX / f"{SAMPLES[0]}.csmp").read_bytes()[:300])
    result = p.add_paths([broken, FIX / f"{SAMPLES[2]}.csmp"])
    assert result["added"] == [f"{SAMPLES[2]}-01"] and "CSMP" in result["skipped"][0]["reason"]


def test_add_same_file_twice_skipped(proj):
    """The same file again is reported as already added, not duplicated."""
    result = proj.add_paths([FIX / f"{SAMPLES[0]}.csmp"])
    assert result["added"] == [] and "уже добавлен" in result["skipped"][0]["reason"]
    assert proj.line_ids() == [LINE]


def test_same_stem_gets_suffix(proj):
    """Another file with the same name gets a numbered source id."""
    proj.add_file(FIX / f"{SAMPLES[0]}.wav")
    assert proj.line_ids() == [LINE, f"{SAMPLES[0]}-2-01"]


@needs_ffmpeg
def test_add_video_extracts_audio(tmp_path, lib):
    """A video source keeps its file and gets an extracted audio track."""
    p = Project.init(tmp_path / "proj", library=lib)
    ids = p.add_file(make_video(tmp_path / "clip.mp4"))
    src = p.root / "sources" / "clip"
    assert ids == ["clip-01"] and (src / "audio.wav").is_file() and (src / "original.mp4").is_file()
    assert p.source("clip")["kind"] == "video"


def test_set_text_status_history(proj):
    """Edited text marks the text checked and is recorded in history."""
    line = proj.set_text(LINE, "Hello, this is me")
    assert line["status"] == "text-checked" and line["text"]["edited"] == "Hello, this is me"
    h = line["history"][-1]
    assert h["field"] == "text" and h["old"] is None and h["new"] == "Hello, this is me"
    assert proj.line(LINE)["text"]["edited"] == "Hello, this is me"


def test_accept_text_requires_text(proj):
    """Accepting needs some text first."""
    with pytest.raises(RevoiceError):
        proj.accept_text(LINE)
    line = proj.line(LINE)
    line["text"]["asr"] = "Hello, it's me"
    proj.save_line(line)
    assert proj.accept_text(LINE)["status"] == "text-checked"


def test_set_text_after_translation_flags_stale(proj):
    """Changing the text after translating keeps the translation and flags it stale."""
    proj.set_text(LINE, "Hello")
    line = proj.line(LINE)
    line["translation"] = "Привет"
    line["status"] = "translated"
    proj.save_line(line)
    line = proj.set_text(LINE, "Hello, this is me")
    assert line["translation"] == "Привет" and line["status"] == "text-checked"
    assert [a["code"] for a in line["attention"]] == ["stale-translation"]


def test_lower_to_only_lowers():
    """lower_to never raises a status."""
    line = {"status": "imported"}
    lower_to(line, Stage.TRANSLATED)
    assert line["status"] == "imported"
    line = {"status": "voiced"}
    lower_to(line, Stage.TEXT_CHECKED)
    assert line["status"] == "text-checked"


def test_assign_unconnected_character_raises(proj, lib):
    """Only characters connected to the project can be assigned."""
    lib.create_character("Самус")
    with pytest.raises(RevoiceError):
        proj.assign_character(LINE, "самус")
    proj.connect(characters=["самус"])
    line = proj.assign_character(LINE, "самус")
    assert line["character"] == "самус" and line["history"][-1]["field"] == "character"


def test_set_length_invalid_mode_raises(proj):
    """Unknown length modes are refused; valid ones go to the line or the project."""
    with pytest.raises(RevoiceError):
        proj.set_length("fast")
    proj.set_length("strict", LINE, target=1.5)
    assert proj.line(LINE)["length"]["mode"] == "strict" and proj.line(LINE)["length"]["target"] == 1.5
    proj.set_length("none")
    assert Project.open(proj.root, library=proj.library).config["length"]["mode"] == "none"


def test_connect_reports_conflicts(proj, lib):
    """Connecting two glossaries that disagree reports the conflict and connects both."""
    lib.create_glossary("a", "A")
    lib.create_glossary("b", "B")
    lib.add_entry("a", GlossaryEntry("Light Beam", "Луч света"))
    lib.add_entry("b", GlossaryEntry("Light Beam", "Световой луч"))
    conflicts = proj.connect(glossaries=["a", "b"])
    assert len(conflicts) == 1 and conflicts[0].source == "Light Beam"
    assert list(proj.config["library"]["glossaries"]) == ["a", "b"]
    assert set(proj.entries()) == {"a", "b"}


def test_connect_unknown_raises(proj):
    """Connecting what the library lacks is refused."""
    with pytest.raises(RevoiceError):
        proj.connect(glossaries=["nope"])


# --- review fixes ---------------------------------------------------------------------------------------------


def test_add_paths_case_clash(tmp_path, lib):
    """Names that differ only in case get distinct ids instead of crashing the batch."""
    p = Project.init(tmp_path / "proj", library=lib)
    (tmp_path / "en").mkdir()
    (tmp_path / "jp").mkdir()
    make_tone(tmp_path / "en" / "Intro.wav")
    make_tone(tmp_path / "jp" / "intro.wav", freq=500.0)
    make_tone(tmp_path / "jp" / "z.wav", freq=600.0)
    result = p.add_paths([tmp_path / "en", tmp_path / "jp"])
    assert len(result["added"]) == 3 and result["skipped"] == []
    assert len({i.casefold() for i in result["added"]}) == 3


def test_add_after_interrupted_add(tmp_path, lib):
    """A leftover source folder from an interrupted add does not block adding the file again."""
    p = Project.init(tmp_path / "proj", library=lib)
    (p.root / "sources" / "tone").mkdir(parents=True)
    result = p.add_paths([make_tone(tmp_path / "tone.wav")])
    assert len(result["added"]) == 1 and result["skipped"] == []


def test_add_paths_unexpected_error_skipped(tmp_path, lib, monkeypatch):
    """Any failure on one file is a skip with its reason; the rest of the batch goes on."""
    from revoice import media
    p = Project.init(tmp_path / "proj", library=lib)
    real = media.probe

    def flaky(path):
        """Fail on one file only."""
        if Path(path).name == "bad.wav":
            raise ValueError("boom")
        return real(path)

    monkeypatch.setattr(media, "probe", flaky)
    result = p.add_paths([make_tone(tmp_path / "bad.wav"), make_tone(tmp_path / "good.wav", freq=500.0)])
    assert result["added"] == ["good-01"] and "ValueError" in result["skipped"][0]["reason"]


def test_add_project_folder_itself_skips_own_files(tmp_path, lib):
    """Adding a folder that contains the project does not pull in the project's own files."""
    p = Project.init(tmp_path / "proj", library=lib)
    make_tone(tmp_path / "proj" / "a.wav")
    p.add_paths([tmp_path / "proj"])
    again = p.add_paths([tmp_path / "proj"])
    assert again["added"] == [] and all("уже добавлен" in s["reason"] for s in again["skipped"])
    assert p.line_ids() == ["a-01"]


def test_nfd_file_name_gives_nfc_id(tmp_path, lib):
    """A decomposed (NFD) Cyrillic name keeps its letters in the id."""
    import unicodedata
    p = Project.init(tmp_path / "proj", library=lib)
    name = unicodedata.normalize("NFD", "Мой голос ёлки.wav")
    ids = p.add_file(make_tone(tmp_path / name))
    assert ids == ["Мой-голос-ёлки-01"]


def test_add_paths_reads_sources_once(tmp_path, lib, monkeypatch):
    """A batch reads the existing sources once, not once per file."""
    from revoice import project as project_module
    p = Project.init(tmp_path / "proj", library=lib)
    for i in range(12):
        make_tone(tmp_path / f"t{i}.wav", seconds=0.2, freq=300.0 + 10 * i)
    reads = []
    real = project_module.load_yaml

    def counting(path):
        """Count source.yaml reads."""
        if Path(path).name == "source.yaml":
            reads.append(path)
        return real(path)

    monkeypatch.setattr(project_module, "load_yaml", counting)
    assert len(p.add_paths(sorted(tmp_path.glob("t*.wav")))["added"]) == 12
    assert len(reads) <= 12


def test_open_skips_foreign_project_yaml(tmp_path, lib):
    """A project.yaml from another tool is not taken for a revoice project."""
    (tmp_path / "project.yaml").write_text("name: other\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    with pytest.raises(RevoiceError, match="project.yaml"):
        Project.open(tmp_path / "sub", library=lib)


def test_line_bad_status_named(proj):
    """A hand-edited unknown status names the file; a Russian label is understood."""
    path = proj.root / "lines" / LINE / "line.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace("status: imported", "status: переведена"),
                    encoding="utf-8")
    assert proj.line(LINE)["status"] == "translated"
    path.write_text(path.read_text(encoding="utf-8").replace("status: переведена", "status: что-то"),
                    encoding="utf-8")
    with pytest.raises(RevoiceError, match="line.yaml"):
        proj.line(LINE)


def test_project_yaml_missing_blocks_defaults(tmp_path, lib):
    """A project.yaml with blocks removed by hand still opens with defaults."""
    p = Project.init(tmp_path / "p", library=lib)
    (p.root / "project.yaml").write_text("revoice: 1\n", encoding="utf-8")
    q = Project.open(p.root, library=lib)
    assert q.config["length"]["mode"] == "recommend" and list(q.config["library"]["glossaries"]) == []


def test_line_ids_with_paths_are_refused(tmp_path):
    """A line id is a folder name, never a path: ids with separators or a line.yaml naming another id are refused."""
    from conftest import make_tone
    from revoice.errors import RevoiceError
    from revoice.library import Library
    from revoice.project import Project
    from revoice.yamlio import save_yaml
    p = Project.init(tmp_path / "proj", library=Library(tmp_path / "lib"))
    line_id = p.add_file(make_tone(tmp_path / "a.wav", seconds=2.0))[0]
    with pytest.raises(RevoiceError):
        p.line("../proj")
    data = p.line(line_id)
    data["id"] = "../../victim"
    save_yaml(p.root / "lines" / line_id / "line.yaml", data)
    with pytest.raises(RevoiceError, match="не совпадает"):
        p.line(line_id)


def test_hidden_and_foreign_folders_are_not_lines_or_sources(tmp_path):
    """A half-done renumbering folder is not a line, and a source.yaml naming another id is refused."""
    from conftest import make_tone
    from revoice.errors import RevoiceError
    from revoice.library import Library
    from revoice.project import Project
    from revoice.yamlio import load_yaml, save_yaml
    p = Project.init(tmp_path / "proj", library=Library(tmp_path / "lib"))
    line_id = p.add_file(make_tone(tmp_path / "a.wav", seconds=2.0))[0]
    hidden = p.root / "lines" / ".renumber-x"
    hidden.mkdir()
    (hidden / "line.yaml").write_text("id: .renumber-x\n")
    assert p.line_ids() == [line_id]
    sid = line_id.rpartition("-")[0]
    meta = load_yaml(p.root / "sources" / sid / "source.yaml")
    meta["id"] = "../elsewhere"
    save_yaml(p.root / "sources" / sid / "source.yaml", meta)
    with pytest.raises(RevoiceError, match="не совпадает"):
        p.source(sid)
    with pytest.raises(RevoiceError):
        p.source("../" + sid)
