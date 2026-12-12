"""Shared library: characters with voice samples and glossaries."""
import numpy as np
import pytest
import soundfile

from revoice.errors import RevoiceError
from revoice.glossary import GlossaryEntry
from revoice.library import Library


def _tone(path, seconds=2.0, rate=22050):
    """Write a mono tone."""
    t = np.arange(int(seconds * rate)) / rate
    soundfile.write(path, (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), rate, subtype="PCM_16")
    return path


def test_create_character_cyrillic(tmp_path):
    """A Russian name gives a lower-case id and keeps the name."""
    lib = Library(tmp_path / "lib")
    assert lib.create_character("Самус") == "самус"
    assert lib.characters() == ["самус"]
    assert lib.character("самус")["name"] == "Самус"


def test_character_id_from_spaces(tmp_path):
    """Spaces in a name become hyphens in the id."""
    assert Library(tmp_path).create_character("Голос меню") == "голос-меню"


def test_duplicate_character_raises(tmp_path):
    """The same id twice is refused."""
    lib = Library(tmp_path)
    lib.create_character("Самус")
    with pytest.raises(RevoiceError):
        lib.create_character("самус")


def test_unknown_character_raises(tmp_path):
    """Reading a missing character gives a readable error."""
    with pytest.raises(RevoiceError, match="нет"):
        Library(tmp_path).character("никто")


def test_add_reference_cuts_segment(tmp_path):
    """A segment of a file is stored as a numbered WAV with its source recorded."""
    lib = Library(tmp_path / "lib")
    cid = lib.create_character("Самус")
    ref = lib.add_reference(cid, _tone(tmp_path / "tone.wav"), source="tone.wav", start=0.5, end=1.5)
    assert ref.name == "1.wav"
    x, sr = soundfile.read(ref)
    assert sr == 22050 and abs(len(x) - 22050) <= 1
    refs = lib.character(cid)["refs"]
    assert refs[0]["source"] == "tone.wav" and refs[0]["file"] == "refs/1.wav"


def test_add_reference_whole_file_numbering(tmp_path):
    """Without bounds the whole file is used and numbering continues."""
    lib = Library(tmp_path)
    cid = lib.create_character("A")
    lib.add_reference(cid, _tone(tmp_path / "t.wav"), source="t.wav")
    second = lib.add_reference(cid, _tone(tmp_path / "t.wav"), source="t.wav")
    assert second.name == "2.wav" and len(lib.character(cid)["refs"]) == 2


def test_glossary_add_replace_list(tmp_path):
    """Entries are added, an entry with the same source is replaced."""
    lib = Library(tmp_path)
    lib.create_glossary("metroid", "Metroid")
    lib.add_entry("metroid", GlossaryEntry("Light Beam", "Световой луч"))
    lib.add_entry("metroid", GlossaryEntry("Energy Tank", "Энергоконтейнер", forms=("Энергоконтейнеры",)))
    lib.add_entry("metroid", GlossaryEntry("light beam", "Луч света", note="как в игре"))
    entries = lib.glossary("metroid")
    assert len(entries) == 2
    assert entries[0] == GlossaryEntry("light beam", "Луч света", note="как в игре")
    assert entries[1].forms == ("Энергоконтейнеры",)
    assert lib.glossaries() == ["metroid"]


def test_unknown_glossary_raises(tmp_path):
    """Adding to a missing glossary gives a readable error."""
    with pytest.raises(RevoiceError):
        Library(tmp_path).add_entry("x", GlossaryEntry("a", "б"))


def test_library_root_with_spaces(tmp_path):
    """A root with spaces and Cyrillic works end to end."""
    lib = Library(tmp_path / "Моя библиотека")
    cid = lib.create_character("Голос")
    lib.add_reference(cid, _tone(tmp_path / "t.wav"), source="t.wav")
    lib.create_glossary("g", "G")
    assert lib.characters() == ["голос"] and lib.glossaries() == ["g"]


def test_glossary_create_with_spaces_then_add(tmp_path):
    """A glossary created with a spaced name is found by that name and by its id."""
    lib = Library(tmp_path)
    path = lib.create_glossary("Metroid Prime", "Metroid Prime")
    assert path.stem == "metroid-prime"
    lib.add_entry("Metroid Prime", GlossaryEntry("Light Beam", "Луч света"))
    assert lib.glossary("metroid-prime")[0].target == "Луч света"


def test_character_lookup_by_name(tmp_path):
    """A character is found by its display name too."""
    lib = Library(tmp_path)
    lib.create_character("Голос меню")
    assert lib.character("Голос меню")["id"] == "голос-меню"


def test_glossary_entries_null_tolerated(tmp_path):
    """A glossary emptied by hand to a bare «entries:» still accepts entries."""
    lib = Library(tmp_path)
    path = lib.create_glossary("g", "G")
    path.write_text("name: G\nentries:\n", encoding="utf-8")
    lib.add_entry("g", GlossaryEntry("a", "б"))
    assert lib.glossary("g") == [GlossaryEntry("a", "б")]


def test_glossary_entry_without_target_named(tmp_path):
    """An entry missing its target names the file and the entry."""
    lib = Library(tmp_path)
    path = lib.create_glossary("g", "G")
    path.write_text("name: G\nentries:\n  - source: Light Beam\n", encoding="utf-8")
    with pytest.raises(RevoiceError, match="g.yaml"):
        lib.glossary("g")
