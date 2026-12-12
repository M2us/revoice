"""YAML io: round trip keeps comments, writes are atomic, errors are readable."""
import pytest

from revoice.errors import RevoiceError
from revoice.yamlio import load_yaml, save_yaml


def test_roundtrip_keeps_comments(tmp_path):
    """A hand comment survives a load, change and save."""
    p = tmp_path / "x.yaml"
    p.write_text("a: 1  # note\nb: 2\n", encoding="utf-8")
    d = load_yaml(p)
    d["b"] = 3
    save_yaml(p, d)
    text = p.read_text(encoding="utf-8")
    assert "# note" in text and "b: 3" in text


def test_save_is_atomic_no_temp_left(tmp_path):
    """Saving twice leaves only the target file in the folder."""
    p = tmp_path / "x.yaml"
    save_yaml(p, {"a": 1})
    save_yaml(p, {"a": 2})
    assert sorted(f.name for f in tmp_path.iterdir()) == ["x.yaml"]


def test_save_creates_parent_dirs(tmp_path):
    """Missing parent folders are created."""
    p = tmp_path / "a" / "b" / "x.yaml"
    save_yaml(p, {"a": 1})
    assert load_yaml(p)["a"] == 1


def test_invalid_yaml_raises_revoice_error(tmp_path):
    """A broken hand edit gives a readable error naming the file."""
    p = tmp_path / "bad.yaml"
    p.write_text("a: [1, 2\n", encoding="utf-8")
    with pytest.raises(RevoiceError, match="bad.yaml"):
        load_yaml(p)


def test_missing_file_raises_revoice_error(tmp_path):
    """A missing file gives a readable error naming the file."""
    with pytest.raises(RevoiceError, match="nope.yaml"):
        load_yaml(tmp_path / "nope.yaml")


def test_cyrillic_written_as_is(tmp_path):
    """Russian text is stored readable, not escaped."""
    p = tmp_path / "t.yaml"
    save_yaml(p, {"text": "Привет, это я"})
    assert "Привет, это я" in p.read_text(encoding="utf-8")
    assert load_yaml(p)["text"] == "Привет, это я"


def test_non_utf8_yaml_raises_revoice_error(tmp_path):
    """A file saved in another encoding gives a readable error naming it."""
    p = tmp_path / "cp.yaml"
    p.write_bytes("текст: привет\n".encode("cp1251"))
    with pytest.raises(RevoiceError, match="cp.yaml"):
        load_yaml(p)
