"""Operations layer shared by the CLI and MCP: a whole foundation flow and the model settings."""
import json

from conftest import FIX, SAMPLES
from revoice import ops

LINE = f"{SAMPLES[0]}-01"


def test_ops_full_flow(tmp_path):
    """Add, character, text, glossary and translation end with one translated line whose next step is voicing."""
    proj = str(tmp_path / "proj")
    ops.init(proj)
    assert ops.add(proj, [str(FIX / f"{SAMPLES[0]}.csmp")])["added"] == [LINE]
    cid = ops.character_create("Голос меню")["character"]
    assert cid == "голос-меню"
    ops.connect(proj, characters=[cid])
    ops.character_assign(proj, LINE, cid)
    ops.text_set(proj, LINE, "Hello, this is me")
    ref = ops.character_ref(cid, proj, LINE)
    assert ref["file"].endswith("1.wav")
    ops.glossary_create("m", "M")
    assert ops.glossary_add("m", "Hello", "Привет")["replaced"] is False
    assert ops.connect(proj, glossaries=["m"])["conflicts"] == []
    brief = ops.brief(proj, LINE)
    assert brief["glossary"][0]["target"] == "Привет" and brief["character"] == cid
    r = ops.translate(proj, LINE, "Привет, это я")
    assert r["violations"] == []
    st = ops.status(proj)
    assert st["counts"] == {"translated": 1}
    assert ops.todo(proj)["lines"][0]["next"] == "озвучить"
    json.dumps([st, ops.todo(proj), brief, r, ops.character_list(), ops.glossary_show("m")], ensure_ascii=False)


def test_status_filters(tmp_path):
    """Status can be filtered by stage."""
    proj = str(tmp_path / "proj")
    ops.init(proj)
    ops.add(proj, [str(FIX / f"{SAMPLES[0]}.csmp"), str(FIX / f"{SAMPLES[1]}.csmp")])
    ops.text_set(proj, LINE, "Hello")
    assert [x["line"] for x in ops.status(proj, stage="imported")["lines"]] == [f"{SAMPLES[1]}-01"]


def test_models_ops(tmp_path):
    """Model sets switch and stage overrides show up in models_show."""
    assert ops.models_show()["model_set"] == "quality"
    ops.models_set("tts", "chatterbox-multilingual")
    assert ops.models_show()["models"]["tts"] == "chatterbox-multilingual"
    assert ops.models_use("light")["models"]["tts"] == "f5-ru-v4-fast"


def test_registry_covers_ops():
    """Every public operation is in the registry used by the CLI and MCP."""
    names = {"init", "add", "status", "todo", "text_set", "text_accept", "brief", "translate", "length_set",
             "character_create", "character_list", "character_assign", "character_ref", "glossary_create",
             "glossary_add", "glossary_show", "connect", "models_show", "models_use", "models_set", "models_check",
             "models_download", "doctor", "separate", "split", "line_cut", "line_join", "line_bounds", "speakers",
             "group_name", "transcribe", "voice", "perform", "takes", "choose", "render", "export", "approve"}
    assert set(ops.OPS) == names
