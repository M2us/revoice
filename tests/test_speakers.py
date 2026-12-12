"""Who speaks: lines grouped by voice, groups matched to characters, two voices in one line, naming a group."""
import numpy as np
import pytest
import soundfile

from fakes import PitchEncoder, tone
from revoice import engines, ops
from revoice.library import Library
from revoice.project import Project
from revoice.speakers import group_name, group_voices, speakers

SR = 22050


def test_group_voices_two_speakers():
    """Close prints form one group, distant ones another, numbered by first appearance."""
    e = np.array([[1, 0], [0.98, 0.2], [0, 1], [0.1, 0.99]], float)
    assert group_voices(e / np.linalg.norm(e, axis=1, keepdims=True)) == [1, 1, 2, 2]


@pytest.fixture
def scene(tmp_path):
    """A recording of lines at the given pitches (1.5 s each, 0.5 s apart) and a project with one line per tone."""
    def build(freqs, extra=None):
        """freqs: Hz per line; extra: a (seconds, [freqs]) line made of consecutive tones appended at the end."""
        parts, spans, t = [], [], 0.0
        for f in freqs:
            parts += [tone(1.5, f, SR), np.zeros(int(0.5 * SR), np.float32)]
            spans.append((t, t + 1.5))
            t += 2.0
        if extra:
            seg = np.concatenate([tone(extra[0] / len(extra[1]), f, SR) for f in extra[1]])
            parts.append(seg)
            spans.append((t, t + len(seg) / SR))
        path = tmp_path / "voices.wav"
        soundfile.write(path, np.concatenate(parts), SR, subtype="FLOAT")
        p = Project.init(tmp_path / "proj", library=Library(tmp_path / "lib"))
        sid = p.add_file(path)[0].rpartition("-")[0]
        ids = p.replace_lines(sid, [{"start": a, "end": b, "text": f"line {i}", "words": [], "language": "en"}
                                    for i, (a, b) in enumerate(spans, 1)])
        engines.reset()
        engines.override("ecapa", PitchEncoder())
        return p, ids

    yield build
    engines.reset()


def _character(p, tmp_path, name, freq):
    """A connected library character with one tone sample of the given pitch."""
    cid = p.library.create_character(name)
    path = tmp_path / f"{name}.wav"
    soundfile.write(path, tone(1.5, freq, SR), SR, subtype="FLOAT")
    p.library.add_reference(cid, path, source="t", text="sample")
    p.connect(characters=[cid])
    return cid


def test_speakers_groups_and_matches_confidently(scene, tmp_path):
    """Two voices make two groups; the one like a character's sample gets that character."""
    p, ids = scene([150, 150, 300, 300])
    low = _character(p, tmp_path, "Low", 150)
    r = speakers(p, ids)
    assert r["groups"]["голос-1"]["lines"] == ids[:2] and r["groups"]["голос-2"]["lines"] == ids[2:]
    assert [p.line(i)["group"] for i in ids] == ["голос-1", "голос-1", "голос-2", "голос-2"]
    assert [p.line(i)["character"] for i in ids[:2]] == [low, low] and p.line(ids[2])["character"] is None
    assert "who" in [a["code"] for a in p.line(ids[2])["attention"]]


def test_unsure_match_flags_who(scene, tmp_path):
    """A voice equally like two characters is not guessed: the line asks who speaks, naming both."""
    p, ids = scene([155, 155])
    _character(p, tmp_path, "A", 150)
    _character(p, tmp_path, "B", 160)
    speakers(p, ids)
    who = {a["code"]: a["message"] for a in p.line(ids[0])["attention"]}["who"]
    assert p.line(ids[0])["character"] is None and "A" in who and "B" in who


def test_two_voices_in_one_line_flagged(scene):
    """A 4 s line whose halves are different voices is flagged."""
    p, ids = scene([150], extra=(4.0, [150, 300]))
    speakers(p, ids)
    assert "two-voices" in [a["code"] for a in p.line(ids[-1])["attention"]]
    assert "two-voices" not in [a["code"] for a in p.line(ids[0])["attention"]]


def test_group_name_assigns_and_adds_samples(scene, tmp_path):
    """Naming a group gives its lines the character and, for a character without samples, its longest lines as
    samples (at most 3, 10 s in all)."""
    p, ids = scene([150, 150, 150, 150, 300])
    speakers(p, ids)
    cid = p.library.create_character("Солдат")
    r = group_name(p, "голос-1", cid)
    assert r["lines"] == ids[:4] and all(p.line(i)["character"] == cid for i in ids[:4])
    assert len(p.library.character(cid)["refs"]) == 3 and p.line(ids[4])["character"] is None


def test_ops_registered():
    """The operations reach the CLI and MCP."""
    assert {"speakers", "group_name"} <= set(ops.OPS)


def test_groups_of_separate_runs_do_not_collide(tmp_path):
    """speakers run per source gives each run its own labels; naming one group touches only its lines."""
    from conftest import make_tone
    p = Project.init(tmp_path / "two", library=Library(tmp_path / "lib"))
    ids = []
    for name, freq in (("a", 150.0), ("b", 300.0)):
        path = tmp_path / f"{name}.wav"
        soundfile.write(path, np.concatenate([tone(1.5, freq, SR), np.zeros(SR // 2, np.float32)] * 2), SR,
                        subtype="FLOAT")
        sid = p.add_file(path)[0].rpartition("-")[0]
        ids.append(p.replace_lines(sid, [{"start": 0.0, "end": 1.5, "text": "x", "words": [], "language": "en"},
                                         {"start": 2.0, "end": 3.5, "text": "y", "words": [], "language": "en"}]))
    engines.reset()
    engines.override("ecapa", PitchEncoder())
    first = speakers(p, ids[0])["groups"]
    second = speakers(p, ids[1])["groups"]
    assert set(first).isdisjoint(second)
    cid = p.library.create_character("Первый")
    group_name(p, next(iter(first)), cid)
    assert all(p.line(i)["character"] is None for i in ids[1])
    engines.reset()


def test_speakers_does_not_demote_approved_lines(scene, tmp_path):
    """A confident match on an accepted line is suggested, not assigned: the approval by ear stays."""
    p, ids = scene([150, 150])
    _character(p, tmp_path, "Low", 150)
    line = p.line(ids[0])
    line["status"], line["translation"] = "approved", "да"
    p.save_line(line)
    speakers(p, ids)
    after = p.line(ids[0])
    assert after["status"] == "approved" and after["character"] is None
    assert "who" in [a["code"] for a in after["attention"]] and p.line(ids[1])["character"] is not None


def test_assigning_a_character_clears_who(scene, tmp_path):
    """Once someone says who speaks, the «who» question goes away."""
    p, ids = scene([155, 155])
    a = _character(p, tmp_path, "A", 150)
    _character(p, tmp_path, "B", 160)
    speakers(p, ids)
    group_name(p, "голос-1", a)
    assert all("who" not in [x["code"] for x in p.line(i)["attention"]] for i in ids)


def test_group_name_skips_flagged_lines_as_samples(scene, tmp_path):
    """Lines flagged no-speech or two-voices are never stored as a character's samples."""
    p, ids = scene([150, 150, 150])
    speakers(p, ids)
    longest = p.line(ids[0])
    p.add_attention(longest, "no-speech", "x")
    p.save_line(longest)
    cid = p.library.create_character("Солдат")
    group_name(p, "голос-1", cid)
    assert all(f"/{ids[0]}" not in r["source"] for r in p.library.character(cid)["refs"])
