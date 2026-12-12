"""Rendering a chosen take to the original's sound and exporting a source in its own or another format."""
import shutil
import subprocess

import pytest
import soundfile

from conftest import FIX, SAMPLES, make_video
from fakes import tone
from revoice.errors import RevoiceError
from revoice.export import approve, export_source, render_line
from revoice.formats.csmp import decode_csmp
from revoice.library import Library
from revoice.project import Project

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
SID = SAMPLES[0]
LINE = f"{SID}-01"


def _voiced(p, line_id, seconds=1.5):
    """Give a line a tone take 1 and mark it voiced."""
    folder = p.root / "lines" / line_id / "takes"
    folder.mkdir(parents=True, exist_ok=True)
    soundfile.write(folder / "1.wav", tone(seconds), 24000, subtype="PCM_16")
    line = p.line(line_id)
    line["take"] = 1
    line["status"] = "voiced"
    p.save_line(line)
    return line_id


@pytest.fixture
def proj(tmp_path):
    """A project with a voiced game line."""
    p = Project.init(tmp_path / "proj", library=Library(tmp_path / "lib"))
    p.add_file(FIX / f"{SID}.csmp")
    _voiced(p, LINE)
    return p


def test_render_matches_rate(proj):
    """The rendered line has the original's rate."""
    path = render_line(proj, LINE)
    assert soundfile.info(path).samplerate == 11025 and proj.line(LINE)["render"]["take"] == 1


def test_export_csmp_same_format(proj):
    """A game file is exported as a valid CSMP at the original rate."""
    render_line(proj, LINE)
    r = export_source(proj, SID)
    assert r["file"].endswith(f"{SID}-ru.csmp")
    pcm, sr = decode_csmp(open(r["file"], "rb").read())
    assert sr == 11025 and len(pcm) / sr >= 1.5 - 0.01


def test_export_wav_format_override(proj):
    """An explicit format wins over the original's."""
    render_line(proj, LINE)
    assert export_source(proj, SID, fmt="wav")["file"].endswith(".wav")


def test_export_compare_file(proj):
    """The compare file is original, 0.6 s, Russian."""
    render_line(proj, LINE)
    r = export_source(proj, SID, fmt="wav", compare=True)
    orig = soundfile.info(FIX / f"{SID}.wav").duration
    ru = soundfile.info(r["file"]).duration
    assert soundfile.info(r["compare"]).duration == pytest.approx(orig + 0.6 + ru, abs=0.01)


def test_export_unrendered_line_reported(proj):
    """A voiced but not rendered line is rendered on export."""
    r = export_source(proj, SID)
    assert r["lines"] == [LINE]


@needs_ffmpeg
def test_export_video_keeps_picture(tmp_path):
    """A video source keeps its picture stream untouched."""
    p = Project.init(tmp_path / "proj", library=Library(tmp_path / "lib"))
    p.add_file(make_video(tmp_path / "clip.mp4"))
    _voiced(p, "clip-01", seconds=1.8)
    r = export_source(p, "clip")

    def md5(path):
        """md5 of the copied video stream."""
        return subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v", "-c", "copy", "-f", "md5", "-"],
                              capture_output=True, text=True, check=True).stdout

    assert r["file"].endswith("clip-ru.mp4") and md5(r["file"]) == md5(tmp_path / "clip.mp4")


def test_approve_requires_voiced(tmp_path):
    """Only a voiced line can be approved."""
    p = Project.init(tmp_path / "proj", library=Library(tmp_path / "lib"))
    p.add_file(FIX / f"{SAMPLES[1]}.csmp")
    with pytest.raises(RevoiceError):
        approve(p, f"{SAMPLES[1]}-01")
    _voiced(p, f"{SAMPLES[1]}-01")
    assert approve(p, f"{SAMPLES[1]}-01")["status"] == "approved"


def test_export_rerenders_stale_take(proj):
    """Exporting after the chosen take changed uses the new take, not the old render."""
    render_line(proj, LINE)
    first = open(export_source(proj, SID, fmt="wav")["file"], "rb").read()
    folder = proj.root / "lines" / LINE / "takes"
    soundfile.write(folder / "2.wav", tone(1.5, freq=330.0), 24000, subtype="PCM_16")
    line = proj.line(LINE)
    line["take"] = 2
    proj.save_line(line)
    assert open(export_source(proj, SID, fmt="wav")["file"], "rb").read() != first


def test_export_no_compare_by_default(proj):
    """The compare file is written only on request."""
    render_line(proj, LINE)
    assert export_source(proj, SID)["compare"] is None
    assert export_source(proj, SID, compare=True)["compare"].endswith(".compare.wav")


def test_export_names_do_not_collide(tmp_path):
    """X.csmp and X.wav from the game folder export to different files."""
    p = Project.init(tmp_path / "proj", library=Library(tmp_path / "lib"))
    p.add_file(FIX / f"{SID}.csmp")
    p.add_file(FIX / f"{SID}.wav")
    _voiced(p, f"{SID}-01")
    _voiced(p, f"{SID}-2-01")
    a, b = export_source(p, SID, fmt="wav")["file"], export_source(p, f"{SID}-2", fmt="wav")["file"]
    assert a != b


# --- plan 5: mixing over the background ------------------------------------------------------------------------

BG_SR = 22050


@pytest.fixture
def separated(tmp_path):
    """A 4 s mix (voice tone 0.5–1.5 s and 2.5–3.5 s over noise), separated by a fake that knows the voice, split
    into two lines; returns (project, sid, ids, mix, voice, background)."""
    import numpy as np
    from fakes import FakeSeparator
    from revoice import engines
    from revoice.separate import separate_source
    n = 4 * BG_SR
    voice = np.zeros(n, np.float32)
    for a in (0.5, 2.5):
        voice[int(a * BG_SR):int((a + 1.0) * BG_SR)] = tone(1.0, 180.0, BG_SR)
    back = (0.05 * np.random.default_rng(3).standard_normal(n)).astype(np.float32)
    path = tmp_path / "mix.wav"
    soundfile.write(path, voice + back, BG_SR, subtype="FLOAT")
    p = Project.init(tmp_path / "proj", library=Library(tmp_path / "lib"))
    sid = p.add_file(path)[0].rpartition("-")[0]
    ids = p.replace_lines(sid, [{"start": 0.4, "end": 1.6, "text": "one", "words": [], "language": "en"},
                                {"start": 2.4, "end": 3.6, "text": "two", "words": [], "language": "en"}])
    engines.reset()
    engines.override("htdemucs", FakeSeparator(lambda x, sr: voice[:len(x), None]))
    separate_source(p, sid, mode="on")
    yield p, sid, ids, voice + back, voice, back
    engines.reset()


def _wav(path):
    """Samples of a written WAV as float64 mono."""
    import numpy as np
    x, _ = soundfile.read(path, dtype="float64")
    return x if x.ndim == 1 else x.mean(axis=1)


def test_separated_export_puts_voice_on_background(separated, tmp_path):
    """Outside dubbed lines the original plays; inside, the background with the Russian voice."""
    import numpy as np
    p, sid, ids, mix, voice, back = separated
    _voiced(p, ids[0], seconds=1.0)
    out = export_source(p, sid, "wav", tmp_path / "out")
    y = _wav(out["file"])
    render = _wav(p.root / "lines" / ids[0] / "render" / "final.wav")
    a = int(0.4 * BG_SR)
    inside = slice(a + int(0.05 * BG_SR), a + len(render) - int(0.05 * BG_SR))
    assert np.allclose(y[inside], back[inside] + render[inside.start - a:inside.stop - a], atol=2e-3)
    assert np.allclose(y[int(2.0 * BG_SR):], mix[int(2.0 * BG_SR):], atol=2e-3)
    assert np.allclose(y[:a - int(0.05 * BG_SR)], mix[:a - int(0.05 * BG_SR)], atol=2e-3)


def test_edges_have_no_clicks(separated, tmp_path):
    """Around the edges of a dubbed stretch no sample jumps more than the sound itself does."""
    import numpy as np
    p, sid, ids, mix, voice, back = separated
    _voiced(p, ids[0], seconds=1.0)
    y = _wav(export_source(p, sid, "wav", tmp_path / "out")["file"])
    render_len = len(_wav(p.root / "lines" / ids[0] / "render" / "final.wav"))
    jumps = np.abs(np.diff(y))
    for edge in (int(0.4 * BG_SR), int(0.4 * BG_SR) + render_len):
        assert jumps[edge - 200:edge + 200].max() <= np.abs(np.diff(mix)).max() + 0.05


def test_overlap_reported_and_tail_extends(separated, tmp_path):
    """A Russian line longer than the gap to the next is reported; a long last line lengthens the track."""
    p, sid, ids, mix, voice, back = separated
    _voiced(p, ids[0], seconds=2.5)
    _voiced(p, ids[1], seconds=2.5)
    out = export_source(p, sid, "wav", tmp_path / "out")
    assert any(ids[0] in o and ids[1] in o for o in out["overlaps"])
    assert len(_wav(out["file"])) / BG_SR > 4.0


def test_stems_written(separated, tmp_path):
    """With stems the Russian voices and the background are written apart too."""
    p, sid, ids, mix, voice, back = separated
    _voiced(p, ids[0], seconds=1.0)
    out = export_source(p, sid, "wav", tmp_path / "out", stems=True)
    assert soundfile.info(out["stems"]["voice"]).duration == pytest.approx(4.0, abs=0.01)
    assert soundfile.info(out["stems"]["background"]).duration == pytest.approx(4.0, abs=0.01)


def test_unseparated_export_reports_no_overlaps(proj, tmp_path):
    """A source without separation is mixed as before and has an empty overlap list."""
    out = export_source(proj, SID, "wav", tmp_path / "out")
    assert out["overlaps"] == [] and out["stems"] is None


def test_overlap_ignores_the_line_itself(separated, tmp_path):
    """A line whose start is not on the sample grid is not reported as running into itself."""
    p, sid, ids, mix, voice, back = separated
    p.set_bounds(ids[0], 0.57, 1.6)
    _voiced(p, ids[0], seconds=0.5)
    assert export_source(p, sid, "wav", tmp_path / "out")["overlaps"] == []


@pytest.fixture
def plain_two(tmp_path):
    """An unseparated 4 s recording with room noise, split into two lines (0.4–1.6 s and 2.0–3.6 s)."""
    import numpy as np
    n = 4 * BG_SR
    room = (0.02 * np.random.default_rng(5).standard_normal(n)).astype(np.float32)
    path = tmp_path / "room.wav"
    soundfile.write(path, room, BG_SR, subtype="FLOAT")
    p = Project.init(tmp_path / "plain", library=Library(tmp_path / "lib"))
    sid = p.add_file(path)[0].rpartition("-")[0]
    ids = p.replace_lines(sid, [{"start": 0.4, "end": 1.6, "text": "one", "words": [], "language": "en"},
                                {"start": 2.0, "end": 3.6, "text": "two", "words": [], "language": "en"}])
    return p, sid, ids, room


def test_unseparated_overlap_keeps_the_tail(plain_two, tmp_path):
    """Without separation too, a Russian line running into the next is placed whole: its tail is not erased."""
    import numpy as np
    p, sid, ids, room = plain_two
    _voiced(p, ids[0], seconds=2.0)
    _voiced(p, ids[1], seconds=1.0)
    out = export_source(p, sid, "wav", tmp_path / "out")
    y = _wav(out["file"])
    tail = y[int(2.1 * BG_SR):int(2.3 * BG_SR)]
    first = _wav(p.root / "lines" / ids[0] / "render" / "final.wav")
    second = _wav(p.root / "lines" / ids[1] / "render" / "final.wav")
    a1, a2 = int(0.4 * BG_SR), int(2.0 * BG_SR)
    want = first[int(2.1 * BG_SR) - a1:int(2.3 * BG_SR) - a1] + second[int(2.1 * BG_SR) - a2:int(2.3 * BG_SR) - a2]
    assert out["overlaps"] and np.allclose(tail, want, atol=3e-3)


def test_unseparated_multiline_edges_soft(plain_two, tmp_path):
    """On an unseparated recording with several lines no sample jumps at the edges of a dubbed stretch."""
    import numpy as np
    p, sid, ids, room = plain_two
    _voiced(p, ids[0], seconds=1.0)
    y = _wav(export_source(p, sid, "wav", tmp_path / "out")["file"])
    render_len = len(_wav(p.root / "lines" / ids[0] / "render" / "final.wav"))
    jumps = np.abs(np.diff(y))
    for edge in (int(0.4 * BG_SR), int(0.4 * BG_SR) + render_len, int(1.6 * BG_SR)):
        assert jumps[edge - 200:edge + 200].max() <= np.abs(np.diff(room)).max() + 0.02


def test_single_line_export_matches_the_old_mix(proj, tmp_path):
    """A one-line source (the game lines) is mixed exactly as before plan 5: zeros over the line, then the render."""
    import numpy as np
    from revoice import media
    out = export_source(proj, SID, "wav", tmp_path / "out")
    y, _ = soundfile.read(out["file"], dtype="float32")
    x, sr = media.decode(FIX / f"{SID}.csmp")
    r, _ = soundfile.read(proj.root / "lines" / LINE / "render" / "final.wav", dtype="float32")
    line = proj.line(LINE)
    a, b = int(round(float(line["start"]) * sr)), int(round(float(line["end"]) * sr))
    track = np.concatenate([x, np.zeros((max(0, a + len(r) - len(x)), 1), np.float32)])
    track[a:b] = 0.0
    track[a:a + len(r)] = r[:, None]
    want = np.clip(np.round(track[:, 0] * 32768), -32768, 32767) / 32768
    assert np.allclose(y if y.ndim == 1 else y[:, 0], want, atol=1 / 32768)
