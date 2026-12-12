"""A long recording split into lines by Whisper's words on its voice track, and the loud speech no line covers.

Rules (seconds): a sentence end or a pause of PHRASE_GAP ends a phrase (a pause over ALWAYS_SPLIT always does); a
phrase shorter than SHORT joins its neighbour across a pause under GLUE_GAP; a phrase longer than MAX_LINE (the F5
sample cap) is cut at its longest inner pause; a phrase is also cut where the voice changes at an inner pause
(voice_cuts: in film dialogue the next speaker often answers sooner than PHRASE_GAP, and punctuation is unsteady); a
line reaches PAD past its words but never past the middle of the pause to the next line.
"""
import shutil

import numpy as np

from revoice import engines, media
from revoice.errors import RevoiceError
from revoice.library import now
from revoice.project import Project
from revoice.reference import source_voice_path
from revoice.separate import _guard, separate_source
from revoice.settings import active_models, load_settings
from revoice.sound import speech_rms

MAX_LINE = 10.0
ALWAYS_SPLIT = 1.5
PHRASE_GAP = 0.7
SHORT = 0.6
GLUE_GAP = 0.4
PAD = 0.15
UNHEARD_MIN = 0.3
CUT_GAP = 0.2
NO_SPEECH_DB = 8.0
GATE_DB = 25.0
GATE_HOLD = 0.3
CUT_SIDE = 0.8
CUT_SPAN = 3.0
SENTENCE_END = ".!?…"
_FRAME = 0.01

Word = tuple[str, float, float]


def _phrases(words: list[Word]) -> list[list[Word]]:
    """Words grouped into phrases at sentence ends and pauses of PHRASE_GAP or more."""
    phrases: list[list[Word]] = []
    for w in words:
        if phrases and (phrases[-1][-1][0].rstrip()[-1:] in SENTENCE_END or w[1] - phrases[-1][-1][2] >= PHRASE_GAP):
            phrases.append([w])
        elif phrases:
            phrases[-1].append(w)
        else:
            phrases.append([w])
    return phrases


def _glue(phrases: list[list[Word]]) -> list[list[Word]]:
    """Phrases shorter than SHORT joined to the next (else the previous) one across a pause under GLUE_GAP."""
    out = [list(p) for p in phrases]
    i = 0
    while i < len(out):
        p = out[i]
        if p[-1][2] - p[0][1] < SHORT and len(out) > 1:
            gap_next = out[i + 1][0][1] - p[-1][2] if i + 1 < len(out) else None
            gap_prev = p[0][1] - out[i - 1][-1][2] if i > 0 else None
            if gap_next is not None and gap_next < GLUE_GAP:
                out[i + 1] = p + out[i + 1]
                del out[i]
                continue
            if gap_prev is not None and gap_prev < GLUE_GAP:
                out[i - 1] = out[i - 1] + p
                del out[i]
                continue
        i += 1
    return out


def _cut_long(phrase: list[Word]) -> list[list[Word]]:
    """A phrase longer than MAX_LINE cut at its longest inner pause, again until every piece fits."""
    if phrase[-1][2] - phrase[0][1] <= MAX_LINE or len(phrase) < 2:
        return [phrase]
    gaps = [phrase[k + 1][1] - phrase[k][2] for k in range(len(phrase) - 1)]
    k = int(np.argmax(gaps)) + 1
    return _cut_long(phrase[:k]) + _cut_long(phrase[k:])


def voice_cuts(x: np.ndarray, sr: int, words: list[Word], encoder) -> list[int]:
    """Where a run of words changes voice: numbers k (cut before words[k]) at inner gaps of CUT_GAP or more whose
    voice prints before and after (up to CUT_SPAN each, at least CUT_SIDE) are less alike than TWO_VOICES_SIM; the
    least alike gap first, then each side again."""
    from revoice.speakers import TWO_VOICES_SIM, _unit
    x = np.asarray(x, np.float64)
    x = x.mean(axis=1) if x.ndim > 1 else x
    best, at = TWO_VOICES_SIM, None
    for k in range(1, len(words)):
        gap_a, gap_b = words[k - 1][2], words[k][1]
        if gap_b - gap_a < CUT_GAP:
            continue
        left = (max(words[0][1], gap_a - CUT_SPAN), gap_a)
        right = (gap_b, min(words[-1][2], gap_b + CUT_SPAN))
        if left[1] - left[0] < CUT_SIDE or right[1] - right[0] < CUT_SIDE:
            continue
        a = _unit(encoder.embed(x[int(left[0] * sr):int(left[1] * sr)], sr))
        b = _unit(encoder.embed(x[int(right[0] * sr):int(right[1] * sr)], sr))
        sim = float(np.dot(a, b))
        if sim < best:
            best, at = sim, k
    if at is None:
        return []
    return voice_cuts(x, sr, words[:at], encoder) + [at] + [at + c for c in voice_cuts(x, sr, words[at:], encoder)]


def _cut_voices(phrase: list[Word], cuts) -> list[list[Word]]:
    """A phrase cut where cuts(phrase) says the voice changes."""
    points = cuts(phrase) if cuts else []
    edges = [0] + list(points) + [len(phrase)]
    return [phrase[a:b] for a, b in zip(edges, edges[1:]) if b > a]


def plan_lines(words: list[Word], duration: float, cuts=None) -> list[dict]:
    """Lines of a recording from Whisper's (word, start, end): [{"start", "end", "words"}] in seconds of the source.

    @param cuts: optional cuts(phrase words) -> word numbers where the voice changes (voice_cuts).
    """
    phrases = [piece for p in _glue(_phrases(sorted(words, key=lambda w: w[1]))) for long in _cut_voices(p, cuts)
               for piece in _cut_long(long)]
    lines = []
    for i, p in enumerate(phrases):
        lo = (phrases[i - 1][-1][2] + p[0][1]) / 2 if i > 0 else 0.0
        hi = (p[-1][2] + phrases[i + 1][0][1]) / 2 if i + 1 < len(phrases) else float(duration)
        lines.append({"start": round(max(lo, p[0][1] - PAD, 0.0), 3),
                      "end": round(min(hi, p[-1][2] + PAD, float(duration)), 3), "words": list(p)})
    return lines


def unheard(voice: np.ndarray, sr: int, spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Stretches of at least UNHEARD_MIN where the voice is loud (within 20 dB of its loudest 10 ms) and no line is;
    gaps under 0.1 s inside a stretch are bridged."""
    x = np.asarray(voice, np.float64)
    x = x.mean(axis=1) if x.ndim > 1 else x
    hop = max(1, int(_FRAME * sr))
    n = len(x) // hop
    if n == 0:
        return []
    e = np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1))
    loud = e > e.max() * 10 ** (-20 / 20)
    for a, b in spans:
        loud[max(0, int(a / _FRAME)):min(n, int(np.ceil(b / _FRAME)))] = False
    runs, i = [], 0
    while i < n:
        if not loud[i]:
            i += 1
            continue
        j = i
        while j < n and (loud[j] or loud[j:j + 10].any()):
            j += 1
        if (j - i) * _FRAME >= UNHEARD_MIN:
            runs.append((round(i * _FRAME, 2), round(j * _FRAME, 2)))
        i = j
    return runs


def gate(voice: np.ndarray, sr: int) -> np.ndarray:
    """The voice track with its quiet leftovers silenced: 10 ms frames more than GATE_DB under its speech level
    become zero unless within GATE_HOLD of a louder frame, with 10 ms ramps. Music bleed between the words is what
    sets Whisper off repeating phrases."""
    x = np.asarray(voice, np.float64)
    hop = max(1, int(_FRAME * sr))
    n = len(x) // hop
    if n == 0:
        return x.copy()
    e = np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1))
    keep = e > speech_rms(x) * 10 ** (-GATE_DB / 20)
    hold = int(GATE_HOLD / _FRAME)
    near = np.convolve(keep.astype(float), np.ones(2 * hold + 1), mode="same") > 0
    mask = np.repeat(near.astype(float), hop)
    mask = np.concatenate([mask, np.full(len(x) - len(mask), mask[-1] if len(mask) else 1.0)])
    ramp = np.ones(hop) / hop
    return x * np.clip(np.convolve(mask, ramp, mode="same"), 0, 1)


def _flag_no_speech(project: Project, ids: list[str], voice: np.ndarray, sr: int) -> list[str]:
    """Flag lines whose voice is NO_SPEECH_DB or more under the median line: Whisper tends to «hear» words in music
    (in a film excerpt it heard «This is pretty freaky.» four times over a quiet voice track).

    @returns the flagged line ids.
    """
    levels = {}
    for line_id in ids:
        line = project.line(line_id)
        seg = voice[int(float(line["start"]) * sr):int(float(line["end"]) * sr)]
        levels[line_id] = 20 * np.log10(max(speech_rms(seg), 1e-12)) if len(seg) else -240.0
    if len(levels) < 2:
        return []
    median = float(np.median(list(levels.values())))
    flagged = []
    for line_id, level in levels.items():
        if level < median - NO_SPEECH_DB:
            line = project.line(line_id)
            project.add_attention(line, "no-speech", f"голос здесь на {median - level:.0f} дБ тише остальных реплик: "
                                                     f"похоже, распознавание услышало речь в музыке (или это шёпот); "
                                                     f"если речи нет, не переводите реплику")
            project.save_line(line)
            flagged.append(line_id)
    return flagged


EDITS = {"text", "cut", "join", "bounds", "character", "translation"}


def _losses(project: Project, sid: str) -> list[str]:
    """Lines of a source whose work a new split would throw away: a translation, takes, a corrected text, a
    character, or any cut, join or bounds edit."""
    lost = []
    for line_id in project.line_ids(source=sid):
        line = project.line(line_id)
        takes = project.root / "lines" / line_id / "takes"
        edited = line["text"]["edited"] or line["character"] or EDITS & {h["field"] for h in line["history"]}
        if line["translation"] or edited or (takes.is_dir() and any(takes.iterdir())):
            lost.append(line_id)
    return lost


def split_source(project: Project, sid: str, force: bool = False) -> dict:
    """Split a source into lines: separate it first if it never was (auto), recognise its voice track and replace its
    lines with one per phrase. Work that would be lost (see _losses) stops it unless force, before anything changes.

    @returns {"source", "lines", "unheard", "separated"}.
    """
    meta = project.source(sid)
    _guard(meta)
    lost = _losses(project, sid)
    if lost and not force:
        raise RevoiceError(f"split заменит реплики, и пропадёт сделанное (перевод, дубли, правка текста, границ "
                           f"или персонажа) у: {', '.join(lost)}. Если это не страшно, повторите с --force")
    if not meta.get("separation"):
        separate_source(project, sid)
    x, sr = media.decode(source_voice_path(project, sid))
    mono = x.mean(axis=1)
    lang = project.config.get("source_language", "auto")
    t = engines.get(active_models(load_settings())["asr"]).transcribe(gate(mono, sr), sr, language=None
                                                                       if lang == "auto" else str(lang),
                                                                       long_form=True)
    encoder = engines.get("ecapa")
    spans = plan_lines([(str(w), float(a), float(b)) for w, a, b in t.words], len(mono) / sr,
                       lambda ws: voice_cuts(mono, sr, ws, encoder))
    ids = []
    if spans:
        ids = project.replace_lines(sid, [{"start": s["start"], "end": s["end"],
                                           "text": " ".join(w for w, _, _ in s["words"]),
                                           "words": [[w, round(a - s["start"], 3), round(b - s["start"], 3)]
                                                     for w, a, b in s["words"]],
                                           "language": t.language} for s in spans])
    _flag_no_speech(project, ids, mono, sr)
    missed = unheard(mono, sr, [(s["start"], s["end"]) for s in spans])
    meta = project.source(sid)
    meta["unheard"] = [list(m) for m in missed]
    meta["split"] = now()
    project.save_source(meta)
    return {"source": sid, "lines": ids, "unheard": [list(m) for m in missed],
            "separated": bool((meta.get("separation") or {}).get("used"))}
