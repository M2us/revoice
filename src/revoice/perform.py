"""Performing a take's markup, natural first: what the take already does is measured, processing adds only what is
missing, and the length fitting of the approved recipe never eats the marks.

perform() takes the natural take with its pauses trimmed and works in this order:
1. the speed-up factor of the approved recipe (pauses trimmed, then at most 1 + MAX_STRETCH), computed on the take
   before any mark, so marks that add or remove time are not undone by it;
2. without marks and moods: only that speed-up (the very same samples as before plan 3);
3. comparing what the take does where each intonation mark is (measure_take) with the typical delivery of all the
   takes made together (baseline_of): a take that already stresses the word or slows the span more than the others
   needs less processing and fits the markup better. Comparing with the rest of the same line does not work: a short
   final command is slower and higher by nature, and the pitch tracker's octave jumps (dropped here) once read as a
   12-semitone rise. Arrows are the exception: they ask for the end of the phrase to rise or fall, so they are judged
   by the take's own pitch slope on its last word (a flat end gets the whole mark). Processing never adds more than
   the mark asks;
4. one Praat PSOLA pass adding the missing pitch and duration (moods only MOOD_SHARE of it);
5. whisper and the turn into whisper by mixing in a whispered copy;
6. the speed-up;
7. manual pauses and breaths at word boundaries, exact and never shortened;
8. a gain curve (loudness spans, emphasis level, whisper level, mood volume) that the caller applies: on the take
   file directly, on the render after the radio chain (its compressor would flatten it otherwise).

A mark on words that could not be bound to time is reported with applied False; the others still run.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from revoice.align import WordTime
from revoice.markup import MOODS, PHRASE_END, Markup, Mood, Op
from revoice.prosody import TimeMap, f0_track, psola, span_db, span_semitones
from revoice.sound import MAX_STRETCH, breath, speech_rms, time_stretch, whisper
from revoice.text import count_syllables

TOLERANCE = 1.02
EMPHASIS = (2.0, 3.0, 1.15)
ARROW_ST = 4.0
WHISPER_DB = -8.0
MOOD_SHARE = 0.5
RAMP = 0.04
BREATH_DB = -18.0
BREATH_GAP = 0.05
MAJOR_ST = 2.0
WHISPER_OVERLAP = 0.02
EDGE_FADE = 0.01
DURATION_EDGE = 0.005
OCTAVE_GUARD = 6.0
RANGE_GUARD = 9.0
JUMP = 1e-6
INTONATION = {"emphasis", "rise", "fall", "pitch", "tempo"}
ADDITIVE = {"pitch", "level", "slope"}


@dataclass
class Performance:
    """A performed take: audio without the gain curve, the curve as (final second, dB) points, the speed-up, the
    length without the marks' changes, the markup fit (None without intonation marks), per-mark reports and the map
    from the natural take's time to the final time."""

    audio: np.ndarray
    sr: int
    gain: list[tuple[float, float]]
    factor: float
    plain_length: float
    fit: float | None
    marks: list[dict]
    timemap: TimeMap


def length_factor(seconds: float, target: float | None) -> float:
    """Speed-up of the approved recipe: 1.0 within TOLERANCE of the target, else at most 1 + MAX_STRETCH."""
    if target is not None and seconds > target * TOLERANCE:
        return min(1 + MAX_STRETCH, seconds / target)
    return 1.0


def _shape(kind: str, a: float, b: float, v: float, t: np.ndarray) -> np.ndarray:
    """Values of one shape at times t: plateau (ramps inside a..b), box (1·v on a..b, ramps outside), glide
    (0 at a to v at b, back to 0 over RAMP), constant."""
    t = np.asarray(t, float)
    if kind == "constant":
        return np.full(t.shape, v)
    if kind == "plateau":
        r = max(min(RAMP, (b - a) / 2), 1e-6)
        return v * np.clip(np.minimum((t - a) / r, (b - t) / r), 0, 1)
    if kind == "box":
        o = WHISPER_OVERLAP
        return v * np.clip(np.minimum((t - (a - o)) / o, ((b + o) - t) / o), 0, 1)
    up = np.clip((t - a) / max(b - a, 1e-6), 0, 1)
    down = np.clip(1 - (t - b) / RAMP, 0, 1)
    return v * np.where(t <= b, up, down)


def _edges(kind: str, a: float, b: float) -> list[float]:
    """Corners of a shape, where its value can bend."""
    if kind == "constant":
        return []
    if kind == "plateau":
        r = min(RAMP, (b - a) / 2)
        return [a, a + r, b - r, b]
    if kind == "box":
        return [a - WHISPER_OVERLAP, a, b, b + WHISPER_OVERLAP]
    return [a, b, b + RAMP]


def _sum(shapes: list[tuple], t: np.ndarray) -> np.ndarray:
    """Sum of shapes at times t."""
    total = np.zeros(np.shape(t))
    for kind, a, b, v in shapes:
        total = total + _shape(kind, a, b, v, t)
    return total


class _Take:
    """The natural take with its words: intervals, phrases, syllables and a pitch track without octave jumps."""

    def __init__(self, x: np.ndarray, sr: int, markup: Markup, times: list[WordTime] | None) -> None:
        """Measure the pitch track once and number the phrases."""
        self.x, self.sr, self.words, self.times = x, sr, markup.words, times
        self.length = len(x) / sr
        self.n = len(self.words)
        self.f0t, f0 = f0_track(x, sr)
        self.f0 = _without_jumps(f0)
        self.syll = [max(count_syllables(w), 1) for w in self.words]
        phrase, self.phrase = 0, []
        for w in self.words:
            self.phrase.append(phrase)
            if w.rstrip()[-1:] in PHRASE_END:
                phrase += 1

    def whole(self, first: int, last: int) -> bool:
        """True when the words are all the words of the line."""
        return first <= 0 and last >= self.n - 1

    def span(self, first: int, last: int) -> tuple[float, float] | None:
        """Seconds covered by words first..last, None when they are not bound to time."""
        if self.whole(first, last):
            return 0.0, self.length
        if self.times is None:
            return None
        return self.times[first].start, self.times[last].end

    def boundary(self, k: int) -> tuple[float, float] | None:
        """The gap before word k (k == n: after the last word), None when it cannot be found."""
        if k <= 0:
            return 0.0, (self.times[0].start if self.times and self.n else 0.0)
        if k >= self.n:
            end = self.times[-1].end if self.times and self.n else self.length
            return end, self.length
        if self.times is None:
            return None
        return self.times[k - 1].end, self.times[k].start

    def others(self, first: int, last: int) -> list[int]:
        """Other words of the same phrase, else of the line (only with word times)."""
        if self.times is None:
            return []
        inside = set(range(first, last + 1))
        phrases = {self.phrase[i] for i in inside}
        near = [j for j in range(self.n) if self.phrase[j] in phrases and j not in inside]
        return near or [j for j in range(self.n) if j not in inside]

    def rest(self, first: int, last: int) -> list[int]:
        """Words outside first..last (only with word times)."""
        return [j for j in range(self.n) if not first <= j <= last] if self.times is not None else []

    def semitones(self, a: float, b: float) -> np.ndarray:
        """Voiced pitch frames between a and b in semitones."""
        sel = (self.f0t >= a) & (self.f0t <= b) & (self.f0 > 0)
        return 12 * np.log2(self.f0[sel])

    def st(self, a: float, b: float) -> float | None:
        """Median pitch of a stretch in semitones, None without voiced frames."""
        return span_semitones(self.f0t, self.f0, a, b)

    def word_st(self, j: int) -> float | None:
        """Median pitch of word j."""
        return self.st(self.times[j].start, self.times[j].end)

    def per_syllable(self, first: int, last: int) -> float:
        """Seconds per syllable of words first..last, counting the words themselves and not the gaps between them."""
        if self.times is None:
            a, b = self.span(first, last)
            return (b - a) / sum(self.syll[first:last + 1])
        spoken = sum(self.times[j].end - self.times[j].start for j in range(first, last + 1))
        return spoken / sum(self.syll[first:last + 1])


def _without_jumps(f0: np.ndarray) -> np.ndarray:
    """F0 with the octave errors of the tracker dropped: voiced frames more than OCTAVE_GUARD semitones away from
    the running median of their 7 voiced neighbours become unvoiced (the track is mirrored at its ends, so the first
    and last frames are checked too), and so do frames more than RANGE_GUARD from the take's median, which catches
    the longer octave runs F5 takes have at the very end of a phrase (287…324 Hz, then 574 Hz)."""
    f0 = np.array(f0, float)
    voiced = np.flatnonzero(f0 > 0)
    if len(voiced) < 3:
        return f0
    st = 12 * np.log2(f0[voiced])
    med = ndimage.median_filter(st, size=7, mode="mirror")
    far = np.abs(st - np.median(st)) > RANGE_GUARD
    f0[voiced[(np.abs(st - med) > OCTAVE_GUARD) | far]] = 0.0
    return f0


def _median(values: list) -> float | None:
    """Median of the values that are not None."""
    vals = [v for v in values if v is not None]
    return float(np.median(vals)) if vals else None


def _diff(a: float | None, b: float | None) -> float | None:
    """a - b, None when either is missing."""
    return a - b if a is not None and b is not None else None


def _ratio(a: float | None, b: float | None) -> float | None:
    """a / b, None when either is missing or b is not positive."""
    return a / b if a is not None and b is not None and b > 0 else None


def _measure_op(take: _Take, op: Op) -> dict[str, float | None]:
    """What a take does where an intonation mark is: pitch, level and length of emphasised words against the other
    words of their phrase, the pitch slope of an arrow's word, a span's pitch or tempo against the rest of the line
    (absolute values for the whole line). Empty when the words are not bound to time."""
    where = take.span(op.first, op.last)
    if where is None:
        return {}
    a, b = where
    whole = take.whole(op.first, op.last)
    if op.kind == "emphasis":
        others = take.others(op.first, op.last)
        word, level, length = take.st(a, b), span_db(take.x, take.sr, a, b), take.per_syllable(op.first, op.last)
        if not others:
            return {"pitch": word, "level": level, "duration": length}
        base_db = _median([span_db(take.x, take.sr, take.times[j].start, take.times[j].end) for j in others])
        base_len = float(np.mean([take.per_syllable(j, j) for j in others]))
        return {"pitch": _diff(word, _median([take.word_st(j) for j in others])), "level": _diff(level, base_db),
                "duration": _ratio(length, base_len)}
    if op.kind in ("rise", "fall"):
        st = take.semitones(a, b)
        if len(st) < 4:
            return {"slope": None}
        half = len(st) // 2
        return {"slope": float(np.median(st[half:]) - np.median(st[:half]))}
    if op.kind == "pitch":
        inside = take.st(a, b)
        if whole:
            return {"pitch": inside}
        return {"pitch": _diff(inside, _median([take.word_st(j) for j in take.rest(op.first, op.last)]))}
    if op.kind == "tempo":
        own = take.per_syllable(op.first, op.last)
        rest = take.rest(op.first, op.last)
        if whole or not rest:
            return {"duration": own}
        return {"duration": _ratio(own, float(np.mean([take.per_syllable(j, j) for j in rest])))}
    return {}


def _measure(take: _Take, markup: Markup) -> dict[str, dict[str, float | None]]:
    """Measures of every intonation mark (keyed by its number in markup.ops) and of the mood (key "mood")."""
    out = {str(i): _measure_op(take, op) for i, op in enumerate(markup.ops) if op.kind in INTONATION}
    if markup.moods:
        st = take.semitones(0.0, take.length)
        out["mood"] = {"pitch": float(np.median(st)) if len(st) else None,
                       "spread": float(np.std(st)) if len(st) > 1 else None,
                       "duration": take.per_syllable(0, take.n - 1) if take.n else None}
    return out


def measure_take(x: np.ndarray, sr: int, markup: Markup, times: list[WordTime] | None) -> dict:
    """What a natural take does where its intonation marks and mood are; empty for a line without them. Measures of
    several takes give the baseline (baseline_of) each take is then compared with."""
    if not any(op.kind in INTONATION for op in markup.ops) and not markup.moods:
        return {}
    return _measure(_Take(x, sr, markup, times), markup)


def baseline_of(measures: list[dict]) -> dict:
    """The typical delivery of the takes: per mark and component the median over the takes that could measure it."""
    out: dict[str, dict[str, float]] = {}
    keys = {k for m in measures for k in m}
    for key in sorted(keys):
        comps = {c for m in measures for c in m.get(key, {})}
        for comp in sorted(comps):
            value = _median([m.get(key, {}).get(comp) for m in measures])
            if value is not None:
                out.setdefault(key, {})[comp] = value
    return out


def _deviation(own: dict, base: dict) -> dict[str, float | None]:
    """How far a take goes from the typical delivery: differences for pitch, level and slope, ratios for duration
    and spread."""
    out = {}
    for comp, value in own.items():
        out[comp] = _diff(value, base.get(comp)) if comp in ADDITIVE else _ratio(value, base.get(comp))
    return out


def _toward(target: float, natural: float | None) -> float:
    """What is missing from natural to target in the target's direction, never more than the target itself."""
    if target == 0:
        return 0.0
    gap = target - (natural or 0.0)
    return float(np.clip(gap, 0.0, target)) if target > 0 else float(np.clip(gap, target, 0.0))


def _scale_toward(target: float, natural: float | None) -> float:
    """A duration or spread scale still missing (log domain, never past the target scale)."""
    return float(np.exp(_toward(np.log(target), np.log(natural) if natural else None)))


def _fit(target: float, natural: float | None) -> float | None:
    """How much of a target the take already does, 0..1; None when it cannot be measured or the target is 0."""
    if natural is None or target == 0:
        return None
    return float(np.clip(natural / target, 0, 1))


def _log_fit(target: float, natural: float | None) -> float | None:
    """_fit for scales (log domain)."""
    return _fit(float(np.log(target)), float(np.log(natural)) if natural else None)


def _mood(names: list[str]) -> Mood | None:
    """The moods combined: pitch and volume add up, duration and spread multiply."""
    if not names:
        return None
    ms = [MOODS[n] for n in names]
    return Mood(sum(m.pitch for m in ms), float(np.prod([m.duration for m in ms])), sum(m.volume for m in ms),
                float(np.prod([m.spread for m in ms])))


def _round(values: dict) -> dict:
    """Values rounded for YAML, None kept."""
    return {k: (round(float(v), 3) if v is not None else None) for k, v in values.items()}


def _report(kind: str, label: str, words: list[int], target: dict, natural: dict, added: dict,
            applied: bool = True, note: str = "") -> dict:
    """One mark's report for YAML; major when processing added more than MAJOR_ST or a long stretch."""
    clean = _round(added)
    duration = clean.get("duration") or 1.0
    major = abs(clean.get("pitch") or 0.0) > MAJOR_ST or not (1 / EMPHASIS[2] - 1e-6 <= duration <= EMPHASIS[2] + 1e-6)
    return {"kind": kind, "label": label, "words": words, "target": _round(target), "natural": _round(natural),
            "added": clean, "applied": applied, "note": note, "major": bool(applied and major)}


def _missing_note(take: _Take, op: Op) -> str:
    """Why a mark could not be placed: the word or the gap that was not found."""
    if op.kind in ("pause", "breath"):
        return f"не нашлось место между «{take.words[op.first - 1]}» и «{take.words[op.first]}» в дубле"
    words = take.words[op.first] if op.first == op.last else f"{take.words[op.first]} … {take.words[op.last]}"
    return f"не нашлось слово «{words}» в дубле"


def perform(x: np.ndarray, sr: int, markup: Markup, times: list[WordTime] | None, target: float | None,
            baseline: dict | None = None) -> Performance:
    """Perform the markup on a natural take whose pauses are trimmed (see the module description).

    @param times: word times in x (from align_words and snap_boundaries), None when the words could not be bound.
    @param target: target seconds of the line, None for length mode none.
    @param baseline: the typical delivery of the takes (baseline_of); None compares the take with itself, so the
        whole of every mark is added.
    """
    length = len(x) / sr
    factor = length_factor(length, target)
    if not markup.ops and not markup.moods:
        audio = np.asarray(time_stretch(x, sr, factor) if factor != 1.0 else x, np.float32)
        return Performance(audio, sr, [], factor, length / factor, None, [], TimeMap.scale(factor, length))
    take = _Take(x, sr, markup, times)
    own = _measure(take, markup)
    base = own if baseline is None else baseline
    pitch_shapes, gain_shapes, whisper_shapes, durations = [], [], [], []
    spread, marks, fits, points = 1.0, [], [], []
    for i, op in enumerate(markup.ops):
        if op.kind in ("pause", "breath"):
            found = take.boundary(op.first)
            if found is None:
                marks.append(_report(op.kind, op.label, [op.first], {}, {}, {}, False, _missing_note(take, op)))
            else:
                points.append((op, found))
                marks.append(_report(op.kind, op.label, [op.first], {"seconds": op.value or 0.0}, {},
                                     {"seconds": op.value or 0.0}))
            continue
        where = take.span(op.first, op.last)
        if where is None:
            marks.append(_report(op.kind, op.label, [op.first, op.last], {}, {}, {}, False, _missing_note(take, op)))
            continue
        a, b = where
        nat = _deviation(own.get(str(i), {}), base.get(str(i), {}))
        words = [op.first, op.last]
        if op.kind == "emphasis":
            add = {"pitch": _toward(EMPHASIS[0], nat.get("pitch")), "level": _toward(EMPHASIS[1], nat.get("level")),
                   "duration": _scale_toward(EMPHASIS[2], nat.get("duration"))}
            part = [f for f in (_fit(EMPHASIS[0], nat.get("pitch")), _fit(EMPHASIS[1], nat.get("level")),
                                _log_fit(EMPHASIS[2], nat.get("duration"))) if f is not None]
            pitch_shapes.append(("plateau", a, b, add["pitch"]))
            gain_shapes.append(("plateau", a, b, add["level"]))
            durations.append((a, b, add["duration"]))
            fits += [float(np.mean(part))] if part else []
            marks.append(_report("emphasis", op.label, words,
                                 {"pitch": EMPHASIS[0], "level": EMPHASIS[1], "duration": EMPHASIS[2]}, nat, add))
        elif op.kind in ("rise", "fall"):
            aim = ARROW_ST if op.kind == "rise" else -ARROW_ST
            slope = own.get(str(i), {}).get("slope")
            add = _toward(aim, slope)
            pitch_shapes.append(("glide", a, b, add))
            fits += [_fit(aim, slope)] if _fit(aim, slope) is not None else []
            marks.append(_report(op.kind, op.label, words, {"pitch": aim}, {"pitch": slope}, {"pitch": add}))
        elif op.kind == "pitch":
            add = _toward(op.value, nat.get("pitch"))
            pitch_shapes.append(("plateau", a, b, add))
            fits += [_fit(op.value, nat.get("pitch"))] if _fit(op.value, nat.get("pitch")) is not None else []
            marks.append(_report("pitch", op.label, words, {"pitch": op.value}, nat, {"pitch": add}))
        elif op.kind == "tempo":
            scale = _scale_toward(op.value, nat.get("duration"))
            durations.append((a, b, scale))
            fit = _log_fit(op.value, nat.get("duration"))
            fits += [fit] if fit is not None else []
            marks.append(_report("tempo", op.label, words, {"duration": op.value}, nat, {"duration": scale}))
        elif op.kind == "volume":
            gain_shapes.append(("plateau", a, b, op.value))
            marks.append(_report("volume", op.label, words, {"level": op.value}, {}, {"level": op.value}))
        elif op.kind in ("whisper", "to_whisper"):
            shape = "box" if op.kind == "whisper" else "glide"
            whisper_shapes.append((shape, a, b, 1.0))
            gain_shapes.append((shape, a, b, WHISPER_DB))
            marks.append(_report(op.kind, op.label, words, {"level": WHISPER_DB}, {}, {"level": WHISPER_DB}))
    mood = _mood(markup.moods)
    if mood is not None:
        nat = _deviation(own.get("mood", {}), base.get("mood", {}))
        if nat.get("spread") is not None and own["mood"].get("spread") is not None:
            nat["spread"] = _ratio(own["mood"]["spread"], base.get("mood", {}).get("spread"))
        add = {"pitch": MOOD_SHARE * _toward(mood.pitch, nat.get("pitch")),
               "spread": float(np.exp(MOOD_SHARE * np.log(_scale_toward(mood.spread, nat.get("spread"))))),
               "duration": float(np.exp(MOOD_SHARE * np.log(_scale_toward(mood.duration, nat.get("duration"))))),
               "level": MOOD_SHARE * mood.volume}
        pitch_shapes.append(("constant", 0.0, length, add["pitch"]))
        gain_shapes.append(("constant", 0.0, length, add["level"]))
        durations.append((0.0, length, add["duration"]))
        spread = add["spread"]
        part = [f for f in (_fit(mood.pitch, nat.get("pitch")), _log_fit(mood.spread, nat.get("spread")),
                            _log_fit(mood.duration, nat.get("duration"))) if f is not None]
        fits += [float(np.mean(part))] if part else []
        marks.append(_report("mood", ", ".join(markup.moods), [0, take.n - 1],
                             {"pitch": mood.pitch, "spread": mood.spread, "duration": mood.duration,
                              "level": mood.volume}, nat, add))
    y, tm1 = _psola(x, sr, length, pitch_shapes, spread, durations)
    y = _whisper(y, sr, whisper_shapes, tm1)
    if factor != 1.0:
        y = time_stretch(y, sr, factor)
    tm12 = tm1.then(TimeMap.scale(factor, tm1(length)))
    y, tm3 = _insert(np.asarray(y, np.float64), sr, points, tm12)
    tm = tm12.then(tm3)
    gain = _gain(gain_shapes, tm, length)
    fit = float(np.mean(fits)) if fits else None
    return Performance(np.asarray(y, np.float32), sr, gain, factor, length / factor, fit, marks, tm)


def _psola(x: np.ndarray, sr: int, length: float, pitch_shapes: list, spread: float,
           durations: list) -> tuple[np.ndarray, TimeMap]:
    """One PSOLA pass for the summed pitch shifts, the mood's spread and the product of the duration spans."""
    shifting = any(abs(v) > 1e-6 for *_, v in pitch_shapes) or abs(spread - 1) > 1e-6
    corners = {0.0, length}
    for a, b, _ in durations:
        corners |= {a - DURATION_EDGE, a, b, b + DURATION_EDGE}
    ts = sorted({min(max(t, 0.0), length) for t in corners})
    values = np.ones(len(ts))
    for a, b, s in durations:
        piece = np.interp(ts, [a - DURATION_EDGE, a, b, b + DURATION_EDGE], [1.0, s, s, 1.0], left=1.0, right=1.0)
        values = values * piece
    dur = [(t, float(v)) for t, v in zip(ts, values)] if np.any(np.abs(values - 1) > 1e-6) else []

    def pitch(t: np.ndarray, f: np.ndarray) -> np.ndarray:
        """New Hz of the pitch tier's points: spread around the median, then the summed shift."""
        if len(f) == 0:
            return f
        med = float(np.exp(np.median(np.log(f))))
        g = med * (f / med) ** spread
        return g * 2 ** (_sum(pitch_shapes, t) / 12)

    y = psola(x, sr, pitch if shifting else None, dur)
    return y, (TimeMap.from_duration(dur, length) if dur else TimeMap.identity(length))


def _whisper(y: np.ndarray, sr: int, shapes: list, tm1: TimeMap) -> np.ndarray:
    """Mix a whispered copy in where the whisper shapes say (moved to the PSOLA output's time)."""
    if not shapes:
        return y
    moved = [(kind, tm1(a), tm1(b), v) for kind, a, b, v in shapes]
    w = np.clip(_sum(moved, np.arange(len(y)) / sr), 0, 1)
    return y * (1 - w) + whisper(y, sr) * w


def _insert(y: np.ndarray, sr: int, points: list, tm: TimeMap) -> tuple[np.ndarray, TimeMap]:
    """Replace each marked gap with its pauses and breaths (in writing order) and fade the speech at its edges."""
    if not points:
        return y, TimeMap.identity(len(y) / sr)
    level = speech_rms(y) * 10 ** (BREATH_DB / 20)
    groups: dict[tuple, list] = {}
    for op, gap in sorted(points, key=lambda p: (p[0].first, p[0].pos)):
        groups.setdefault((op.first, gap), []).append(op)
    parts, mapping, cursor, shift = [], [(0.0, 0.0)], 0, 0.0
    fade = int(EDGE_FADE * sr)
    for (_, (a, b)), ops in sorted(groups.items(), key=lambda g: g[0][0]):
        start, end = int(round(tm(a) * sr)), int(round(tm(b) * sr))
        start, end = min(max(start, cursor), len(y)), min(max(end, cursor), len(y))
        if end < start:
            start = end = (start + end) // 2
        speech = y[cursor:start].copy()
        if cursor > 0 and len(speech) > fade:
            speech[:fade] *= np.linspace(0, 1, fade)
        if start > 0 and len(speech) > fade:
            speech[-fade:] *= np.linspace(1, 0, fade)
        content = []
        for op in ops:
            if op.kind == "pause":
                content.append(np.zeros(int(round(op.value * sr))))
            else:
                b_ = breath(sr)
                b_ = b_ * level / max(float(np.sqrt(np.mean(b_ ** 2))), 1e-12)
                content += [np.zeros(int(BREATH_GAP * sr)), b_, np.zeros(int(BREATH_GAP * sr))]
        inserted = np.concatenate(content) if content else np.zeros(0)
        parts += [speech, inserted]
        mapping.append((start / sr, start / sr + shift))
        shift += (len(inserted) - (end - start)) / sr
        mapping.append((end / sr + (JUMP if end == start else 0.0), end / sr + shift))
        cursor = end
    tail = y[cursor:].copy()
    if cursor > 0 and len(tail) > fade:
        tail[:fade] *= np.linspace(0, 1, fade)
    parts.append(tail)
    mapping.append((len(y) / sr, len(y) / sr + shift))
    clean = [mapping[0]]
    for p in mapping[1:]:
        if p[0] > clean[-1][0] or (p[0] == clean[-1][0] and p[1] > clean[-1][1]):
            clean.append(p)
    return np.concatenate(parts), TimeMap(clean)


def _gain(shapes: list, tm: TimeMap, length: float) -> list[tuple[float, float]]:
    """Gain points in final time: the summed shapes at their corners and at the time map's points."""
    if not any(abs(v) > 1e-6 for *_, v in shapes):
        return []
    corners = {0.0, length} | {p[0] for p in tm.points}
    for kind, a, b, _ in shapes:
        corners |= set(_edges(kind, a, b))
    ts = np.array(sorted(t for t in corners if 0.0 <= t <= length))
    values = _sum(shapes, ts)
    out = []
    for t, v in zip(ts, values):
        point = (round(tm(float(t)), 6), round(float(v), 4))
        if not out or point[0] > out[-1][0]:
            out.append(point)
    return out
