"""Performing a take's markup: natural first, processing adds what is missing, length fitting never eats the marks."""
import numpy as np
import pytest

from fakes import SR, FakeWordASR, FakeWordTTS
from revoice.align import align_words, snap_boundaries
from revoice.markup import parse
from revoice.perform import baseline_of, measure_take, perform
from revoice.prosody import f0_track, span_semitones
from revoice.sound import time_stretch, trim_pauses


def _take(text, boost=()):
    """A fake word take of a marked text: (markup, natural take, word times)."""
    tts = FakeWordTTS(boost=boost)
    m = parse(text)
    x = trim_pauses(*tts.synthesize(m.synth, None, None, 1))
    times = snap_boundaries(align_words(m.words, FakeWordASR(tts).transcribe(x, SR).words, len(x) / SR), x, SR)
    return m, x, times


def _perf(text, target=None, times="auto", boost=(), baseline=None):
    """Perform a marked text on a fake word take; returns the performance, the natural take and its word times."""
    m, x, found = _take(text, boost)
    times = found if times == "auto" else times
    return perform(x, SR, m, times, target, baseline), x, times


def _bursts(y):
    """(start, end) of the sounding stretches of samples (frames within 40 dB of the loudest, gaps of 30 ms+)."""
    hop = int(0.005 * SR)
    y = np.asarray(y, np.float64)
    e = np.sqrt((y[:len(y) // hop * hop].reshape(-1, hop) ** 2).mean(1)) + 1e-12
    loud = e > e.max() * 10 ** (-40 / 20)
    runs, i = [], 0
    while i < len(loud):
        if not loud[i]:
            i += 1
            continue
        j = i
        while j < len(loud) and (loud[j] or loud[j:j + 6].any()):
            j += 1
        runs.append((i * hop / SR, j * hop / SR))
        i = j
    return runs


def _st(y, a, b):
    """Median pitch of a stretch in semitones, edges of 20 ms left out."""
    times, f0 = f0_track(y, SR)
    return span_semitones(times, f0, a + 0.02, b - 0.02)


def _voiced_share(y, a, b):
    """Share of voiced pitch frames between a and b."""
    times, f0 = f0_track(y, SR)
    sel = (times >= a) & (times <= b)
    return float((f0[sel] > 0).mean())


def test_no_markup_is_plain_fit():
    """No marks: exactly the approved recipe (speed-up only), nothing else."""
    p, x, _ = _perf("Раз два три", target=0.5, times=None)
    assert np.array_equal(p.audio, np.asarray(time_stretch(x, SR, p.factor), np.float32))
    assert p.gain == [] and p.fit is None and p.marks == [] and p.factor == pytest.approx(1.15)
    assert p.plain_length == pytest.approx(len(x) / SR / 1.15)


def test_pause_exact_and_not_squeezed():
    """A manual pause lasts exactly what was written even when the line is sped up to the limit."""
    p, _, _ = _perf("Раз два. [пауза 700мс] Три", target=0.3)
    b = _bursts(p.audio)
    assert p.factor == pytest.approx(1.15) and b[2][0] - b[1][1] == pytest.approx(0.7, abs=0.012)
    assert p.fit is None and p.marks[0]["applied"]


def test_emphasis_raises_word_and_reports():
    """A plain word marked for emphasis gets the missing pitch, length and loudness."""
    p, x, t = _perf("Раз *два* три")
    m = p.marks[0]
    assert m["applied"] and m["added"]["pitch"] == pytest.approx(2.0, abs=0.2) and m["added"]["level"] > 2.5
    nb, fb = _bursts(x), _bursts(p.audio)
    assert _st(p.audio, *fb[1]) - _st(x, *nb[1]) == pytest.approx(m["added"]["pitch"], abs=0.4)
    assert (fb[1][1] - fb[1][0]) / (nb[1][1] - nb[1][0]) == pytest.approx(1.15, abs=0.05)
    assert max(db for _, db in p.gain) == pytest.approx(m["added"]["level"], abs=0.01)


def test_natural_emphasis_against_other_takes():
    """A take that stresses the word more than the other takes do (3 st, 3 dB, 15%) needs nothing added."""
    m, x, t = _take("Раз *два* три")
    plain = measure_take(x, SR, m, t)
    p, _, _ = _perf("Раз *два* три", boost=(1,), baseline=baseline_of([plain]))
    assert p.marks[0]["added"]["pitch"] == 0 and p.marks[0]["added"]["duration"] == pytest.approx(1.0, abs=0.01)
    assert p.fit == pytest.approx(1.0, abs=0.05)


def test_single_take_gets_full_processing():
    """With nothing to compare with, the take's own delivery is the baseline: the whole mark is added."""
    p, _, _ = _perf("Раз *два* три", boost=(1,))
    assert p.marks[0]["added"]["pitch"] == pytest.approx(2.0) and p.fit is not None


def test_baseline_is_the_median_of_takes():
    """The baseline of a measure is its median over the takes, values that could not be measured left out."""
    b = baseline_of([{"0": {"pitch": 1.0, "level": None}}, {"0": {"pitch": 3.0, "level": 2.0}},
                     {"0": {"pitch": 10.0, "level": 4.0}}])
    assert b == {"0": {"pitch": 3.0, "level": 3.0}}


def test_added_never_exceeds_the_mark():
    """A take that rises where a fall is asked gets the fall the mark asks for, not more."""
    p, _, _ = _perf("Раз два! ↘", baseline={"0": {"slope": -20.0}})
    assert p.marks[0]["added"]["pitch"] == pytest.approx(-4.0)


def test_naturally_slow_span_is_still_slowed():
    """A span the take says slower than the rest of the line is still made 20% slower than itself."""
    p, x, _ = _perf("{медленнее 20%: Раз} два три", boost=(0,))
    nb, fb = _bursts(x), _bursts(p.audio)
    assert (fb[0][1] - fb[0][0]) / (nb[0][1] - nb[0][0]) == pytest.approx(1.2, abs=0.05)


def test_slower_span_survives_length_fit():
    """A slower span sounds 20% slower than the same take without the mark, after the same speed-up."""
    (a, _, _), (b, _, _) = _perf("Раз два три четыре", target=0.5), _perf("Раз два {медленнее 20%: три четыре}",
                                                                          target=0.5)
    ra, rb = _bursts(a.audio), _bursts(b.audio)
    assert a.factor == b.factor and a.plain_length == pytest.approx(b.plain_length)
    assert (rb[3][1] - rb[2][0]) / (ra[3][1] - ra[2][0]) == pytest.approx(1.2, abs=0.05)


def test_whisper_span_unvoiced_and_quieter_gain():
    """Whispered words lose their voicing, the rest keeps it; the whisper is 8 dB down in the gain curve."""
    p, _, _ = _perf("{шёпот: раз два} три")
    b = _bursts(p.audio)
    assert _voiced_share(p.audio, b[0][0] + 0.03, b[-2][1] - 0.03) < 0.2
    assert _voiced_share(p.audio, b[-1][0] + 0.03, b[-1][1] - 0.03) > 0.8
    assert min(db for _, db in p.gain) == pytest.approx(-8.0)


def test_quieter_span_gain_plateau():
    """A quieter span is a -4 dB plateau over its words only."""
    p, _, t = _perf("{тише: раз} два")
    curve = dict(p.gain)
    assert min(curve.values()) == pytest.approx(-4.0) and p.gain[-1][1] == 0.0


def test_edges_and_whole_line_without_times():
    """Marks at the edges and over the whole line need no word times."""
    p, x, _ = _perf("[пауза 300мс] *Раз* ↗ [вдох]", times=None)
    assert all(m["applied"] for m in p.marks)
    assert len(p.audio) / SR == pytest.approx(len(x) / SR * 1.15 + 0.3 + 0.35 + 0.1, abs=0.05)


def test_word_marks_without_times_reported():
    """A mark on a word that could not be found is reported, not dropped silently."""
    p, _, _ = _perf("Раз *два* три", times=None)
    assert p.marks[0]["applied"] is False and "два" in p.marks[0]["note"]


def test_rise_lifts_the_end_of_the_last_word():
    """An upward arrow ends the last word higher than it starts."""
    p, _, _ = _perf("Раз два! ↗")
    b = _bursts(p.audio)
    times, f0 = f0_track(p.audio, SR)
    rise = span_semitones(times, f0, *b[-1], "last") - span_semitones(times, f0, *b[-1], "first")
    assert p.marks[0]["added"]["pitch"] == pytest.approx(4.0, abs=0.3) and rise > 2.5


def test_mood_adds_half():
    """A mood the take does not show yet gets half of its shift."""
    p, _, _ = _perf("Раз два три\n@настроение: грустно")
    assert p.marks[0]["kind"] == "mood" and p.marks[0]["added"]["pitch"] == pytest.approx(-1.0, abs=0.3)


def test_gain_stays_on_its_word_when_a_pause_fills_a_closed_gap():
    """A pause between two touching words does not drag an earlier quieter word's gain along."""
    from revoice.align import WordTime
    m, x, t = _take("{тише 10дБ: Раз} два [пауза 1с] три")
    t = [t[0], WordTime(t[1].start, t[2].start, True), t[2]]
    p = perform(x, SR, m, t, None)
    quiet = [s for s, db in p.gain if db <= -9.9]
    assert quiet and t[0].start - 0.01 <= min(quiet) and max(quiet) <= t[0].end + 0.01


def test_octave_jumps_at_the_edges_are_dropped():
    """Octave errors down in the first and last voiced frames are dropped like ones in the middle."""
    from revoice.perform import _without_jumps
    f0 = np.array([0.0] * 3 + [100.0, 100.0] + [200.0] * 20 + [100.0, 100.0] + [0.0] * 3)
    cleaned = _without_jumps(f0)
    assert (cleaned[3:5] == 0).all() and (cleaned[25:27] == 0).all() and (cleaned[5:25] == 200.0).all()


def test_arrow_judged_by_the_take_own_end():
    """An arrow asks for the end to rise, not to rise more than other takes: a flat end gets the whole rise even
    when the other takes fall."""
    p, _, _ = _perf("Раз два! ↗", baseline={"0": {"slope": -10.0}})
    assert p.marks[0]["added"]["pitch"] == pytest.approx(4.0) and p.fit == pytest.approx(0.0)


def test_octave_runs_far_from_the_voice_are_dropped():
    """A run of octave errors too long for the running median (6 frames at the end) is dropped by the range guard;
    a real rise of 6 semitones stays."""
    from revoice.perform import _without_jumps
    f0 = np.array([200.0] * 20 + [400.0] * 6)
    assert (_without_jumps(f0)[20:] == 0).all()
    rise = np.array([200.0] * 20 + [200 * 2 ** (6 / 12)] * 6)
    assert (_without_jumps(rise) > 0).all()
