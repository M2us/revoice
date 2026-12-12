"""Prosody of a take: pitch and level of stretches (what a take already does on its own) and changes of pitch and
duration in one Praat PSOLA pass, with a time map that tells where an input moment ends up after time changes."""
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


def _mono(x: np.ndarray) -> np.ndarray:
    """Mono float64 samples."""
    x = np.asarray(x, np.float64)
    return x.mean(axis=1) if x.ndim > 1 else x


def f0_track(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Frame times and F0 in Hz (0 where unvoiced), 10 ms steps, Praat 60–600 Hz as analysis.pitch_contour."""
    import parselmouth
    pitch = parselmouth.Sound(_mono(x), sampling_frequency=sr).to_pitch(time_step=0.01, pitch_floor=60,
                                                                         pitch_ceiling=600)
    return np.asarray(pitch.xs()), np.asarray(pitch.selected_array["frequency"])


def span_semitones(times: np.ndarray, f0: np.ndarray, a: float, b: float, stat: str = "median") -> float | None:
    """Pitch of the voiced frames between a and b in semitones (12·log2 Hz): median, max, or the mean of the first
    or last 20% of them; None without voiced frames."""
    sel = (times >= a) & (times <= b) & (f0 > 0)
    if not sel.any():
        return None
    st = 12 * np.log2(f0[sel])
    edge = max(1, int(round(len(st) * 0.2)))
    if stat == "max":
        return float(st.max())
    if stat == "first":
        return float(st[:edge].mean())
    if stat == "last":
        return float(st[-edge:].mean())
    return float(np.median(st))


def span_db(x: np.ndarray, sr: int, a: float, b: float) -> float:
    """RMS level of the samples between a and b in dB."""
    x = _mono(x)
    seg = x[max(0, int(a * sr)):max(0, int(b * sr))]
    rms = float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
    return 20 * np.log10(rms + 1e-12)


def psola(x: np.ndarray, sr: int, pitch: Callable[[np.ndarray, np.ndarray], np.ndarray] | None,
          duration: list[tuple[float, float]]) -> np.ndarray:
    """Pitch and duration changed by Praat's overlap-add resynthesis; nothing to change returns a plain copy.

    @param pitch: maps the times and Hz of the pitch tier's points to new Hz, or None to keep the pitch.
    @param duration: (second, relative duration) points of a DurationTier, empty to keep the timing.
    """
    if pitch is None and not duration:
        return np.array(x, copy=True)
    import parselmouth
    from parselmouth.praat import call
    snd = parselmouth.Sound(_mono(x), sampling_frequency=sr)
    manip = call(snd, "To Manipulation", 0.01, 75, 600)
    if pitch is not None:
        tier = call(manip, "Extract pitch tier")
        count = int(call(tier, "Get number of points"))
        ts = np.array([call(tier, "Get time from index", i) for i in range(1, count + 1)])
        fs = np.array([call(tier, "Get value at index", i) for i in range(1, count + 1)])
        new = call("Create PitchTier", "shifted", snd.xmin, snd.xmax)
        for t, f in zip(ts, pitch(ts, fs) if count else []):
            call(new, "Add point", float(t), float(f))
        call([new, manip], "Replace pitch tier")
    if duration:
        tier = call("Create DurationTier", "timing", snd.xmin, snd.xmax)
        for t, d in duration:
            call(tier, "Add point", float(t), float(d))
        call([tier, manip], "Replace duration tier")
    return np.asarray(call(manip, "Get resynthesis (overlap-add)").values[0], np.float64)


@dataclass
class TimeMap:
    """Monotone piecewise-linear map from input seconds to output seconds; beyond the ends it goes on with slope 1."""

    points: list[tuple[float, float]]

    def __call__(self, t: float) -> float:
        """Output time of an input time."""
        xs, ys = self._arrays()
        if t <= xs[0]:
            return float(ys[0] + (t - xs[0]))
        if t >= xs[-1]:
            return float(ys[-1] + (t - xs[-1]))
        return float(np.interp(t, xs, ys))

    def _arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Input and output times as arrays."""
        pts = self.points or [(0.0, 0.0)]
        return np.array([p[0] for p in pts], float), np.array([p[1] for p in pts], float)

    def inverse(self, t: float) -> float:
        """Input time of an output time."""
        return TimeMap([(b, a) for a, b in self.points])(t)

    def then(self, other: "TimeMap") -> "TimeMap":
        """This map followed by other."""
        ins = {p[0] for p in self.points} | {self.inverse(p[0]) for p in other.points}
        return TimeMap([(t, other(self(t))) for t in sorted(ins)])

    @staticmethod
    def identity(duration: float) -> "TimeMap":
        """Nothing moves."""
        return TimeMap([(0.0, 0.0), (float(duration), float(duration))])

    @staticmethod
    def scale(factor: float, duration: float) -> "TimeMap":
        """A speed-up by factor (atempo): output time = input time / factor."""
        return TimeMap([(0.0, 0.0), (float(duration), float(duration) / factor)])

    @staticmethod
    def from_duration(points: list[tuple[float, float]], duration: float) -> "TimeMap":
        """Output time as the integral of a DurationTier (linear between points, constant beyond them)."""
        pts = sorted(points)
        if not pts:
            return TimeMap.identity(duration)

        def rel(t: float) -> float:
            """Relative duration at t."""
            return float(np.interp(t, [p[0] for p in pts], [p[1] for p in pts]))

        marks = sorted({0.0, float(duration)} | {min(max(p[0], 0.0), duration) for p in pts})
        out, acc = [(marks[0], 0.0)], 0.0
        for a, b in zip(marks, marks[1:]):
            acc += (b - a) * (rel(a) + rel(b)) / 2
            out.append((b, acc))
        return TimeMap(out)
