"""Words of a take bound to time: the text's words matched to Whisper's word timings (which every take already gets
from back-recognition), the words Whisper missed placed between their neighbours by syllables, and the edges moved
to the quietest spot nearby, since Whisper's times are off by up to ~0.1 s and a pause cut there would split a
syllable."""
from dataclasses import dataclass

import numpy as np

from revoice.text import count_syllables, normalize

MAX_WORD_DIFF = 0.5
_FRAME = 0.005


@dataclass(frozen=True)
class WordTime:
    """Start and end of a word in seconds; matched False when it was placed between matched neighbours."""

    start: float
    end: float
    matched: bool


def _ratio(a: str, b: str) -> float:
    """Edit distance of two normalised words over the longer length (0 same, 1 nothing in common)."""
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[len(b)] / max(len(a), len(b), 1)


def _pairs(words: list[str], heard: list[str]) -> list[tuple[int, int]]:
    """Best monotone matching of word numbers (Needleman–Wunsch, similar words only, gaps free)."""
    a, b = [normalize(w) for w in words], [normalize(h) for h in heard]
    n, m = len(a), len(b)
    score = np.zeros((n + 1, m + 1))
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            r = _ratio(a[i - 1], b[j - 1])
            diag = score[i - 1, j - 1] + (1 - r) if r <= MAX_WORD_DIFF else -1.0
            score[i, j] = max(score[i - 1, j], score[i, j - 1], diag)
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        r = _ratio(a[i - 1], b[j - 1])
        if r <= MAX_WORD_DIFF and np.isclose(score[i, j], score[i - 1, j - 1] + (1 - r)):
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif np.isclose(score[i, j], score[i - 1, j]):
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def align_words(words: list[str], heard: list[tuple[str, float, float]], duration: float) -> list[WordTime] | None:
    """Times of the text's words from Whisper's (word, start, end); None when fewer than half of them were found.

    @param duration: length of the take, the end for words after the last found one.
    """
    if not words:
        return []
    found = {i: heard[j] for i, j in _pairs(words, [h[0] for h in heard])}
    if 2 * len(found) < len(words):
        return None
    times: list[WordTime | None] = [WordTime(float(found[i][1]), float(found[i][2]), True) if i in found else None
                                    for i in range(len(words))]
    i = 0
    while i < len(words):
        if times[i] is not None:
            i += 1
            continue
        j = i
        while j < len(words) and times[j] is None:
            j += 1
        t0 = times[i - 1].end if i > 0 else 0.0
        t1 = times[j].start if j < len(words) else float(duration)
        weights = [max(count_syllables(w), 1) for w in words[i:j]]
        edges = t0 + (t1 - t0) * np.cumsum([0] + weights) / sum(weights)
        for k in range(i, j):
            times[k] = WordTime(float(edges[k - i]), float(edges[k - i + 1]), False)
        i = j
    return times


def snap_boundaries(times: list[WordTime], x: np.ndarray, sr: int, window: float = 0.06) -> list[WordTime]:
    """Each word end moved to the start of the quietest 5 ms frame within ±window, each start to the end of one;
    an overlap with the previous word is settled at the middle."""
    x = np.asarray(x, np.float64)
    x = x.mean(axis=1) if x.ndim > 1 else x
    hop = max(1, int(_FRAME * sr))
    n = len(x) // hop
    if n == 0:
        return list(times)
    e = np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1))

    def quiet(t: float, last: bool) -> float:
        """Time of the quietest frame near t: its start for an end, its end for a start."""
        lo, hi = max(0, int((t - window) * sr / hop)), min(n, int(np.ceil((t + window) * sr / hop)))
        if hi <= lo:
            return t
        part = e[lo:hi]
        best = np.flatnonzero(part <= part.min())
        f = lo + (best[-1] if last else best[0])
        return float((f + 1) * hop / sr if last else f * hop / sr)

    out: list[WordTime] = []
    for w in times:
        start, end = quiet(w.start, True), quiet(w.end, False)
        if end <= start:
            start, end = w.start, w.end
        if out and start < out[-1].end:
            mid = (start + out[-1].end) / 2
            out[-1] = WordTime(out[-1].start, mid, out[-1].matched)
            start = mid
        out.append(WordTime(start, end, w.matched))
    return out
