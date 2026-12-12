"""Fast stand-ins for the real engines, for pipeline tests."""
import numpy as np

from revoice.engines.asr import Transcript
from revoice.text import count_syllables

SR = 24000


def tone(seconds, freq=220.0, sr=SR):
    """A voiced-looking tone with harmonics."""
    t = np.arange(int(seconds * sr)) / sr
    return (0.3 * (np.sin(2 * np.pi * freq * t) + 0.4 * np.sin(4 * np.pi * freq * t))).astype(np.float32)


class FakeTTS:
    """Natural take: syllables/6 × k seconds of tone with a 0.6 s pause in the middle; with duration: exactly that."""

    def __init__(self, k=1.0):
        """k scales the natural length."""
        self.k = k
        self.calls = []

    def synthesize(self, text, ref_audio, ref_text, seed, duration=None):
        """Tone take."""
        self.calls.append({"text": text, "seed": seed, "duration": duration})
        if duration:
            return tone(duration, 200 + seed), SR
        half = count_syllables(text) / 6 * self.k / 2
        return np.concatenate([tone(half, 200 + seed), np.zeros(int(0.6 * SR), np.float32), tone(half, 200 + seed)]), SR


class FakeASR:
    """Returns a fixed text, or echoes the last synthesised text when none is given."""

    def __init__(self, text=None, tts=None):
        """text: what to hear; tts: echo its last call."""
        self.text = text
        self.tts = tts

    def transcribe(self, x, sr, language=None, long_form=False):
        """Fixed transcript."""
        from revoice.text import plain_text
        heard = self.text if self.text is not None else plain_text(self.tts.calls[-1]["text"])
        return Transcript(heard, [], language or "ru")


class FakeAccentizer:
    """Leaves the text unchanged."""

    def process(self, text):
        """No stress marks."""
        return text


class FakeEncoder:
    """Every recording sounds the same."""

    def embed(self, x, sr):
        """Constant unit vector."""
        return np.array([1.0, 0.0])


def _plain_words(text):
    """Words of a text for synthesis (stress marks dropped, punctuation kept on its word)."""
    from revoice.markup import _words
    from revoice.text import plain_text
    return _words(plain_text(text))


class FakeWordTTS:
    """Each word a tone burst (syllables/6 s, 180 + 15 × its number Hz) with 0.08 s between words, 0.4 s after a
    phrase; words listed in boost are 3 semitones higher, 3 dB louder and 15% longer (natural emphasis)."""

    def __init__(self, gap=0.08, boost=(), boost_seeds=None):
        """gap: silence between words; boost: numbers of naturally emphasised words; boost_seeds: only takes with
        these seeds emphasise them (None: every take)."""
        self.gap = gap
        self.boost = set(boost)
        self.boost_seeds = None if boost_seeds is None else set(boost_seeds)
        self.calls = []

    def synthesize(self, text, ref_audio, ref_text, seed, duration=None):
        """Word bursts with 0.1 s of silence at both ends."""
        self.calls.append({"text": text, "seed": seed, "duration": duration})
        parts = [np.zeros(int(0.1 * SR), np.float32)]
        words = _plain_words(text)
        for i, word in enumerate(words):
            freq, gain, length = 180 + 15 * i, 1.0, max(count_syllables(word), 1) / 6
            if i in self.boost and (self.boost_seeds is None or seed in self.boost_seeds):
                freq, gain, length = freq * 2 ** (3 / 12), 10 ** (3 / 20), length * 1.15
            parts.append(gain * tone(length, freq))
            pause = 0.4 if word[-1] in ".!?" else self.gap
            parts.append(np.zeros(int((pause if i + 1 < len(words) else 0.1) * SR), np.float32))
        return np.concatenate(parts).astype(np.float32), SR


class FakeWordASR:
    """Finds the tone bursts (frames within 40 dB of the loudest, gaps of 30 ms or more) and names them with the
    words of the last synthesised text; words numbered in drop get no timing (the text stays whole)."""

    def __init__(self, tts, drop=(), drop_seeds=None):
        """tts: the FakeWordTTS whose last text is heard; drop: word numbers left without timing; drop_seeds: only
        for takes with these seeds (None: every take)."""
        self.tts = tts
        self.drop = set(drop)
        self.drop_seeds = None if drop_seeds is None else set(drop_seeds)

    def transcribe(self, x, sr, language=None, long_form=False):
        """Transcript with word timings found in the samples."""
        x = np.asarray(x, np.float64)
        hop = int(0.01 * sr)
        e = np.sqrt((x[:len(x) // hop * hop].reshape(-1, hop) ** 2).mean(1)) + 1e-12
        loud = e > e.max() * 10 ** (-40 / 20)
        runs, i = [], 0
        while i < len(loud):
            if not loud[i]:
                i += 1
                continue
            j = i
            while j < len(loud) and (loud[j] or loud[j:j + 3].any()):
                j += 1
            runs.append((i * hop / sr, j * hop / sr))
            i = j
        words = _plain_words(self.tts.calls[-1]["text"])
        drop = self.drop if self.drop_seeds is None or self.tts.calls[-1]["seed"] in self.drop_seeds else set()
        timed = [(w, a, b) for n, (w, (a, b)) in enumerate(zip(words, runs)) if n not in drop]
        return Transcript(" ".join(words), timed, language or "ru")


class FixedTTS:
    """Gives back one recorded synthesis whatever it is asked (the golden F5 output)."""

    def __init__(self, raw, sr):
        """Keep the samples."""
        self.raw, self.sr = raw, sr
        self.calls = []

    def synthesize(self, text, ref_audio, ref_text, seed, duration=None):
        """The recorded samples."""
        self.calls.append({"text": text, "seed": seed, "duration": duration})
        return self.raw.copy(), self.sr


class FakeSeparator:
    """Splits a mix with a known voice: voice_fn(x, sr) gives the voice, the rest is the background."""

    def __init__(self, voice_fn):
        """voice_fn(x, sr) -> (frames, channels) voice for the given mix."""
        self.voice_fn = voice_fn
        self.calls = 0

    def separate(self, x, sr):
        """Voice and background of the mix."""
        self.calls += 1
        voice = np.asarray(self.voice_fn(x, sr), np.float32).reshape(x.shape)
        return voice, (np.asarray(x, np.float32) - voice)


class PitchEncoder:
    """A voice print from the dominant frequency: tones an octave apart are different «voices», equal tones the
    same one."""

    def embed(self, x, sr):
        """Unit vector whose angle follows log2 of the strongest frequency between 60 and 1000 Hz."""
        x = np.asarray(x, np.float64)
        x = x.mean(axis=1) if x.ndim > 1 else x
        spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
        freqs = np.fft.rfftfreq(len(x), 1 / sr)
        sel = (freqs > 60) & (freqs < 1000)
        theta = np.log2(freqs[sel][np.argmax(spec[sel])] / 100.0) * np.pi / 2
        return np.array([np.cos(theta), np.sin(theta)])
