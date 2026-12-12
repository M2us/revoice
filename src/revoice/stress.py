"""Word stress for synthesis: RUAccent places `+` before stressed vowels; words the user already marked keep the
user's mark. Automatic marks on one-vowel words are dropped: there the stress is unambiguous, and F5 read the mark as
emphasis (an automatic mark on the pronoun "im" made a whole line slower and stressed)."""
import re

from revoice.engines import MODELS, cache_dir

_WORD = re.compile(r"\+?\w[\w+\-]*")
_VOWELS = set("аеёиоуыэюяaeiouy")


class Accentizer:
    """RUAccent loaded once (models in revoice's cache folder)."""

    def __init__(self, model_id: str) -> None:
        """Load the omograph model and the dictionary."""
        from ruaccent import RUAccent
        self.model = RUAccent()
        self.model.load(omograph_model_size=MODELS[model_id]["size"], use_dictionary=True,
                        workdir=str(cache_dir() / "ruaccent"))

    def process(self, text: str) -> str:
        """Text with `+` before every stressed vowel."""
        return self.model.process_all(text)


def add_stress(text: str, accentizer) -> str:
    """Stress marks for every word: the accentizer's, except in words where the user already put a `+`."""
    words = _WORD.findall(text)
    if not words:
        return text
    accented = _WORD.findall(accentizer.process(text.replace("+", "")))
    if len(accented) == len(words):
        chosen = [w if "+" in w else a for w, a in zip(words, accented)]
    else:
        lookup = {a.replace("+", "").lower(): a for a in accented}
        chosen = []
        for w in words:
            a = lookup.get(w.lower())
            chosen.append(w if "+" in w or a is None else (a if w[:1].islower() else a[:1].upper() + a[1:]))
    chosen = [c if "+" in w or sum(ch in _VOWELS for ch in c.lower()) > 1 else c.replace("+", "")
              for w, c in zip(words, chosen)]
    it = iter(chosen)
    return _WORD.sub(lambda m: next(it), text)
