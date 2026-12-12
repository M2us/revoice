"""Text helpers: plain text from the performance markup, normalised text for matching, syllable estimates.

plain_text is the light markup strip the foundation needs (glossary checks, length estimates); the full markup
parser with exact operations comes in plan 3.
"""
import re
import unicodedata

SYLLABLES_PER_SECOND = 6.0
VOWELS = set("аеёиоуыэюяaeiouy")
_SPAN = re.compile(r"\{[^{}:]*:\s*([^{}]*)\}")
_POINT = re.compile(r"\[[^\]]*\]")
_STRESS = re.compile(r"\+(?=[^\W\d_])")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.!?;:…])")


def plain_text(marked: str, keep_stress: bool = False) -> str:
    """Text without markup: no @-lines, [points], {span: …} wrappers, * or arrows; stress pluses go too unless
    keep_stress (the text handed to synthesis keeps them)."""
    lines = [line for line in marked.splitlines() if not line.strip().startswith("@")]
    text = _POINT.sub(" ", " ".join(lines))
    previous = None
    while previous != text:
        previous = text
        text = _SPAN.sub(r"\1", text)
    text = text.replace("*", "").replace("↗", " ").replace("↘", " ")
    if not keep_stress:
        text = _STRESS.sub("", text)
    text = re.sub(r"\s+", " ", text)
    return _SPACE_BEFORE_PUNCT.sub(r"\1", text).strip()


def normalize(text: str) -> str:
    """NFC, acute stress marks dropped, lower case, yo (U+0451) as ye (U+0435), punctuation removed (inner hyphens stay), single spaces."""
    text = unicodedata.normalize("NFC", text).replace("\u0301", "").lower().replace("ё", "е")
    text = re.sub(r"[^\w\s-]|_", " ", text)
    text = re.sub(r"(?<!\w)-|-(?!\w)", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def count_syllables(text: str) -> int:
    """Number of vowels in the plain text, a syllable estimate for Russian and English."""
    return sum(1 for ch in plain_text(text).lower() if ch in VOWELS)


def estimate_seconds(text: str) -> float:
    """Spoken length estimate at SYLLABLES_PER_SECOND."""
    return count_syllables(text) / SYLLABLES_PER_SECOND
