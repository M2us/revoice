"""Glossary of terms: which terms a source line contains and whether the translation keeps their fixed target.

Source terms match as whole words. In the translation each target word may carry a case ending: a word matches
when it starts with the target word minus its last two letters (at least three letters kept), so an inflected form
of the target (a Russian case ending) counts for the target. Irregular forms are listed in `forms`.
"""
from collections.abc import Iterable
from dataclasses import dataclass

from revoice.text import normalize, plain_text


@dataclass(frozen=True)
class GlossaryEntry:
    """One term: its fixed translation, extra accepted forms and scope."""

    source: str
    target: str
    forms: tuple[str, ...] = ()
    no_translate: bool = False
    character: str | None = None
    note: str = ""


@dataclass(frozen=True)
class Violation:
    """A term from the source whose fixed translation is missing."""

    source: str
    expected: tuple[str, ...]
    message: str


@dataclass(frozen=True)
class Conflict:
    """One source term translated differently by connected glossaries: (glossary id, target) pairs."""

    source: str
    targets: tuple[tuple[str, str], ...]


def _words(text: str) -> list[str]:
    """Normalised words of a text with markup removed."""
    return normalize(plain_text(text)).split()


def _contains(words: list[str], phrase: list[str], stem: bool) -> bool:
    """True when the phrase occurs as consecutive words, by prefix stems or exactly."""
    if not phrase:
        return False
    keys = [w[:max(3, len(w) - 2)] for w in phrase] if stem else phrase
    for i in range(len(words) - len(phrase) + 1):
        window = words[i:i + len(phrase)]
        if all((t.startswith(k) if stem else t == k) for t, k in zip(window, keys)):
            return True
    return False


def find_terms(source_text: str, entries: Iterable[GlossaryEntry], character: str | None = None) -> list[GlossaryEntry]:
    """Entries whose source term occurs in the text as whole words, scoped to the character."""
    words = _words(source_text)
    return [e for e in entries
            if (e.character is None or e.character == character) and _contains(words, _words(e.source), stem=False)]


def check_translation(source_text: str, translation: str, entries: Iterable[GlossaryEntry],
                      character: str | None = None) -> list[Violation]:
    """Violations: terms found in the source whose target (or a listed form) is not in the translation."""
    words = _words(translation)
    out = []
    for e in find_terms(source_text, entries, character):
        expected = (e.source,) if e.no_translate else (e.target, *e.forms)
        if any(_contains(words, _words(x), stem=True) for x in expected):
            continue
        if e.no_translate:
            message = f"«{e.source}» не переводится и должно остаться как есть"
        else:
            message = f"«{e.source}» переводится как «{e.target}»"
        out.append(Violation(source=e.source, expected=expected, message=message))
    return out


def find_conflicts(glossaries: dict[str, list[GlossaryEntry]]) -> list[Conflict]:
    """Source terms that connected glossaries translate differently."""
    seen: dict[str, list[tuple[str, str, str]]] = {}
    for gid in sorted(glossaries):
        for e in glossaries[gid]:
            seen.setdefault(normalize(e.source), []).append((gid, e.target, e.source))
    out = []
    for items in seen.values():
        if len({normalize(t) for _, t, _ in items}) > 1:
            out.append(Conflict(source=items[0][2], targets=tuple((g, t) for g, t, _ in items)))
    return out
