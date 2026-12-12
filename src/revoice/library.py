"""The shared library outside projects: characters with their voice samples, and glossaries of terms.

Layout: <root>/characters/<id>/character.yaml (+ refs/<n>.wav) and <root>/glossaries/<id>.yaml. Voice samples are
copied in, so a character does not depend on the project it came from.
"""
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import soundfile

from revoice import media
from revoice.errors import RevoiceError
from revoice.glossary import GlossaryEntry
from revoice.text import normalize
from revoice.yamlio import load_yaml, save_yaml


def slug(name: str) -> str:
    """Id from a name: lower case, spaces as hyphens, letters (Cyrillic too), digits, hyphens and underscores."""
    s = re.sub(r"\s+", "-", unicodedata.normalize("NFC", name).strip().lower())
    s = re.sub(r"[^\w-]", "", s)
    if not s:
        raise RevoiceError(f"Из имени «{name}» не получается идентификатор")
    return s


def now() -> str:
    """Current UTC time in ISO format, seconds precision."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Library:
    """Characters and glossaries stored under one root folder."""

    def __init__(self, root: Path) -> None:
        """Open (or lazily create) a library at root."""
        self.root = Path(root)

    def _char_file(self, character_id: str) -> Path:
        """character.yaml of an id (or a name, slugged), which must exist."""
        path = self.root / "characters" / slug(character_id) / "character.yaml"
        if not path.is_file():
            raise RevoiceError(f"Персонажа «{character_id}» нет в библиотеке {self.root}")
        return path

    def create_character(self, name: str, character_id: str | None = None) -> str:
        """Create a character; returns its id. RevoiceError if the id is taken."""
        cid = slug(character_id or name)
        path = self.root / "characters" / cid / "character.yaml"
        if path.exists():
            raise RevoiceError(f"Персонаж «{cid}» уже есть в библиотеке")
        save_yaml(path, {"id": cid, "name": name, "refs": [], "fx": {"preset": None}, "created": now()})
        return cid

    def character_dir(self, character_id: str) -> Path:
        """Folder of an existing character."""
        return self._char_file(character_id).parent

    def character(self, character_id: str):
        """The character's data (refs, fx, name); a refs list emptied by hand reads as empty."""
        data = load_yaml(self._char_file(character_id))
        data["refs"] = data.get("refs") or []
        return data

    def characters(self) -> list[str]:
        """Ids of all characters, sorted."""
        base = self.root / "characters"
        return sorted(p.parent.name for p in base.glob("*/character.yaml")) if base.is_dir() else []

    def add_reference(self, character_id: str, audio: Path, source: str, start: float | None = None,
                      end: float | None = None, text: str | None = None) -> Path:
        """Copy a voice sample (optionally a start..end segment in seconds) with what it says into the refs.

        @returns the stored WAV path (refs/<n>.wav, n counting from 1).
        """
        path = self._char_file(character_id)
        data = self.character(character_id)
        x, sr = media.decode(Path(audio))
        a = int(round((start or 0.0) * sr))
        b = int(round(end * sr)) if end is not None else len(x)
        if not 0 <= a < b <= len(x):
            raise RevoiceError(f"Отрезок {start}–{end} с вне записи длиной {len(x) / sr:.3f} с")
        refs_dir = path.parent / "refs"
        refs_dir.mkdir(parents=True, exist_ok=True)
        taken = [int(p.stem) for p in refs_dir.glob("*.wav") if p.stem.isdigit()]
        out = refs_dir / f"{max(taken, default=0) + 1}.wav"
        soundfile.write(out, x[a:b], sr, subtype="PCM_16")
        data["refs"].append({"file": f"refs/{out.name}", "source": source, "start": start, "end": end, "text": text,
                             "added": now()})
        save_yaml(path, data)
        return out

    def _gloss_file(self, glossary_id: str) -> Path:
        """Glossary file of an id (or a name, slugged), which must exist."""
        path = self.root / "glossaries" / f"{slug(glossary_id)}.yaml"
        if not path.is_file():
            raise RevoiceError(f"Словаря «{glossary_id}» нет в библиотеке {self.root}")
        return path

    def create_glossary(self, glossary_id: str, name: str) -> Path:
        """Create an empty glossary; RevoiceError if it exists."""
        path = self.root / "glossaries" / f"{slug(glossary_id)}.yaml"
        if path.exists():
            raise RevoiceError(f"Словарь «{glossary_id}» уже есть")
        save_yaml(path, {"name": name, "entries": []})
        return path

    def add_entry(self, glossary_id: str, entry: GlossaryEntry) -> bool:
        """Add an entry; one with the same source (normalised) is replaced in place.

        @returns True when an existing entry was replaced, False when appended.
        """
        path = self._gloss_file(glossary_id)
        data = load_yaml(path)
        data["entries"] = data.get("entries") or []
        item = {"source": entry.source, "target": entry.target, "forms": list(entry.forms),
                "no_translate": entry.no_translate, "character": entry.character, "note": entry.note}
        key = normalize(entry.source)
        for i, old in enumerate(data["entries"]):
            if normalize(str(old["source"])) == key:
                data["entries"][i] = item
                save_yaml(path, data)
                return True
        data["entries"].append(item)
        save_yaml(path, data)
        return False

    def glossary(self, glossary_id: str) -> list[GlossaryEntry]:
        """Entries of a glossary in file order; an entry without source or target names the file and entry."""
        path = self._gloss_file(glossary_id)
        data = load_yaml(path) or {}
        out = []
        for i, e in enumerate(data.get("entries") or [], 1):
            for key in ("source", "target"):
                if not isinstance(e, dict) or e.get(key) in (None, ""):
                    raise RevoiceError(f"{path}: в статье №{i} нет поля «{key}»")
            out.append(GlossaryEntry(source=str(e["source"]), target=str(e["target"]),
                                     forms=tuple(str(f) for f in e.get("forms") or ()),
                                     no_translate=bool(e.get("no_translate", False)), character=e.get("character"),
                                     note=str(e.get("note") or "")))
        return out

    def glossaries(self) -> list[str]:
        """Ids of all glossaries, sorted."""
        base = self.root / "glossaries"
        return sorted(p.stem for p in base.glob("*.yaml")) if base.is_dir() else []
