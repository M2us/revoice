"""A dubbing project: a folder of sources, lines with their texts and statuses, and its links to the library.

Layout: project.yaml; sources/<sid>/{original.<ext>, source.yaml[, audio.wav for video]};
lines/<sid>-NN/line.yaml. Every edit of text, translation or character is kept in the line's history, and an
upstream edit lowers the status so later stages are redone. Hand-edited files are checked when read: missing
blocks get defaults, a broken value is reported with its file.
"""
import hashlib
import re
import shutil
import tempfile
import unicodedata
from pathlib import Path

import soundfile

from revoice import media
from revoice.errors import RevoiceError
from revoice.glossary import Conflict, GlossaryEntry, find_conflicts
from revoice.library import Library, now
from revoice.settings import load_settings
from revoice.status import STAGE_LABELS, Stage, lower_to, rank
from revoice.yamlio import load_yaml, save_yaml

SUPPORTED_AUDIO = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac", ".opus", ".aiff", ".csmp"}
SUPPORTED_VIDEO = {".mp4", ".mkv", ".mov", ".avi", ".webm"}
LENGTH_MODES = ("strict", "recommend", "none")
CONFIG = "project.yaml"
OWN_FOLDERS = ("sources", "lines", "out")
_LABEL_TO_STAGE = {label: str(stage) for stage, label in STAGE_LABELS.items()}


def _sha256(path: Path) -> str:
    """Hex SHA-256 of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _safe_id(stem: str) -> str:
    """File stem as an id: NFC, case kept, spaces as hyphens, only letters, digits, hyphens and underscores."""
    s = re.sub(r"[^\w-]", "", re.sub(r"\s+", "-", unicodedata.normalize("NFC", stem).strip()))
    return s or "source"


def _with_defaults(config):
    """project.yaml with blocks removed by hand restored to their defaults."""
    config.setdefault("source_language", "auto")
    config.setdefault("target_language", "ru")
    for key, default in (("length", {"mode": "recommend"}), ("output", {"format": "same"}),
                         ("library", {"characters": [], "glossaries": []})):
        if not isinstance(config.get(key), dict):
            config[key] = default
    config["length"].setdefault("mode", "recommend")
    config["output"].setdefault("format", "same")
    for key in ("characters", "glossaries"):
        config["library"][key] = config["library"].get(key) or []
    return config


class Project:
    """A project folder and the shared library it uses."""

    def __init__(self, root: Path, config, library: Library) -> None:
        """Wrap an opened project; use init() or open()."""
        self.root = Path(root)
        self.config = _with_defaults(config)
        self.library = library

    @classmethod
    def init(cls, root: Path, target_language: str = "ru", length_mode: str = "recommend",
             output_format: str = "same", library: Library | None = None) -> "Project":
        """Create a project at root; RevoiceError when one exists there."""
        root = Path(root)
        if (root / CONFIG).exists():
            raise RevoiceError(f"Проект уже есть: {root / CONFIG}")
        if length_mode not in LENGTH_MODES:
            raise RevoiceError(f"Неизвестный режим длины «{length_mode}»; есть: {', '.join(LENGTH_MODES)}")
        config = {"revoice": 1, "source_language": "auto", "target_language": target_language,
                  "length": {"mode": length_mode}, "output": {"format": output_format},
                  "library": {"characters": [], "glossaries": []}}
        save_yaml(root / CONFIG, config)
        return cls(root, load_yaml(root / CONFIG), library or Library(load_settings().library))

    @classmethod
    def open(cls, root: Path, library: Library | None = None) -> "Project":
        """Open the revoice project at root or the nearest folder above it; other tools' project.yaml are skipped."""
        start = Path(root).resolve()
        for folder in (start, *start.parents):
            if (folder / CONFIG).is_file():
                config = load_yaml(folder / CONFIG)
                if isinstance(config, dict) and config.get("revoice"):
                    return cls(folder, config, library or Library(load_settings().library))
        raise RevoiceError(f"Не найден project.yaml проекта revoice в {start} и выше: сначала revoice init")

    def save_config(self) -> bool:
        """Write project.yaml."""
        return save_yaml(self.root / CONFIG, self.config)

    # --- sources ---------------------------------------------------------------------------------------------

    def _sources(self) -> list:
        """Data of all sources."""
        return [load_yaml(f) for f in sorted((self.root / "sources").glob("*/source.yaml"))]

    def source(self, sid: str):
        """A source's data (name, kind, rate, duration, order); its id must be its folder's name."""
        if not sid or "/" in sid or "\\" in sid or sid.startswith("."):
            raise RevoiceError(f"«{sid}» не похоже на имя источника")
        path = self.root / "sources" / sid / "source.yaml"
        if not path.is_file():
            raise RevoiceError(f"Источника «{sid}» нет в проекте")
        data = load_yaml(path)
        if str(data.get("id")) != sid:
            raise RevoiceError(f"{path}: id «{data.get('id')}» не совпадает с папкой источника «{sid}»")
        return data

    def save_source(self, data) -> bool:
        """Write a source's data."""
        return save_yaml(self.root / "sources" / str(data["id"]) / "source.yaml", data)

    def add_file(self, path: Path, sources: list | None = None) -> list[str]:
        """Add one audio or video file as a source with one line spanning it.

        @param {list | None} sources: already loaded sources (a batch passes its list, which is extended).
        @returns the new line ids; RevoiceError for unsupported, broken or already added files.
        """
        path = Path(path)
        sources = self._sources() if sources is None else sources
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_AUDIO | SUPPORTED_VIDEO:
            raise RevoiceError(f"Формат «{suffix or path.name}» не поддерживается: {path.name}")
        if not path.is_file():
            raise RevoiceError(f"Файл не найден: {path}")
        digest = _sha256(path)
        for s in sources:
            if s["sha256"] == digest:
                raise RevoiceError(f"{path.name} уже добавлен как {s['id']}")
        info = media.probe(path)
        base_dir = self.root / "sources"
        base_dir.mkdir(parents=True, exist_ok=True)
        taken = {str(s["id"]).casefold() for s in sources} | {p.name.casefold() for p in base_dir.iterdir()}
        base = sid = _safe_id(path.stem)
        n = 1
        while sid.casefold() in taken:
            n += 1
            sid = f"{base}-{n}"
        data = {"id": sid, "name": path.name, "sha256": digest, "kind": info.kind, "codec": info.codec,
                "sample_rate": info.sample_rate, "channels": info.channels, "duration": round(info.duration, 6),
                "order": max((int(s.get("order", 0)) for s in sources), default=0) + 1, "added": now()}
        tmp = Path(tempfile.mkdtemp(prefix=".adding-", dir=base_dir))
        try:
            shutil.copy2(path, tmp / f"original{suffix}")
            if info.kind == "video":
                x, sr = media.decode(path)
                soundfile.write(tmp / "audio.wav", x, sr, subtype="FLOAT")
            save_yaml(tmp / "source.yaml", data)
            tmp.rename(base_dir / sid)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        sources.append(data)
        line_id = f"{sid}-01"
        self.save_line({"id": line_id, "source": sid, "start": 0.0, "end": round(info.duration, 6),
                        "character": None, "status": str(Stage.IMPORTED), "attention": [],
                        "text": {"asr": None, "edited": None}, "translation": None,
                        "length": {"mode": None, "target": None}, "history": []})
        return [line_id]

    def _own(self, f: Path) -> bool:
        """True for the project's own files (project.yaml, sources/, lines/, out/)."""
        try:
            rel = f.resolve().relative_to(self.root.resolve())
        except ValueError:
            return False
        return rel.parts[0] in OWN_FOLDERS or rel.name == CONFIG

    def add_paths(self, paths: list[Path]) -> dict:
        """Add files and folders (recursively, hidden ones and the project's own skipped); one file failing for
        any reason is a skip with its reason and does not stop the batch.

        @returns {"added": [line ids], "skipped": [{"path", "reason"}]}.
        """
        files = []
        for p in map(Path, paths):
            if p.is_dir():
                files += sorted(f for f in p.rglob("*") if f.is_file()
                                and not any(part.startswith(".") for part in f.relative_to(p).parts))
            else:
                files.append(p)
        sources = self._sources()
        added, skipped = [], []
        for f in files:
            if self._own(f):
                continue
            try:
                added += self.add_file(f, sources)
            except RevoiceError as error:
                skipped.append({"path": str(f), "reason": str(error)})
            except Exception as error:
                skipped.append({"path": str(f), "reason": f"{type(error).__name__}: {error}"})
        return {"added": added, "skipped": skipped}

    # --- lines -----------------------------------------------------------------------------------------------

    def line_ids(self, source: str | None = None) -> list[str]:
        """Line ids by source order and position; with source, only that source's lines (no line files read)."""
        ids = [p.parent.name for p in (self.root / "lines").glob("*/line.yaml") if not p.parent.name.startswith(".")]
        if source is not None:
            ids = [i for i in ids if i.rpartition("-")[0] == source]
        order = {str(s["id"]): int(s.get("order", 0)) for s in self._sources()} if source is None else {}

        def key(line_id: str) -> tuple:
            """Sort key: source order, then the line number."""
            sid, _, num = line_id.rpartition("-")
            return order.get(sid, 1 << 30), sid, int(num) if num.isdigit() else 0

        return sorted(ids, key=key)

    def line(self, line_id: str):
        """A line's data, checked: missing lists get defaults, a Russian status label is understood, a broken
        value is reported with the file. RevoiceError for an unknown id."""
        if not line_id or "/" in line_id or "\\" in line_id or line_id.startswith("."):
            raise RevoiceError(f"«{line_id}» не похоже на имя реплики")
        path = self.root / "lines" / line_id / "line.yaml"
        if not path.is_file():
            raise RevoiceError(f"Реплики «{line_id}» нет в проекте")
        line = load_yaml(path)
        if not isinstance(line, dict):
            raise RevoiceError(f"{path}: ожидается описание реплики")
        for key in ("id", "source", "start", "end", "status"):
            if line.get(key) is None:
                raise RevoiceError(f"{path}: нет поля «{key}»")
        status = _LABEL_TO_STAGE.get(str(line["status"]), str(line["status"]))
        if status not in {str(s) for s in Stage}:
            raise RevoiceError(f"{path}: неизвестный статус «{line['status']}»; есть: {', '.join(map(str, Stage))}")
        line["status"] = status
        if str(line["id"]) != line_id:
            raise RevoiceError(f"{path}: id «{line['id']}» не совпадает с папкой реплики «{line_id}»")
        for key in ("attention", "history"):
            line[key] = line.get(key) or []
        if not isinstance(line.get("text"), dict):
            line["text"] = {"asr": None, "edited": None}
        if not isinstance(line.get("length"), dict):
            line["length"] = {"mode": None, "target": None}
        line.setdefault("character", None)
        line.setdefault("translation", None)
        return line

    def replace_lines(self, sid: str, lines: list[dict]) -> list[str]:
        """Replace a source's lines with recognised ones ({start, end, text, words, language}), numbered in order.

        @returns the new line ids.
        """
        for line_id in self.line_ids(source=sid):
            shutil.rmtree(self.root / "lines" / line_id, ignore_errors=True)
        width = 3 if len(lines) >= 100 else 2
        ids = []
        for i, item in enumerate(lines, 1):
            line_id = f"{sid}-{i:0{width}d}"
            self.save_line({"id": line_id, "source": sid, "start": float(item["start"]), "end": float(item["end"]),
                            "character": None, "status": str(Stage.TRANSCRIBED), "attention": [],
                            "text": {"asr": item["text"], "edited": None}, "translation": None,
                            "length": {"mode": None, "target": None}, "history": [], "words": item["words"],
                            "language": item.get("language")})
            ids.append(line_id)
        return ids

    def _ordered(self, sid: str) -> list:
        """A source's lines by start time."""
        return sorted((self.line(i) for i in self.line_ids(source=sid)), key=lambda x: float(x["start"]))

    def _renumber(self, sid: str) -> dict[str, str]:
        """Number a source's lines -01… again in order of their start (folders move with their takes).

        @returns {old id: new id} for the lines whose id changed.
        """
        lines = self._ordered(sid)
        width = 3 if len(lines) >= 100 else 2
        moves = {str(x["id"]): f"{sid}-{i:0{width}d}" for i, x in enumerate(lines, 1)}
        moves = {old: new for old, new in moves.items() if old != new}
        base = self.root / "lines"
        for old in moves:
            (base / old).rename(base / f".renumber-{old}")
        for old, new in moves.items():
            (base / f".renumber-{old}").rename(base / new)
            line = load_yaml(base / new / "line.yaml")
            line["history"] = line.get("history") or []
            self.record(line, "id", old, new)
            line["id"] = new
            self.save_line(line)
        return moves

    def _reset_text(self, line, why: str) -> bool:
        """After a change of bounds the line must be recognised again; a translation it keeps is flagged stale."""
        self.record(line, "text", dict(line["text"]), {"asr": None, "edited": None})
        line["text"] = {"asr": None, "edited": None}
        line.pop("words", None)
        line["status"] = str(Stage.IMPORTED)
        self.clear_attention(line, "two-voices")
        self.clear_attention(line, "no-speech")
        if line["translation"]:
            self.add_attention(line, "stale-translation", f"перевод сделан до того, как {why}")
        return True

    def cut_line(self, line_id: str, at: float) -> list[str]:
        """Cut a line in two at a second of its source; both need recognising again.

        @returns the ids of the two lines after renumbering.
        """
        line = self.line(line_id)
        sid = str(line["source"])
        if not float(line["start"]) < at < float(line["end"]):
            raise RevoiceError(f"{at} с вне реплики {line_id} ({line['start']}–{line['end']} с)")
        taken = max(int(i.rpartition("-")[2]) for i in self.line_ids(source=sid))
        second = {"id": f"{sid}-{taken + 1:02d}", "source": sid, "start": float(at), "end": float(line["end"]),
                  "character": line["character"], "status": str(Stage.IMPORTED), "attention": [],
                  "text": {"asr": None, "edited": None}, "translation": None,
                  "length": {"mode": None, "target": None}, "history": []}
        self.record(second, "cut", None, f"вторая часть {line_id}")
        self.record(line, "cut", None, f"разрезана на {at} с")
        self.record(line, "end", line["end"], float(at))
        line["end"] = float(at)
        self._reset_text(line, "реплику разрезали")
        self.save_line(line)
        self.save_line(second)
        moves = self._renumber(sid)
        return [moves.get(line_id, line_id), moves.get(second["id"], second["id"])]

    def join_line(self, line_id: str, force: bool = False) -> str:
        """Join a line with the next line of its source; a next line with a translation or takes needs force.

        @returns the joined line's id after renumbering.
        """
        line = self.line(line_id)
        sid = str(line["source"])
        order = [str(x["id"]) for x in self._ordered(sid)]
        pos = order.index(line_id)
        if pos + 1 >= len(order):
            raise RevoiceError(f"После реплики {line_id} нет реплики, с которой склеить")
        nxt = self.line(order[pos + 1])
        takes = self.root / "lines" / order[pos + 1] / "takes"
        if (nxt["translation"] or (takes.is_dir() and any(takes.iterdir()))) and not force:
            raise RevoiceError(f"У реплики {order[pos + 1]} есть перевод или дубли, склейка их уберёт: "
                               f"повторите с --force")
        self.record(line, "join", None, f"склеена с {nxt['id']}")
        self.record(line, "end", line["end"], nxt["end"])
        line["end"] = float(nxt["end"])
        joined = " ".join(str(t) for t in (line["translation"], nxt["translation"]) if t)
        if joined != (line["translation"] or ""):
            self.record(line, "translation", line["translation"], joined or None)
            line["translation"] = joined or None
        self._reset_text(line, "реплики склеили")
        self.save_line(line)
        shutil.rmtree(self.root / "lines" / order[pos + 1])
        return self._renumber(sid).get(line_id, line_id)

    def set_bounds(self, line_id: str, start: float, end: float) -> bool:
        """Move a line's bounds within its source without crossing its neighbours; it needs recognising again."""
        line = self.line(line_id)
        sid = str(line["source"])
        duration = float(self.source(sid).get("duration") or 0)
        if not 0 <= start < end <= duration + 1e-6:
            raise RevoiceError(f"Границы {start}–{end} с вне записи длиной {duration:.3f} с")
        order = self._ordered(sid)
        pos = [str(x["id"]) for x in order].index(line_id)
        if pos > 0 and start < float(order[pos - 1]["end"]):
            raise RevoiceError(f"Начало налезает на реплику {order[pos - 1]['id']} (она до {order[pos - 1]['end']} с)")
        if pos + 1 < len(order) and end > float(order[pos + 1]["start"]):
            raise RevoiceError(f"Конец налезает на реплику {order[pos + 1]['id']} (она с {order[pos + 1]['start']} с)")
        self.record(line, "bounds", [line["start"], line["end"]], [float(start), float(end)])
        line["start"], line["end"] = float(start), float(end)
        self._reset_text(line, "границы реплики сдвинули")
        return self.save_line(line)

    def save_line(self, line) -> bool:
        """Write a line's data."""
        return save_yaml(self.root / "lines" / str(line["id"]) / "line.yaml", line)

    def record(self, line, field: str, old, new) -> bool:
        """Append a history entry."""
        line["history"].append({"time": now(), "field": field, "old": old, "new": new})
        return True

    def add_attention(self, line, code: str, message: str) -> bool:
        """Set an attention item; one with the same code is replaced."""
        self.clear_attention(line, code)
        line["attention"].append({"code": code, "message": message})
        return True

    def clear_attention(self, line, code: str) -> bool:
        """Remove attention items with the code; True when one was removed."""
        keep = [a for a in line["attention"] if a["code"] != code]
        removed = len(keep) != len(line["attention"])
        line["attention"] = keep
        return removed

    def set_text(self, line_id: str, text: str):
        """Store the corrected source text; the line becomes text-checked, a translation is flagged stale."""
        line = self.line(line_id)
        self.record(line, "text", line["text"]["edited"], text)
        line["text"]["edited"] = text
        line["status"] = str(Stage.TEXT_CHECKED)
        if line["translation"] is not None:
            self.add_attention(line, "stale-translation", "перевод сделан по старому тексту")
        self.save_line(line)
        return line

    def accept_text(self, line_id: str):
        """Accept the recognised text as correct; RevoiceError when there is no text yet."""
        line = self.line(line_id)
        if not (line["text"]["edited"] or line["text"]["asr"]):
            raise RevoiceError(f"У реплики {line_id} ещё нет текста")
        if rank(line["status"]) < rank(Stage.TEXT_CHECKED):
            line["status"] = str(Stage.TEXT_CHECKED)
            self.save_line(line)
        return line

    def assign_character(self, line_id: str, character_id: str):
        """Set who speaks; only connected characters. A voiced line goes back to translated."""
        if character_id not in list(self.config["library"]["characters"]):
            raise RevoiceError(f"Персонаж «{character_id}» не подключён к проекту: revoice connect")
        line = self.line(line_id)
        self.record(line, "character", line["character"], character_id)
        line["character"] = character_id
        self.clear_attention(line, "who")
        lower_to(line, Stage.TRANSLATED)
        self.save_line(line)
        return line

    def set_length(self, mode: str, line_id: str | None = None, target: float | None = None) -> bool:
        """Length mode (and optional target seconds) for one line or, without a line, the project default."""
        if mode not in LENGTH_MODES:
            raise RevoiceError(f"Неизвестный режим длины «{mode}»; есть: {', '.join(LENGTH_MODES)}")
        if line_id is None:
            self.config["length"]["mode"] = mode
            return self.save_config()
        line = self.line(line_id)
        self.record(line, "length", dict(line["length"]), {"mode": mode, "target": target})
        line["length"] = {"mode": mode, "target": target}
        return self.save_line(line)

    # --- library ---------------------------------------------------------------------------------------------

    def connect(self, characters: list[str] = (), glossaries: list[str] = ()) -> list[Conflict]:
        """Connect library characters and glossaries; returns conflicts between the connected glossaries."""
        known_c, known_g = set(self.library.characters()), set(self.library.glossaries())
        for cid in characters:
            if cid not in known_c:
                raise RevoiceError(f"Персонажа «{cid}» нет в библиотеке {self.library.root}")
        for gid in glossaries:
            if gid not in known_g:
                raise RevoiceError(f"Словаря «{gid}» нет в библиотеке {self.library.root}")
        lib = self.config["library"]
        for key, items in (("characters", characters), ("glossaries", glossaries)):
            for item in items:
                if item not in list(lib[key]):
                    lib[key].append(item)
        self.save_config()
        return find_conflicts(self.entries())

    def entries(self) -> dict[str, list[GlossaryEntry]]:
        """Entries of every connected glossary by glossary id."""
        return {gid: self.library.glossary(gid) for gid in self.config["library"]["glossaries"]}
