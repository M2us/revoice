"""Operations with JSON answers: the one layer both the command line and the MCP server call.

Every operation takes plain arguments (paths as strings) and returns a JSON-compatible dict; failures raise
RevoiceError with a readable message.
"""
import json
from collections.abc import Callable
from pathlib import Path

from revoice import doctor as _doctor
from revoice import progress
from revoice import export as _export
from revoice.markup import parse
from revoice.voice import perform_line, performable_takes, voice_line
from revoice.transcribe import transcribe_line
from revoice.yamlio import load_yaml
from revoice.brief import apply_translation, translation_brief
from revoice.errors import RevoiceError
from revoice.glossary import GlossaryEntry
from revoice.library import Library
from revoice.project import Project
from revoice.reference import source_voice_path
from revoice.separate import separate_source
from revoice.split import split_source
from revoice.speakers import group_name as _group_name
from revoice.speakers import speakers as _speakers
from revoice.settings import MODEL_SETS, active_models, load_settings, save_settings, set_model, use_model_set
from revoice.status import STAGE_LABELS, Stage

NEXT_STEP = {Stage.IMPORTED: "распознать", Stage.TRANSCRIBED: "проверить текст", Stage.TEXT_CHECKED: "перевести",
             Stage.TRANSLATED: "озвучить", Stage.VOICED: "прослушать и принять", Stage.APPROVED: None}


def _plain(obj):
    """Plain JSON types from YAML containers (CommentedMap, CommentedSeq)."""
    return json.loads(json.dumps(obj, ensure_ascii=False, default=str))


def _library() -> Library:
    """The shared library named by the settings."""
    return Library(load_settings().library)


def _project(project: str) -> Project:
    """Open the project at or above a path."""
    return Project.open(Path(project), library=_library())


def init(path: str, target_language: str = "ru", length_mode: str = "recommend", output_format: str = "same") -> dict:
    """Create a project folder. length_mode: strict | recommend | none; output_format: same or a suffix."""
    p = Project.init(Path(path), target_language=target_language, length_mode=length_mode,
                     output_format=output_format, library=_library())
    return {"project": str(p.root), "config": _plain(p.config)}


def add(project: str, paths: list[str]) -> dict:
    """Add audio/video/CSMP files or folders (recursively); bad files are skipped with a reason."""
    return _project(project).add_paths([Path(p) for p in paths])


def status(project: str, stage: str | None = None, character: str | None = None) -> dict:
    """Lines with status, character, texts and attention, optionally filtered; counts per status."""
    p = _project(project)
    lines, counts = [], {}
    for line_id in p.line_ids():
        line = p.line(line_id)
        if (stage and line["status"] != stage) or (character and line["character"] != character):
            continue
        counts[line["status"]] = counts.get(line["status"], 0) + 1
        lines.append({"line": line_id, "status": line["status"], "label": STAGE_LABELS[Stage(line["status"])],
                      "character": line["character"], "text": line["text"]["edited"] or line["text"]["asr"],
                      "translation": line["translation"], "attention": _plain(line["attention"])})
    return {"lines": lines, "counts": counts}


def todo(project: str) -> dict:
    """What is left: per line the next step and anything that needs attention; approved lines are omitted.

    A voiced line also lists `listen`: the chosen take and the next best ones by score (up to 3 in all), for the user
    to compare by ear, since F5 takes differ in delivery.
    """
    p = _project(project)
    st = status(project)
    lines = []
    for x in st["lines"]:
        step = NEXT_STEP[Stage(x["status"])]
        if step is None and not x["attention"]:
            continue
        item = {"line": x["line"], "status": x["status"], "next": step, "attention": x["attention"]}
        if x["status"] == "voiced":
            item["listen"] = _best_takes(p, x["line"])
            note = _heavy_note(p, x["line"])
            if note:
                item["note"] = note
        lines.append(item)
    unheard = []
    for s in p._sources():
        spans = [(float(p.line(i)["start"]), float(p.line(i)["end"])) for i in p.line_ids(source=str(s["id"]))]
        left = [u for u in s.get("unheard") or [] if not any(a <= u[0] + 0.05 and b >= u[1] - 0.05 for a, b in spans)]
        if left:
            unheard.append({"source": str(s["id"]), "spans": _plain(left)})
    return {"lines": lines, "counts": st["counts"], "unheard": unheard}


def _heavy_note(p: Project, line: str) -> str | None:
    """A hint when processing had to add a lot of a mark to the chosen take (more takes may do it naturally)."""
    take = p.line(line).get("take")
    meta_path = p.root / "lines" / line / "takes" / f"{take}.yaml"
    if not take or not meta_path.is_file():
        return None
    heavy = []
    for mark in load_yaml(meta_path).get("marks") or []:
        if not mark.get("major"):
            continue
        added = mark.get("added") or {}
        parts = []
        if added.get("pitch"):
            parts.append(f"{float(added['pitch']):+.1f} пт".replace(".", ","))
        if added.get("duration") and abs(float(added["duration"]) - 1) > 1e-6:
            parts.append(f"длительность ×{float(added['duration']):.2f}".replace(".", ","))
        heavy.append(f"{mark['label']} {', '.join(parts)}".strip())
    if not heavy:
        return None
    return f"обработка добавила много: {'; '.join(heavy)}; можно сделать ещё дублей (revoice voice --line {line})"


def _best_takes(p: Project, line: str, count: int = 3) -> list[int]:
    """The chosen take first, then the best others by score."""
    folder = p.root / "lines" / line / "takes"
    metas = [load_yaml(f) for f in folder.glob("*.yaml")] if folder.is_dir() else []
    chosen = p.line(line).get("take")
    ranked = [int(m["n"]) for m in sorted(metas, key=lambda m: -float(m.get("score", 0))) if int(m["n"]) != chosen]
    return ([int(chosen)] if chosen else []) + ranked[:count - (1 if chosen else 0)]


def text_set(project: str, line: str, text: str) -> dict:
    """Store the corrected source text of a line (marks the text checked)."""
    data = _project(project).set_text(line, text)
    return {"line": line, "status": data["status"], "attention": _plain(data["attention"])}


def text_accept(project: str, line: str) -> dict:
    """Accept the recognised text of a line as correct."""
    return {"line": line, "status": _project(project).accept_text(line)["status"]}


def brief(project: str, line: str) -> dict:
    """Translation brief: text, neighbours, character, glossary terms, length target (a recommendation)."""
    return _plain(translation_brief(_project(project), line))


def translate(project: str, line: str, text: str) -> dict:
    """Store the Russian translation (markup allowed) and get glossary violations and the length estimate.

    When takes of the same words exist (only the markup changed), the markup is performed on them at once and the
    answer carries "performed"; a failure there keeps the translation and flags the line perform-failed.
    """
    p = _project(project)
    result = apply_translation(p, line, text)
    if performable_takes(p, line, parse(text).synth)[0]:
        try:
            result["performed"] = perform_line(p, line)
        except Exception as error:
            message = str(error) if isinstance(error, RevoiceError) else f"{type(error).__name__}: {error}"
            data = p.line(line)
            p.add_attention(data, "perform-failed", f"разметку не удалось исполнить: {message}")
            p.save_line(data)
            result["perform_error"] = message
    return _plain(result)


def length_set(project: str, mode: str, line: str | None = None, target: float | None = None) -> dict:
    """Length mode strict | recommend | none for a line (with optional target seconds) or the project default."""
    _project(project).set_length(mode, line, target)
    return {"mode": mode, "line": line, "target": target}


def character_create(name: str, id: str | None = None) -> dict:
    """Create a character in the shared library; returns its id."""
    return {"character": _library().create_character(name, id)}


def character_list() -> dict:
    """Characters of the shared library with their sample counts."""
    lib = _library()
    return {"characters": [{"id": c, "name": lib.character(c)["name"], "refs": len(lib.character(c)["refs"])}
                           for c in lib.characters()]}


def character_assign(project: str, line: str, character: str) -> dict:
    """Set who speaks a line (the character must be connected to the project)."""
    return {"line": line, "character": _project(project).assign_character(line, character)["character"]}


def character_ref(character: str, project: str, line: str) -> dict:
    """Use a line's stretch of its source as a voice sample of the character."""
    p = _project(project)
    data = p.line(line)
    text = data["text"]["edited"] or data["text"]["asr"]
    if not text:
        raise RevoiceError(f"У реплики {line} нет текста: сначала распознайте или задайте текст реплики")
    out = p.library.add_reference(character, source_voice_path(p, str(data["source"])), source=f"{p.root.name}/{line}",
                                  start=float(data["start"]), end=float(data["end"]), text=text)
    return {"character": character, "file": str(out)}


def glossary_create(id: str, name: str) -> dict:
    """Create a glossary in the shared library."""
    path = _library().create_glossary(id, name)
    return {"glossary": path.stem, "file": str(path)}


def glossary_add(glossary: str, source: str, target: str, forms: list[str] | None = None, no_translate: bool = False,
                 character: str | None = None, note: str = "") -> dict:
    """Add or replace a glossary entry (forms: other accepted spellings of the target)."""
    entry = GlossaryEntry(source=source, target=target, forms=tuple(forms or ()), no_translate=no_translate,
                          character=character, note=note)
    return {"glossary": glossary, "replaced": _library().add_entry(glossary, entry)}


def glossary_show(glossary: str) -> dict:
    """Entries of a glossary."""
    return {"glossary": glossary, "entries": [
        {"source": e.source, "target": e.target, "forms": list(e.forms), "no_translate": e.no_translate,
         "character": e.character, "note": e.note} for e in _library().glossary(glossary)]}


def connect(project: str, characters: list[str] | None = None, glossaries: list[str] | None = None) -> dict:
    """Connect library characters and glossaries to the project; reports glossary conflicts."""
    conflicts = _project(project).connect(characters or [], glossaries or [])
    return {"conflicts": [{"source": c.source, "targets": [list(t) for t in c.targets]} for c in conflicts]}


def models_show() -> dict:
    """Current model set, the models per stage, all known sets and the library location."""
    s = load_settings()
    return {"model_set": s.model_set, "models": active_models(s), "overrides": dict(s.overrides), "sets": MODEL_SETS,
            "library": str(s.library)}


def models_use(name: str) -> dict:
    """Switch to a named model set (quality | light); clears per-stage overrides."""
    save_settings(use_model_set(load_settings(), name))
    return models_show()


def models_set(stage: str, model: str) -> dict:
    """Use a specific model for one stage (asr | tts | vc | separate)."""
    save_settings(set_model(load_settings(), stage, model))
    return models_show()


def models_check() -> dict:
    """Models the current set needs: what each does, download size, source, license, and whether it is here.

    Show the missing ones to the person and ask before models_download: the download is large and the Russian F5
    weights are for non-commercial use only.
    """
    from revoice import downloads
    return downloads.check()


def models_download(models: list[str] | None = None) -> dict:
    """Download the missing models of the current set (or just the given ids) after the person agreed.

    @returns {"done", "failed"} plus the models_check report.
    """
    from revoice import downloads
    return downloads.fetch(models)


def doctor() -> dict:
    """Check ffmpeg, memory and accelerators, advise a model set and name the models still to download."""
    return _doctor.doctor()


def _batch(p: Project, ids: list[str], work, stage: str = "") -> dict:
    """Run work(line_id) for each id, reporting progress; one failure is reported and the batch goes on."""
    done, failed = [], []
    for n, line_id in enumerate(ids, 1):
        progress.report(stage, n, len(ids), line_id)
        try:
            done.append(_plain(work(line_id)))
        except Exception as error:
            failed.append({"line": line_id, "error": str(error) if isinstance(error, RevoiceError)
                           else f"{type(error).__name__}: {error}"})
    return {"done": done, "failed": failed}


def _pick(p: Project, lines: list[str] | None, statuses: set[str]) -> list[str]:
    """The given lines, or every line whose status is in statuses."""
    if lines:
        return list(lines)
    return [i for i in p.line_ids() if p.line(i)["status"] in statuses]


def separate(project: str, sources: list[str] | None = None, mode: str | None = None, force: bool = False) -> dict:
    """Separate voice from background per source (default: every source); mode auto | on | off."""
    p = _project(project)
    ids = list(sources) if sources else [str(s["id"]) for s in p._sources()]
    done, failed = [], []
    for n, sid in enumerate(ids, 1):
        progress.report("separate", n, len(ids), sid)
        try:
            done.append(_plain(separate_source(p, sid, mode, force)))
        except Exception as error:
            failed.append({"source": sid, "error": str(error) if isinstance(error, RevoiceError)
                           else f"{type(error).__name__}: {error}"})
    return {"done": done, "failed": failed}


def split(project: str, sources: list[str] | None = None, force: bool = False) -> dict:
    """Split recordings into lines by their recognised phrases (default: sources never split; name a source to split
    it again); force replaces lines with work on them."""
    p = _project(project)
    every = p._sources()
    ids = list(sources) if sources else [str(s["id"]) for s in every if not s.get("split")]
    skipped = [] if sources else [{"source": str(s["id"]), "reason": "уже разрезан; чтобы разрезать заново, "
                                   "укажите --source"} for s in every if s.get("split")]
    done, failed = [], []
    for n, sid in enumerate(ids, 1):
        progress.report("split", n, len(ids), sid)
        try:
            done.append(_plain(split_source(p, sid, force)))
        except Exception as error:
            failed.append({"source": sid, "error": str(error) if isinstance(error, RevoiceError)
                           else f"{type(error).__name__}: {error}"})
    return {"done": done, "failed": failed, "skipped": skipped}


def line_cut(project: str, line: str, at: float) -> dict:
    """Cut a line in two at a second of its source (lines are renumbered in order)."""
    return {"lines": _project(project).cut_line(line, float(at))}


def line_join(project: str, line: str, force: bool = False) -> dict:
    """Join a line with the next one (force when the next has a translation or takes)."""
    return {"line": _project(project).join_line(line, force)}


def line_bounds(project: str, line: str, start: float, end: float) -> dict:
    """Move a line's bounds in seconds of its source."""
    _project(project).set_bounds(line, float(start), float(end))
    return {"line": line, "start": float(start), "end": float(end)}


def speakers(project: str, sources: list[str] | None = None) -> dict:
    """Group the lines of the given sources (default: all) by voice and match the groups to characters."""
    p = _project(project)
    ids = [i for i in p.line_ids() if not sources or i.rpartition("-")[0] in sources]
    return _plain(_speakers(p, ids))


def group_name(project: str, group: str, character: str) -> dict:
    """Give a voice group a library character (adding samples when it has none)."""
    return _plain(_group_name(_project(project), group, character))


def transcribe(project: str, lines: list[str] | None = None, force: bool = False) -> dict:
    """Recognise lines (default: all not yet recognised; force re-recognises)."""
    p = _project(project)
    ids = list(lines) if lines else [i for i in p.line_ids() if force or not p.line(i)["text"]["asr"]]
    return _batch(p, ids, lambda i: transcribe_line(p, i, force=force), "transcribe")


def voice(project: str, lines: list[str] | None = None, takes: int = 5) -> dict:
    """Voice lines with `takes` new takes each (default: all translated, not yet voiced lines)."""
    p = _project(project)
    return _batch(p, _pick(p, lines, {"translated"}), lambda i: voice_line(p, i, takes=takes), "voice")


def perform(project: str, lines: list[str] | None = None) -> dict:
    """Perform the current markup on existing takes without synthesis (default: translated lines whose takes have
    the same words)."""
    p = _project(project)

    def ready(line_id: str) -> bool:
        """A translated line with takes of the same words."""
        data = p.line(line_id)
        if data["status"] != "translated" or not data["translation"]:
            return False
        try:
            return bool(performable_takes(p, line_id, parse(str(data["translation"])).synth)[0])
        except RevoiceError:
            return False

    ids = list(lines) if lines else [i for i in p.line_ids() if ready(i)]
    return _batch(p, ids, lambda i: perform_line(p, i), "perform")


def takes(project: str, line: str) -> dict:
    """All takes of a line with their scores and which one is chosen."""
    p = _project(project)
    folder = p.root / "lines" / line / "takes"
    items = [_plain(load_yaml(f)) for f in sorted(folder.glob("*.yaml"), key=lambda f: int(f.stem))] \
        if folder.is_dir() else []
    return {"line": line, "chosen": p.line(line).get("take"), "takes": items}


def choose(project: str, line: str, take: int) -> dict:
    """Choose another take for a line by hand (later markup edits keep it) and render it."""
    p = _project(project)
    data = p.line(line)
    if not (p.root / "lines" / line / "takes" / f"{int(take)}.wav").is_file():
        raise RevoiceError(f"Нет дубля {take} у реплики {line}")
    p.record(data, "take", data.get("take"), int(take))
    data["take"] = int(take)
    data["take_manual"] = True
    p.save_line(data)
    path = _export.render_line(p, line)
    return {"line": line, "take": int(take), "render": str(path)}


def render(project: str, lines: list[str] | None = None) -> dict:
    """Bring the chosen takes to the original's sound (default: all voiced lines)."""
    p = _project(project)
    return _batch(p, _pick(p, lines, {"voiced", "approved"}),
                  lambda i: {"line": i, "file": str(_export.render_line(p, i))}, "render")


def export(project: str, sources: list[str] | None = None, format: str | None = None, out: str | None = None,
           keep_original: bool = False, compare: bool = False, stems: bool = False) -> dict:
    """Write sources with their Russian lines (default: every source with a voiced line); compare files and the
    Russian voices and background apart (stems) on request."""
    p = _project(project)
    if not sources:
        voiced = [p.line(i) for i in _pick(p, None, {"voiced", "approved"})]
        sources = sorted({str(x["source"]) for x in voiced})
    done, failed = [], []
    for n, sid in enumerate(sources, 1):
        progress.report("export", n, len(sources), sid)
        try:
            done.append(_export.export_source(p, sid, format, Path(out) if out else None, keep_original, compare,
                                              stems))
        except Exception as error:
            failed.append({"source": sid, "error": str(error) if isinstance(error, RevoiceError)
                           else f"{type(error).__name__}: {error}"})
    return {"done": done, "failed": failed}


def approve(project: str, line: str) -> dict:
    """Accept a voiced line."""
    return _export.approve(_project(project), line)


OPS: dict[str, Callable[..., dict]] = {f.__name__: f for f in (
    init, add, status, todo, text_set, text_accept, brief, translate, length_set, character_create, character_list,
    character_assign, character_ref, glossary_create, glossary_add, glossary_show, connect, models_show, models_use,
    models_set, models_check, models_download, doctor, separate, split, line_cut, line_join, line_bounds, speakers, group_name,
    transcribe, voice, perform, takes, choose, render, export, approve)}
