"""Translation step: the brief the controlling agent translates from, and storing its translation with checks.

The length target is a recommendation for the agent; the final fit is checked after voicing (plan 2).
"""
from revoice.errors import RevoiceError
from revoice.glossary import check_translation, find_terms
from revoice.markup import parse
from revoice.project import Project
from revoice.status import Stage
from revoice.text import SYLLABLES_PER_SECOND, estimate_seconds


def _text(line) -> str | None:
    """Corrected text, else the recognised one."""
    return line["text"]["edited"] or line["text"]["asr"]


def _length(project: Project, line) -> dict:
    """Length mode and target (seconds, syllables) of a line; no target in mode none."""
    mode = line["length"]["mode"] or project.config["length"]["mode"]
    if mode == "none":
        return {"mode": mode, "target_seconds": None, "target_syllables": None}
    target = line["length"]["target"]
    seconds = float(target) if target is not None else float(line["end"]) - float(line["start"])
    return {"mode": mode, "target_seconds": seconds, "target_syllables": round(seconds * SYLLABLES_PER_SECOND)}


def _neighbors(project: Project, line) -> dict:
    """Texts of the previous and next line of the same source."""
    same = project.line_ids(source=str(line["source"]))
    pos = same.index(str(line["id"]))
    prev = _text(project.line(same[pos - 1])) if pos > 0 else None
    nxt = _text(project.line(same[pos + 1])) if pos + 1 < len(same) else None
    return {"prev": prev, "next": nxt}


def _entries(project: Project) -> list:
    """All entries of the connected glossaries."""
    return [e for entries in project.entries().values() for e in entries]


def translation_brief(project: Project, line_id: str) -> dict:
    """What the agent needs to translate a line: text, context, character, glossary terms and length."""
    line = project.line(line_id)
    text = _text(line)
    terms = find_terms(text or "", _entries(project), line["character"])
    return {"line": line_id, "text": text, "character": line["character"],
            "neighbors": _neighbors(project, line),
            "glossary": [{"source": e.source, "target": e.target, "forms": list(e.forms),
                          "no_translate": e.no_translate, "note": e.note} for e in terms],
            "length": _length(project, line)}


def apply_translation(project: Project, line_id: str, text: str) -> dict:
    """Store the agent's translation: markup check first, then history, status translated, glossary and length.

    @returns {"status", "violations", "estimate_seconds", "target_seconds", "over_by", "unknown_moods"};
    RevoiceError without source text, MarkupError (nothing stored) for broken markup.
    """
    markup = parse(text)
    line = project.line(line_id)
    source = _text(line)
    if not source:
        raise RevoiceError(f"У реплики {line_id} нет исходного текста: сначала распознать или задать текст")
    project.record(line, "translation", line["translation"], text)
    line["translation"] = text
    line["status"] = str(Stage.TRANSLATED)
    violations = check_translation(source, text, _entries(project), line["character"])
    if violations:
        project.add_attention(line, "glossary", "; ".join(v.message for v in violations))
    else:
        project.clear_attention(line, "glossary")
    project.clear_attention(line, "stale-translation")
    project.clear_attention(line, "perform-failed")
    project.save_line(line)
    estimate = estimate_seconds(text)
    target = _length(project, line)["target_seconds"]
    over = estimate - target if target is not None and estimate > target else None
    return {"status": line["status"],
            "violations": [{"source": v.source, "expected": list(v.expected), "message": v.message}
                           for v in violations],
            "estimate_seconds": estimate, "target_seconds": target, "over_by": over,
            "unknown_moods": list(markup.unknown_moods)}
