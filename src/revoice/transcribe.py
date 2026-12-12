"""Recognising lines: text, word timings (relative to the line) and language from the chosen ASR model."""
from revoice import engines
from revoice.project import Project
from revoice.reference import line_audio
from revoice.settings import active_models, load_settings
from revoice.status import Stage


def transcribe_line(project: Project, line_id: str, model_id: str | None = None, force: bool = False) -> dict:
    """Recognise a line; one that already has recognised text is skipped unless force.

    @returns {"line", "text", "language", "status", "skipped"}.
    """
    line = project.line(line_id)
    if line["text"]["asr"] and not force:
        return {"line": line_id, "text": line["text"]["asr"], "language": line.get("language"),
                "status": line["status"], "skipped": True}
    asr = engines.get(model_id or active_models(load_settings())["asr"])
    x, sr = line_audio(project, line)
    lang = project.config.get("source_language", "auto")
    t = asr.transcribe(x, sr, language=None if lang == "auto" else str(lang))
    project.record(line, "asr", line["text"]["asr"], t.text)
    line["text"]["asr"] = t.text
    line["words"] = [[w, round(a, 3), round(b, 3)] for w, a, b in t.words]
    line["language"] = t.language
    if line["status"] == str(Stage.IMPORTED):
        line["status"] = str(Stage.TRANSCRIBED)
    project.save_line(line)
    return {"line": line_id, "text": t.text, "language": t.language, "status": line["status"], "skipped": False}
