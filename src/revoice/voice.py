"""Voicing a translated line (mode A): several F5 takes in the reference voice, each fitted to the length mode and
performing the line's markup, checked by back-recognition, melody, smoothness (no hoarse spots) and voice, then the
best one is chosen; the manner counts more than the voice likeness, as the user asked.

Each take keeps F5's raw output (`<n>.raw.wav`) and the words bound to time, so the markup can be performed again
without a new synthesis (perform_line). Takes made together are compared with each other where the marks are
(perform.baseline_of): the one that already does what the markup asks needs less processing and scores higher. The natural take (pauses trimmed, before any change) is what recognition,
smoothness, melody and voice are measured on, so whisper or a deliberate change of melody does not count against it.

Length fitting (the recipe the user approved by ear): one natural synthesis, never a fixed length, which made the
delivery flat and swallowed the pauses; pauses over 0.25 s are trimmed; then a pitch-keeping speed-up of at most
1 + MAX_STRETCH, computed before the marks so it never eats them (perform.py). Audio is never cut. An overrun is
reported; in strict mode it also flags the line «too-long».
"""
from pathlib import Path

import numpy as np
import soundfile

from revoice import engines
from revoice.align import WordTime, align_words, snap_boundaries
from revoice.analysis import cer, contour_similarity, pitch_contour, roughness, similarity
from revoice.errors import RevoiceError
from revoice.library import now
from revoice.markup import Markup, parse
from revoice.perform import INTONATION, TOLERANCE, Performance, baseline_of, measure_take, perform
from revoice.project import Project
from revoice.reference import line_audio, reference_for, source_voice_path
from revoice.settings import active_models, load_settings
from revoice.sound import apply_gain, gain_curve, trim_pauses
from revoice.status import Stage, rank
from revoice.stress import add_stress
from revoice.yamlio import load_yaml, save_yaml

OK_CER = 0.15
ROUGH_CEILING = 0.12
MARKED_SHARE = 0.2


def _target(project: Project, line) -> float | None:
    """Target seconds of a line by its length mode, None for mode none."""
    mode = line["length"]["mode"] or project.config["length"]["mode"]
    if mode == "none":
        return None
    target = line["length"]["target"]
    return float(target) if target is not None else float(line["end"]) - float(line["start"])


def _score(parts: dict, fit: float | None) -> float:
    """The approved score (recognition 0.5, smoothness 0.15, melody 0.15, length 0.1, voice 0.1); with intonation
    marks 1 - MARKED_SHARE of it plus MARKED_SHARE of the markup fit.

    @param parts: cer, smooth, contour_sim, length_fit and speaker_sim of the take.
    """
    base = (0.5 * (1 - min(parts["cer"], 1.0)) + 0.15 * parts["smooth"] + 0.15 * parts["contour_sim"]
            + 0.1 * parts["length_fit"] + 0.1 * parts["speaker_sim"])
    return base if fit is None else (1 - MARKED_SHARE) * base + MARKED_SHARE * fit


def _marked(markup: Markup) -> bool:
    """True when the line has intonation marks or a mood, so every take is scored with its markup fit."""
    return any(op.kind in INTONATION for op in markup.ops) or bool(markup.moods)


def _choose(results: list[dict]) -> dict:
    """Best take by score among those that sound like the text and perform all their marks (falling back step by
    step when none does)."""
    pool = [r for r in results if r["ok"]] or results
    pool = [r for r in pool if r["applied"]] or pool
    return max(pool, key=lambda r: r["score"])


def _write_take(folder: Path, n: int, perf: Performance, parts: dict, meta: dict, target: float | None,
                marked: bool) -> dict:
    """Write a performed take (its file with the gain curve, the dry file when there is a curve, its YAML) and
    return the item for the answer; on a marked line a take that could not measure its marks scores fit 0."""
    sr = perf.sr
    dry = folder / f"{n}.dry.wav"
    if perf.gain:
        soundfile.write(dry, perf.audio, sr, subtype="PCM_16")
        wet = apply_gain(perf.audio, gain_curve(perf.gain, len(perf.audio), sr))
        soundfile.write(folder / f"{n}.wav", wet, sr, subtype="PCM_16")
    else:
        dry.unlink(missing_ok=True)
        soundfile.write(folder / f"{n}.wav", perf.audio, sr, subtype="PCM_16")
    length = len(perf.audio) / sr
    parts = {**parts, "length_fit": min(1.0, target / perf.plain_length) if target else 1.0}
    fit = perf.fit if perf.fit is not None or not marked else 0.0
    score = _score(parts, fit)
    item = {"n": n, "length": round(length, 3), "plain_length": round(perf.plain_length, 3),
            "cer": round(parts["cer"], 3), "speaker_sim": round(parts["speaker_sim"], 3),
            "contour_sim": round(parts["contour_sim"], 3), "roughness": round(parts["roughness"], 4),
            "markup_fit": round(fit, 3) if fit is not None else None, "score": round(score, 4),
            "ok": parts["cer"] <= OK_CER, "applied": all(m["applied"] for m in perf.marks)}
    save_yaml(folder / f"{n}.yaml", {**item, **meta, "stretch": round(perf.factor, 4), "target": target,
                                      "marks": perf.marks, "gain": [[t, db] for t, db in perf.gain]})
    return item


def _words_meta(markup: Markup, times) -> list | None:
    """Bound words for the take's YAML: [word, start, end, matched], None when they could not be bound."""
    if times is None:
        return None
    return [[w, round(float(t.start), 4), round(float(t.end), 4), bool(t.matched)] for w, t in zip(markup.words, times)]


def _apply_attention(project: Project, line, best: dict, marks: list[dict], markup: Markup,
                     target: float | None) -> bool:
    """Flags from the chosen take: marks not applied, unknown moods, and in strict mode an overrun with what the
    markup added."""
    for code in ("markup-not-applied", "unknown-mood", "too-long"):
        project.clear_attention(line, code)
    missing = [f"{m['label']}: {m['note']}" for m in marks if not m["applied"]]
    if missing:
        project.add_attention(line, "markup-not-applied", "; ".join(missing))
    if markup.unknown_moods:
        names = ", ".join(f"«{m}»" for m in markup.unknown_moods)
        project.add_attention(line, "unknown-mood", f"настроение {names} не знаю: оно не применено")
    mode = line["length"]["mode"] or project.config["length"]["mode"]
    if mode == "strict" and target and best["length"] > target * TOLERANCE:
        message = f"длиннее цели на {best['length'] - target:.2f} с: сократите перевод"
        added = best["length"] - best["plain_length"]
        if added > 0.05:
            message += f"; разметка добавила {added:.2f} с"
        project.add_attention(line, "too-long", message)
    return True


def voice_line(project: Project, line_id: str, takes: int = 3, models: dict | None = None) -> dict:
    """Make `takes` new takes of a translated line, perform its markup, score them, choose the best and mark the
    line voiced; a manual choice ends here.

    @returns {"line", "status", "take", "takes": [{n, length, cer, speaker_sim, contour_sim, markup_fit, score, ok}],
    "over_by", "attention"}.
    """
    if takes < 1:
        raise RevoiceError("Число дублей должно быть не меньше 1")
    line = project.line(line_id)
    if not line["translation"] or rank(line["status"]) < rank(Stage.TRANSLATED):
        raise RevoiceError(f"Реплика {line_id} ещё не переведена")
    markup = parse(str(line["translation"]))
    ref, ref_text = reference_for(project, line)
    models = models or active_models(load_settings())
    tts, asr = engines.get(models["tts"]), engines.get(models["asr"])
    accentizer, encoder = engines.get(models["stress"]), engines.get("ecapa")
    text = add_stress(markup.synth, accentizer)
    target = _target(project, line)
    orig, orig_sr = line_audio(project, line)
    orig_contour = pitch_contour(orig, orig_sr)
    rx, rsr = soundfile.read(ref, dtype="float32")
    ref_emb = encoder.embed(rx, rsr)
    folder = project.root / "lines" / line_id / "takes"
    folder.mkdir(parents=True, exist_ok=True)
    start = max((int(p.stem) for p in folder.glob("*.wav") if p.stem.isdigit()), default=0) + 1
    natural = []
    for n in range(start, start + takes):
        raw, sr = tts.synthesize(text, ref, ref_text, seed=n)
        soundfile.write(folder / f"{n}.raw.wav", raw, sr, subtype="FLOAT")
        x = trim_pauses(raw, sr)
        heard = asr.transcribe(x, sr, language=str(project.config.get("target_language", "ru")))
        rough = roughness(x, sr)
        parts = {"cer": cer(markup.plain, heard.text), "speaker_sim": similarity(encoder.embed(x, sr), ref_emb),
                 "contour_sim": contour_similarity(pitch_contour(x, sr), orig_contour), "roughness": rough,
                 "smooth": 1.0 - min(1.0, rough / ROUGH_CEILING)}
        times = align_words(markup.words, heard.words, len(x) / sr)
        if times is not None:
            times = snap_boundaries(times, x, sr)
        meta = {"engine": "f5", "model": models["tts"], "seed": n, "character": line["character"],
                "voice": _voice_print(project, line),
                "text": text, "synth_source": markup.synth,
                "markup": str(line["translation"]), "asr_text": heard.text, "words": _words_meta(markup, times),
                "smooth": round(parts["smooth"], 4), "reference": str(ref), "created": now()}
        natural.append((n, x, sr, parts, times, meta))
    base = baseline_of([measure_take(x, sr, markup, times) for _, x, sr, _, times, _ in natural])
    results, marks_of = [], {}
    for n, x, sr, parts, times, meta in natural:
        perf = perform(x, sr, markup, times, target, base)
        results.append(_write_take(folder, n, perf, parts, meta, target, _marked(markup)))
        marks_of[n] = perf.marks
    best = _choose(results)
    project.record(line, "take", line.get("take"), best["n"])
    if line.get("take") != best["n"] and "render" in line:
        del line["render"]
    line["take"] = best["n"]
    line["take_manual"] = False
    line["status"] = str(Stage.VOICED)
    project.clear_attention(line, "asr-mismatch")
    project.clear_attention(line, "perform-failed")
    if not any(r["ok"] for r in results):
        project.add_attention(line, "asr-mismatch", "ни в одном дубле не слышно точно того, что в тексте")
    _apply_attention(project, line, best, marks_of[best["n"]], markup, target)
    project.save_line(line)
    over = round(best["length"] - target, 3) if target and best["length"] > target * TOLERANCE else None
    return {"line": line_id, "status": line["status"], "take": best["n"], "takes": results, "over_by": over,
            "attention": [dict(a) for a in line["attention"]]}


def _voice_print(project: Project, line) -> dict:
    """What a take was made from: the voice track it heard and the line's bounds."""
    return {"track": source_voice_path(project, str(line["source"])).name,
            "start": round(float(line["start"]), 3), "end": round(float(line["end"]), 3)}


def performable_takes(project: Project, line_id: str, synth: str) -> tuple[list[int], list[dict]]:
    """Takes of a line the markup can be performed on (same text for synthesis, same character, same voice track and
    bounds, raw F5 output kept) and the others with the reason: (numbers, [{"n", "reason"}]). Takes made before
    plan 5 carry no voice print and count only while the source is read from its original."""
    folder = project.root / "lines" / line_id / "takes"
    line = project.line(line_id)
    character = line["character"]
    current = _voice_print(project, line)
    ready, skipped = [], []
    metas = sorted(folder.glob("*.yaml"), key=lambda f: int(f.stem)) if folder.is_dir() else []
    for path in metas:
        meta = load_yaml(path)
        n = int(meta["n"])
        if meta.get("synth_source") is None or not (folder / f"{n}.raw.wav").is_file():
            skipped.append({"n": n, "reason": "дубль сделан до разметки: нет исходного звука F5"})
        elif meta.get("character") != character:
            skipped.append({"n": n, "reason": "дубль озвучен другим голосом: персонаж реплики сменился"})
        elif (meta.get("voice") or {"track": None}) != current and not (meta.get("voice") is None
                                                                       and not current["track"].startswith("vocals")):
            skipped.append({"n": n, "reason": "дубль сделан по другой дорожке голоса или по другим границам реплики"})
        elif meta["synth_source"] != synth:
            skipped.append({"n": n, "reason": "дубль озвучен с другим текстом"})
        else:
            ready.append(n)
    return ready, skipped


def perform_line(project: Project, line_id: str) -> dict:
    """Perform the current markup again on the line's takes of the same text, without synthesis; a manual choice
    stays, otherwise the best take is chosen. The line becomes voiced (an accepted one too: its sound changed).

    @returns {"line", "take", "manual", "best", "takes", "skipped", "attention"}.
    """
    line = project.line(line_id)
    if not line["translation"]:
        raise RevoiceError(f"Реплика {line_id} ещё не переведена")
    markup = parse(str(line["translation"]))
    ready, skipped = performable_takes(project, line_id, markup.synth)
    if not ready:
        reasons = "; ".join(sorted({s["reason"] for s in skipped})) or "дублей нет"
        raise RevoiceError(f"У реплики {line_id} нет дублей, на которых можно исполнить разметку ({reasons}): "
                           f"нужен новый синтез (revoice voice)")
    folder = project.root / "lines" / line_id / "takes"
    target = _target(project, line)
    natural = []
    for n in ready:
        meta = load_yaml(folder / f"{n}.yaml")
        raw, sr = soundfile.read(folder / f"{n}.raw.wav", dtype="float32")
        x = trim_pauses(raw, sr)
        times = [WordTime(float(s), float(e), bool(m)) for _, s, e, m in meta["words"]] if meta.get("words") else None
        natural.append((n, meta, x, sr, times))
    base = baseline_of([measure_take(x, sr, markup, times) for _, _, x, sr, times in natural])
    results, marks_of = [], {}
    for n, meta, x, sr, times in natural:
        perf = perform(x, sr, markup, times, target, base)
        rough = float(meta["roughness"])
        parts = {"cer": float(meta["cer"]), "speaker_sim": float(meta["speaker_sim"]),
                 "contour_sim": float(meta["contour_sim"]), "roughness": rough,
                 "smooth": float(meta.get("smooth", 1.0 - min(1.0, rough / ROUGH_CEILING)))}
        keep = {k: meta[k] for k in ("engine", "model", "seed", "character", "voice", "text", "asr_text", "words",
                                     "smooth", "reference", "created") if k in meta}
        results.append(_write_take(folder, n, perf, parts, {**keep, "synth_source": markup.synth,
                                                            "markup": str(line["translation"]), "performed": now()},
                                   target, _marked(markup)))
        marks_of[n] = perf.marks
    best = _choose(results)
    manual = bool(line.get("take_manual")) and line.get("take") in ready
    chosen = int(line["take"]) if manual else best["n"]
    if chosen != line.get("take"):
        project.record(line, "take", line.get("take"), chosen)
        line.pop("render", None)
    line["take"] = chosen
    if line["status"] != str(Stage.VOICED):
        project.record(line, "status", line["status"], str(Stage.VOICED))
    line["status"] = str(Stage.VOICED)
    project.clear_attention(line, "asr-mismatch")
    project.clear_attention(line, "perform-failed")
    if not any(r["ok"] for r in results):
        project.add_attention(line, "asr-mismatch", "ни в одном дубле не слышно точно того, что в тексте")
    item = next(r for r in results if r["n"] == chosen)
    _apply_attention(project, line, item, marks_of[chosen], markup, target)
    project.save_line(line)
    return {"line": line_id, "take": chosen, "manual": manual, "best": best["n"], "takes": results,
            "skipped": skipped, "attention": [dict(a) for a in line["attention"]]}
