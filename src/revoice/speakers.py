"""Who speaks in a recording: lines grouped by their voice prints (ECAPA on the voice track), groups matched to the
project's characters by their samples, lines whose halves sound like two people flagged, and a group named as a
character in one go.

Thresholds come from measurement: ECAPA similarity of one person's lines was 0.42–0.80 for `say` voices but mostly
0.2–0.5 for actors in a film excerpt with music, and 0.17 at most between different people in both.

Unsure answers are never guessed: the line gets attention «who» (a match below MATCH_SIM, or two characters within
MATCH_MARGIN) or «two-voices».
"""
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from revoice import engines
from revoice.errors import RevoiceError
from revoice.project import Project
from revoice.reference import line_audio, source_voice_path
from revoice.status import Stage

GROUP_SIM = 0.2
MATCH_SIM = 0.3
MATCH_MARGIN = 0.1
TWO_VOICES_SIM = 0.12
MIN_EMBED = 1.0
TWO_VOICES_MIN = 3.0
SAMPLE_LINES = 3
GROUP_PREFIX = "голос-"
SAMPLE_SECONDS = 10.0


def _unit(v: np.ndarray) -> np.ndarray:
    """A vector scaled to length 1."""
    v = np.asarray(v, np.float64)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def group_voices(embeddings: np.ndarray) -> list[int]:
    """Group numbers (from 1, in order of first appearance) by average-linkage clustering on cosine distance,
    cut at 1 - GROUP_SIM."""
    e = np.asarray(embeddings, np.float64)
    if len(e) == 0:
        return []
    if len(e) == 1:
        return [1]
    raw = fcluster(linkage(e, method="average", metric="cosine"), t=1 - GROUP_SIM, criterion="distance")
    order: dict[int, int] = {}
    return [order.setdefault(int(c), len(order) + 1) for c in raw]


def _character_prints(project: Project, encoder) -> dict[str, np.ndarray]:
    """Mean voice print of each connected character that has samples."""
    import soundfile
    prints = {}
    for cid in project.config["library"]["characters"]:
        refs = project.library.character(cid)["refs"]
        folder = project.library.character_dir(cid)
        vecs = []
        for ref in refs:
            x, sr = soundfile.read(folder / ref["file"], dtype="float32")
            vecs.append(_unit(encoder.embed(x, sr)))
        if vecs:
            prints[str(cid)] = _unit(np.mean(vecs, axis=0))
    return prints


def _flag(project: Project, line, code: str, message: str | None) -> bool:
    """Set or clear one attention code on a line."""
    if message:
        project.add_attention(line, code, message)
    else:
        project.clear_attention(line, code)
    return True


def _num(value: float) -> str:
    """A similarity for a Russian message: two decimals with a comma."""
    return f"{value:.2f}".replace(".", ",")


def _match(prints: dict[str, np.ndarray], centroid: np.ndarray,
           names: dict[str, str]) -> tuple[str | None, float | None, str | None]:
    """(character, similarity, doubt): a confident character, or None with the reason for asking who speaks."""
    if not prints:
        return None, None, None
    sims = sorted(((float(np.dot(v, centroid)), cid) for cid, v in prints.items()), reverse=True)
    best, cid = sims[0]
    second = sims[1] if len(sims) > 1 else None
    if best < MATCH_SIM:
        return None, best, (f"голос не похож ни на одного подключённого персонажа (ближе всех {names[cid]}, "
                            f"{_num(best)}): назовите группу (revoice group name)")
    if second is not None and best - second[0] < MATCH_MARGIN:
        return None, best, (f"кто говорит? похоже на {names[cid]} ({_num(best)}) "
                            f"или {names[second[1]]} ({_num(second[0])})")
    return cid, best, None


def speakers(project: Project, line_ids: list[str]) -> dict:
    """Group the lines by voice, match the groups to characters, flag two voices in a line.

    Labels continue after those other lines of the project already carry, so separate runs never share a label; a
    confident match is assigned only to lines not voiced yet (an assignment would undo their approval by ear).

    @returns {"groups": {GROUP_PREFIX + "N": {"lines", "character", "similarity"}}, "short": [line ids too short to tell]}.
    """
    encoder = engines.get("ecapa")
    chosen = set(line_ids)
    taken = [int(str(project.line(i).get("group") or "").rpartition("-")[2] or 0) for i in project.line_ids()
             if i not in chosen and str(project.line(i).get("group") or "").startswith(GROUP_PREFIX)]
    offset = max(taken, default=0)
    prints, ids, short = [], [], []
    for line_id in line_ids:
        line = project.line(line_id)
        x, sr = line_audio(project, line)
        if len(x) / sr < MIN_EMBED:
            short.append(line_id)
            if line.get("group"):
                project.record(line, "group", line.get("group"), None)
                line["group"] = None
            _flag(project, line, "who", "слишком коротко, чтобы узнать голос: назначьте персонажа сами")
            project.save_line(line)
            continue
        prints.append(_unit(encoder.embed(x, sr)))
        ids.append(line_id)
        two = None
        if len(x) / sr >= TWO_VOICES_MIN:
            half = len(x) // 2
            sim = float(np.dot(_unit(encoder.embed(x[:half], sr)), _unit(encoder.embed(x[half:], sr))))
            if sim < TWO_VOICES_SIM:
                two = f"похоже, в реплике два голоса ({_num(sim)}): проверьте разбиение (revoice line cut)"
        _flag(project, line, "two-voices", two)
        project.save_line(line)
    characters = _character_prints(project, encoder)
    names = {cid: str(project.library.character(cid)["name"]) for cid in characters}
    groups: dict[str, dict] = {}
    numbers = group_voices(np.array(prints)) if prints else []
    for line_id, number, vec in zip(ids, numbers, prints):
        name = f"{GROUP_PREFIX}{offset + number}"
        groups.setdefault(name, {"lines": [], "vecs": []})
        groups[name]["lines"].append(line_id)
        groups[name]["vecs"].append(vec)
    out = {}
    for name, g in groups.items():
        cid, sim, doubt = _match(characters, _unit(np.mean(g["vecs"], axis=0)), names)
        for line_id in g["lines"]:
            line = project.line(line_id)
            if line.get("group") != name:
                project.record(line, "group", line.get("group"), name)
                line["group"] = name
            message = doubt
            heard = line["status"] in (str(Stage.VOICED), str(Stage.APPROVED))
            if cid and line["character"] and line["character"] != cid:
                message = f"назначен {line['character']}, а голос похож на {names[cid]} ({_num(sim)})"
            elif cid and not line["character"] and heard:
                message = (f"голос похож на {names[cid]} ({_num(sim)}); реплика уже озвучена, поэтому персонаж "
                           f"не назначен сам: если так, revoice character assign")
            _flag(project, line, "who", message)
            project.save_line(line)
            if cid and not line["character"] and not heard:
                project.assign_character(line_id, cid)
        out[name] = {"lines": g["lines"], "character": cid, "similarity": round(sim, 3) if sim is not None else None}
    return {"groups": out, "short": short}


def group_name(project: Project, group: str, character: str) -> dict:
    """Give every line of a voice group a character (connecting it to the project); a character without samples
    gets the group's longest lines with text as samples (at most SAMPLE_LINES, SAMPLE_SECONDS in all).

    @returns {"group", "character", "lines", "samples"}.
    """
    if character not in project.library.characters():
        raise RevoiceError(f"Персонажа «{character}» нет в библиотеке: создайте его (revoice character create)")
    members = [i for i in project.line_ids() if project.line(i).get("group") == group]
    if not members:
        raise RevoiceError(f"Группы «{group}» нет: сначала revoice speakers")
    if character not in list(project.config["library"]["characters"]):
        project.connect(characters=[character])
    for line_id in members:
        if project.line(line_id)["character"] != character:
            project.assign_character(line_id, character)
    samples = []
    if not project.library.character(character)["refs"]:
        total = 0.0
        lines = sorted((project.line(i) for i in members), key=lambda x: float(x["start"]) - float(x["end"]))
        doubtful = {"no-speech", "two-voices"}
        lines = [x for x in lines if not doubtful & {a["code"] for a in x["attention"]}]
        for line in lines:
            text = line["text"]["edited"] or line["text"]["asr"]
            length = float(line["end"]) - float(line["start"])
            if not text or total + length > SAMPLE_SECONDS or len(samples) >= SAMPLE_LINES:
                continue
            samples.append(str(project.library.add_reference(
                character, source_voice_path(project, str(line["source"])), source=f"{project.root.name}/{line['id']}",
                start=float(line["start"]), end=float(line["end"]), text=str(text))))
            total += length
    return {"group": group, "character": character, "lines": members, "samples": samples}
