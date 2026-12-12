"""Performance markup: the marked Russian text parsed into the text for synthesis, its words, operations bound to
word numbers, and moods; every mistake is reported with its 1-based character place.

Marks (the Russian names are the main syntax; each has an English synonym, shown here):
- `[pause 2s]`, `[pause 300ms]`, `[pause]` (DEFAULT_PAUSE): silence of that length between two words;
- `[breath]`: a breath between two words;
- `*word*`: emphasis of the words inside;
- `{faster 20%: …}`, `{slower: …}` (DEFAULT_TEMPO_PCT), `{louder 6dB: …}`, `{quieter: …}` (DEFAULT_VOLUME_DB),
  `{higher 3: …}`, `{lower: …}` (DEFAULT_PITCH_ST, at most MAX_PITCH_ST), `{whisper: …}`, `{to whisper: …}`: spans,
  nestable;
- `↗` / `↘` after a phrase: rise or fall at the end of the word before it;
- a line `@mood: …` with mood words of the whole line (Russian words, MOODS); unknown words are kept apart, not
  errors.

Point marks (`pause`, `breath`) sit at a word boundary: `first` is the number of the word after it (0 at the start,
len(words) at the end) and `last = first - 1`. Span marks cover words `first..last` inclusive. Tempo values are
duration scales (`slower 20%` → 1.2, `faster 20%` → 1/1.2), volume values dB, pitch values semitones.
"""
import re
from dataclasses import dataclass

from revoice.errors import RevoiceError
from revoice.text import plain_text

DEFAULT_PAUSE = 0.5
DEFAULT_TEMPO_PCT = 15
DEFAULT_VOLUME_DB = 4.0
DEFAULT_PITCH_ST = 2.0
MAX_PITCH_ST = 12
MAX_TEMPO_PCT = 100
MAX_VOLUME_DB = 20
MAX_PAUSE_S = 10

ARROWS = {"↗": "rise", "↘": "fall"}
PHRASE_END = ".!?…"
_POINT_NAMES = {"пауза": "pause", "pause": "pause", "вдох": "breath", "breath": "breath"}
_SPAN_NAMES = {"быстрее": ("tempo", -1), "faster": ("tempo", -1), "медленнее": ("tempo", 1), "slower": ("tempo", 1),
               "громче": ("volume", 1), "louder": ("volume", 1), "тише": ("volume", -1), "quieter": ("volume", -1),
               "softer": ("volume", -1), "выше": ("pitch", 1), "higher": ("pitch", 1), "ниже": ("pitch", -1),
               "lower": ("pitch", -1), "в шёпот": ("to_whisper", 0), "в шепот": ("to_whisper", 0),
               "to whisper": ("to_whisper", 0), "шёпот": ("whisper", 0), "шепот": ("whisper", 0),
               "whisper": ("whisper", 0)}
_UNITS = {"pause": {"": 1.0, "с": 1.0, "s": 1.0, "сек": 1.0, "мс": 0.001, "ms": 0.001},
          "tempo": {"": 1.0, "%": 1.0}, "volume": {"": 1.0, "дб": 1.0, "db": 1.0},
          "pitch": {"": 1.0, "пт": 1.0, "st": 1.0, "полутон": 1.0, "полутона": 1.0, "полутонов": 1.0}}
_NUMBER = re.compile(r"^(\d+(?:[.,]\d+)?)\s*(\S*)$")
_WORDLIKE = re.compile(r"[^\W_]")
_MOOD_LINE = re.compile(r"^@\s*([^:]*?)\s*(?::\s*(.*))?$")


@dataclass(frozen=True)
class Mood:
    """Shifts of a mood: mean pitch (semitones), duration scale, volume (dB) and melody spread scale."""

    pitch: float
    duration: float
    volume: float
    spread: float


MOODS: dict[str, Mood] = {
    "спокойно": Mood(-0.5, 1.05, -1.0, 0.85), "устало": Mood(-1.5, 1.12, -3.0, 0.7),
    "тревожно": Mood(1.0, 0.95, 0.0, 1.1), "напряжённо": Mood(1.0, 0.97, 1.0, 0.9),
    "сердито": Mood(0.5, 0.95, 3.0, 1.2), "радостно": Mood(2.0, 0.95, 1.0, 1.3),
    "грустно": Mood(-2.0, 1.12, -2.0, 0.75), "испуганно": Mood(2.5, 0.9, 0.0, 1.2),
    "уверенно": Mood(-0.5, 1.0, 2.0, 1.0), "торжественно": Mood(-1.0, 1.1, 2.0, 1.1)}
MOOD_SYNONYMS = {"calm": "спокойно", "tired": "устало", "anxious": "тревожно", "tense": "напряжённо",
                 "напряженно": "напряжённо", "angry": "сердито", "happy": "радостно", "sad": "грустно",
                 "scared": "испуганно", "confident": "уверенно", "solemn": "торжественно"}


@dataclass(frozen=True)
class Op:
    """One operation of the markup, bound to word numbers (see the module description)."""

    kind: str
    first: int
    last: int
    value: float | None
    pos: int
    label: str


@dataclass(frozen=True)
class Markup:
    """A parsed marked text: synth keeps the user's `+`, plain is text.plain_text of the marked text."""

    synth: str
    plain: str
    words: list[str]
    ops: list[Op]
    moods: list[str]
    unknown_moods: list[str]


class MarkupError(RevoiceError):
    """Mistakes in the markup: problems are (1-based character place, message) pairs, all listed in the text."""

    def __init__(self, problems: list[tuple[int, str]], text: str) -> None:
        """Build the readable message with a bit of text around each place."""
        self.problems = sorted(problems)
        parts = [f"символ {p}: {message} ({_context(text, p)})" for p, message in self.problems]
        super().__init__("Ошибки в разметке: " + "; ".join(parts))


def _context(text: str, place: int) -> str:
    """A few characters around a 1-based place, on one line."""
    a, b = max(0, place - 7), min(len(text), place + 10)
    snippet = text[a:b].replace("\n", " ")
    return ("…" if a > 0 else "") + snippet + ("…" if b < len(text) else "")


def _is_word(token: str) -> bool:
    """True for a token with a letter or digit (punctuation alone is not a word)."""
    return bool(_WORDLIKE.search(token.replace("+", "")))


def _count_words(out: str) -> int:
    """Number of words in the text produced so far."""
    return sum(1 for token in out.split() if _is_word(token))


def _span_first(out: str) -> int:
    """Number of the first word of a span opened now: a word being typed is included."""
    count = _count_words(out)
    tokens = out.split()
    if out and not out[-1].isspace() and tokens and _is_word(tokens[-1]):
        return count - 1
    return count


def _words(plain: str) -> list[str]:
    """Words of the plain text; punctuation-only tokens stick to the word before (or after, at the start)."""
    words, lead = [], ""
    for token in plain.split():
        if _is_word(token):
            words.append(lead + token)
            lead = ""
        elif words:
            words[-1] += " " + token
        else:
            lead += token + " "
    return words


def _number(kind: str, arg: str, problems: list, place: int) -> float | None:
    """The number of a command in its unit (seconds, %, dB, semitones); None with a problem when unreadable."""
    m = _NUMBER.match(arg)
    if not m:
        problems.append((place, f"непонятное число «{arg}»"))
        return None
    unit = m.group(2).lower()
    if unit not in _UNITS[kind]:
        problems.append((place, f"неизвестная единица «{m.group(2)}»"))
        return None
    return round(float(m.group(1).replace(",", ".")) * _UNITS[kind][unit], 6)


def _point(content: str, place: int, problems: list) -> tuple[str, float | None] | None:
    """A [pause …] or [breath] mark: (kind, seconds or None), or None with a problem."""
    words = content.strip().split(None, 1)
    kind = _POINT_NAMES.get(words[0].lower()) if words else None
    if kind is None:
        problems.append((place, f"неизвестная метка «{content.strip()}» в […]"))
        return None
    arg = words[1].strip() if len(words) > 1 else ""
    if kind == "breath":
        if arg:
            problems.append((place, "у [вдох] нет числа"))
            return None
        return kind, None
    if not arg:
        return kind, DEFAULT_PAUSE
    seconds = _number("pause", arg, problems, place)
    if seconds is None:
        return None
    if not 0 < seconds <= MAX_PAUSE_S:
        problems.append((place, f"пауза от 0 до {MAX_PAUSE_S} с"))
        return None
    return kind, seconds


def _command(head: str, place: int, problems: list) -> tuple[str, float | None] | None:
    """The command of a {…: …} span: (kind, value), or None with a problem."""
    text = head.strip()
    low = text.lower()
    name = next((n for n in sorted(_SPAN_NAMES, key=len, reverse=True)
                 if low == n or low.startswith(n + " ")), None)
    if name is None:
        problems.append((place, f"неизвестная команда «{text.split()[0] if text else ''}»"))
        return None
    kind, sign = _SPAN_NAMES[name]
    arg = text[len(name):].strip()
    if kind in ("whisper", "to_whisper"):
        if arg:
            problems.append((place, f"у «{name}» нет числа"))
            return None
        return kind, None
    if kind == "tempo":
        pct = _number("tempo", arg, problems, place) if arg else DEFAULT_TEMPO_PCT
        if pct is None:
            return None
        if not 0 < pct <= MAX_TEMPO_PCT:
            problems.append((place, f"темп от 1 до {MAX_TEMPO_PCT}%"))
            return None
        return kind, round(1 + pct / 100, 6) if sign > 0 else round(1 / (1 + pct / 100), 6)
    value = _number(kind, arg, problems, place) if arg else (DEFAULT_VOLUME_DB if kind == "volume" else DEFAULT_PITCH_ST)
    if value is None:
        return None
    limit = MAX_VOLUME_DB if kind == "volume" else MAX_PITCH_ST
    if value > limit:
        unit = "дБ" if kind == "volume" else "полутонов"
        problems.append((place, f"{'громкость' if kind == 'volume' else 'высота'} не больше {limit} {unit}"))
        return None
    return kind, sign * value


def _moods(lines: list[tuple[int, str]], problems: list) -> tuple[list[str], list[str]]:
    """Known and unknown mood words from the @-lines (place, text)."""
    known, unknown = [], []
    for place, line in lines:
        m = _MOOD_LINE.match(line.strip())
        name = m.group(1).lower() if m else ""
        if name not in ("настроение", "mood"):
            problems.append((place, f"неизвестная строка «@{name}»: есть только @настроение"))
            continue
        words = [w.strip().lower() for w in (m.group(2) or "").split(",") if w.strip()]
        if not words:
            problems.append((place, "пустое настроение"))
            continue
        for w in words:
            canon = MOOD_SYNONYMS.get(w, w)
            if canon in MOODS:
                known.append(canon)
            else:
                unknown.append(w)
    return known, unknown


def parse(marked: str) -> Markup:
    """Parse a marked text; MarkupError lists every mistake with its place."""
    problems: list[tuple[int, str]] = []
    mood_lines, body = [], []
    offset = 0
    for line in marked.splitlines(keepends=True):
        if line.strip().startswith("@"):
            mood_lines.append((offset + len(line) - len(line.lstrip()) + 1, line))
            body.append(" " * len(line))
        else:
            body.append(line)
        offset += len(line)
    text = "".join(body)
    out: list[str] = []
    ops: list[Op] = []
    stack: list[dict] = []
    emphasis: dict | None = None
    i = 0
    while i < len(text):
        ch = text[i]
        place = i + 1
        typed = "".join(out)
        if ch == "[":
            end = text.find("]", i)
            if end < 0:
                problems.append((place, "метка […] не закрыта"))
                break
            found = _point(text[i + 1:end], place, problems)
            if found:
                at = _count_words(typed)
                ops.append(Op(found[0], at, at - 1, found[1], place, text[i:end + 1]))
            out.append(" ")
            i = end + 1
            continue
        if ch == "{":
            colon = text.find(":", i)
            close = min([p for p in (text.find("{", i + 1), text.find("}", i)) if p >= 0], default=len(text))
            span = {"place": place, "first": _span_first(typed), "kind": None, "value": None, "label": ""}
            if colon < 0 or colon > close:
                problems.append((place, "после команды в {…} нужно двоеточие"))
                stack.append(span)
                i += 1
                continue
            found = _command(text[i + 1:colon], place, problems)
            if found:
                if found[0] in ("whisper", "to_whisper") and any(s["kind"] in ("whisper", "to_whisper") for s in stack):
                    problems.append((place, "шёпот внутри шёпота"))
                else:
                    span.update(kind=found[0], value=found[1], label="{" + text[i + 1:colon].strip() + ": …}")
            stack.append(span)
            i = colon + 1
            continue
        if ch == "}":
            if not stack:
                problems.append((place, "лишняя «}»"))
                i += 1
                continue
            span = stack.pop()
            if emphasis is not None and emphasis["depth"] > len(stack):
                problems.append((emphasis["place"], "*…* пересекает границу куска {…}"))
                emphasis = None
            last = _count_words(typed) - 1
            if last < span["first"]:
                problems.append((span["place"], "кусок {…} пуст"))
            elif span["kind"]:
                ops.append(Op(span["kind"], span["first"], last, span["value"], span["place"], span["label"]))
            i += 1
            continue
        if ch == "*":
            if emphasis is None:
                emphasis = {"place": place, "first": _span_first(typed), "depth": len(stack), "start": len(typed)}
            else:
                if emphasis["depth"] != len(stack):
                    problems.append((emphasis["place"], "*…* пересекает границу куска {…}"))
                else:
                    last = _count_words(typed) - 1
                    if last < emphasis["first"]:
                        problems.append((emphasis["place"], "*…* пуст"))
                    else:
                        inner = plain_text(typed[emphasis["start"]:]).strip()
                        ops.append(Op("emphasis", emphasis["first"], last, None, emphasis["place"], f"*{inner}*"))
                emphasis = None
            i += 1
            continue
        if ch in ARROWS:
            words = _count_words(typed)
            rest = re.sub(r"\[[^\]]*\]", " ", text[i + 1:text.find("\n", i) if "\n" in text[i:] else len(text)])
            before = typed.rstrip()[-1:] if typed.strip() else ""
            if words == 0:
                problems.append((place, "стрелке не к чему относиться: перед ней нет слова"))
            elif rest.strip() and before not in PHRASE_END:
                problems.append((place, "стрелка ставится после фразы"))
            else:
                ops.append(Op(ARROWS[ch], words - 1, words - 1, None, place, ch))
            out.append(" ")
            i += 1
            continue
        out.append(" " if ch == "\n" else ch)
        i += 1
    for span in stack:
        problems.append((span["place"], "кусок {…} не закрыт"))
    if emphasis is not None:
        problems.append((emphasis["place"], "звёздочка * без пары"))
    known, unknown = _moods(mood_lines, problems)
    if problems:
        raise MarkupError(problems, marked)
    synth = plain_text("".join(out), keep_stress=True)
    plain = plain_text(synth)
    return Markup(synth=synth, plain=plain, words=_words(plain), ops=sorted(ops, key=lambda o: o.pos),
                  moods=known, unknown_moods=unknown)
