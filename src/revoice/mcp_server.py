"""MCP server over stdio: every operation of revoice.ops as a tool with the same name and answer."""
import functools
import threading
from collections.abc import Callable
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from revoice.errors import RevoiceError
from revoice.ops import OPS

INSTRUCTIONS = """revoice dubs speech into Russian locally. First use on a computer: models_check() lists the
models the current set needs; if some are missing, show the person each one (what it does, size, source, license;
the Russian F5 weights are for non-commercial use only) and ask; only after a yes call models_download().
Workflow per project:
add -> transcribe -> text_set / text_accept -> brief -> translate -> voice -> (todo: listen / takes / choose) ->
export -> the user listens -> approve.
Translate from brief(): keep glossary targets, aim at length.target_syllables (a recommendation unless mode is
strict). Russian text may carry markup: `+` before the stressed vowel (з+амок), [пауза 2с], [пауза 300мс], [вдох],
*слово* (emphasis), {быстрее 20%: …}, {медленнее: …}, {громче 6дБ: …}, {тише: …}, {выше 3: …}, {ниже 2: …},
{шёпот: …}, {в шёпот: …}, ↗/↘ after a phrase, a line `@настроение: устало, тревожно`. English names work too
(pause, breath, faster, slower, louder, quieter, higher, lower, whisper, to whisper, @mood). Defaults without a
number: pause 0.5 s, tempo 15%, louder/quieter 4 dB, higher/lower 2 semitones (at most 12). The user may describe
the delivery in words; write the markup.
Voicing performs all markup: intonation marks are first sought in the takes themselves, processing adds the rest.
translate refuses broken markup and names the places of the mistakes. When only the markup changes (same words),
translate performs it on the existing takes at once (answer: performed, the line is voiced again); perform() does it
on demand. Marks that could not be placed flag the line markup-not-applied, unknown moods unknown-mood.
Long recordings with music, sounds or several voices (a film scene, a game cutscene, a video; up to 20 minutes and
2 channels per source): add -> split (separates voice from background first: auto keeps clean lines as they are;
force with separate(mode=on|off)) -> speakers (groups lines by voice as «голос-N», matches connected characters) ->
group_name(group, character) for each voice -> brief / translate -> voice -> export (the Russian voice goes over the
real background; overlaps lists Russian lines running into the next one; stems writes voice and background apart).
Fix the split with line_cut / line_join / line_bounds. Attention codes: who (unsure who speaks or too short),
two-voices (cut the line), and todo()["unheard"] lists loud speech that no line covers.
Use todo() to see what is left. Paths must be absolute: the server's working folder is not the user's."""
PATH_ARGS = ("project", "path", "out")
READ_ONLY = {"status", "todo", "brief", "takes", "models_show", "models_check", "character_list", "glossary_show",
             "doctor"}
_LOCK = threading.Lock()


def _tool(fn: Callable[..., dict]) -> Callable[..., dict]:
    """The operation with relative paths refused and every failure turned into a ToolError the agent can read.

    Every tool but the READ_ONLY ones runs under one lock: the SDK runs tools in worker threads, and two edits at once
    (a cut renumbering folders while a voicing writes takes) could leave the project broken.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs) -> dict:
        """Check paths, then call the operation."""
        paths = [kwargs[k] for k in PATH_ARGS if isinstance(kwargs.get(k), str)] + list(kwargs.get("paths") or [])
        for value in paths:
            if not Path(value).expanduser().is_absolute():
                raise ToolError(f"Нужен абсолютный путь, а не «{value}»: рабочая папка сервера не ваша")
        try:
            if fn.__name__ in READ_ONLY:
                return fn(*args, **kwargs)
            with _LOCK:
                return fn(*args, **kwargs)
        except RevoiceError as error:
            raise ToolError(str(error)) from None
        except Exception as error:
            raise ToolError(f"{type(error).__name__}: {error}") from None

    return wrapper


def build_server() -> MCPServer:
    """Server with all operations registered as tools."""
    server = MCPServer("revoice", instructions=INSTRUCTIONS)
    for name, fn in OPS.items():
        server.add_tool(_tool(fn), name=name)
    return server


def run() -> bool:
    """Serve over stdio until the client disconnects."""
    build_server().run("stdio")
    return True
