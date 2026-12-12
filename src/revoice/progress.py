"""How far a long batch is, on stderr: only when the command line turns it on, so the MCP server stays quiet and
JSON answers on stdout stay clean."""
import sys

ENABLED = False


def report(stage: str, done: int, total: int, what: str = "") -> bool:
    """Write a «stage: done of total (what)» line (in Russian) to stderr when enabled.

    @returns True when something was written.
    """
    if not ENABLED:
        return False
    sys.stderr.write(f"{stage}: {done} из {total}" + (f" ({what})" if what else "") + "\n")
    sys.stderr.flush()
    return True
