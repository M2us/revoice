"""Human-editable YAML: round-trip loading that keeps comments, and atomic saving."""
import os
import tempfile
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML
from ruamel.yaml.error import MarkedYAMLError, YAMLError

from revoice.errors import RevoiceError


def _yaml() -> YAML:
    """A round-trip YAML instance that writes Unicode as is."""
    yaml = YAML()
    yaml.allow_unicode = True
    yaml.width = 4096
    yaml.indent(mapping=2, sequence=4, offset=2)
    return yaml


def load_yaml(path: Path) -> Any:
    """Load a YAML file with its comments kept.

    @param {Path} path: file to read.
    @returns the loaded document; a readable RevoiceError if it is missing or broken.
    """
    path = Path(path)
    if not path.is_file():
        raise RevoiceError(f"Файл не найден: {path}")
    try:
        with path.open(encoding="utf-8") as fh:
            return _yaml().load(fh)
    except MarkedYAMLError as error:
        mark = error.problem_mark or error.context_mark
        where = f", строка {mark.line + 1}" if mark is not None else ""
        raise RevoiceError(f"Ошибка YAML в {path}{where}: {error.problem or error}") from None
    except YAMLError as error:
        raise RevoiceError(f"Ошибка YAML в {path}: {error}") from None
    except UnicodeDecodeError:
        raise RevoiceError(f"Файл {path} не в кодировке UTF-8: пересохраните его в UTF-8") from None


def save_yaml(path: Path, data: Any) -> bool:
    """Write YAML atomically: a temp file in the same folder, then a rename over the target.

    @param {Path} path: file to write; missing folders are created.
    @param {Any} data: document to dump.
    @returns True when written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            _yaml().dump(data, fh)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return True
