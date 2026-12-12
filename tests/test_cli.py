"""Command line: JSON output for agents, readable errors and exit codes."""
import json

from conftest import FIX, SAMPLES
from revoice.cli import main


def test_cli_json_status(tmp_path, capsys):
    """--json status prints valid JSON with counts."""
    proj = tmp_path / "proj"
    assert main(["init", str(proj)]) == 0
    assert main(["-p", str(proj), "add", str(FIX / f"{SAMPLES[0]}.csmp")]) == 0
    capsys.readouterr()
    assert main(["-p", str(proj), "--json", "status"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["counts"] == {"imported": 1}


def test_cli_human_todo(tmp_path, capsys):
    """Without --json the todo list is readable Russian."""
    proj = tmp_path / "proj"
    main(["init", str(proj)])
    main(["-p", str(proj), "add", str(FIX / f"{SAMPLES[0]}.csmp")])
    capsys.readouterr()
    assert main(["-p", str(proj), "todo"]) == 0
    out = capsys.readouterr().out
    assert f"{SAMPLES[0]}-01" in out and "распознать" in out


def test_cli_nested_commands(tmp_path, capsys):
    """Grouped commands reach their operations."""
    proj = tmp_path / "proj"
    main(["init", str(proj)])
    main(["-p", str(proj), "add", str(FIX / f"{SAMPLES[0]}.csmp")])
    assert main(["-p", str(proj), "text", "set", f"{SAMPLES[0]}-01", "Hello, this is me"]) == 0
    assert main(["-p", str(proj), "translate", "set", f"{SAMPLES[0]}-01", "Привет, это я"]) == 0
    assert main(["glossary", "create", "m", "Metroid"]) == 0
    assert main(["glossary", "add", "m", "Energy Tank", "Энергоконтейнер", "--form", "Энергоконтейнеры"]) == 0
    capsys.readouterr()
    assert main(["--json", "glossary", "show", "m"]) == 0
    assert json.loads(capsys.readouterr().out)["entries"][0]["forms"] == ["Энергоконтейнеры"]


def test_cli_error_exit_code(tmp_path, capsys):
    """Outside a project the error names project.yaml and the exit code is 1."""
    assert main(["-p", str(tmp_path), "status"]) == 1
    assert "project.yaml" in capsys.readouterr().err


def test_cli_error_json(tmp_path, capsys):
    """With --json the error is a JSON object on stdout."""
    assert main(["-p", str(tmp_path), "--json", "status"]) == 1
    assert "project.yaml" in json.loads(capsys.readouterr().out)["error"]


def test_cli_init_uses_project_flag(tmp_path, monkeypatch):
    """init without a path creates the project where -p points."""
    monkeypatch.chdir(tmp_path)
    assert main(["-p", "dub", "init"]) == 0
    assert (tmp_path / "dub" / "project.yaml").is_file() and not (tmp_path / "project.yaml").exists()


def test_cli_unexpected_error_one_line(tmp_path, capsys, monkeypatch):
    """An unexpected failure is one readable line and exit code 1, not a traceback."""
    from revoice import ops

    def boom(*args, **kwargs):
        """Fail unexpectedly."""
        raise ValueError("сломалось")

    monkeypatch.setattr(ops, "status", boom)
    assert main(["-p", str(tmp_path), "status"]) == 1
    err = capsys.readouterr().err
    assert "сломалось" in err and "Traceback" not in err


def test_cli_json_survives_prints(tmp_path, capsys, monkeypatch):
    """Library prints during an operation do not break --json output."""
    from revoice import ops

    def chatty(project, stage=None, character=None):
        """Print like F5 does, then answer."""
        print("vocab : something")
        return {"counts": {}}

    monkeypatch.setattr(ops, "status", chatty)
    assert main(["-p", str(tmp_path), "--json", "status"]) == 0
    assert json.loads(capsys.readouterr().out) == {"counts": {}}


def test_cli_models_check_and_download(monkeypatch, capsys):
    """«models check» lists what is missing; «models download --model» fetches only that model."""
    from revoice import downloads, engines
    have = set()
    monkeypatch.setattr(downloads, "is_cached", lambda m: m in have)
    monkeypatch.setattr(engines, "get", lambda m: have.add(m))
    assert main(["--json", "models", "check"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ready"] is False and len(out["models"]) == 5
    assert main(["--json", "models", "download", "--model", "ecapa"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [d["model"] for d in out["done"]] == ["ecapa"] and have == {"ecapa"}


def test_cli_json_flag_after_the_command(capsys):
    """--json works after the command too, since agents often put it there."""
    assert main(["models", "show", "--json"]) == 0
    assert "model_set" in json.loads(capsys.readouterr().out)


def test_cli_doctor_is_readable(capsys):
    """Without --json doctor prints short lines a person can read, not raw JSON."""
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "ffmpeg" in out and "Набор моделей" in out and not out.lstrip().startswith("{")


def test_cli_models_hint_uses_uv_run(monkeypatch, capsys):
    """The readable models check tells how to download with uv run, since revoice is not on PATH."""
    from revoice import downloads
    monkeypatch.setattr(downloads, "is_cached", lambda m: False)
    assert main(["models", "check"]) == 0
    assert "uv run revoice models download" in capsys.readouterr().out
