"""Command line `revoice`: the operations of revoice.ops, readable for people and JSON (--json) for agents."""
import argparse
import contextlib
import json
import sys

from revoice import ops, progress
from revoice.errors import RevoiceError


def _parser() -> argparse.ArgumentParser:
    """Argument parser with every command; each sub-command stores its operation call in `run`."""
    p = argparse.ArgumentParser(prog="revoice", description="Русская озвучка любой речи (локально, бесплатно)")
    p.add_argument("-p", "--project", default=".", help="папка проекта или любая папка внутри него")
    p.add_argument("--json", action="store_true", help="ответ в JSON (для агентов)")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("init", help="создать проект")
    c.add_argument("path", nargs="?", default=None, help="папка проекта (по умолчанию -p)")
    c.add_argument("--target-language", default="ru")
    c.add_argument("--length-mode", default="recommend", choices=("strict", "recommend", "none"))
    c.add_argument("--output-format", default="same")
    c.set_defaults(run=lambda a: ops.init(a.path or a.project, a.target_language, a.length_mode, a.output_format))

    c = sub.add_parser("add", help="добавить файлы или папки")
    c.add_argument("paths", nargs="+")
    c.set_defaults(run=lambda a: ops.add(a.project, a.paths))

    c = sub.add_parser("status", help="реплики и их статусы")
    c.add_argument("--stage")
    c.add_argument("--character")
    c.set_defaults(run=lambda a: ops.status(a.project, a.stage, a.character))

    sub.add_parser("todo", help="что осталось сделать").set_defaults(run=lambda a: ops.todo(a.project))

    g = sub.add_parser("text", help="исходный текст").add_subparsers(dest="sub", required=True)
    c = g.add_parser("set", help="исправить текст реплики")
    c.add_argument("line")
    c.add_argument("text")
    c.set_defaults(run=lambda a: ops.text_set(a.project, a.line, a.text))
    c = g.add_parser("accept", help="принять распознанный текст")
    c.add_argument("line")
    c.set_defaults(run=lambda a: ops.text_accept(a.project, a.line))

    g = sub.add_parser("translate", help="перевод").add_subparsers(dest="sub", required=True)
    c = g.add_parser("brief", help="задание на перевод")
    c.add_argument("line")
    c.set_defaults(run=lambda a: ops.brief(a.project, a.line))
    c = g.add_parser("set", help="записать перевод (можно с разметкой)")
    c.add_argument("line")
    c.add_argument("text")
    c.set_defaults(run=lambda a: ops.translate(a.project, a.line, a.text))

    g = sub.add_parser("length", help="режим длины").add_subparsers(dest="sub", required=True)
    c = g.add_parser("set", help="strict | recommend | none для проекта или реплики")
    c.add_argument("mode", choices=("strict", "recommend", "none"))
    c.add_argument("--line")
    c.add_argument("--target", type=float)
    c.set_defaults(run=lambda a: ops.length_set(a.project, a.mode, a.line, a.target))

    g = sub.add_parser("character", help="персонажи библиотеки").add_subparsers(dest="sub", required=True)
    c = g.add_parser("create")
    c.add_argument("name")
    c.add_argument("--id")
    c.set_defaults(run=lambda a: ops.character_create(a.name, a.id))
    g.add_parser("list").set_defaults(run=lambda a: ops.character_list())
    c = g.add_parser("assign", help="кто говорит реплику")
    c.add_argument("line")
    c.add_argument("character")
    c.set_defaults(run=lambda a: ops.character_assign(a.project, a.line, a.character))
    c = g.add_parser("ref", help="взять реплику как образец голоса")
    c.add_argument("character")
    c.add_argument("line")
    c.set_defaults(run=lambda a: ops.character_ref(a.character, a.project, a.line))

    g = sub.add_parser("glossary", help="словари библиотеки").add_subparsers(dest="sub", required=True)
    c = g.add_parser("create")
    c.add_argument("id")
    c.add_argument("name")
    c.set_defaults(run=lambda a: ops.glossary_create(a.id, a.name))
    c = g.add_parser("add")
    c.add_argument("glossary")
    c.add_argument("source")
    c.add_argument("target")
    c.add_argument("--form", action="append", default=[])
    c.add_argument("--no-translate", action="store_true")
    c.add_argument("--character")
    c.add_argument("--note", default="")
    c.set_defaults(run=lambda a: ops.glossary_add(a.glossary, a.source, a.target, a.form, a.no_translate,
                                                  a.character, a.note))
    c = g.add_parser("show")
    c.add_argument("glossary")
    c.set_defaults(run=lambda a: ops.glossary_show(a.glossary))

    c = sub.add_parser("connect", help="подключить персонажей и словари к проекту")
    c.add_argument("--character", action="append", default=[])
    c.add_argument("--glossary", action="append", default=[])
    c.set_defaults(run=lambda a: ops.connect(a.project, a.character, a.glossary))

    g = sub.add_parser("models", help="наборы моделей").add_subparsers(dest="sub", required=True)
    g.add_parser("show", help="текущий набор моделей").set_defaults(run=lambda a: ops.models_show())
    c = g.add_parser("use", help="выбрать набор: quality или light")
    c.add_argument("name")
    c.set_defaults(run=lambda a: ops.models_use(a.name))
    c = g.add_parser("set", help="своя модель для одного шага")
    c.add_argument("stage")
    c.add_argument("model")
    c.set_defaults(run=lambda a: ops.models_set(a.stage, a.model))
    g.add_parser("check", help="каких моделей не хватает: размер, источник, лицензия").set_defaults(
        run=lambda a: ops.models_check())
    c = g.add_parser("download", help="скачать недостающие модели (с согласия человека)")
    c.add_argument("--model", action="append", help="только эта модель (можно несколько раз)")
    c.set_defaults(run=lambda a: ops.models_download(a.model))

    c = sub.add_parser("separate", help="отделить голос от фона")
    c.add_argument("--source", action="append", default=None)
    c.add_argument("--mode", choices=["auto", "on", "off"], default=None)
    c.add_argument("--force", action="store_true")
    c.set_defaults(run=lambda a: ops.separate(a.project, a.source, a.mode, a.force))

    c = sub.add_parser("split", help="разрезать запись на реплики")
    c.add_argument("--source", action="append", default=None)
    c.add_argument("--force", action="store_true")
    c.set_defaults(run=lambda a: ops.split(a.project, a.source, a.force))

    g = sub.add_parser("line", help="правка разбиения записи").add_subparsers(dest="sub", required=True)
    c = g.add_parser("cut", help="разрезать реплику на секунде записи")
    c.add_argument("line")
    c.add_argument("at", type=float)
    c.set_defaults(run=lambda a: ops.line_cut(a.project, a.line, a.at))
    c = g.add_parser("join", help="склеить реплику со следующей")
    c.add_argument("line")
    c.add_argument("--force", action="store_true")
    c.set_defaults(run=lambda a: ops.line_join(a.project, a.line, a.force))
    c = g.add_parser("bounds", help="сдвинуть границы реплики")
    c.add_argument("line")
    c.add_argument("start", type=float)
    c.add_argument("end", type=float)
    c.set_defaults(run=lambda a: ops.line_bounds(a.project, a.line, a.start, a.end))

    c = sub.add_parser("speakers", help="сгруппировать реплики по голосу")
    c.add_argument("--source", action="append", default=None)
    c.set_defaults(run=lambda a: ops.speakers(a.project, a.source))

    g = sub.add_parser("group", help="группы голосов").add_subparsers(dest="sub", required=True)
    c = g.add_parser("name", help="назначить группе персонажа")
    c.add_argument("group")
    c.add_argument("character")
    c.set_defaults(run=lambda a: ops.group_name(a.project, a.group, a.character))

    c = sub.add_parser("transcribe", help="распознать реплики")
    c.add_argument("--line", action="append", default=None)
    c.add_argument("--force", action="store_true")
    c.set_defaults(run=lambda a: ops.transcribe(a.project, a.line, a.force))

    c = sub.add_parser("voice", help="озвучить переведённые реплики")
    c.add_argument("--line", action="append", default=None)
    c.add_argument("--takes", type=int, default=5)
    c.set_defaults(run=lambda a: ops.voice(a.project, a.line, a.takes))

    c = sub.add_parser("perform", help="исполнить разметку на готовых дублях")
    c.add_argument("--line", action="append", default=None)
    c.set_defaults(run=lambda a: ops.perform(a.project, a.line))

    c = sub.add_parser("takes", help="дубли реплики")
    c.add_argument("line")
    c.set_defaults(run=lambda a: ops.takes(a.project, a.line))

    c = sub.add_parser("choose", help="выбрать дубль")
    c.add_argument("line")
    c.add_argument("take", type=int)
    c.set_defaults(run=lambda a: ops.choose(a.project, a.line, a.take))

    c = sub.add_parser("render", help="привести выбранные дубли к звучанию оригинала")
    c.add_argument("--line", action="append", default=None)
    c.set_defaults(run=lambda a: ops.render(a.project, a.line))

    c = sub.add_parser("export", help="записать результат (формат оригинала по умолчанию)")
    c.add_argument("--source", action="append", default=None)
    c.add_argument("--format")
    c.add_argument("--out")
    c.add_argument("--keep-original", action="store_true")
    c.add_argument("--compare", action="store_true", help="ещё файл «оригинал, пауза, русский»")
    c.add_argument("--stems", action="store_true", help="ещё русский голос и фон отдельными файлами")
    c.set_defaults(run=lambda a: ops.export(a.project, a.source, a.format, a.out, a.keep_original, a.compare,
                                            a.stems))

    c = sub.add_parser("approve", help="принять озвученную реплику")
    c.add_argument("line")
    c.set_defaults(run=lambda a: ops.approve(a.project, a.line))

    sub.add_parser("doctor", help="проверить окружение").set_defaults(run=lambda a: ops.doctor())
    sub.add_parser("mcp", help="MCP-сервер для агентов (stdio)").set_defaults(run=None)
    return p


def _render(cmd: str, result: dict) -> str:
    """Readable text: lists for status and todo, indented JSON for the rest."""
    if cmd == "status":
        rows = []
        for x in result["lines"]:
            who = f" [{x['character']}]" if x["character"] else ""
            text = f"  {x['text'] or '—'} → {x['translation'] or '—'}"
            rows.append(f"{x['line']}  {x['label']}{who}\n{text}")
            rows += [f"  ! {a['message']}" for a in x["attention"]]
        counts = ", ".join(f"{k}: {v}" for k, v in result["counts"].items()) or "реплик нет"
        return "\n".join(rows + [f"Итого — {counts}"])
    if cmd == "todo":
        rows = []
        for x in result["lines"]:
            listen = f" (послушать дубли {', '.join(map(str, x['listen']))})" if x.get("listen") else ""
            rows.append(f"{x['line']}: {x['next'] or 'внимание'}{listen}")
            rows += [f"  ! {a['message']}" for a in x["attention"]]
            rows += [f"  ~ {x['note']}"] if x.get("note") else []
        for u in result.get("unheard", []):
            spans = ", ".join(f"{a:.1f}–{b:.1f} с".replace(".", ",") for a, b in u["spans"])
            rows.append(f"{u['source']}: речь без реплики на {spans}")
        return "\n".join(rows or ["Всё сделано"])
    if "missing_mb" in result:
        return _render_models(result)
    if cmd == "doctor":
        return _render_doctor(result)
    return json.dumps(result, ensure_ascii=False, indent=2)


def _render_models(result: dict) -> str:
    """Models check or download: one line per model, what is missing and how much, the license notes."""
    rows = [f"{x['model']}: не скачана ({x['error']})" for x in result.get("failed", [])]
    rows += [f"{x['model']}: скачана" for x in result.get("done", [])]
    for m in result["models"]:
        mark = "есть" if m["cached"] else f"нужно скачать ≈{m['size_mb']} МБ"
        rows.append(f"[{mark}] {m['stage']}: {m['model']} ({m['what']})\n    {m['source']}, лицензия {m['license']}")
    total = result["missing_mb"]
    rows.append("Все модели на месте" if result["ready"] else
                f"Не хватает ≈{total / 1024:.1f} ГБ: uv run revoice models download".replace(".", ","))
    rows += [f"Модели лежат в {result['locations']['huggingface']} и {result['locations']['revoice']}"]
    return "\n".join(rows + [f"* {n}" for n in result["notes"]])


def _render_doctor(r: dict) -> str:
    """doctor in short lines: ffmpeg, memory, accelerator, model set and what is still to download."""
    ffmpeg = r["ffmpeg"].get("version") or r["ffmpeg"].get("error", "")
    card = r["gpu"]["name"] if r["gpu"] else "нет, считается на процессоре"
    rows = [f"ffmpeg: {ffmpeg}", f"Python {r['python']}, {r['platform']}", f"Память: {r['memory_gb']} ГБ",
            f"Ускоритель: {card}", f"Набор моделей: {r['model_set']} (подходит {r['advice']})",
            "Модели: все на месте" if r["models_ready"] else
            f"Модели: не хватает {', '.join(r['missing_models'])}; подробно uv run revoice models check",
            f"Библиотека персонажей и словарей: {r['library']}"]
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    """Run one command; 0 on success, 1 on a RevoiceError (message on stderr, or JSON with --json)."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--json" in argv:
        # agents often put --json after the command; it is a global flag, so move it to the front
        argv = ["--json"] + [a for a in argv if a != "--json"]
    args = _parser().parse_args(argv)
    progress.ENABLED = args.cmd != "mcp"
    if args.cmd == "mcp":
        from revoice.mcp_server import run
        run()
        return 0
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = args.run(args)
    except Exception as error:
        message = str(error) if isinstance(error, RevoiceError) else f"внутренняя ошибка ({type(error).__name__}): {error}"
        if args.json:
            print(json.dumps({"error": message}, ensure_ascii=False))
        else:
            print(f"Ошибка: {message}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else _render(args.cmd, result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
