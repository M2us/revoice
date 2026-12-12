"""A film excerpt dubbed for listening (run by hand, real models, needs the internet once): «Tears of Steel» by the
Blender Foundation (CC-BY 3.0, mango.blender.org).

    uv run python tests/make_background_demo.py prepare   # fetch the excerpt, separate, split, group voices
    (the agent names the voice groups and translates every line with revoice translate set)
    uv run python tests/make_background_demo.py finish    # voice, export, copy into the listening folder (OUT)

Only the excerpt is fetched (ffmpeg reads the remote file in ranges); nothing lands in the user's own library.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPIKE = ROOT / "spike"
os.environ["REVOICE_LIBRARY"] = str(SPIKE / "demo-library")
os.environ["REVOICE_CONFIG"] = str(SPIKE / "demo-settings.yaml")

from revoice import ops  # noqa: E402

URL = "https://download.blender.org/demo/movies/ToS/tears_of_steel_720p.mov"
START, LENGTH = 20, 120
EXCERPT = SPIKE / "tos" / "excerpt.mov"
PROJECT = SPIKE / "demo-tos"
OUT = SPIKE / "слушать-фон"


def fetch() -> Path:
    """The excerpt, fetched once with the picture and sound copied as they are."""
    if EXCERPT.is_file():
        return EXCERPT
    EXCERPT.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(START), "-i", URL, "-t", str(LENGTH), "-map", "0",
                    "-c", "copy", str(EXCERPT)], check=True)
    return EXCERPT


def prepare() -> bool:
    """Fetch, make the project, separate, split and group voices; print the lines for translating."""
    excerpt = fetch()
    print(f"excerpt: {excerpt} ({excerpt.stat().st_size / 1e6:.1f} МБ)")
    shutil.rmtree(PROJECT, ignore_errors=True)
    p = str(PROJECT)
    ops.init(p)
    ops.add(p, [str(excerpt)])
    print("separate:", ops.separate(p))
    split = ops.split(p)
    print("split:", split["failed"] or {k: v for k, v in split["done"][0].items() if k != "lines"})
    groups = ops.speakers(p)["groups"]
    for name, g in groups.items():
        print(name, g["lines"])
    for x in ops.status(p)["lines"]:
        print(x["line"], x["text"], [a["code"] for a in x["attention"]])
    return True


def finish() -> bool:
    """Voice every translated line, export the video and copy original and Russian into the listening folder."""
    p = str(PROJECT)
    r = ops.voice(p)
    print("voice failed:", r["failed"])
    e = ops.export(p)
    print("export:", e["failed"] or e["done"][0]["overlaps"])
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    shutil.copy2(EXCERPT, OUT / f"00_оригинал{EXCERPT.suffix}")
    shutil.copy2(e["done"][0]["file"], OUT / f"01_русский{EXCERPT.suffix}")
    print("todo:", ops.todo(p))
    return True


if __name__ == "__main__":
    sys.exit(0 if {"prepare": prepare, "finish": finish}[sys.argv[1]]() else 1)
