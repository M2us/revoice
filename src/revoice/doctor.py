"""Environment check: ffmpeg, memory, accelerators, and which model set fits this computer.

The advice only suggests a set; nothing is pinned to the machine.
"""
import ctypes
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from revoice.errors import RevoiceError
from revoice.media import require_ffmpeg
from revoice.settings import active_models, load_settings


def advise(memory_gb: float, vram_gb: float | None) -> str:
    """Model set that fits: «quality» with 16 GB of memory or 8 GB of video memory, else «light»."""
    return "quality" if memory_gb >= 16 or (vram_gb or 0) >= 8 else "light"


def total_memory_gb() -> float:
    """Installed memory in GB (macOS sysctl, Windows GlobalMemoryStatusEx, Linux /proc/meminfo), 0 if unknown."""
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout
            return int(out.strip()) / 2 ** 30
        if sys.platform == "win32":

            class _Status(ctypes.Structure):
                """MEMORYSTATUSEX."""

                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            ("avail", ctypes.c_ulonglong), ("page_total", ctypes.c_ulonglong),
                            ("page_avail", ctypes.c_ulonglong), ("virt_total", ctypes.c_ulonglong),
                            ("virt_avail", ctypes.c_ulonglong), ("ext", ctypes.c_ulonglong)]

            status = _Status()
            status.length = ctypes.sizeof(_Status)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return status.total / 2 ** 30
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / 2 ** 20
    except (OSError, ValueError, AttributeError):
        return 0.0
    return 0.0


def gpu() -> dict | None:
    """The accelerator: an NVIDIA card through nvidia-smi, Apple Silicon (shared memory), or None."""
    smi = shutil.which("nvidia-smi")
    if smi:
        out = subprocess.run([smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.strip().splitlines()
        if out:
            name, mem = [x.strip() for x in out[0].split(",")[:2]]
            return {"name": name, "vram_gb": round(float(mem) / 1024, 1)}
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return {"name": "Apple Silicon (MPS/MLX, общая память)", "vram_gb": None}
    return None


def doctor() -> dict:
    """Report: ok (ffmpeg found), Python, platform, memory, GPU, advised set, current set and models, and which of
    the models still have to be downloaded (models_ready, missing_models; details in «models check»)."""
    report = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        ffmpeg, _ = require_ffmpeg()
        version = subprocess.run([str(ffmpeg), "-version"], capture_output=True, text=True).stdout.splitlines()
        report["ffmpeg"] = {"path": str(ffmpeg), "version": version[0] if version else ""}
        report["ok"] = True
    except RevoiceError as error:
        report["ffmpeg"] = {"error": str(error)}
        report["ok"] = False
    memory = round(total_memory_gb(), 1)
    card = gpu()
    settings = load_settings()
    report.update({"memory_gb": memory, "gpu": card, "advice": advise(memory, card and card["vram_gb"]),
                   "model_set": settings.model_set, "models": active_models(settings),
                   "library": str(settings.library)})
    from revoice import downloads
    missing = [m["model"] for m in downloads.check()["models"] if not m["cached"]]
    report.update({"models_ready": not missing, "missing_models": missing})
    return report
