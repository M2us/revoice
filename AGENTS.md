# revoice: guide for AI agents

revoice dubs speech into Russian, locally and for free. You drive it; the person listens and decides. What the program can do is in [README.md](README.md). This file covers installing it on a new computer, working with it, and changing its code.

General rules:
- talk to the person in their language, briefly, without needless jargon;
- **never download or install anything without the person's consent**: first say what, from where and how big;
- do not use paid cloud services: the point of revoice is that everything runs locally and for free;
- what sounds good is decided by the person's ears, not by measurements.

The program's own messages, command help and markup are in Russian. Relay them to the person in their language.

## 1. Installing on a new computer

Go step by step. Every step ends with a check: if it fails, see section 4 instead of moving on.

How to run commands:
- run every command of this section from the **repository root**: the folder with `pyproject.toml` and this `AGENTS.md` (not `src/revoice`). From any other folder `uv run revoice` will not find the program;
- the global flags `--json` and `-p PROJECT` go **right after `revoice`, before the command**: `uv run revoice --json models check`, `uv run revoice --json -p /path/to/project todo` (a `--json` placed later is accepted too);
- the program is not on PATH: always use `uv run revoice …`.

### Step 1. System

- System and processor: `uname -sm` (macOS, Linux) or `$env:PROCESSOR_ARCHITECTURE` (PowerShell).
- Free disk space: `df -h .` (macOS, Linux) or `Get-PSDrive` (PowerShell). About 6 GB is needed: about 2 GB for the Python environment and up to 4 GB of models.
- Memory size comes in step 4.

What is supported:
- macOS on Apple Silicon (`Darwin arm64`): the main platform, tested.
- Windows and Linux on x86_64: should work, not tested. Tell the person up front. Windows and Linux on ARM are not tested either.
- macOS on Intel (`Darwin x86_64`): not supported, the required library builds do not exist. Stop and explain.

### Step 2. Tools

Check: `uv --version`, `ffmpeg -version`, `git --version`.

If something is missing, offer to install it and do so once the person agrees:
- macOS: `brew install uv ffmpeg` (needs Homebrew);
- Windows: `winget install astral-sh.uv` and `winget install Gyan.FFmpeg`;
- Linux: uv as described at https://docs.astral.sh/uv/getting-started/installation/, ffmpeg from the system's packages.

Newly installed tools show up only in a new terminal: ask the person to restart the terminal, or you, if you cannot do it yourself.

uv should be recent (tested with 0.13). If in step 3 uv complains about `uv.lock` or the build, offer to update it: `uv self update` or `brew upgrade uv`.

### Step 3. Environment

Tell the person that `uv sync` downloads about 2 GB of libraries (PyTorch and others) from PyPI and, if Python 3.12 is not on the computer, Python itself (about 30 MB from GitHub, the python-build-standalone project). Once they agree:

```bash
uv sync --locked
```

Check: `uv run revoice --help` prints the list of commands.

### Step 4. Computer check

```bash
uv run revoice --json doctor
```

- `ok: true` only means ffmpeg was found. `false`: go back to step 2.
- `memory_gb`, `gpu`: memory and graphics card. On Apple Silicon `vram_gb` is empty because the memory is shared.
- `advice`: the model set that fits (`quality` with 16 GB of memory or 8 GB of video memory, else `light`). If `advice` differs from `model_set`, offer to switch: `uv run revoice models use light` (or `quality`).
- `models`: the set's model per step. `vc: seed-vc` belongs to a future mode and is not used now; there is nothing to download for it.
- `models_ready`, `missing_models`: whether everything is downloaded and what is missing (details in step 5).
- `library`: the folder of the character and glossary library; it may not exist yet and appears with the first character or glossary.

### Step 5. Models

```bash
uv run revoice --json models check
```

Show the person a table of the missing models (`cached: false`): what the model does (`what`), how much to download (`size_mb`), where from (`source`), the license (`license`), and the total (`missing_mb`). Always say that the Russian F5-TTS weights are published under CC-BY-NC-4.0, that is for non-commercial use only. Ask whether to download.

Only after a yes:

```bash
uv run revoice --json models download
```

This takes a few minutes: run it in the background if you can; progress goes to stderr. Exit code 0 does not mean everything arrived: look at `failed` (models with an error) and `ready` in the answer. If the download was interrupted, run the command again: what is already there is not downloaded twice.

If the person agrees to only part of the download: `--model NAME` (repeatable).

**Until `ready` is `true`, do not start dubbing or tests with models:** a command that needs a missing model downloads it on first use, and the person has not agreed to that.

### Step 6. Tests

```bash
uv run pytest -q -rs
```

Expect about 380 `passed`, about 20 `skipped` and no `failed`. Skipped tests are fine, and `-rs` prints why: they need the models (`REVOICE_SLOW=1`), private game files or the test scene, none of which are in the repository. Do not build the scene.

If `ready` is `true`, check the real models (one or two minutes):

```bash
REVOICE_SLOW=1 uv run pytest -q tests/test_end_to_end.py
```

In PowerShell: `$env:REVOICE_SLOW=1; uv run pytest -q tests/test_end_to_end.py; Remove-Item Env:REVOICE_SLOW`. The test recognises an English phrase, voices a ready Russian translation and writes a CSMP file.

### Step 7. Connecting to the agent (MCP)

This changes your client's settings: ask first. The server starts with `uv run --project <full path to the repository root> revoice mcp`. Quote paths with spaces.

- Claude Code: `claude mcp add -s user revoice -- uv run --project <path> revoice mcp`. With `-s user` the server is available from any folder; without it only from the current one.
- Codex: in `~/.codex/config.toml` a `[mcp_servers.revoice]` table with `command = "uv"` and `args = ["run", "--project", "<path>", "revoice", "mcp"]`.
- Other clients: the same command as a stdio server.

The client usually needs a restart. Check: the revoice server's `doctor` tool is available. If MCP cannot be connected, work through the command line. The names mean the same but are split by spaces: the tool `text_set` is the command `revoice text set`, `brief` is `revoice translate brief`, `group_name` is `revoice group name`; the full list is in `uv run revoice --help` and in the README.

### Step 8. Summary for the person

Say briefly: what is installed, which model set, where the models are (`locations` in the `models check` answer), and that work can start. For example: "Give me a file or a folder and tell me what to dub."

## 2. Dubbing

The detailed workflow is in the MCP server's instructions (`src/revoice/mcp_server.py`, `INSTRUCTIONS`) and in the README. The essentials:

1. Project: `init`, then `add` with files or folders. Use absolute paths.
2. A long recording with music or several voices: `split`, then `speakers`, then `group_name` for every voice group.
3. `transcribe`, then check the text: `text_set` (fix) or `text_accept`.
4. You translate: `brief` gives the task (neighbouring lines, character, glossary terms, length in syllables), `translate` stores the translation. Keep to the glossary and the length. Write markup when the person describes the delivery in words.
5. `voice`, then `export`. Tell the person where the files are and let them listen. For important lines offer 2–3 best takes (`todo` shows `listen`, then `takes` and `choose`).
6. `approve` only after the person has listened and agreed.

`todo` tells at any time what is left. "Needs attention" codes explain what is wrong (`who`, `two-voices`, `markup-not-applied`, a length overrun and others); resolve each one with the person or fix it.

Rights: dub only what the person has the rights to; clone someone's voice only with that person's consent.

## 3. Changing the code

### Layout

- `src/revoice/`:
  - `engines/`: the models (Whisper, F5, Demucs) and their registry;
  - `downloads.py`: which models are missing, and downloading them;
  - `formats/`: DSP-ADPCM and CSMP;
  - `voice.py`: takes, length, scoring; `markup.py`, `align.py`, `prosody.py`, `perform.py`: markup;
  - `sound.py`: pauses, speed-up, the sound chains (radio and clean), whisper, breath;
  - `separate.py`, `split.py`, `speakers.py`: background, cutting a recording, voice groups;
  - `project.py`, `library.py`, `brief.py`, `export.py`, `ops.py` (every operation), `cli.py`, `mcp_server.py`.
- `tests/`: pytest. `fixtures/audio/` is synthetic sound (`make_fixtures.py`). Slow tests (`slow`) run with `REVOICE_SLOW=1`. Optional local folders that are never committed: `fixtures/game/` (your own game lines and the golden take from `make_golden.py`) and `fixtures/scene/` (a scene with macOS voices from `make_scene.py`); without them those tests are skipped.

### Code rules

- Code, comments, docstrings and commit messages in English. Messages for the person (errors, hints) in Russian.
- Every function has a docstring. A `#` comment is one line. No bare `return`: a function always returns a value. The bodies of `if` and `for` always go on their own lines.
- Test first, then code. Fast tests must not touch the network or real models: use the fakes in `tests/fakes.py` and `engines.override`.
- A new operation: a function in `ops.py`, an entry in `OPS`, a command in `cli.py`. If it changes nothing, add it to `READ_ONLY` in `mcp_server.py`; otherwise it runs under the shared lock.

### Tuned by ear

These values were tuned by listening. Change them only after the person has heard the result and agreed:

- F5 speaks at its own pace; never force a length inside F5: the speech turns sluggish and loses its pauses;
- pauses are trimmed to 0.25 s, the speed-up without a pitch change is at most 1.15 times; if a line still does not fit, the program asks for a shorter translation;
- the F5 voice sample: the character's joined samples up to 10 s, or the line itself when it has no character;
- take scoring: recognition errors 0.5, voice smoothness 0.15, melody 0.15, length 0.1, voice similarity 0.1;
- radio (sound up to 16 kHz): band, compression always (ratio at least 2), tanh drive 2.5, equaliser, level; full-rate sound takes the clean chain (timbre ±6 dB, level);
- markup "natural first": processing adds only what the best take lacks; the targets are in the README;
- background separation in `auto` when the background in speech pauses is louder than −30 dB against the speech; voice group thresholds in `speakers.py`.

A line without markup must sound as before. If you have `fixtures/game/golden81`, a test compares it with the golden take sample by sample.

## 4. When something goes wrong

- **`uv sync` fails on an Intel Mac:** the platform is not supported.
- **"ffmpeg не найден" (ffmpeg not found):** install ffmpeg (step 2); new tools show up only in a new terminal.
- **`Failed to spawn: revoice`:** the command was not run from the repository root (see the start of section 1).
- **Models do not download:** check the internet connection and the disk space (`failed` in the `models download` answer). If Hugging Face is not reachable from the person's network, another network route or a mirror through the `HF_ENDPOINT` variable is needed. If the download was interrupted, just run `models download` again.
- **Not enough memory:** `uv run revoice models use light`.
- **Windows with an NVIDIA card is slow:** PyPI installs PyTorch without CUDA, so it computes on the processor. This is untested; install a CUDA build of PyTorch only with the person's consent.
- **After recreating `.venv` the first dubbing wants the internet:** part of RUAccent lives inside the environment and is downloaded again.
- **An error in a command's answer:** the Russian error text says what is wrong; retell it to the person and suggest what to do.
