# revoice

Free, local Russian dubbing of any speech: game voice lines, videos, films. An AI agent (Claude Code, Codex and others) drives it through a command line or an MCP server; you listen and decide.

What you get:
- the Russian voice keeps the delivery and the sound of the original: a radio line stays a radio line, a film voice sits on the film's real background;
- correct Russian word stress (RUAccent, plus your own `+` marks);
- control over the performance with markup right in the translation: pauses, emphasis, whisper, tempo, pitch, mood;
- the Metroid Prime Trilogy game format CSMP (GameCube/Wii DSP-ADPCM) is read and written like WAV, MP3 or video.

Honest note on quality: the voices come from the open F5-TTS model with a Russian fine-tune. Delivery and intonation carry over well, voice likeness is moderate, and different male characters can sound alike. Paid cloud services sound better.

The program itself talks Russian (command help, messages, markup), since it is made for Russian dubbing.

## Quick start with an agent

1. Clone the repository and open the folder in your agent (Claude Code, Codex, Cursor and so on).
2. Ask: "Install and set up revoice following AGENTS.md".

The agent checks the computer, sets up the environment, shows which models have to be downloaded (size, source, license) and downloads them once you agree. Then it connects the MCP server and checks that everything works. The step-by-step guide for agents is [AGENTS.md](AGENTS.md).

## Where it runs

| System | State |
|---|---|
| macOS on Apple Silicon (M1 or newer), 16 GB of memory or more | tested, the main platform |
| Windows, Linux (NVIDIA card or CPU) | should work, not tested |
| macOS on Intel | not supported (the required library builds do not exist) |

Disk space: about 6 GB, 2 GB for the Python environment and up to 4 GB of models. With 8 GB of memory use the lighter model set `light`.

## Models

The models are not in this repository: they are downloaded from Hugging Face once, after that everything works offline. `revoice models check` lists them for your computer with "here / to download", `revoice models download` fetches the missing ones.

| Step | Model | Size | License |
|---|---|---|---|
| speech recognition | [Whisper large-v3 turbo](https://huggingface.co/mlx-community/whisper-large-v3-turbo) (MLX on a Mac, faster-whisper elsewhere) | ≈1.6 GB | MIT |
| speech synthesis | [F5-TTS, Russian fine-tune v4_winter](https://huggingface.co/Misha24-10/F5-TTS_RUSSIAN) and the [Vocos](https://huggingface.co/charactr/vocos-mel-24khz) vocoder | ≈1.4 GB | **CC-BY-NC-4.0**, vocoder MIT |
| word stress | [RUAccent](https://huggingface.co/ruaccent/accentuator) turbo3.1 | ≈0.7 GB | MIT |
| voice print | [SpeechBrain ECAPA](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) | ≈90 MB | Apache-2.0 |
| voice apart from background | [Demucs htdemucs](https://huggingface.co/adefossez/HTDemucs) | ≈85 MB | MIT |

About 3.9 GB in total. The `light` set (`revoice models use light`) takes Whisper small, RUAccent tiny2.1 and F5 with 16 steps instead of 32, about 2.5 GB in total. The earlier Russian F5 v2 stays available: `revoice models set tts f5-ru-v2` (takes are reproduced exactly only by the version that made them).

**Important:** the author of the Russian F5-TTS weights published them under CC-BY-NC-4.0, that is for non-commercial use only. This applies to the dubbing you make, not to the revoice code.

Where the models go: Whisper, F5, ECAPA and Demucs into the Hugging Face cache (`~/.cache/huggingface`, set by `HF_HOME`), RUAccent into revoice's cache folder (macOS `~/Library/Caches/revoice`, Windows `%LOCALAPPDATA%\revoice\Cache`, Linux `~/.cache/revoice`). `revoice models check` prints the exact folders. A small part of RUAccent (`koziev`) is installed inside the `.venv` environment, so after recreating it the first dubbing needs the internet again.

## Manual installation

You need [uv](https://docs.astral.sh/uv/) (it brings Python 3.12 itself), git and ffmpeg:
- macOS: `brew install uv ffmpeg`;
- Windows: `winget install astral-sh.uv` and `winget install Gyan.FFmpeg`;
- Linux: uv as its website says, ffmpeg from your system's packages.

```bash
git clone https://github.com/M2us/revoice.git
cd revoice
uv sync --locked                 # environment (about 2 GB)
uv run revoice doctor            # ffmpeg, memory, GPU, advice on the model set
uv run revoice models check      # which models are missing and how big they are
uv run revoice models download   # download the missing ones
uv run pytest -q                 # fast tests, no models needed
```

## Connecting an agent (MCP)

The server starts with `uv run --project <path to revoice> revoice mcp` and speaks stdio. Pass absolute paths to the tools.

Claude Code:

```bash
claude mcp add -s user revoice -- uv run --project /full/path/to/revoice revoice mcp
```

Codex (`~/.codex/config.toml`):

```toml
[mcp_servers.revoice]
command = "uv"
args = ["run", "--project", "/full/path/to/revoice", "revoice", "mcp"]
```

Other MCP clients take the same command and arguments. Without MCP an agent can use the command line: `--json` right after `revoice` gives JSON answers.

## How the work goes

1. `init` and `add`: a project and its source files (audio, video, CSMP, whole folders).
2. For a long recording, `split`: the voice is separated from the background, the recording is cut into lines, and `speakers` groups them by voice.
3. `transcribe`: speech recognition. Fix the text (`text set`) or accept it (`text accept`).
4. `translate brief` and `translate set`: the agent gets a brief (text, neighbouring lines, character, glossary terms, target length) and stores the translation, with markup if wanted.
5. `voice`: several takes per line, each checked by recognising it back, voice smoothness, melody, length and voice similarity; the best one is chosen automatically.
6. `export`: the result in the original's format (CSMP built on the source file, video without re-encoding the picture, a film with the Russian voice over its real background).
7. You listen. `takes` and `choose` pick another take, `approve` accepts a line.

`todo` tells at any time what is left to do.

## Features in more detail

**Projects and library.** Line statuses, edit history, "needs attention" flags. A shared library of characters (voice samples) and glossaries, `~/revoice-library` by default.

**Voicing.** RUAccent places the stress, your `+` marks are kept. A line with a character is voiced from that character's joined samples (up to 10 s), so the voice does not change from line to line; a line without a character is voiced from itself. Length fitting: pauses are trimmed to 0.25 s, then the speech is sped up without a pitch change, at most 1.15 times. If the line still does not fit, the program reports by how much and asks for a shorter translation. Sound is never cut off.

**Sound matching.** Low-rate sound (game lines up to 16 kHz) is matched to the original as a whole: band, compression, drive, timbre, level. That is how a radio line stays a radio line. Full-rate sound (films, videos) goes through a clean chain: gentle timbre and level matching, the highs are kept.

**Background and several voices.** The voice is separated from music and effects (Demucs). In `auto` mode the separated tracks are used only when background is heard in the pauses of speech. A long recording is cut into lines by phrases (at most 10 s each); fix the cuts with `line cut | join | bounds`, then `transcribe` the changed lines again. Lines are grouped by voice and matched with the library's characters. On export the Russian voice goes over the real background with smooth joins, and the program reports a Russian line that runs into the next one. `export --stems` also writes the Russian voice and the background apart. A source may be up to 20 minutes long with at most 2 channels (mix 5.1 down first: `ffmpeg -i file -ac 2 stereo.wav`).

**Markup.** Natural first: among the takes the one where F5 already comes closest to the markup is chosen, and processing adds only what is missing. Words are placed in time with Whisper. A markup mistake stops the translation from being stored, and the answer names the places. When only the markup changes, it is performed on the existing takes without new synthesis.

## Commands

```bash
revoice init my-project                              # create a project
revoice -p my-project add files_or_folders…          # add audio/video/csmp
revoice -p my-project status | todo                  # statuses / what is left
revoice -p my-project text set LINE "corrected text"
revoice -p my-project text accept LINE
revoice -p my-project translate brief LINE           # translation brief
revoice -p my-project translate set LINE "Прив+ет, {тише: это я}"
revoice -p my-project length set strict|recommend|none [--line LINE] [--target 1.9]
revoice character create "Samus" | list
revoice -p my-project connect --character samus --glossary metroid
revoice -p my-project character assign LINE samus
revoice -p my-project character ref samus LINE      # a line as a voice sample
revoice glossary create metroid "Metroid"
revoice glossary add metroid "Energy Tank" "Энергоконтейнер" [--form Энергоконтейнеры] [--no-translate] [--note …]
revoice glossary show metroid
revoice -p my-project separate [--source SOURCE…] [--mode auto|on|off]   # voice apart from background
revoice -p my-project split [--source SOURCE…] [--force]       # cut a recording into lines
revoice -p my-project line cut LINE 12.5 | join LINE | bounds LINE 3.2 5.9
revoice -p my-project speakers [--source SOURCE…]               # voice groups
revoice -p my-project group name голос-1 samus                  # give a group a character
revoice -p my-project transcribe [--line LINE…] [--force]       # recognise
revoice -p my-project voice [--line LINE…] [--takes 3]          # voice translated lines
revoice -p my-project perform [--line LINE…]                    # perform markup on existing takes
revoice -p my-project takes LINE | choose LINE 2                # takes and choice
revoice -p my-project render | export [--format wav] [--out folder] [--keep-original] [--compare] [--stems]
revoice -p my-project approve LINE                              # accept after listening
revoice models show | use light | set tts <model>
revoice models check | download [--model MODEL]
revoice doctor
revoice mcp                                          # MCP server (stdio)
```

`--json` right after `revoice` gives JSON answers. Run the commands as `uv run revoice …` from the repository folder, or activate its `.venv`.

## Markup in the Russian text

| Mark | Meaning |
|---|---|
| `+` before a vowel | stress: `з+амок` / `зам+ок` |
| `[пауза 2с]`, `[пауза 300мс]`, `[пауза]` | a pause of exact length between words; 0.5 s without a number |
| `[вдох]` | a breath between words |
| `*слово*` | emphasis: 2 semitones higher, 3 dB louder, 15% longer |
| `{быстрее 20%: …}`, `{медленнее: …}` | tempo of a span; 15% without a number |
| `{громче 6дБ: …}`, `{тише: …}` | loudness of a span; 4 dB without a number |
| `{выше 3: …}`, `{ниже 2: …}` | pitch in semitones; 2 without a number, at most 12 |
| `{шёпот: …}`, `{в шёпот: …}` | whisper (8 dB below speech) / a smooth turn into a whisper |
| `↗` / `↘` after a phrase | rise / fall at the end of the phrase by 4 semitones |
| `@настроение: устало, тревожно` | colour of the whole line: спокойно (calm), устало (tired), тревожно (anxious), напряжённо (tense), сердито (angry), радостно (glad), грустно (sad), испуганно (scared), уверенно (confident), торжественно (solemn) |

Spans nest. English names work too: `[pause 2s]`, `[breath]`, `{faster: …}`, `{slower: …}`, `{louder 6dB: …}`, `{quieter: …}`, `{higher: …}`, `{lower: …}`, `{whisper: …}`, `{to whisper: …}`, `@mood: …` (the mood words themselves are Russian). A mood is gentle: processing adds at most half of what is missing, an unknown word is flagged `unknown-mood`.

## Design notes

- **Why F5-TTS.** Russian F5-TTS, Qwen3-TTS and Chatterbox were compared on game radio lines (November 2026): F5 gave clean takes every time, the closest voice, and it understands `+` stress marks. Voice transfer with Seed-VC on top made the speech sound foreign.
- **Why v4_winter.** Compared with the Russian F5 v2 on the same lines and seeds (December 2026) it sounded the same or slightly better, made half the recognition errors and spoke more compactly: on a film excerpt 2 lines of 15 needed the full speed-up instead of 6, and 1 Russian line ran into the next instead of 3.
- **F5 speaks at its own pace.** Forcing a length inside F5 made the speech sluggish and ate the pauses, so the length is fitted afterwards (trimmed pauses, at most 1.15 times faster).
- **Takes are a lottery.** Any change of text or seed gives a different take; a take is reproduced exactly from its seed and text. Five takes are made by default and scored: recognition errors 0.5, voice smoothness 0.15, melody 0.15, length 0.1, voice similarity 0.1.
- **Measured, not added.** The sound is matched to the original by measurement rather than by adding an effect.

These values were tuned by ear; change them only with a listening test.

## Tests

```bash
uv run pytest -q                    # fast, no models (about 20 s)
REVOICE_SLOW=1 uv run pytest -q     # with the real models (a few minutes; download them first)
```

The test audio is synthetic (`tests/make_fixtures.py`); the slow tests take real speech from the example that ships with the f5-tts package. Tests on real game lines and on a test scene with macOS voices run only if you put your own files into `tests/fixtures/game/` and build the scene with `tests/make_scene.py`; otherwise they are skipped.

## License and rights

The revoice code is licensed under the [GNU GPL v3](LICENSE) or later.

The models are not part of this repository and come under their own licenses (see the table above). The Russian F5-TTS allows non-commercial use only.

Dub only what you have the rights to, and do not pass a synthesized voice off as a real person. Clone someone's voice only with their consent. No game files are included: the program works with your own copies.

`tests/make_background_demo.py` downloads an excerpt of the film "Tears of Steel" (Blender Foundation, CC-BY 3.0) for a listening check.
