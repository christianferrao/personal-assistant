# Broco

Local-first personal AI assistant. Talks directly to Ollama; no agent frameworks.

## Requirements

- Python 3.11+
- Runtime dependencies installed with the project: `jsonschema`, `fastapi`, `uvicorn`, `python-dotenv`, `ddgs`
- Optional voice extra: `faster-whisper`, `piper-tts`
- Ubuntu desktop GUI packages: `python3-gi`, `gir1.2-gtk-4.0`, `gir1.2-adw-1`, audio helpers (`pulseaudio-utils`/`alsa-utils`)
- Ollama with the models pulled:
  - `qwen3:4b` (fast tier)
  - `qwen3:8b` (main tier, default)
  - `huihui_ai/qwen3-abliterated:14b` (advanced tier)

## Run

Ollama must allow only one model loaded at a time and one parallel request. For a
foreground server:

```sh
OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_MAX_QUEUE=8 ollama serve
```

If Ollama runs as a systemd service, add a drop-in and restart it:

```sh
sudo systemctl edit ollama.service
```

```ini
[Service]
Environment="OLLAMA_NUM_PARALLEL=1"
Environment="OLLAMA_MAX_LOADED_MODELS=1"
Environment="OLLAMA_MAX_QUEUE=8"
```

```sh
sudo systemctl daemon-reload
sudo systemctl restart ollama
```

Then chat from the terminal:

```sh
python -m broco "hello"
python -m broco --list
python -m broco -c 1 "follow-up question"
python -m broco --fast "hi"
python -m broco --deep "design a caching strategy"
python -m broco "/deep explain CAP theorem trade-offs"
```

The CLI streams the reply and saves the conversation and routing decision in SQLite.
Use `--model` to override the model for one run, `--host` to override the Ollama URL,
`--fast` / `--deep` (or the `/fast` and `/deep` prompt prefixes) to force a tier, and
`-c/--conversation` to resume a saved conversation.

## Web interface

Start the web server on localhost:

```sh
broco-web
# or: python -m broco.web
```

Open <http://127.0.0.1:8000>. The page is responsive (plain HTML/CSS/JS, no build
step), streams replies over SSE, lists saved conversations, shows history and tool
calls, and has an Auto/Fast/Main/Advanced model selector. It uses the same SQLite
database and routing/tool pipeline as the CLI.

For phone access on the LAN, set a bind address and an access token:

```sh
BROCO_WEB_HOST=0.0.0.0 BROCO_WEB_TOKEN='choose-a-long-token' broco-web
```

Broco refuses to bind to a non-loopback address without `BROCO_WEB_TOKEN`. The browser
signs in with that token (HttpOnly session cookie) or API clients can send
`Authorization: Bearer <token>`. Use only on a trusted LAN; put the app behind an
HTTPS reverse proxy if exposed beyond it, and allow the port through the firewall only
for trusted devices. `--host` and `--port` override the environment for one run.

API endpoints: `GET /health` (alias `/api/health`), `GET /api/auth`,
`POST /api/login`, `POST /api/logout`, `GET /api/tiers`,
`GET /api/conversations`, `GET /api/conversations/{id}`,
`POST /api/chat` (SSE), and voice endpoints under `/api/voice/`.

## Voice (push-to-talk)

The desktop voice app is a local GTK4/libadwaita push-to-talk client for Ubuntu. It
records only while you click, sends audio to the FastAPI backend, reuses `/api/chat`,
and speaks replies locally with Piper. Wake-word detection is deferred to Phase 5b.

Install system packages and options:

```sh
sudo apt install python3-gi gir1.2-gtk-4.0 gir1.2-adw-1 pulseaudio-utils alsa-utils
uv pip install -e ".[voice]"        # or: uv pip install -r requirements-voice.txt
```

Download the default Piper voice model (faster-whisper downloads its model on first
use):

```sh
.venv/bin/python -m piper_tts.download_voices \
  --download-dir "${XDG_DATA_HOME:-$HOME/.local/share}/broco/voices" \
  en_US-amy-medium
```

Start the backend (`broco-web`), then run the desktop app:

```sh
scripts/broco-voice
# optional: install a launcher (add --desktop to copy to your Desktop)
scripts/install-desktop-launcher.sh
```

`scripts/broco-voice` starts `broco-web` locally if it is not already running, sources
`.env`, and launches the GTK app with Ubuntu's system Python. Voice endpoints return
503 with a clear message until the `voice` extra and models are installed.

Voice endpoints: `GET /api/voice/status`, `POST /api/voice/transcribe` (raw
`audio/wav`), `POST /api/voice/speak` (`{"text": "..."}` → `audio/wav`). They use the
same token auth as the web API.

See `docs/voice.md` for model paths, environment variables, and troubleshooting.

## Routing

Routing is deterministic and in-process; no extra model call is made. Explicit
overrides win. Otherwise:

- **fast** (`qwen3:4b`, disabled by default): greetings and short simple requests.
  Enable with `BROCO_ENABLED_FAST=true`; `--fast` / `/fast` still forces it. The
  current model revision cannot disable thinking, so it is disabled by default (see
  `docs/evaluation.md`).
- **main** (`qwen3:8b`): default for normal conversation, recipes, tasks, and any
  tool-related request.
- **advanced** (`huihui_ai/qwen3-abliterated:14b`, thinking off by default): explicit
  depth, complex patterns (design, debug, prove, compare, plan), long prompts, or
  escalation requests.

A conversation keeps its current tier (session affinity) unless an override or a
strong signal changes it. New conversations start on `main` unless the first prompt
is clearly fast or advanced. Each turn records tier, model, rule, reason, override
flag, timings, and token counts in SQLite. Model evaluation notes are in
`docs/evaluation.md`.

## Tools

The main tier can call three built-in tools through Ollama's native tool calling:

- `current_time` — local date, time, weekday, and timezone (offline).
- `weather` — current conditions from Open-Meteo (no API key). The model passes a
  location, or falls back to `BROCO_LOCATION` when set. Results are cached briefly.
- `web_search` — provider-based search. The default provider is `ddgs` (keyless
  metasearch via DuckDuckGo and other engines), so search works without extra
  configuration. SearXNG is optional: set `BROCO_SEARCH_PROVIDER=searxng` and
  `BROCO_SEARXNG_URL` to a local SearXNG instance with JSON output enabled. Use
  `BROCO_SEARCH_PROVIDER=none` to disable search. If a provider fails, the tool
  returns a clear error and the model explains it. Public instances such as
  `searx.org` are often Cloudflare-blocked and are not a reliable JSON API.

Tools are only offered to the `main` tier. The backend validates arguments with JSON
Schema, runs handlers with a timeout-safe error path, and sends tool errors back to
the model so it can explain them. Live-data requests (weather, search, current time)
have a guard: if the model answers without calling the required tool, Broco retries
once and otherwise returns a safe fallback instead of invented data. Every tool call
and result or error is stored in SQLite.

Recipe generation is handled by the `main` model as a prompt, not as a tool.

## Personality and mood

Broco has a small persona and a mood derived from the machine's CPU load average
(standard library only, no extra dependency). Each message samples a mood from a
load band (relaxed, focused, busy, tired, ...), appends a short mood paragraph to
the system prompt, and the chosen mood appears in the reply metadata and web UI.
The prompt instructs Broco to have feelings without letting mood alter facts, tool
results, or live-data handling. Tool rounds within one turn keep the same mood.
Disable the feature with `BROCO_MOOD_ENABLED=false`. Because the system prompt
changes per message, Ollama re-evaluates the prompt prefix each turn; the mood
paragraph is kept short for that reason.

## Environment variables

- `BROCO_OLLAMA_HOST` (default `http://127.0.0.1:11434`)
- `BROCO_MODEL_FAST` (default `qwen3:4b`)
- `BROCO_MODEL_MAIN` (default `qwen3:8b`)
- `BROCO_MODEL_ADVANCED` (default `huihui_ai/qwen3-abliterated:14b`)
- `BROCO_NUM_CTX_FAST` (default `4096`)
- `BROCO_NUM_CTX_MAIN` (default `8192`)
- `BROCO_NUM_CTX_ADVANCED` (default `8192`)
- `BROCO_THINK_FAST` / `BROCO_THINK_MAIN` / `BROCO_THINK_ADVANCED`
  (defaults `false`, `false`, `false`; `qwen3:4b` currently ignores `false`)
- `BROCO_KEEP_ALIVE_FAST` / `BROCO_KEEP_ALIVE_MAIN` / `BROCO_KEEP_ALIVE_ADVANCED`
  (default `5m`; seconds or duration string)
- `BROCO_ENABLED_FAST` (default `false`), `BROCO_ENABLED_MAIN` (default `true`),
  `BROCO_ENABLED_ADVANCED` (default `true`)
- `BROCO_MAX_NUM_CTX` (default `16384`; raise on a larger machine)
- `BROCO_NUM_PARALLEL` (default `1`; must be `1`)
- `BROCO_DB_PATH` (default `$XDG_DATA_HOME/broco/broco.db` or
  `~/.local/share/broco/broco.db`)
- `BROCO_LOCATION` (default unset; home city for the `weather` tool)
- `BROCO_SEARCH_PROVIDER` (default `ddgs`; options `ddgs`, `searxng`, `none`)
- `BROCO_SEARXNG_URL` (default unset; SearXNG base URL with JSON output enabled;
  only used when `BROCO_SEARCH_PROVIDER=searxng`)
- `BROCO_WEB_HOST` (default `127.0.0.1`; use `0.0.0.0` for LAN/phone access)
- `BROCO_WEB_PORT` (default `8000`)
- `BROCO_WEB_TOKEN` (default unset; required for non-loopback bind; shared login token)
- `BROCO_MOOD_ENABLED` (default `true`; set `false` to use the base system prompt)
- `BROCO_STT_MODEL` (default `base.en`; faster-whisper model)
- `BROCO_STT_DEVICE` (default `cpu`)
- `BROCO_STT_COMPUTE_TYPE` (default `int8`)
- `BROCO_STT_CPU_THREADS` (default `4`)
- `BROCO_STT_LANGUAGE` (default `en`; empty for auto)
- `BROCO_STT_DOWNLOAD_ROOT` (default `$XDG_DATA_HOME/broco/models/whisper`)
- `BROCO_TTS_MODEL` (default `$XDG_DATA_HOME/broco/voices/en_US-amy-medium.onnx`)

## Develop

Create a virtual environment with uv and install the development requirements:

```sh
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Then run the checks:

```sh
pytest
ruff check .
mypy broco tests
```

`tests/test_live.py` is marked `live`, runs only when Ollama is reachable and the
required models are pulled (including a live `current_time` tool-loop smoke test),
and is skipped otherwise. Use `pytest -m "not live"` to skip live tests explicitly.
