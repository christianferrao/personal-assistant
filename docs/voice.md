# Voice (push-to-talk, Phase 5a)

Broco's first voice interface is a local **push-to-talk** desktop app. It records only
while the microphone button is active, transcribes locally with faster-whisper, sends
the text to the existing FastAPI backend (`POST /api/chat`), and speaks the reply with
Piper. Wake-word detection ("Broco") is deferred to Phase 5b.

## Architecture

```txt
Desktop button / scripts/broco-voice
  -> GTK4 + libadwaita app (system Python + PyGObject, stdlib HTTP/audio helpers)
  -> /api/voice/transcribe (faster-whisper, backend venv)
  -> /api/chat SSE (existing router/tools/SQLite backend)
  -> /api/voice/speak (Piper, backend venv)
  -> playback via paplay/pw-play/aplay
```

- The GUI uses Ubuntu's `/usr/bin/python3` because PyGObject/libadwaita come from apt,
  not the uv virtualenv. It uses only stdlib + `gi` and talks to the backend over HTTP.
- The backend runs in the uv venv; optional STT/TTS packages are imported lazily.
- Core Broco still runs without the optional voice extra; voice endpoints return
  `503` with an installation hint when dependencies are missing.
- All conversations, routing decisions and tool calls are stored by the existing
  backend in the same SQLite database.
- No always-on microphone and no wake word in Phase 5a.

## Ubuntu prerequisites

```sh
sudo apt install python3-gi gir1.2-gtk-4.0 gir1.2-adw-1 pulseaudio-utils alsa-utils
```

The GUI detects `parec`/`arecord` for recording and `paplay`/`pw-play`/`aplay` for
playback. If none are available it shows an actionable error.

## Install optional voice dependencies

```sh
uv pip install -e ".[voice]"
# or:
uv pip install -r requirements-voice.txt
```

This installs `faster-whisper` (STT) and `piper-tts` (TTS).

## Models

### Speech-to-text

Default model: `base.en` on CPU with `int8` compute type and 4 CPU threads. The model
is downloaded by faster-whisper on first use into:

```txt
~/.local/share/broco/models/whisper
```

Useful overrides:

```txt
BROCO_STT_MODEL=tiny.en          # smaller/faster, less accurate
BROCO_STT_MODEL=small.en         # better accuracy, more RAM/latency
BROCO_STT_COMPUTE_TYPE=int8
```

### Text-to-speech

Download a Piper voice into the default directory:

```sh
.venv/bin/python -m piper_tts.download_voices \
  --download-dir "${XDG_DATA_HOME:-$HOME/.local/share}/broco/voices" \
  en_US-amy-medium
```

Default expected path:

```txt
~/.local/share/broco/voices/en_US-amy-medium.onnx
```

Override with `BROCO_TTS_MODEL=/path/to/voice.onnx` (the matching `.onnx.json` must
exist next to it).

## Run

Start the backend (or let the launcher start it):

```sh
broco-web
```

Then launch the desktop app:

```sh
scripts/broco-voice
```

`scripts/broco-voice` sources `.env`, checks `/health`, starts `broco-web` in the
background if needed (logging to `~/.local/share/broco/web.log`), and runs the GTK app
with `/usr/bin/python3`.

Install a desktop launcher:

```sh
scripts/install-desktop-launcher.sh
# copy to Desktop too:
scripts/install-desktop-launcher.sh --desktop
```

On GNOME, if the copied Desktop icon does not launch on double-click, right-click it
and choose **Allow Launching**.

## Usage

1. Click the green microphone button → status shows **Listening**.
2. Speak the question, then click again → **Transcribing**.
3. Broco shows the transcript, streams/collects the reply → **Thinking**.
4. The reply is spoken locally via Piper → **Speaking**.
5. The app returns to **Ready**. Use the new-document button to start a new
   conversation.

Errors (backend offline, missing voice packages, missing model, audio helper missing,
microphone permission) are shown in the status line with an actionable message.

## API endpoints

All require the same auth as the web API (`BROCO_WEB_TOKEN` via session cookie or
`Authorization: Bearer <token>`; auth is disabled if no token is configured).

- `GET /api/voice/status` — `{stt_available, tts_available, stt_model, tts_model}`
- `POST /api/voice/transcribe` — raw `audio/wav` body → `{"text": "..."}`
  (max 10 MB; WAV header required)
- `POST /api/voice/speak` — `{"text": "..."}` → `audio/wav` (max 2000 chars)

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `BROCO_STT_MODEL` | `base.en` | faster-whisper model name/path |
| `BROCO_STT_DEVICE` | `cpu` | faster-whisper device |
| `BROCO_STT_COMPUTE_TYPE` | `int8` | faster-whisper compute type |
| `BROCO_STT_CPU_THREADS` | `4` | faster-whisper CPU threads |
| `BROCO_STT_LANGUAGE` | `en` | language; empty for auto |
| `BROCO_STT_DOWNLOAD_ROOT` | `~/.local/share/broco/models/whisper` | model cache |
| `BROCO_TTS_MODEL` | `~/.local/share/broco/voices/en_US-amy-medium.onnx` | Piper voice model |
| `BROCO_WEB_HOST` / `BROCO_WEB_PORT` | `127.0.0.1` / `8000` | backend URL for the GUI |
| `BROCO_WEB_TOKEN` | unset | token sent by the GUI as Bearer auth |

## Resource notes

The voice stack should stay efficient on the 16 GB laptop alongside `qwen3:8b`
(~6.7 GB loaded). Defaults use `base.en`/`int8`/4 threads and a medium Piper voice.
If memory or latency is tight, use `BROCO_STT_MODEL=tiny.en` and a smaller Piper
voice. Models are loaded lazily on the first voice request.

## Troubleshooting

- **`No module named gi`**: install the apt packages above; run the GUI with system
  Python via `scripts/broco-voice` (do not install PyGObject into the uv venv).
- **503 voice not installed**: run `uv pip install -e ".[voice]"`.
- **Piper voice model not found**: run the download command above or set
  `BROCO_TTS_MODEL`.
- **No audio recorded**: check microphone permissions in Ubuntu Settings → Privacy →
  Microphone and that `parec` or `arecord` is installed.
- **Backend offline**: start `broco-web` or use `scripts/broco-voice` which starts it.
- **401/authentication**: source `.env` (the launcher does this) or export
  `BROCO_WEB_TOKEN` before running the GUI.
