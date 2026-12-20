# Broco

Local-first personal AI assistant. Talks directly to Ollama; no agent frameworks.

## Requirements

- Python 3.11+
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
required models are pulled, and is skipped otherwise. Use `pytest -m "not live"` to
skip live tests explicitly.
