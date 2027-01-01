# AGENTS.md

Guidance for coding agents working in this repository.

## Project

Broco is a local-first personal AI assistant. It talks directly to a local Ollama
instance and stays framework-free: no LangChain, LlamaIndex, or agent frameworks.
Minimal dependencies: standard library first, with any justified dependency listed in
`PLAN.md`.

Target machine: Lenovo Yoga Slim 7i (Intel Core Ultra 5 125H, 16 GB RAM, Ubuntu 24.04).

LLM defaults (three configurable tiers):

- fast: `qwen3:4b`, `num_ctx` 4096, thinking off, disabled by default
- main: `qwen3:8b`, `num_ctx` 8192, thinking off
- advanced: `huihui_ai/qwen3-abliterated:14b`, `num_ctx` 8192, thinking off
- `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1`
- `num_ctx` capped at 16384 by default for 16 GB RAM; configurable via `BROCO_MAX_NUM_CTX`
- Evaluation notes: `docs/evaluation.md`

## Layout

- `broco/` — package
  - `config.py` — `Config` and per-tier `TierConfig` with environment overrides
  - `llm.py` — streaming Ollama `/api/chat` client, availability check, metrics, errors
  - `mood.py` — personality prompt and stdlib CPU-load mood sampling
  - `router.py` — deterministic tier/model routing, overrides, prompt commands
  - `queue.py` — in-process single-request queue
  - `storage.py` — SQLite store with schema versioning (conversations, messages,
    routing decisions, tool calls)
  - `agent.py` — one routed, persisted conversation turn
  - `tools/` — registry with JSON Schema validation plus `current_time`, `weather`
    (Open-Meteo), and `web_search` (`ddgs` default, SearXNG optional)
  - `web.py` — FastAPI JSON API, SSE chat streaming, token auth, static frontend
  - `static/` — responsive HTML/CSS/JS web page (no build step)
  - `voice/` — optional voice package: config, faster-whisper STT, Piper TTS, FastAPI
    routes, stdlib HTTP/audio client, GTK4/libadwaita push-to-talk desktop app + assets
  - `scripts/` — `broco-voice` launcher wrapper and desktop launcher installer
  - `cli.py` / `__main__.py` — CLI entry point (streaming, resume/list)
- `tests/` — pytest suite, including a live smoke test that skips without Ollama
- `requirements.txt` — uv/pip development requirements (pytest, ruff, mypy)
- `AGENTS.md`, `PLAN.md`, `opencode.json` — harness configuration

## Commands

```sh
pytest
ruff check .
mypy broco tests
```

## Rules

- Standard library first unless a dependency is explicitly agreed and recorded in
  `PLAN.md`.
- Do not add frameworks or agent libraries.
- Do not implement wake-word/always-on listening until Phase 5b; push-to-talk voice is
  optional and must stay disabled unless the `voice` extra and models are installed.
- Voice GUI runs on system `/usr/bin/python3` (GTK4/libadwaita via apt); backend runs
  in the uv venv. Keep GUI imports/package `broco.voice.__init__` light.
- Voice STT/TTS dependencies are optional (`pyproject` extra `[voice]`); core tests
  must pass without them.
- Tools need JSON Schema parameters; validate arguments before execution and return
  tool errors to the model instead of crashing. Never let the model invent live data.
- The web server must require `BROCO_WEB_TOKEN` when binding to a non-loopback address.
- Keep per-tier `num_ctx` at or below `BROCO_MAX_NUM_CTX` (16384 default).
- Keep one model request in flight at a time for the 16 GB laptop.
- Keep routing deterministic; do not add a per-message LLM classifier.
- Keep changes small and run pytest, ruff, and mypy before committing.

## Harness

- ASK / plan mode explains code and architecture and does not edit application files.
- BUILD mode inspects, plans, implements incrementally, runs checks, and updates docs.
- OpenCode is the coding harness only; it is never Broco's runtime engine.
