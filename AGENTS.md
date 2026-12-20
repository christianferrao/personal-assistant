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
  - `router.py` — deterministic tier/model routing, overrides, prompt commands
  - `queue.py` — in-process single-request queue
  - `storage.py` — SQLite store with schema versioning (conversations, messages,
    routing decisions, tool calls)
  - `agent.py` — one routed, persisted conversation turn
  - `tools/` — tool registry scaffold (no tool implementations yet)
  - `ui/` — UI placeholder (not implemented)
  - `voice/` — voice placeholder (not implemented)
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
- Do not implement tool logic, UI templates, or voice until planned.
- Keep per-tier `num_ctx` at or below `BROCO_MAX_NUM_CTX` (16384 default).
- Keep one model request in flight at a time for the 16 GB laptop.
- Keep routing deterministic; do not add a per-message LLM classifier.
- Keep changes small and run pytest, ruff, and mypy before committing.

## Harness

- ASK / plan mode explains code and architecture and does not edit application files.
- BUILD mode inspects, plans, implements incrementally, runs checks, and updates docs.
- OpenCode is the coding harness only; it is never Broco's runtime engine.
