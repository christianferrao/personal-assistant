# AGENTS.md

Guidance for coding agents working in this repository.

## Project

Broco is a local-first personal AI assistant. It talks to a local Ollama instance and is
deliberately framework-free: standard library only, no LangChain, LlamaIndex, or agent
frameworks.

Target machine: Lenovo Yoga Slim 7i (Intel Core Ultra 5 125H, 16 GB RAM, Ubuntu 24.04).

LLM defaults:

- Model: `huihui_ai/qwen3-abliterated:14b`
- Context: capped at 16384 tokens
- `OLLAMA_NUM_PARALLEL=1`

## Layout

- `broco/` — package
  - `config.py` — `Config` dataclass with environment overrides
  - `llm.py` — minimal Ollama HTTP client (`/api/chat`)
  - `agent.py` — minimal conversation loop skeleton
  - `tools/` — tool registry scaffold (no tool implementations yet)
  - `ui/` — UI placeholder (not implemented)
  - `voice/` — voice placeholder (not implemented)
  - `cli.py` / `__main__.py` — CLI entry point
- `tests/` — pytest suite
- `AGENTS.md`, `PLAN.md`, `opencode.json` — harness configuration

## Commands

```sh
pytest
ruff check .
mypy broco tests
```

## Rules

- Standard library only unless explicitly agreed.
- Do not add frameworks or agent libraries.
- Do not implement tool logic, UI templates, or voice until planned.
- Keep `num_ctx` at or below 16384 for RAM constraints.
- Keep changes small and run pytest, ruff, and mypy before committing.
