# PLAN.md

Living plan for Broco. Update as phases complete.

## Constraints

- Local-first, single developer, simple.
- No frameworks, no LangChain, no LlamaIndex, no agent frameworks.
- Standard library only.
- 16 GB RAM: one Ollama request at a time (`OLLAMA_NUM_PARALLEL=1`), `num_ctx` <= 16384.

## Phase 0 — Scaffolding (done)

- [x] Repository harness: `opencode.json`, `AGENTS.md`, `PLAN.md`
- [x] Python project metadata (`pyproject.toml`) with pytest, ruff, mypy config
- [x] `broco` package skeleton with config, minimal Ollama client, agent loop, CLI
- [x] Tool registry scaffold (no tool logic)
- [x] UI and voice placeholder packages
- [x] Unit tests for config, llm client, agent, CLI, and tool registry

## Phase 1 — Core chat

- [ ] Verify against live Ollama with the default model
- [ ] Streaming responses
- [ ] Conversation persistence (SQLite)

## Phase 2 — Tools

- [ ] Tool schema/JSON wiring for Ollama tool calls
- [ ] First tools (files, shell, reminders) — TBD

## Phase 3 — Interfaces

- [ ] Minimal web UI
- [ ] Voice input/output

## Phase 4 — Memory

- [ ] Long-term memory and retrieval — TBD
