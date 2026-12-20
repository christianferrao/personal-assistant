> Historical scaffolding specification. The current architecture and plan live in
> [PLAN.md](PLAN.md).

You are building the project harness (scaffolding) for **Broco**, a local-first personal AI assistant.

## Context

- Machine: Lenovo Yoga Slim 7i, Intel Core Ultra 5 125H, 16 GB RAM, Ubuntu 24.04 LTS
- LLM: Ollama, model `huihui_ai/qwen3-abliterated:14b`, context capped at 16384 tokens
- `OLLAMA_NUM_PARALLEL=1` (16 GB RAM constraint)
- No frameworks. No LangChain. No LlamaIndex. No agent frameworks.
- Single developer. Keep it simple.

## Task

Create the complete project scaffolding for `broco/`. Do NOT implement tool logic, UI templates, or voice. Only create the structure, config, and minimal runnable skeleton.

## Deliverables (create all of these)

### 1. `opencode.json`
```json
{
  "$schema": "https://opencode.ai/config.json",
  "instructions": ["AGENTS.md", "PLAN.md"]
}
