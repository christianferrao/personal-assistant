# Broco

Local-first personal AI assistant. Standard library only, no agent frameworks.

## Requirements

- Python 3.11+
- Ollama with `huihui_ai/qwen3-abliterated:14b` pulled

## Run

```sh
OLLAMA_NUM_PARALLEL=1 ollama serve   # in one terminal
python -m broco "hello"
```

Environment variables:

- `BROCO_OLLAMA_HOST` (default `http://127.0.0.1:11434`)
- `BROCO_MODEL` (default `huihui_ai/qwen3-abliterated:14b`)
- `BROCO_NUM_CTX` (default `16384`, capped at `16384`)

## Develop

```sh
pytest
ruff check .
mypy broco tests
```
