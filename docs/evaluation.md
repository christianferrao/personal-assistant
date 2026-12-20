# Model evaluation (Phase 2)

Date: 2026-12-20

Machine: Lenovo Yoga Slim 7i, Intel Core Ultra 5 125H, 16 GB RAM, Ubuntu 24.04
Ollama: 0.40.25
Models: `qwen3:4b`, `qwen3:8b`, `huihui_ai/qwen3-abliterated:14b`

## Method

Small manual evaluation, not a benchmark platform:

- Direct Ollama `/api/chat` requests with `stream: false`, `keep_alive: 0`, explicit
  `num_ctx`, and a small `num_predict` cap so slow models do not run indefinitely.
- Wall time and Ollama's `load_duration` / `eval_count` were recorded.
- Quality was judged by whether the model produced a correct, relevant answer.
- The routing prompt set in `tests/data/routing_prompts.json` is checked by unit tests.

## Thinking-mode capability (`/api/show`)

| Model | `thinking.values` | Result with `think: false` |
| --- | --- | --- |
| `qwen3:4b` | `[true]` | Ignored; reasoning is generated inline in `message.content` |
| `qwen3:8b` | `[false, true]` | Works; clean final answer |
| `huihui_ai/qwen3-abliterated:14b` | `[false, true]` | Works; clean final answer |

## Latency and quality

Cap: `num_predict=120`, `think=false` (unless noted), `num_ctx` 4096 for 4B and 8192
for 8B.

| Model | Prompt | Wall | Load | Eval tokens | Result |
| --- | --- | ---: | ---: | ---: | --- |
| `qwen3:4b` | "Explain in two sentences why the sky is blue." | 14.2 s | 3.5 s | 120 (length) | Truncated mid-reasoning; no answer |
| `qwen3:4b` | "What is the capital of France?" | 14.0 s | 2.8 s | 120 (length) | Truncated mid-reasoning; no answer |
| `qwen3:8b` | "Explain in two sentences why the sky is blue." | 16.8 s | 6.4 s | 55 (stop) | Correct two-sentence answer |
| `qwen3:8b` | "What is the capital of France?" | 8.7 s | 6.5 s | 8 (stop) | "The capital of France is Paris." |

Without a token cap, using Broco's streaming client with `keep_alive: 0`:

- `qwen3:4b`, REST API design prompt: 328 s, 2446 eval tokens, mostly inline reasoning.
- `qwen3:4b`, sky prompt: 34 s, 334 eval tokens, reasoning plus answer.

Advanced tier (`huihui_ai/qwen3-abliterated:14b`, `num_ctx=2048`, `num_predict=80`):

- `think=true`, "What is the capital of France?": 35.3 s, 80 tokens (length), output
  began with unrelated Chinese text followed by reasoning; no answer.
- `think=false`, same prompt: 15.3 s (10.8 s load), 8 tokens, correct answer.

Hard prompt ("Design a simple REST API for a todo app and list the main endpoints",
`think=false`, `num_ctx=4096`, `num_predict=140`):

| Model | Wall | Load | Eval tokens | Quality |
| --- | ---: | ---: | ---: | --- |
| `qwen3:8b` | 30.2 s | 6.1 s | 140 (length) | Reasonable endpoint design, truncated by cap |
| `qwen3:14b-abliterated` | 55.3 s | 10.6 s | 140 (length) | Similar structure, ~1.8x slower, no clear quality gain |

## Conclusions and default changes

- **`qwen3:8b` with `think=false` is the reliable default.** It gives correct answers
  and is the fastest path to a useful reply.
- **Fast tier (`qwen3:4b`) is disabled by default.** This Ollama/model revision cannot
  disable thinking (`thinking.values = [true]`), so the "fast" model spends many tokens
  reasoning and is often slower to a useful answer than 8B. It stays available via
  `--fast` / `/fast` or `BROCO_ENABLED_FAST=true` for experiments.
- **Advanced tier (`14b` abliterated) defaults to `think=false` and stays opt-in /
  escalation-only.** Thinking mode produced incoherent output, and on the hard prompt
  the model was ~1.8x slower than 8B without a clear quality gain. Re-evaluate if a
  better 14B model or fixed thinking template is available.
- **No LLM classifier is needed.** Deterministic rules cover the representative prompt
  set and are fast and testable.

## Lifecycle observations

- All evaluation calls used `keep_alive: 0`; `ollama ps` was empty afterwards, so each
  model was unloaded before the next was loaded.
- The Ollama systemd service on this laptop currently has only `PATH` in its
  environment, so `OLLAMA_MAX_LOADED_MODELS=1` is not yet active. Apply the drop-in in
  `README.md` and restart Ollama to enforce one loaded model with the default
  `keep_alive` of 5 minutes.
