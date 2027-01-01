# PLAN.md

Living plan for Broco. Update as phases complete.

## Constraints

- Local-first, single developer, simple.
- Single application: the Broco backend talks directly to Ollama. OpenCode is the coding
  harness, never the runtime engine.
- No LangChain, LlamaIndex, agent frameworks, or external model providers.
- Minimal dependencies: standard library first. A dependency is added only when it
  replaces substantial, well-solved work, and must be listed in the dependency table.
- Laptop target (16 GB RAM shared with the iGPU, one request at a time, context <= 16384)
  sets the defaults, but nothing may be hardcoded to that hardware.
- All three models stay supported through configurable tiers:
  `qwen3:4b` (fast), `qwen3:8b` (main), `huihui_ai/qwen3-abliterated:14b` (advanced).

## Architecture overview

- One package, `broco/`: `config`, `llm` (Ollama client), `agent` (orchestrator),
  `storage` (SQLite), `cli`, later `router`, `tools`, `web` and `voice`.
- Request flow: interface -> orchestrator -> router (tier, model, options; Phase 2) ->
  Ollama `/api/chat` (with tool schemas when applicable) -> tool loop (backend validates
  and executes; Phase 3) -> reply -> persist message, routing decision and tool calls ->
  interface.
- One request in flight at a time, enforced by an in-process queue/lock, matching
  `OLLAMA_NUM_PARALLEL=1`.
- Models are configured by role (tier), not by hardcoded model name:
  `BROCO_MODEL_FAST`, `BROCO_MODEL_MAIN`, `BROCO_MODEL_ADVANCED`.

## Model responsibilities

| Tier | Default model | Use | Thinking | num_ctx (laptop default) |
| --- | --- | --- | --- | --- |
| fast | `qwen3:4b` | greetings, short chat, simple Q&A, classification, lightweight tasks (disabled by default; see evaluation) | off (not supported by this model revision) | 4096-8192 |
| main | `qwen3:8b` | default for normal conversation, general questions, recipes, everyday reasoning, tool selection/coordination, explaining tool results | off by default, on for moderate reasoning if measured useful | 8192 (max 16384) |
| advanced | `huihui_ai/qwen3-abliterated:14b` | explicit or rule-triggered complex reasoning, difficult technical questions, multi-step planning, demanding analysis | off by default (thinking mode produced incoherent output in evaluation) | 8192 (max 16384) |

Notes:

- The 14B abliterated model is not assumed to reason better. Abliteration can reduce
  coherence and instruction-following, and on this laptop it is much slower and needs
  ~9 GB of weights alone. It stays opt-in/escalation until the evaluation shows a real
  quality gain over 8B.
- Phase 2 evaluation (`docs/evaluation.md`) found that `qwen3:4b` cannot disable
  thinking in the current Ollama/model revision and was not faster to a useful answer
  than 8B, so the fast tier is disabled by default (`BROCO_ENABLED_FAST=true` or
  `--fast` enables it). The 14B thinking mode produced incoherent output, so advanced
  thinking defaults off. `qwen3:8b` with thinking off is the reliable default.
- Tools are offered to `main` by default. `fast` does not get tools. `advanced` gets
  tools only if evaluation shows it is reliable enough.
- Each tier configures: model name, `num_ctx`, `think`, `keep_alive`, enabled flag.
  Qwen3 supports the Ollama `think` field; verify per model via `/api/show`.

## Model routing

Simple, deterministic, in-process. No per-message LLM classifier, no extra routing stage.

Priority:

1. Explicit override always wins: CLI flag, API field, web model selector,
   `/fast` and `/deep` commands.
2. Deterministic rules on the prompt and conversation state:
   - `fast`: greeting or very short simple utterance, no tool intent, no reasoning
     signal, conversation already on `fast`.
   - `advanced`: explicit request for depth, long multi-part prompts, clear complex
     patterns (prove, design, debug, compare/trade-offs, multi-step plan), or user
     escalation after an unsatisfactory answer.
   - `main`: everything else, including any tool intent and any normal conversation.
3. Session affinity: keep a conversation on its current tier unless overridden or a
   strong signal appears. Switching models means unloading and loading, which is slow.
   New conversations start on `main`.

Tools: the router does not decide tool calls with a model call. Tool schemas are passed
to the selected model, the model emits `tool_calls`, and the backend validates and
executes them. For live-data intents (weather, web search, current time) add a
deterministic guard: if the model answers without calling the tool, the backend either
retries once with the tool required or the reply must state it cannot fetch live data.
The model must never invent live data.

Every decision records: tier, model, rule, reason, override flag, latency, load time,
prompt/eval token counts (from the Ollama response). Rules live in one module with a
table-driven test set so they are easy to tune.

## RAM and model lifecycle

Ollama server settings (documented deployment requirement, not managed by Broco):

- `OLLAMA_NUM_PARALLEL=1`
- `OLLAMA_MAX_LOADED_MODELS=1` (Ollama's default is 3, which can load all three models)
- `OLLAMA_MAX_QUEUE` small, e.g. 8
- `OLLAMA_KEEP_ALIVE` configurable; default 5-10 minutes
- Consider `OLLAMA_KV_CACHE_TYPE=q8_0` (halves KV cache) after measuring quality

Application behavior:

- Always send explicit `num_ctx` (Ollama's default is only 4096) and `keep_alive`
  per request. Context length is per tier, not one global cap.
- One model in RAM at a time. Let Ollama unload the idle model; if measurements show a
  memory spike during a switch, unload the previous model first with `keep_alive: 0`.
- One in-process request queue serializes all interfaces (CLI, web, voice).
- Cold model loads are slow on the iGPU. Use generous timeouts, stream output, and
  record `load_duration` so the UI can show "loading model".
- Check `/api/tags` for model availability. Clear errors for: Ollama unreachable, model
  not pulled, insufficient memory, timeout. Never auto-pull. If `advanced` cannot load,
  report it; optional configured fallback to `main`, default is to surface the error.
- No custom memory manager. Server settings, per-request options, and the queue are
  enough.

## Tools

Tool definition: name, description, JSON Schema `parameters`, and a handler taking
validated arguments and returning JSON-serializable data. Tools are model-independent.

- Extend the registry scaffold with parameter schemas.
- Validate arguments in the backend before execution (`jsonschema` is the justified
  dependency here); reject unknown tools and invalid arguments.
- Tool loop: call `/api/chat` with `tools`; collect `tool_calls`; execute each with a
  timeout; append the assistant tool-call message and `role: "tool"` results; call the
  model again. Maximum 5 iterations. Tool errors are returned to the model as
  structured errors so it can explain them, and are persisted. Tool rounds are
  non-streaming at first; only the final answer streams.

Implementation order:

1. `current_time` — offline, no dependencies, proves the loop end to end.
2. `weather` — Open-Meteo (no API key), stdlib HTTP, configured home location, short
   cache.
3. `web_search` — provider behind a small interface. Default is `ddgs` (keyless
   metasearch, works out of the box); SearXNG is optional via
   `BROCO_SEARCH_PROVIDER=searxng` and `BROCO_SEARXNG_URL` (local instance with
   JSON output enabled). Public instances such as `searx.org` are often
   Cloudflare-blocked.
4. Recipe generation is a `main` model prompt, not a tool. It may use `web_search`
   only when live information is requested.

Not planned: filesystem, shell, and reminder tools (not required, high risk).

## Persistence

SQLite through stdlib `sqlite3`. Path configurable via `BROCO_DB_PATH` with an XDG data
directory default. WAL mode, foreign keys, schema version via `PRAGMA user_version`
with a small migration function. No ORM.

Tables (JSON columns for arguments/results):

- `conversations(id, title, created_at, updated_at)`
- `messages(id, conversation_id, role, content, thinking, model, created_at)`
- `routing_decisions(id, message_id, tier, model, rule, reason, is_override,
  duration_ms, load_ms, prompt_tokens, eval_tokens, created_at)`
- `tool_calls(id, message_id, tool_name, arguments_json, result_json, status, error,
  started_at, finished_at)`

Persistence is part of Phase 1: history is core, and routing and tool records depend
on it. No embeddings or long-term memory yet.

## Interfaces

Order: CLI -> HTTP API and web UI -> voice. All use the same backend.

- CLI: streaming output, persistent conversations (new/list/resume), model override
  (`--model`, and later `--fast`, `--deep`).
- Web: the backend serves a JSON API and a static responsive page (plain HTML/CSS/JS,
  no build step). SSE for streaming, history view from SQLite, model selector. Phone
  access over the LAN requires a configurable bind address and a simple shared-token
  login before exposing it; document firewall and HTTPS considerations.
- Backend framework: FastAPI + uvicorn at that phase (see dependency table).
- Voice: independent adapters behind small interfaces — speech to text, text to speech,
  and later wake word "Broco". Phase 5a adds a GTK4/libadwaita push-to-talk desktop
  app calling the same HTTP API; the GUI runs with system Python + PyGObject while the
  backend runs in the uv venv. Voice is optional and never imported by core. Wake word
  (Phase 5b) will use a locally trained openWakeWord model from Colab.

## Dependencies

Rule: stdlib first; every runtime dependency must appear here with a reason and stay
replaceable.

| Area | Choice | Why | Phase |
| --- | --- | --- | --- |
| HTTP client | stdlib `urllib` | sufficient for Ollama NDJSON streaming and simple tool HTTP calls | 1 |
| Config | stdlib dataclass + env + `tomllib` | no settings framework needed | 1 |
| Logging | stdlib `logging` | sufficient | 1 |
| SQLite | stdlib `sqlite3` | no ORM needed for this schema | 1 |
| Tool argument validation | `jsonschema` | mature JSON Schema validation; avoids a hand-written validator | 3 |
| Env file loading | `python-dotenv` | mature `.env` parser; avoids custom parsing rules | 4 |
| Web search | `ddgs` | maintained keyless metasearch library; avoids fragile HTML scraping and blocked public SearXNG instances | 3 |
| Web backend | `fastapi` + `uvicorn` | request validation, SSE/WebSocket, static files, OpenAPI; not an agent framework | 4 |
| Web frontend | plain HTML/CSS/JS | no Node or SPA framework needed | 4 |
| Testing | `pytest`, `ruff`, `mypy` (existing), `httpx` only for API tests | current tooling | 4 |
| Voice STT/TTS (optional) | `faster-whisper`, `piper-tts` (extra `[voice]`) | local offline STT/TTS; lazy-loaded; core runs without them | 5a |
| Voice GUI (system) | GTK4 + libadwaita via apt `python3-gi`, `gir1.2-gtk-4.0`, `gir1.2-adw-1` | native Ubuntu dark look; no pip GUI deps; GUI runs with system Python | 5a |
| Voice wake word (later) | openWakeWord + local `broco.onnx` artifact | offline custom wake word trained in Colab | 5b |

## Harness

- ASK / plan mode: explain code and architecture, debug, review; no file edits except
  plan documents in `docs/plans/`.
- BUILD mode: inspect, plan, identify affected modules, implement incrementally, run
  tests, update docs.
- No second agent framework inside Broco.

## Testing and evaluation

- Unit tests (no Ollama required, fake client/server): per-tier config; router rule
  table with representative prompts and overrides; request payload (streaming, tools,
  `num_ctx`, `think`, `keep_alive`); tool validation, execution and errors; tool loop
  with fake tool calls; persistence round trip; CLI; API; voice config, voice API
  validation/errors/auth with fake STT/TTS, and desktop HTTP/SSE/WAV helpers.
- Live smoke tests marked `live`, skipped when Ollama is unreachable: model
  availability, chat, streaming, model switch (verify only one model loaded via
  `/api/ps`), tool call, load failure handling.
- Routing evaluation set: small file of ~15-25 representative prompts with expected
  tier and tool expectation, run manually and in rule tests. Measure latency, eval
  tokens and load time from response metadata recorded in SQLite. Compare 4B vs 8B for
  whether fast mode is meaningfully quicker and still acceptable, and 8B vs 14B on hard
  prompts to decide whether 14B stays. No benchmarking platform.
- Manual voice checklist (`docs/voice.md`): push-to-talk on Ubuntu, STT/TTS models,
  backend offline/missing dependency errors, microphone permission, RAM (`free -m`,
  `ollama ps`) with `qwen3:8b` loaded; no wake word yet.
- RAM checklist (manual, documented): `free -m` and `ollama ps` before, during and
  after a model switch; expected footprints (~2.5 / ~5 / ~9 GB weights plus KV cache).

## Migration and portability

- No hardcoded hardware limits in code: per-tier models, `num_ctx`, `keep_alive` are
  config values; the 16384 cap is a configurable laptop default, not a fixed constant.
- Ollama endpoint configurable; Broco is only a client, so the model host can later be
  another machine. Server settings are documented as deployment requirements.
- Database path configurable; SQLite file is portable; timestamps in UTC ISO 8601.
- Model names are config values; no code branches on model name.
- Deployment docs cover env vars, optional config file, Ollama service settings, and
  running the backend as a service.

## Phased implementation

### Phase 0 — Scaffolding (done)

- [x] Repository harness: `opencode.json`, `AGENTS.md`, `PLAN.md`
- [x] Python project metadata (`pyproject.toml`) with pytest, ruff, mypy config
- [x] `broco` package skeleton with config, minimal Ollama client, agent loop, CLI
- [x] Tool registry scaffold (no tool logic)
- [x] UI and voice placeholder packages
- [x] Unit tests for config, llm client, agent, CLI, and tool registry

### Phase 1 — Core chat, streaming, persistence (done)

- [x] Per-tier config (fast/main/advanced with model, `num_ctx`, `think`, `keep_alive`);
      default main model changes to `qwen3:8b`
- [x] Ollama client: streaming (NDJSON), `think`, `keep_alive`, tool fields, response
      metrics; clear error types
- [x] SQLite store with schema versioning; conversations, messages, routing and tool
      tables created
- [x] Agent persists conversations; CLI supports streaming and resume/list
- [x] Docs updated (`AGENTS.md`, `README.md`)
- Done when: live chat works against `qwen3:8b`, streams to the terminal, survives a
  restart via SQLite, errors are clear, and all checks pass. (Verified live on the
  laptop: `qwen3:8b` loaded at 8192 context, streamed reply, stored and resumed via
  SQLite; `pytest`, `ruff`, `mypy` pass.)

### Phase 2 — Routing and model lifecycle (done)

- [x] Router module with deterministic rules, overrides, session affinity, decision
      records
- [x] Single-request queue; availability check; model load failure handling; per-tier
      options sent on every request
- [x] Ollama server settings documented; one-model-at-a-time verified (evaluation
      calls used `keep_alive: 0` and `ollama ps` was empty between models; the systemd
      drop-in in README still needs applying and restarting Ollama for the default 5m
      keep-alive)
- [x] Routing eval prompt set (`tests/data/routing_prompts.json`) and tests;
      latency/quality comparison recorded in `docs/evaluation.md`; defaults adjusted
      from the findings (fast tier disabled by default, advanced thinking off)
- Done when: representative prompts route as specified, explicit override works,
  routing decisions are persisted, a model switch keeps only one model loaded, and a
  14B load failure produces a clear error. (Verified by unit tests for routing,
  overrides, persistence, queue serialization, availability checks, and load errors;
  live evaluation recorded in `docs/evaluation.md`.)

### Phase 3 — Tools (done)

- [x] Parameter schemas in registry, validation, tool loop, iteration cap, error
      handling, persistence of calls and results
- [x] `current_time`, `weather`, `web_search`; recipe prompt for `main`
- [x] Live-data guard so weather/search/time are not invented
- Done when: model calls tools for weather, search and time requests; tool failures
  are explained to the user; tool calls and results are stored; tests pass without
  Ollama. (Verified by unit tests with fake clients and live CLI checks: weather
  returned Open-Meteo data, unconfigured web search returned a clear error that the
  model explained, `current_time` live tool-loop test passed, and all tool calls were
  persisted in SQLite.)

### Phase 4 — Web interface (done)

- [x] JSON API and static responsive page, SSE streaming, history view, model
      selector, token login, configurable bind address
- Done when: the assistant is usable from the laptop and phone browser on the LAN,
  history matches SQLite, and CLI and web share the same backend. (Verified by API
  tests and a live local server check: static page, auth 401/login, tiers, SSE
  `delta`/`done`, and persisted history. Phone access uses the same responsive page
  with `BROCO_WEB_HOST=0.0.0.0` and `BROCO_WEB_TOKEN`; non-loopback bind without a
  token is refused.)

### Phase 5a — Push-to-talk voice (code done; live audio check pending)

- [x] GTK4/libadwaita dark push-to-talk desktop app with broccoli-green accent
      (`broco/voice/desktop.py`), backend/audio client helpers
- [x] Optional faster-whisper STT and Piper TTS adapters, lazy-loaded; voice endpoints
      `/api/voice/status`, `/api/voice/transcribe`, `/api/voice/speak` with auth,
      validation, clear 503 when extras are missing, and logging
- [x] Desktop launcher wrapper (`scripts/broco-voice`) and launcher installer; starts
      backend if needed; no wake word or always-on mic
- [x] Green broccoli theme for the web UI + icon
- [x] Unit tests for voice config, API (fake STT/TTS), and desktop client helpers;
      core tests pass without voice extras; real Piper + faster-whisper tiny.en
      round-trip verified locally (~0.5 s TTS, ~0.8 s STT)
- [ ] Manual live audio check on laptop: microphone → STT → `/api/chat` → Piper
      playback, plus RAM/latency note and desktop launcher check
- Done when: push-to-talk records only while active, transcribes locally, reuses the
  shared backend, speaks the reply locally, persists the conversation/tool calls, and
  errors are visible and actionable.

### Phase 5c — Personality and mood (done)

- [x] `broco/mood.py`: stdlib CPU-load sampler (`os.getloadavg` with `/proc/loadavg`
      fallback), load-band → mood table, injectable `MoodProvider`
- [x] System prompt appends a short mood/persona paragraph with guardrails (mood is
      flavour only; never alters facts, tool results, or live data)
- [x] Mood sampled per message in `Agent.ask`, fixed for tool rounds, recorded on
      `Reply` and exposed in the web SSE `done` event; `BROCO_MOOD_ENABLED=false`
      disables it
- [x] Tests in `tests/test_mood.py` and updated `tests/test_agent.py`; no new
      dependencies

### Phase 5b — Wake word (later)

- [ ] Voice spike/Colab training of an openWakeWord "Broco" model; download artifact
      and verify compatibility with local openWakeWord version
- [ ] `WakeWordDetector` adapter, pause during recording/playback, toggle in desktop
      app; keep push-to-talk fallback
- Done when: saying "Broco" triggers the same push-to-talk pipeline reliably, with
  measured false-trigger behavior and no regression when disabled.

### Phase 6 — Memory

- [ ] Long-term memory and retrieval — TBD after Phase 5

## Risks

- 14B on the iGPU may be too slow or not better than 8B; abliteration may hurt
  quality. Evaluation decides whether it stays.
- Model switching costs time and can spike RAM; mitigated by server settings, queue,
  and `keep_alive`, but must be measured.
- Qwen3 thinking mode adds latency and context use; keep it off for fast, measure for
  others.
- 4B tool calling is likely unreliable; tools stay on `main`.
- Web search needs a provider (key or local instance); keep it abstract and configurable.
- Custom wake word model training is the largest voice risk (Phase 5b).
- Voice models share RAM with Ollama; default to small STT (`base.en`/`int8`) and
  medium Piper, lazy-load, and measure. GUI uses system Python/PyGObject; if that is
  unavailable, document apt install (fallback is a styled web voice page).
- LAN web access needs at least a token and clear documentation.
- Ollama defaults change (4096 context, 3 loaded models); always send explicit options
  and document server env.
