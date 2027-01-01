# Questions: desktop app conversation history + Broco mood/personality

Date: 2027-01-01
Status: open — ASK mode, no implementation agreed.

Grounding:

- Desktop voice app: `broco/voice/desktop.py` — holds only `self.conversation_id`
  in memory, resets to `None` on launch/New button; no `/api/conversations` call, no
  history list or message view.
- Web list API exists: `broco/web.py` `GET /api/conversations` and
  `GET /api/conversations/{id}`; web JS loads them (`broco/static/app.js`).
- System prompt: `broco/agent.py` `SYSTEM_PROMPT` (line 26), injectable via
  `Agent.system_prompt`; used by CLI, web, and voice.
- Tests assert the exact prompt: `tests/test_agent.py` lines 139 and 194.
- Dependency rule: stdlib first, no new deps unless recorded in `PLAN.md`.
- Laptop defaults: `qwen3:8b`, `num_ctx` 8192, one request in flight.
- CPU sampling today: none in codebase (`psutil` is not a dependency).

---

## C. "Little Broco app" does not show previous conversations

Finding: the GTK "Broco Voice" app simply has no history feature — it is a
push-to-talk window with a New-conversation button. Earlier conversations are still
saved in SQLite (they appear in the web UI under `/api/conversations`, and in CLI
`--list`). Nothing is lost; the desktop UI never requests the list.

Questions:

- Confirm which app you mean: the GTK "Broco Voice" desktop app, or the web page?
  (If the web page shows an empty list, it is likely a different `BROCO_DB_PATH`
  between the server process and the CLI — worth checking first.)
- For the desktop app, what should history look like: a simple list/drawer to pick
  a recent conversation and resume it, reopening the last conversation at startup,
  or a full transcript view?
- Should the desktop app use the existing `/api/conversations` endpoints (needs
  backend auth token handling, which `BackendClient` already has), or read SQLite
  directly? Recommended: HTTP API, same as voice.
- How many conversations to show (recent N / all), and should titles come from the
  first prompt as today?
- Resuming an old conversation should continue its session affinity and tool
  history — confirm that behaviour is wanted.

---

## D. Personality + mood based on CPU usage

Resolved 2027-01-01: implemented per-message CPU-load mood in `broco/mood.py`,
injected in `Agent`, exposed on `Reply`/web SSE, toggle `BROCO_MOOD_ENABLED`.
See `PLAN.md` Phase 5c. Questions below are kept for reference.

Feasible without new dependencies, but a few decisions are needed:

Known trade-offs / constraints:

1. **Prompt caching cost.** Ollama reuses the KV cache only while the prompt prefix
   is identical. If the mood text changes the system prompt every message, each
   turn re-evaluates the system prompt and the first part of the history, which is
   slow on the iGPU. Keeping the mood stable per conversation (sample at
   conversation start, or change rarely) avoids most of this.
2. **CPU sampling with stdlib.** Options on Linux: delta of `/proc/stat` jiffies
   between two reads, or `os.getloadavg()` (Unix only; no Windows). Needs a window
   (e.g. sample over 0.2–0.5 s or reuse last sample) to avoid noise. No `psutil`
   needed.
3. **Determinism/tests.** Mood must come from an injectable provider/sampler so
   tests can pin a fixed mood; current tests compare the exact `SYSTEM_PROMPT`
   (`tests/test_agent.py`), so they will need adjusting.
4. **Tone rule vs persona rule.** The current prompt says "Never invent live data
   … if a tool fails, say so." A persona that "has feelings" needs an explicit
   exception: feelings are persona colour, not factual claims, and must not leak
   into live-data answers or tool usage.
5. **Recording mood.** Nothing in the schema stores mood today; optional column or
   log line if you want it visible/debuggable.
6. **All interfaces get it.** Injecting into `Agent` applies to CLI, web, and
   voice simultaneously. Do you also want the mood shown in the UI/desktop (small
   badge), or only colour the text?

Questions:

- Should mood be sampled per **conversation** (stable, cheaper on KV cache) or per
  **message** ("alive" but slower)? Recommended: per conversation, optionally with
  a small chance to shift.
- Should the mood mapping be deterministic from CPU load only, or load + time/date
  + randomness (e.g. occasional random mood)? What are the tiers (e.g. idle →
  relaxed/content, moderate → focused, high → tired/stressed) and how much text
  should vary per turn?
- Is it Broco's mood (anthropomorphic feeling, e.g. "tired when the machine is
  busy") or the machine's status phrased playfully? Either way, should replies
  state the feeling directly ("I'm feeling…") only when asked, or sprinkle it into
  tone/emoji?
- OK to add a stdlib human-readable CPU sampler (e.g. `os.getloadavg` or
  `/proc/stat`) and inject it as a `MoodProvider` in `broco` (injectable, no new
  dependency)? Should it be cached per request?
- Should the persona be hardcoded in `SYSTEM_PROMPT` or configurable (env/config
  field) so users can customize or disable it? Any allowed tone constraints (e.g.
  no emojis, max one sentence of feeling)?
- Confirm the persona is roleplay: no false factual claims, and live-data/tool
  answers stay accurate regardless of mood. Want the system prompt to say "you are
  a roleplay persona; do not claim real emotions as facts", or simply have the
  model say how it feels?
- Should mood be persisted (new column/field) or log-only for debugging? Any
  concern about tests asserting `SYSTEM_PROMPT` exactly?
- Should all interfaces (CLI, web, voice desktop) share the same persona/mood?
  Should the GTK/web UI show the mood, or is that out of scope?
