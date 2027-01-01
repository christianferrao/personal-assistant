# Questions: document/PDF tool (tax) and WhatsApp auto-reply

Date: 2027-01-01
Status: open — ASK mode, no implementation agreed.

Grounding:

- Tool contract: `broco/tools/registry.py` (JSON Schema params, validated before
  execution, errors returned as `ToolOutcome`).
- Tool loop: `broco/agent.py` (`MAX_TOOL_ROUNDS = 5`, tools only on `main` tier).
- Rules: `PLAN.md` dependency table (stdlib first; every runtime dependency listed);
  "Not planned: filesystem, shell, and reminder tools (not required, high risk)".
- Laptop budget: `main` = `qwen3:8b`, `num_ctx` 8192 default (cap 16384).
- Web API has no file upload endpoint today (`broco/web.py`: JSON only, no multipart).

---

## A. PDF / document tool for a tax declaration

Short answer: technically yes, it fits the existing tool pattern, but it exceeds
current plan rules and needs decisions.

Known constraints / gaps:

1. **stdlib cannot parse PDFs.** Adding it needs an entry in the `PLAN.md`
   dependency table (e.g. `pypdf` pure-python, `pdfplumber` for layout/tables, or a
   `pdftotext` subprocess via poppler with no Python dep). Scanned PDFs would need
   OCR (`tesseract`), which is a much heavier dependency.
2. **PLAN.md lists filesystem tools as "not planned (high risk)".** A document tool
   reads local files, so this rule must be explicitly revisited, including path
   scoping (directory allowlist, no arbitrary absolute paths, no traversal, read-only,
   no delete/write).
3. **Context budget.** Tax bundles (Lohnsteuerbescheinigung, receipts, ELSTER forms)
   are far longer than 8192 tokens. Options: tool returns extracted text/structure and
   Broco summarises; deterministic field extraction with the model only explaining;
   or chunked retrieval (ties into Phase 6 memory). Raw dump into context will not fit.
4. **Accuracy and liability.** Tax figures are high-stakes. The model must not invent
   or recompute amounts silently; extraction should be deterministic where possible
   and answers should cite page/field. Broco is not tax advice.
5. **Data retention.** `tool_calls` persists arguments and results in SQLite. Storing
   full PDF text and amounts there is a deliberate privacy choice to confirm.
6. **Where the file comes from.** CLI path argument is simplest; web needs a new
   upload endpoint (multipart/`UploadFile`) with size limits and auth.

Questions:

- Which inputs must work: text PDFs only, or also scanned/image PDFs (OCR), other
  formats (CSV, photos)?
- How are files supplied: CLI path, web upload, or a configured documents directory
  (`BROCO_DOCS_DIR`)? Should paths be restricted to that directory?
- Preferred dependency: `pypdf` (minimal), `pdfplumber` (tables/layout), or
  `pdftotext` via poppler? Please pick one to record in `PLAN.md`.
- Desired behaviour: (a) extract text and answer questions over it, (b) extract
  structured fields (e.g. amounts, dates, employer) deterministically, or (c) both?
- Max document size/pages, and how should it handle overflow beyond 8192 tokens —
  truncate with a warning, summarise in passes, or defer to Phase 6 retrieval?
- Should this be a new checklist item/phase in `PLAN.md` (e.g. "Phase 6A —
  documents") and should the "no filesystem tools" note be amended?
- Output guardrails: require page/field citations, refuse to file or compute tax
  liability, add "not tax advice" wording, and include synthetic fixture tests?
- Retention: may tool results containing tax data be persisted in SQLite as today?

---

## B. WhatsApp auto-reply that impersonates the user

Short answer: not feasible or advisable as specified with the current stack; a
human-in-the-loop draft flow is feasible.

Why the auto-send variant does not fit:

1. **No official API for personal WhatsApp.** Meta's WhatsApp Business Cloud API is
   for business numbers, requires Meta approval and opt-in templates, and cannot read
   a personal inbox. Anything that sends from your personal number uses
   reverse-engineered, unofficial clients (whatsapp-web.js, Baileys), which violates
   WhatsApp's Terms and risks account bans.
2. **Stack conflicts.** Those bridges are Node.js libraries requiring a linked
   device/browser session and credential storage. Broco is Python, stdlib-first,
   no Node, no browser dependency, one request in flight.
3. **No background daemon.** Broco is CLI + FastAPI request/response; there is no
   always-on worker, and the single in-process queue means autonomous replies would
   block your own chat/voice use.
4. **Model reliability and liability.** An 8B model auto-sending messages as you can
   make commitments, quote wrong amounts, or agree to plans you never saw. Auto-sent
   text carries your identity with no review step and no memory of the relationship.
5. **Privacy.** Incoming message text and contact history would land in SQLite; an
   unofficial client also holds your WhatsApp session credentials on disk.

Feasible alternative (recommended):

- You forward/paste a message (CLI, web) or send it as text; Broco produces a suggested
  reply; you review and send it yourself. No new subsystem, no ToS risk.
- If automated replies are genuinely wanted, Telegram's official Bot API is the
  legitimate target for a pilot (bot identity is distinct from you, no ban risk).

Questions:

- Is auto-sending a hard requirement, or would a "suggested draft, I press send" flow
  satisfy the use case?
- If auto-send is required: are you explicitly accepting WhatsApp ToS violation and
  account-ban risk, and willing to add a Node bridge (breaking the no-Node rule) and
  store a linked-device session on disk?
- Scope if pursued: which chats/contacts trigger replies (allowlist), keyword or
  all-message, quiet hours, rate limits, never initiate conversations?
- Guardrails: read-only/dry-run mode first, max length, forbid commitments/money/
  links, full draft+send logging, kill switch, per-contact allowlist?
- Do you want replies labelled as AI-generated, and who is accountable for their
  content?
- OK to persist incoming/outgoing message text in SQLite (retention?), given current
  tables only cover Broco conversations?
- Would a Telegram bot pilot (official API, separate identity) be acceptable to test
  auto-reply workflows without the WhatsApp risks?
