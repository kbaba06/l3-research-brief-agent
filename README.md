# 10-K Research Brief Agent (L3)

A multi-agent service that answers questions about Form 10-K filings with a **typed, cited
research brief**. A lead agent delegates to a filings sub-agent and a web sub-agent, a verify
step checks the draft against what was actually found, and the result is served through a CLI, a
REST API and an A2A endpoint with auth, rate limits, sessions and tracing.

Every point in a brief cites a filing page (`[file.pdf p.N]`) or an `https://` URL.

## How it works

```
CLI ─┐
REST ┼─► service.run_brief(request, session_id, caller) ─► graph: lead → verify → END
A2A ─┘                                                       (issues? one revision, then verify)

lead      tools: research_filings, research_web, calculate        → Brief
filings   tools: search_filings, list_filings, calculate  (own MCP server)  → Findings
web       tools: tavily_search, tavily_extract            (Tavily MCP)      → Findings
```

- Sub-agents return only compact `Findings` (claim, value, citation), never raw passages, so the
  lead's context stays small. Each agent has an explicit tool allowlist; none can ingest, write
  files or run code (`calculate` is an AST whitelist, never `eval`).
- **Verify** checks that every citation appears in the session's findings ledger, that every
  point is cited, and (LLM check) that claims match the findings and nothing is out of scope.
  Unresolved issues go into `brief.warnings` and `verified` is `false`.
- The lead refuses investment advice and unrelated tasks.
- Request, response and error shapes are in `src/contracts.py`; OpenAPI is at `/docs`.

## Setup

Needs Python 3.11+ and Node.js >= 18 (LiteParse and the Tavily MCP server run via `npx`).

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env   # then fill in your keys
```

| Variable | Required | Default | Description |
|---|---|---|---|
| `GROQ_API_KEY` | yes | | Groq key |
| `JINA_API_KEY` | yes | | Jina key (embeddings) |
| `QDRANT_URL`, `QDRANT_API_KEY` | yes | | Qdrant Cloud cluster |
| `QDRANT_COLLECTION_NAME` | no | `filings_l3` | L3's own collection |
| `TAVILY_API_KEY` | no | | Without it, web research is unavailable |
| `API_KEYS` | for the API | empty | Comma-separated bearer keys; none set = every API call is 401 |
| `ADMIN_KEYS` | no | empty | Comma-separated keys allowed to ingest PDFs over HTTP (`POST /v1/ingest`, the UI's upload tab). Empty = ingest only through the CLI |
| `MAX_UPLOAD_BYTES` | no | `26214400` | Largest PDF the ingest route accepts (25 MB) |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | no | | Both set = also send traces to Langfuse |
| `LANGFUSE_HOST` | no | `https://cloud.langfuse.com` | Other Langfuse region or self-hosted URL |
| `GROQ_MODEL` / `JUDGE_MODEL` | no | `openai/gpt-oss-120b` / `qwen/qwen3.8-27b` | Agent model / verify and judge model (keep a different family) |
| `RATE_LIMIT_PER_MIN` | no | `10` | Per key, plus one request in flight per key |
| `REQUEST_TIMEOUT_S` | no | `180` | Time limit per request |
| `MAX_DELEGATIONS`, `FILINGS_TOOL_LIMIT`, `WEB_TOOL_LIMIT` | no | `8`, `6`, `4` | Tool call limits (see `src/config.py`) |

Ingest the 10-K PDFs once per file (operator step, Form 10-K PDFs only). `data/` is git-ignored,
so download the PDFs from SEC EDGAR into it first:

```bash
python -m src.cli ingest data/apple10k.pdf
```

## Run

### CLI

```bash
python -m src.cli brief "What was Apple's diluted EPS in its latest 10-K?" --session demo
python -m src.cli brief "And Amazon's?" --session demo     # sessions persist across runs
python -m src.cli brief "Apple vs Amazon: net income and top risks" --json
python -m src.cli serve --port 8000                         # the API, on 127.0.0.1
```

Exit codes: 0 ok, 1 service error, 2 invalid input. Errors print as
`code: message (trace_id=...)` on stderr.

### Web UI

With the server running, open http://127.0.0.1:8000/ui. It has two tabs:

- **Chat:** asks for one of your `API_KEYS` (and an optional session id), then shows each brief
  with its verified flag, tokens, cost and trace id.
- **Ingest 10-K:** upload a Form 10-K PDF and click Ingest. It needs one of the `ADMIN_KEYS`; an
  ordinary API key gets a 403. It shows the same messages as the CLI (already ingested, not a
  10-K).

The page calls the API through the app itself, so auth, rate limits, sessions and errors are the
API's own. Ingest over HTTP is `POST /v1/ingest?filename=apple10k.pdf` with the raw PDF as the
body and `Authorization: Bearer <admin key>`; it returns `{file, company, pages, chunks}`.

### REST API

```bash
export L3_API_KEY=dev-key-1      # one of the API_KEYS values

curl -sS http://127.0.0.1:8000/v1/health
curl -sS -X POST http://127.0.0.1:8000/v1/briefs \
  -H "Authorization: Bearer $L3_API_KEY" -H "Content-Type: application/json" \
  -d '{"request": "What was the diluted EPS of Apple in its latest 10-K?", "session_id": "demo-1"}'
```

Every response carries an `X-Trace-Id` header.

### A2A

The agent card is at `/.well-known/agent-card.json` (no auth). JSON-RPC is at `POST /a2a` with
the same bearer auth and rate limit. Both v1.0 `SendMessage` (send `A2A-Version: 1.0`) and v0.3
`message/send` work; `contextId` maps to the session id.

```bash
curl -sS -X POST http://127.0.0.1:8000/a2a \
  -H "Authorization: Bearer $L3_API_KEY" -H "Content-Type: application/json" -H "A2A-Version: 1.0" \
  -d '{"jsonrpc": "2.0", "id": 1, "method": "SendMessage", "params": {"message": {
        "messageId": "m1", "role": "ROLE_USER", "contextId": "a2a-demo-1",
        "parts": [{"text": "What was the diluted EPS of Apple in its latest 10-K?"}]}}}'
```

### Errors

Every path returns `{"error": {"code", "message", "trace_id"}}` and never a stack trace.

| HTTP | `code` | When |
|---|---|---|
| 401 | `unauthorized` | Missing or unknown API key |
| 403 | `forbidden` | A valid API key that is not in `ADMIN_KEYS` used `/v1/ingest` |
| 404 | `not_found` | Unknown path or session (also for a session owned by another key, on purpose) |
| 413 / 422 | `invalid_request` | Body over 16 KB; empty or over-long request, bad `session_id`, bad JSON; wrong method (405) |
| 409 | `already_ingested` | `/v1/ingest` got a PDF that is already in the collection |
| 429 | `rate_limited` | Over the rate limit, or a second request in flight; `Retry-After` set |
| 500 | `internal` | Unexpected failure |
| 502 | `upstream_error` | Groq, Tavily, Qdrant, MCP or an agent limit failed |
| 504 | `timeout` | Over `REQUEST_TIMEOUT_S`; the session stays usable |

The CLI reports `already_ingested` with exit 1. A2A carries the error body as a data part;
malformed A2A JSON gets the SDK's JSON-RPC `-32700` error instead.

## Data handling and security

| Data | Where | Contents |
|---|---|---|
| Traces | `logs/<date>.jsonl` | One line per model call, tool call, verify pass and request: ids, hashed caller, request text and tool args (truncated to 500 chars), tokens, cost, latency, status |
| Sessions | `data/sessions.db` | Outer-graph checkpoints (lead messages, findings ledger, briefs) and session owners; no raw passages |
| Langfuse (optional) | Langfuse Cloud or your host | Only if the Langfuse keys are set: full prompts, tool inputs/outputs (filing passages, web text) and outputs, tagged with session id and hashed caller |
| Knowledge base | Qdrant Cloud | Chunks and embeddings of the ingested 10-Ks. Written by the CLI or by an admin key through `/v1/ingest` (the PDF is kept only in a temp folder during ingest) |

Nothing is rotated or deleted automatically. Do not send secrets or personal data in requests.
Text sent to Groq, Jina and Tavily leaves the machine; filings are public documents.

- **Auth is a stub:** static bearer keys from `API_KEYS`. The server binds to `127.0.0.1`. Keys
  are hashed (`sha256[:16]`) before use as caller and limiter key; raw keys never reach logs or
  `sessions.db`. Provider keys live only in `.env` (git-ignored).
- **Sessions** belong to the creating caller (the hashed API key). The CLI uses the constant owner
  `cli`, so any local CLI user can resume any CLI session: fine for a local single-user tool.
- **Prompt injection:** web pages and filing text are treated as data. Sub-agents return
  schema-validated `Findings`, so the lead never sees raw page text, and verify rejects citations
  no sub-agent found.
- **Limits:** 16 KB body, 2,000 chars of request, per-key rate limit and one request in flight per
  key, 180 s timeout, per-agent tool and model call limits.

## Evaluation

The repo is meant to be evaluated with a 15-case set (lookups, comparisons, arithmetic, a full
brief, a session follow-up, out-of-scope, refusals, an injection case) using deterministic checks
(schema, expected facts, citations resolvable, `verified`, expected agents, refusals, forbidden
content) plus an LLM judge (accuracy, grounding, completeness, clarity, 1 to 5; reference-guided,
temperature 0, different model family) and a regression gate against a saved baseline. The latest
run passed 15/15 with mean judge scores around 4.7 to 4.9, at about $0.19 per run. The eval
files, tests and examples are kept local (git-ignored) and are not part of this repo.

## Limitations

- A2A: no streaming; the rate limit counts per HTTP request; the in-flight guard may release if
  the client disconnects while the executor keeps running.
- Verify checks the brief against the findings ledger, not that the period matches the user's
  intent (for example "latest" resolving to the wrong fiscal year).
- `ingest` handles only bad-file and already-ingested errors cleanly; a missing file or a Qdrant or
  Jina outage prints a traceback.
- Single instance only: sessions, rate limits and the A2A task store are in process or in local
  SQLite.
- Groq only; Form 10-K PDFs only (filings are not fetched from EDGAR). Cost figures are estimates.
- The body-size middleware sets Starlette's private `request._body`, which may break on an
  upgrade.

Future hardening: real auth (OAuth/SSO, per-user keys with rotation), Redis-backed rate limits,
shared sessions (Postgres), prompt-injection screening (for example Groq
`meta-llama/llama-prompt-guard-2-86m`), streaming, period checking in verify, log rotation.
