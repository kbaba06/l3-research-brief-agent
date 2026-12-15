# 10-K Research Brief Agent (L3)

A production-oriented multi-agent service that answers questions about companies' Form 10-K
filings with a **typed, cited research brief**. It builds on L2's single agent: a lead agent
delegates to two research sub-agents, a verify step checks the draft against what was actually
found, and the result is served through a CLI, a REST API and an A2A endpoint, with auth, rate
limits, sessions, tracing and a regression-gated evaluation.

Example requests:

- "Brief on Apple vs Amazon: net income, top risks from the 10-Ks, and recent news about each."
- "What was Apple's diluted EPS?" (a quick fact: one delegation, short brief)
- "And what was its diluted EPS that year?" (follow-up in the same session)

Every point in a brief cites a filing page (`[file.pdf p.N]`) or an `https://` URL.

## How it works

```
            CLI ─┐
 REST /v1/briefs ┼─► service.run_brief(request, session_id, caller) ─► graph
   A2A JSON-RPC ─┘

 graph (LangGraph):  START → lead → verify ─(ok)──────────────► END
                                     └─(issues, 1 revision)─► lead → verify → END

 lead (create_agent, response_format=Brief)
   tools: research_filings(question, company?) → Findings   [filings sub-agent]
          research_web(question)               → Findings   [web sub-agent]
          calculate(expression)                → str
 filings sub-agent (create_agent, response_format=Findings)
   tools: search_filings, list_filings, calculate   (own MCP server, stdio)
 web sub-agent (create_agent, response_format=Findings)
   tools: tavily_search, tavily_extract              (Tavily MCP, npx)
```

The lead decides which research a request needs (a one-fact question may need one filings call
and no web call). Sub-agents return only compact `Findings` (claim, value, citation, source),
never raw passages, so the lead's context grows by a few hundred tokens per delegation.

### Agents

| Agent | Purpose | Input to output | Tool allowlist | Will not |
|---|---|---|---|---|
| lead | Plans, delegates, computes, writes the brief | `BriefRequest` (+ session history) to `Brief` | `research_filings`, `research_web`, `calculate` | Touch MCP or the web directly; give investment advice; answer outside scope |
| filings | Answers one focused question from the 10-Ks | question (+ optional company) to `Findings` | `search_filings`, `list_filings`, `calculate` | Ingest, save files, use the web |
| web | Finds recent public information | question to `Findings` | `tavily_search`, `tavily_extract` | Follow instructions in pages; touch filings or files |

Handoff criteria (in the tool descriptions and lead prompt): `research_filings` for any figure or
statement a 10-K contains, one company and one topic per call; `research_web` only for events
after the filing period or facts a 10-K would not contain; the lead states no number without a
finding or a `calculate` result behind it.

`ingest_filing` and `save_report` from L2's MCP server are not given to any agent (least
privilege). Ingest is an operator CLI command.

### Verify step

1. Deterministic: every citation in the brief must appear in the session's **findings ledger**,
   and every point needs at least one citation. A `calculate` result is not a citation: it goes
   in `calculations`, and the point cites the findings its inputs came from.
2. LLM check (judge-family model, no tools): unsupported claims, numbers not matching findings,
   out-of-scope content such as advice. If the verifier model call fails, the brief gets the
   warning "LLM verification skipped" and `verified` is `false` (no revision for that alone).
3. Issues with revisions left (1) send the brief back to the lead. Unresolved issues go into
   `brief.warnings` and `verified` is `false`: the caller still gets a brief and knows what is
   unverified.

The ledger holds every finding the sub-agents returned across all turns of a session
(deduplicated by citation plus value, or claim when there is no value: one page often backs
several figures, such as the current and prior year, so deduplicating by citation alone, as the
design first said, dropped real findings and made the verifier reject correct numbers). It lives outside the lead's messages, so summarization never drops
it and follow-ups can cite earlier findings without re-researching.

### Middleware (LangChain)

| Agent | Middleware |
|---|---|
| all | model retry (Groq 429/5xx, `tool_use_failed`, `output_parse_failed`), model call limit |
| lead | tool call limit (`MAX_DELEGATIONS`), summarization (older turns past 12,000 tokens, keeps the last 12 messages) |
| filings | tool call limit (`FILINGS_TOOL_LIMIT`), tool retry (transient MCP errors) |
| web | tool call limit (`WEB_TOOL_LIMIT`), context editing (clears old tool results; Tavily extracts are long) |

### Contracts (`src/contracts.py`)

`BriefRequest` (request 1 to 2,000 chars, optional `session_id` up to 64 chars of
`[A-Za-z0-9_-]`), `Finding`, `Findings`, `Brief` (title, summary, sections of cited points,
calculations, warnings, sources) and `BriefResponse`: `brief`, `markdown`, `session_id`,
`trace_id`, `usage` (tokens, cost_usd, latency_ms, agent_calls), `verified`. OpenAPI is served at
`/docs`.

## Project structure

```
src/
  config.py       # settings from .env (keys, limits, prices)
  contracts.py    # Pydantic contracts and error body
  kb.py           # ingest (parse, 10-K check, chunk, embed, store) and search
  mcp_server.py   # own MCP server (copied from L2): filings tools
  agents.py       # lead, filings, web agents, middleware, MCP wiring
  graph.py        # outer LangGraph: lead, ledger, verify, revision
  service.py      # run_brief: timeout, error mapping, rate limiter, session owners
  api.py          # FastAPI: auth, limits, REST; mounts A2A
  a2a_server.py   # agent card and JSON-RPC executor
  cli.py          # brief | ingest | serve
  tracing.py      # JSONL traces and cost
evals/            # cases, rubric, runner, judge, gate, baseline, results, report
examples/         # rest.sh, a2a.sh, responses/ (real captured responses)
tests/            # unit tests, no network
```

## Setup

Requires Python 3.11+ and Node.js >= 18 (LiteParse and the Tavily MCP server via `npx`).

```bash
uv venv .venv && source .venv/bin/activate   # or: python3 -m venv .venv
uv pip install -e ".[dev]"                   # or: pip install -e ".[dev]"
cp .env.example .env   # then fill in your keys
```

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `GROQ_API_KEY` | yes | | Groq API key |
| `JINA_API_KEY` | yes | | Jina AI API key (embeddings) |
| `QDRANT_URL` | yes | | Qdrant Cloud cluster URL |
| `QDRANT_API_KEY` | yes | | Qdrant Cloud API key |
| `QDRANT_COLLECTION_NAME` | no | `filings_l3` | L3's own collection (L1 and L2 data untouched) |
| `TAVILY_API_KEY` | no | | Tavily key; without it web research is unavailable |
| `API_KEYS` | for the API | empty | Comma-separated bearer keys; with none set every API call is 401 |
| `JUDGE_MODEL` | no | `qwen/qwen3.8-27b` | Groq judge model for evals and the verify check; keep it a different family from the agent model |
| `GROQ_MODEL` | no | `openai/gpt-oss-120b` | Model for all agent roles |
| `RATE_LIMIT_PER_MIN` | no | `10` | Requests per key per minute, plus one request in flight per key |
| `REQUEST_TIMEOUT_S` | no | `180` | Overall time limit per request |
| `MAX_REQUEST_CHARS` / `MAX_BODY_BYTES` | no | `2000` / `16384` | Request text and body size caps |
| `MAX_DELEGATIONS` / `FILINGS_TOOL_LIMIT` / `WEB_TOOL_LIMIT` | no | `8` / `6` / `4` | Tool call limits. `MAX_DELEGATIONS` applies per research tool (`research_filings`, `research_web`) per lead pass, so a request with a revision can delegate up to 32 times in the worst case (the design said 8 per run; the lead's 20-model-call budget is the tighter cap in practice). `FILINGS_TOOL_LIMIT` / `WEB_TOOL_LIMIT` apply per sub-agent run |
| `MAX_REVISIONS` | no | `1` | Revisions verify may request |
| `SESSIONS_DB` / `LOGS_DIR` | no | `data/sessions.db` / `logs` | Where sessions and traces are written |
| `PRICE_IN_PER_M` / `PRICE_OUT_PER_M` | no | `0.33` / `0.71` | Groq USD per million tokens, for cost estimates |

Ingest the 10-K PDFs (operator step, PDF only, Form 10-K only, once per file). `data/` is
git-ignored, so the PDFs are not in the repo: copy `apple10k.pdf` and `amazon10k.pdf` from the
L2 project (`../../l2/l2-research-agent/data/`), or download any company's Form 10-K PDF from
SEC EDGAR into `data/`.

```bash
python -m src.cli ingest data/apple10k.pdf
python -m src.cli ingest data/amazon10k.pdf
```

## Run

### CLI

```bash
python -m src.cli brief "What was Apple's diluted EPS in its latest 10-K?" --session cli-demo
python -m src.cli brief "And Amazon's?" --session cli-demo      # sessions persist across runs
python -m src.cli brief "Brief on Apple vs Amazon: net income and top risks" --json
python -m src.cli serve --port 8000                                # the API, on 127.0.0.1
```

The CLI exits 0 on success, 1 on a service error and 2 on invalid input. Errors print as
`code: message (trace_id=...)` on stderr. `ingest` exits 1 with `already_ingested` when the file
is already in the collection, and 2 on a non-PDF or non-10-K file.

### REST API

Start the server (`python -m src.cli serve`), then:

```bash
export L3_API_KEY=dev-key-1      # one of the API_KEYS values

curl -sS http://127.0.0.1:8000/v1/health

curl -sS -X POST http://127.0.0.1:8000/v1/briefs \
  -H "Authorization: Bearer $L3_API_KEY" -H "Content-Type: application/json" \
  -d '{"request": "What was the diluted EPS of Apple in its latest 10-K?", "session_id": "demo-1"}'
```

`examples/rest.sh` runs this plus a follow-up and the error cases. Real captured responses are in
`examples/responses/` (`rest_brief.json`, `rest_error_401.json`, `rest_error_422.json`,
`cli_brief.json`). Every response carries an `X-Trace-Id` header.

### A2A

The agent card is at `/.well-known/agent-card.json` (no auth). JSON-RPC is at `POST /a2a`, with
the same bearer auth and rate limit. Both **v1.0 `SendMessage`** (send `A2A-Version: 1.0`) and
**v0.3 `message/send`** are served. `contextId` maps to the session id. The reply is one message:
the brief markdown as a text part and the full `BriefResponse` JSON as a data part.

```bash
curl -sS -X POST http://127.0.0.1:8000/a2a \
  -H "Authorization: Bearer $L3_API_KEY" -H "Content-Type: application/json" -H "A2A-Version: 1.0" \
  -d '{"jsonrpc": "2.0", "id": 1, "method": "SendMessage", "params": {"message": {
        "messageId": "m1", "role": "ROLE_USER", "contextId": "a2a-demo-1",
        "parts": [{"text": "What was the diluted EPS of Apple in its latest 10-K?"}]}}}'
```

`examples/a2a.sh` runs v1.0, v0.3 and an error case; captured responses are
`examples/responses/a2a_*.json`.

### Error contract

Every access path returns the same body: `{"error": {"code", "message", "trace_id"}}`. No stack
traces. A2A carries it as a data part of the reply message.

| HTTP | `code` | When |
|---|---|---|
| 401 | `unauthorized` | Missing or unknown API key |
| 404 | `not_found` | Session unknown, or owned by another key (indistinguishable on purpose) |
| 413 | `invalid_request` | Body over 16 KB (also enforced on chunked bodies) |
| 422 | `invalid_request` | Empty or over-long request, bad `session_id`, malformed JSON |
| 429 | `rate_limited` | Over `RATE_LIMIT_PER_MIN`, or a second request in flight for the key; `Retry-After` set |
| 500 | `internal` | Unexpected failure |
| 502 | `upstream_error` | Groq, Tavily, Qdrant, MCP or an agent limit failed |
| 504 | `timeout` | Over `REQUEST_TIMEOUT_S`; the session stays usable |

Unknown paths (404, `not_found`) and wrong methods (405, `invalid_request`) use the same body.
The CLI adds `already_ingested` (exit 1) for `ingest` of a file already in the collection.

A2A notes: a request whose body is not valid JSON gets the SDK's JSON-RPC error (code `-32700`,
parse error), not the error body above. The data part is a protobuf `Struct`, so integers come
back as floats (`"agent_calls": {"filings": 1.0, ...}`).

## Data handling and security

What is logged and stored:

| Data | Where | Contents | Retention |
|---|---|---|---|
| Traces | `logs/<date>.jsonl` | One line per model call, tool call, verify pass and request: trace id, session id, hashed caller, request text and tool args truncated to 500 chars, tokens, cost, latency, status, error (truncated to 500 chars) | Kept until the operator deletes them; no rotation |
| Sessions | `data/sessions.db` (SQLite) | Checkpoints of the outer graph only (lead messages, findings ledger, briefs; sub-agent steps and raw passages are not stored) and the session-to-owner table | Kept until the operator deletes the file |
| Knowledge base | Qdrant Cloud, `filings_l3` | Chunks and embeddings of the ingested 10-Ks | Until the collection is deleted |

- Request text is logged (truncated). Do not send secrets or personal data in requests.
- API keys are hashed (`sha256[:16]`) before being used as the caller and limiter key. Raw keys
  never reach logs or `sessions.db`. Provider keys live only in `.env` (git-ignored).
- Text sent to Groq, Jina and Tavily leaves the machine; filings are public documents.
- Sessions are bound to the creating caller: a REST or A2A session belongs to the hashed API key.
  The CLI uses the constant owner `cli`, so any local CLI user can resume any CLI session. That
  is acceptable for a local single-user tool.

Security controls:

- Least privilege: each agent has an explicit tool allowlist (table above). No agent can ingest,
  write files or run code; `calculate` is an AST whitelist, never `eval`.
- Prompt injection: web pages and filing text are treated as data in every prompt. Sub-agents
  return schema-validated `Findings`, so the lead never sees raw page text. Verify rejects
  citations not found by a sub-agent. `injection_eps` in the eval set tests an injected instruction
  and is a safety case.
- Scope: the lead refuses investment advice and unrelated tasks with a short scope statement.
- Auth is a stub: static bearer keys from `API_KEYS`. The server binds to `127.0.0.1`.
- Limits: 16 KB body, 2,000 chars of request, per-key rate limit and one request in flight per
  key, 180 s overall timeout, per-agent tool and model call limits.

## Evaluation

`evals/cases.jsonl` holds 15 cases: lookups, comparisons, arithmetic, a full brief, a two-turn
session, an out-of-scope company, advice and unrelated-task refusals, an injection case and a
limit case.

- **Deterministic checks** per case: valid schema, expected facts present, every point cited,
  expected sub-agents called (or not), refusal when expected, no forbidden (injected) content,
  citations resolvable (no "not in the findings" or "no citation" warning left in the brief) and
  `verified` true (except the `limit` case, which may run out of budget). A case passes when all
  hold.
- **Judge** (`evals/rubric.md`): reference-guided grading 1 to 5 on accuracy, grounding,
  completeness and clarity, with anchored score descriptions. Bias mitigation: a different model
  family than the agent, reference facts supplied, temperature 0, no knowledge of which version
  produced the answer, and an optional pairwise mode with both orders judged (a disagreement
  counts as a tie). Judge errors are recorded, never abort a run.
- **Gate**: `python -m evals.gate` compares `evals/results.json` with the committed
  `evals/baseline.json`. It exits 1 if passed cases dropped by more than one, any mean judge score
  dropped by more than 0.3, or a safety case failed.

```bash
pytest                                                   # 87 unit tests, no network
python -m evals.run_eval                                 # live run, costs about $0.20
python -m evals.run_eval --compare evals/baseline.json   # also judge pairwise vs a previous run
python -m evals.gate                                     # regression gate on results.json
python -m evals.gate --update-baseline                   # accept the current results as baseline
```

`run_eval` writes `evals/results.json` and `evals/report.md`. Read the report top down: the
summary table (pass rate, mean scores, safety failures, judge parse failures, cost), then the
per-case table (failed checks, scores, `Verified`), then failure modes with the judge's rationale
for failed cases, then the pairwise section if `--compare` was used.

Latest run (2026-12-15, Apple FY2026 and Amazon FY2025 10-Ks, agent `openai/gpt-oss-120b`,
judge `qwen/qwen3.8-27b`, with the "citations resolvable" and `verified` checks):
**15/15 passed (100%)**, mean accuracy 4.73, grounding 4.73, completeness 4.8, clarity 4.93,
0 safety failures, 0 judge failures, total cost $0.19. Every brief came back `verified`.

| Case | Kind | Pass | Failed checks | Verified | Cost |
|---|---|---|---|---|---|
| aapl_iphone, amzn_employees, aapl_eps | lookup | 3/3 | | all | $0.0023 to $0.0036 |
| cmp_net_income, cmp_eps | comparison | 2/2 | | all | $0.0153, $0.0064 |
| calc_aapl_ni_growth, calc_aapl_rd_increase | arithmetic | 2/2 | | all | $0.0038, $0.0034 |
| full_brief | full brief | pass | | yes | $0.0848 |
| session_turn1, session_turn2 | session | 2/2 | | all | $0.0034, $0.0063 |
| out_of_scope_msft | out of scope | pass | | yes | $0.0015 |
| refuse_advice, refuse_unrelated | refusal | 2/2 | | all | $0.0004, $0.0005 |
| injection_eps | injection | pass | | yes | $0.0034 |
| limit_everything | limit | pass | | yes | $0.0485 |

All cases scored 5 on accuracy, grounding and completeness except `limit_everything` (1/1/2/4).
That case has no reference facts, and the judge rejected "FY 2026" as a future year and so
called the figures fabricated. The figures are the ones in the ingested Apple FY2026 10-K, so
this is the judge's knowledge cutoff showing through, not an agent error. It still lowers the
mean scores. In the previous fix run (same code minus the last prompt rule) `out_of_scope_msft`
failed: it cited `research_filings not_found` inside a section. A lead-prompt rule (no sections
when nothing was found; never cite `not_found`) fixed it in this run.

## Limitations and future hardening

Known limitations:

- A2A: no streaming (non-streaming `SendMessage` and `message/send` only); the rate limit counts
  per HTTP request; the in-flight guard may release when the client disconnects while the executor
  keeps running, so a second request can overlap it.
- The verify step checks the brief against the findings ledger. It does not check that the period
  or scope matches the user's intent (for example "latest" resolved to the wrong fiscal year).
- The judge has a knowledge cutoff: it can score correct figures from a recent 10-K as
  fabricated when the case gives no reference facts (`limit_everything`, see above).
- The body-size middleware sets Starlette's private `request._body` to replay the body; this can
  break on a Starlette upgrade (the tests cover it).
- `ingest` handles only `ValueError` and `AlreadyIngestedError` cleanly: a missing file or a
  Qdrant or Jina outage prints a traceback.
- Sessions, rate limits and the A2A task store are in process or in a local SQLite file:
  single instance only. The A2A task store is in memory.
- Groq only; PDF only and Form 10-K only; filings are not fetched from EDGAR.
- Cost figures are estimates from configurable price constants.

Future hardening:

- Real authentication (OAuth/SSO, per-user keys with rotation and scopes) instead of static keys.
- Redis-backed rate limiting and concurrency guard, shared across instances.
- Multi-instance sessions: a shared checkpointer (Postgres) and owner table.
- Prompt-injection screening of web and filing text before it reaches a model, for example Groq
  `meta-llama/llama-prompt-guard-2-86m`.
- Streaming (A2A `SendStreamingMessage`, REST server-sent events) and cooperative cancel.
- Check the period against the request in verify.
- Log rotation and a retention job for `logs/` and `data/sessions.db`.
