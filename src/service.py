"""Brief service: wraps the graph with timeouts, error mapping, rate limits, session ownership."""

import asyncio
import sqlite3
import time
import uuid
from contextlib import AsyncExitStack
from pathlib import Path

from langchain_core.messages import HumanMessage

from src import graph as graph_mod
from src.agents import (
    build_filings_agent,
    build_lead_agent,
    build_model,
    build_web_agent,
    load_mcp_tools,
    make_research_tools,
)
from src.config import settings
from src.contracts import Brief, BriefRequest, BriefResponse, Usage, render_markdown
from src.tracing import (
    LOG_CONTEXT,
    TraceHandler,
    langfuse_config,
    langfuse_flush,
    log_event,
    new_trace_id,
)

ROOT = Path(__file__).resolve().parent.parent


class ServiceError(Exception):
    def __init__(self, code: str, status: int, message: str, trace_id: str):
        super().__init__(message)
        self.code, self.status, self.message, self.trace_id = code, status, message, trace_id


class RateLimiter:
    """Sliding 60 s window per key, plus a one-request-at-a-time guard per key."""

    def __init__(self, per_min: int, clock=time.monotonic):
        self.per_min, self.clock = per_min, clock
        self._hits: dict[str, list[float]] = {}
        self._busy: set[str] = set()

    def check(self, key: str) -> float | None:
        now = self.clock()
        hits = [t for t in self._hits.get(key, []) if now - t < 60]
        if len(hits) >= self.per_min:
            self._hits[key] = hits
            return hits[0] + 60 - now
        self._hits[key] = [*hits, now]
        return None

    def acquire(self, key: str) -> bool:
        if key in self._busy:
            return False
        self._busy.add(key)
        return True

    def release(self, key: str) -> None:
        self._busy.discard(key)


class SessionOwners:
    def __init__(self, path: str):
        db = ROOT / path  # an absolute path replaces ROOT
        db.parent.mkdir(parents=True, exist_ok=True)
        self.path = str(db)
        with sqlite3.connect(self.path) as c:
            c.execute("CREATE TABLE IF NOT EXISTS session_owner "
                      "(session_id TEXT PRIMARY KEY, key TEXT NOT NULL)")

    def claim(self, session_id: str, key: str) -> bool:
        """True if the session is new (now owned by key) or already owned by key."""
        with sqlite3.connect(self.path) as c:  # one transaction: insert-or-ignore, then read
            c.execute("INSERT OR IGNORE INTO session_owner VALUES (?, ?)", (session_id, key))
            return c.execute("SELECT key FROM session_owner WHERE session_id = ?",
                             (session_id,)).fetchone()[0] == key


def _placeholder() -> Brief:
    return graph_mod.failed_brief(["No brief was produced."])


class Service:
    def __init__(self):
        self.graph = None
        self.owners: SessionOwners | None = None
        self._stack: AsyncExitStack | None = None

    @classmethod
    def for_tests(cls, graph, owners: SessionOwners) -> "Service":
        s = cls()
        s.graph, s.owners = graph, owners
        return s

    async def start(self) -> None:
        stack = AsyncExitStack()
        try:
            tools = await load_mcp_tools(stack)
            saver = await stack.enter_async_context(graph_mod.open_checkpointer())
            model = build_model()
            tool_list = list(tools.values())
            research = make_research_tools(build_filings_agent(model, tool_list),
                                           build_web_agent(model, tool_list))
            lead = build_lead_agent(model, research, model)
            self.graph = graph_mod.build_graph(lead, build_model(settings.judge_model, 0), saver)
            self.owners = SessionOwners(settings.sessions_db)
        except BaseException:
            await stack.aclose()
            raise
        self._stack = stack

    async def close(self) -> None:
        langfuse_flush()  # ponytail: no-op unless Langfuse is configured
        if self._stack:
            stack, self._stack = self._stack, None
            await stack.aclose()

    async def run_brief(self, req: BriefRequest, caller: str,
                        trace_id: str | None = None) -> BriefResponse:
        trace_id = trace_id or new_trace_id()
        session_id = req.session_id or uuid.uuid4().hex
        token = LOG_CONTEXT.set({"trace_id": trace_id, "session_id": session_id,
                                 "caller": caller})  # caller is already hashed
        try:
            return await self._run(req, caller, trace_id, session_id)
        finally:
            LOG_CONTEXT.reset(token)

    async def _run(self, req: BriefRequest, caller: str, trace_id: str,
                   session_id: str) -> BriefResponse:
        if not self.owners.claim(session_id, caller):
            # Same answer as an unknown session: never reveal that it exists.
            raise ServiceError("not_found", 404, "Session not found.", trace_id)
        handler = TraceHandler(trace_id, session_id, caller)
        lf = langfuse_config(session_id, caller, trace_id)
        config = {"recursion_limit": graph_mod.RECURSION_LIMIT,
                  "callbacks": [handler, *lf.get("callbacks", [])],
                  "configurable": {"thread_id": session_id}, "metadata": lf.get("metadata", {})}
        start, status, error = time.perf_counter(), "ok", None
        try:
            state = await asyncio.wait_for(
                self.graph.ainvoke({"messages": [HumanMessage(req.request)]}, config),
                settings.request_timeout_s)
        except TimeoutError:
            status, error = "timeout", "timeout"
            raise ServiceError("timeout", 504, "The request timed out; the session is still "
                               "usable.", trace_id) from None
        except Exception as e:  # Groq/httpx/MCP/langgraph limits: upstream to the caller
            status, error = "error", f"{type(e).__name__}: {e}"[:500]
            raise ServiceError("upstream_error", 502, "An upstream dependency failed.",
                               trace_id) from e
        finally:
            latency = round((time.perf_counter() - start) * 1000)
            log_event({"span": "request", "args": req.request, "status": status, "error": error,
                       "latency_ms": latency, "tokens": handler.tokens, "cost_usd": handler.cost,
                       "agent_calls": handler.agent_calls})
        brief = state.get("structured_response") or _placeholder()
        verified = bool(state.get("verified")) and state.get("structured_response") is not None
        # graph.verify already folds issues into brief.warnings; add only what is missing
        brief = brief.model_copy(update={"warnings": [
            *brief.warnings, *(i for i in state.get("issues") or [] if i not in brief.warnings)]})
        calls = handler.agent_calls
        return BriefResponse(
            brief=brief, markdown=render_markdown(brief), session_id=session_id,
            trace_id=trace_id, verified=verified,
            usage=Usage(tokens=handler.tokens, cost_usd=handler.cost, latency_ms=latency,
                        agent_calls={"filings": calls.get("research_filings", 0),
                                     "web": calls.get("research_web", 0)}))


_service: Service | None = None
_lock = asyncio.Lock()


async def get_service() -> Service:
    global _service
    async with _lock:
        if _service is None:
            s = Service()
            await s.start()  # a failed start closes its own stack, in this task
            _service = s
        return _service
