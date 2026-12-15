"""JSONL tracing: one span record per model/tool call, plus cost estimates."""

import json
import time
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.callbacks import AsyncCallbackHandler

from src.config import settings

ROOT = Path(__file__).resolve().parent.parent
AGENT_TOOLS = ("research_filings", "research_web")
# {trace_id, session_id, caller} of the request in flight; set by service.run_brief, merged into
# every log line (asyncio tasks inherit it, so sub-agent and verify lines carry it too).
LOG_CONTEXT: ContextVar[dict] = ContextVar("log_context", default={})


def new_trace_id() -> str:
    return uuid.uuid4().hex


def cost_usd(input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * settings.price_in_per_m + output_tokens * settings.price_out_per_m) / 1e6


def log_event(record: dict) -> dict:
    """Stamp, add request context, truncate args/error, append to logs/<date>.jsonl."""
    now = datetime.now(timezone.utc)
    record = {"ts": now.isoformat(timespec="milliseconds"), **LOG_CONTEXT.get(), **record}
    for k in ("args", "error"):
        if record.get(k) is not None:
            record[k] = str(record[k])[:500]
    logs = ROOT / settings.logs_dir  # an absolute logs_dir replaces ROOT
    logs.mkdir(parents=True, exist_ok=True)
    with open(logs / f"{now:%Y-%m-%d}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")
    return record


def langfuse_config(session_id: str, caller: str, trace_id: str) -> dict:
    """Langfuse callback + metadata for the run config; {} unless both keys are set."""
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return {}
    from langfuse import Langfuse
    from langfuse.langchain import CallbackHandler

    Langfuse(public_key=settings.langfuse_public_key, secret_key=settings.langfuse_secret_key,
             base_url=settings.langfuse_host)  # idempotent: returns the shared client
    return {"callbacks": [CallbackHandler()],
            "metadata": {"langfuse_session_id": session_id, "langfuse_user_id": caller,
                         "langfuse_tags": ["l3"], "trace_id": trace_id}}


def langfuse_flush() -> None:
    if settings.langfuse_public_key and settings.langfuse_secret_key:
        from langfuse import get_client
        get_client().flush()


class TraceHandler(AsyncCallbackHandler):
    def __init__(self, trace_id: str, session_id: str, caller: str):
        self.trace_id, self.session_id, self.caller = trace_id, session_id, caller
        self.tokens = 0
        self.cost = 0.0
        self.agent_calls: dict[str, int] = {}
        self._runs: dict = {}  # run_id -> (start time, name, args)

    def _start(self, run_id, name, args=None):
        self._runs[run_id] = (time.perf_counter(), name, args)

    def _span(self, span, run_id, parent_run_id, **fields):
        start, name, args = self._runs.pop(run_id, (time.perf_counter(), None, None))
        if args is not None:
            fields["args"] = args
        log_event({
            "trace_id": self.trace_id, "session_id": self.session_id, "caller": self.caller,
            "span": span, "name": name, "run_id": str(run_id),
            "parent": str(parent_run_id) if parent_run_id else None,
            "latency_ms": round((time.perf_counter() - start) * 1000), **fields,
        })

    async def on_chat_model_start(self, serialized, messages, *, run_id, name=None, **kwargs):
        self._start(run_id, name or (serialized or {}).get("name"))

    async def on_llm_end(self, response, *, run_id, parent_run_id=None, **kwargs):
        usage = {}
        for gens in response.generations:
            for g in gens:
                usage = getattr(getattr(g, "message", None), "usage_metadata", None) or usage
        tin, tout = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        cost = cost_usd(tin, tout)
        self.tokens += usage.get("total_tokens", tin + tout)
        self.cost += cost
        self._span("model", run_id, parent_run_id, status="ok",
                   tokens_in=tin, tokens_out=tout, cost_usd=cost)

    async def on_llm_error(self, error, *, run_id, parent_run_id=None, **kwargs):
        self._span("model", run_id, parent_run_id, status="error", error=str(error))

    async def on_tool_start(self, serialized, input_str, *, run_id, name=None, **kwargs):
        name = name or (serialized or {}).get("name")
        self._start(run_id, name, input_str)
        if name in AGENT_TOOLS:
            self.agent_calls[name] = self.agent_calls.get(name, 0) + 1

    async def on_tool_end(self, output, *, run_id, parent_run_id=None, **kwargs):
        self._span("tool", run_id, parent_run_id, status="ok")

    async def on_tool_error(self, error, *, run_id, parent_run_id=None, **kwargs):
        self._span("tool", run_id, parent_run_id, status="error", error=str(error))
