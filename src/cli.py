"""CLI: python -m src.cli brief|ingest|serve."""

import argparse
import asyncio
import json
import sys

from pydantic import ValidationError

from src.contracts import BriefRequest, error_body
from src.service import ServiceError, get_service
from src.tracing import new_trace_id

CALLER = "cli"


def _fail(code: str, message: str, trace_id: str) -> None:
    e = error_body(code, message, trace_id)["error"]
    print(f"{e['code']}: {e['message']} (trace_id={e['trace_id']})", file=sys.stderr)


async def _brief(req: BriefRequest, service, as_json: bool) -> int:
    tid = new_trace_id()
    owned = service is None
    try:
        service = service or await get_service()
    except Exception:  # message deliberately generic: startup errors may carry secrets
        _fail("upstream_error", "Service failed to start; check configuration and "
              "dependencies.", tid)
        return 1
    try:
        r = await service.run_brief(req, CALLER, tid)
    except ServiceError as e:
        _fail(e.code, e.message, e.trace_id)
        return 1
    finally:
        if owned:  # close MCP sessions inside this event loop, not at interpreter exit
            await service.close()
    if as_json:
        print(r.model_dump_json(indent=2))
    else:
        u = r.usage
        print(r.markdown)
        print(f"session={r.session_id} trace={r.trace_id} verified={r.verified} "
              f"tokens={u.tokens} cost=${u.cost_usd:.4f} latency={u.latency_ms}ms")
    return 0


def main(argv: list[str] | None = None, service=None) -> int:
    p = argparse.ArgumentParser(prog="src.cli")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("brief")
    b.add_argument("request")
    b.add_argument("--session")
    b.add_argument("--json", action="store_true")
    sub.add_parser("ingest").add_argument("pdf")
    sub.add_parser("serve").add_argument("--port", type=int, default=8000)
    a = p.parse_args(argv)
    if a.cmd == "brief":
        try:
            req = BriefRequest(request=a.request, session_id=a.session)
        except ValidationError as e:
            _fail("invalid_request", e.errors()[0]["msg"], new_trace_id())
            return 2
        return asyncio.run(_brief(req, service, a.json))
    if a.cmd == "ingest":
        from src import kb  # lazy: pulls in qdrant
        tid = new_trace_id()
        try:
            print(json.dumps(kb.ingest(a.pdf), indent=2, default=str))
        except ValueError as e:
            _fail("invalid_request", str(e), tid)
            return 2
        except kb.AlreadyIngestedError as e:
            _fail("already_ingested", str(e), tid)
            return 1
        return 0
    import uvicorn
    uvicorn.run("src.api:app", host="127.0.0.1", port=a.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
