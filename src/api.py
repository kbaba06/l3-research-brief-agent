"""FastAPI app: REST + A2A, bearer auth, rate limits, one error shape."""

import asyncio
import hashlib
import inspect
import math
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from src import kb
from src import service as svc
from src.a2a_server import mount_a2a
from src.config import settings
from src.contracts import BriefRequest, BriefResponse, error_body
from src.service import RateLimiter, ServiceError, get_service
from src.tracing import new_trace_id
from src.ui import mount_ui

limiter = RateLimiter(settings.rate_limit_per_min)
GUARDED = ("/v1/briefs", "/a2a")


@asynccontextmanager
async def lifespan(app):
    service = await get_service()
    yield
    await service.close()


app = FastAPI(title="10-K Research Brief Agent", lifespan=lifespan)


def _err(code: str, status: int, msg: str, trace_id: str, headers: dict | None = None):
    return JSONResponse(error_body(code, msg, trace_id), status, headers)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:16]  # raw keys never reach logs or the db


@app.middleware("http")
async def guard(request: Request, call_next):
    tid = request.state.trace_id = new_trace_id()
    acquired = None
    try:
        resp = None
        if request.url.path in GUARDED and request.method == "POST":
            resp, acquired = await _guard(request, tid)
        if resp is None:
            try:
                resp = await call_next(request)
            except Exception:  # unexpected: same error shape, never a stack trace
                resp = _err("internal", 500, "Internal error.", tid)
        resp.headers["X-Trace-Id"] = tid
        return resp
    finally:
        if acquired:
            limiter.release(acquired)


async def _guard(request: Request, tid: str):
    """(refusal response, None) or (None, acquired key); caller releases the key."""
    try:
        declared = int(request.headers.get("content-length") or 0)
    except ValueError:
        return _err("invalid_request", 422, "Invalid Content-Length header.", tid), None
    body = b""
    if declared <= settings.max_body_bytes:
        async for chunk in request.stream():  # abort as soon as the cap is passed
            body += chunk
            if len(body) > settings.max_body_bytes:
                declared = len(body)
                break
    if declared > settings.max_body_bytes:
        return _err("invalid_request", 413, "Request body too large.", tid), None
    request._body = body  # starlette replays a cached body to the endpoint
    auth = request.headers.get("authorization", "")
    token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    if token not in settings.api_key_set:
        return _err("unauthorized", 401, "Missing or unknown API key.", tid), None
    key = request.state.caller = hash_key(token)
    retry = limiter.check(key)
    if retry is not None:
        return _err("rate_limited", 429, "Rate limit exceeded.", tid,
                    {"Retry-After": str(max(1, math.ceil(retry)))}), None
    if not limiter.acquire(key):
        return _err("rate_limited", 429, "One request at a time per key.", tid,
                    {"Retry-After": "1"}), None
    return None, key


def caller(request: Request) -> str:
    return request.state.caller


@app.exception_handler(ServiceError)
async def _service_error(request: Request, e: ServiceError):
    return _err(e.code, e.status, e.message, e.trace_id)


@app.exception_handler(HTTPException)
async def _http_error(request: Request, e: HTTPException):  # 404 / 405 from routing
    code = "not_found" if e.status_code == 404 else "invalid_request"
    return _err(code, e.status_code, str(e.detail), request.state.trace_id, e.headers)


@app.exception_handler(RequestValidationError)
async def _validation_error(request: Request, e: RequestValidationError):
    msg = "; ".join(f"{'.'.join(str(p) for p in x['loc'][1:]) or 'body'}: {x['msg']}"
                    for x in e.errors())
    return _err("invalid_request", 422, msg, request.state.trace_id)


@app.post("/v1/briefs", response_model=BriefResponse)
async def create_brief(req: BriefRequest, request: Request, key: str = Depends(caller),
                       service: svc.Service = Depends(get_service)):
    return await service.run_brief(req, key, request.state.trace_id)


def _bearer(request: Request) -> str:
    auth = request.headers.get("authorization", "")
    return auth[7:].strip() if auth.lower().startswith("bearer ") else ""


@app.post("/v1/ingest")
async def ingest_pdf(request: Request, filename: str = "upload.pdf"):
    """Operator action: the raw PDF is the request body. Admin keys only (ADMIN_KEYS)."""
    tid = request.state.trace_id
    token = _bearer(request)
    if token not in settings.admin_key_set:
        if token in settings.api_key_set:
            return _err("forbidden", 403, "This key may not ingest filings.", tid)
        return _err("unauthorized", 401, "Missing or unknown API key.", tid)
    name = Path(filename).name
    if not name.lower().endswith(".pdf"):
        return _err("invalid_request", 422, "Only PDF files are supported.", tid)
    key = hash_key(token)
    retry = limiter.check(key)
    if retry is not None:
        return _err("rate_limited", 429, "Rate limit exceeded.", tid,
                    {"Retry-After": str(max(1, math.ceil(retry)))})
    if not limiter.acquire(key):
        return _err("rate_limited", 429, "One request at a time per key.", tid,
                    {"Retry-After": "1"})
    try:
        too_big = _err("invalid_request", 413, "PDF too large.", tid)
        try:
            if int(request.headers.get("content-length") or 0) > settings.max_upload_bytes:
                return too_big
        except ValueError:
            return _err("invalid_request", 422, "Invalid Content-Length header.", tid)
        with tempfile.TemporaryDirectory() as tmp:
            path, size = Path(tmp) / name, 0
            with path.open("wb") as f:
                async for chunk in request.stream():  # abort as soon as the cap is passed
                    size += len(chunk)
                    if size > settings.max_upload_bytes:
                        return too_big
                    f.write(chunk)
            try:  # ponytail: no timeout; large PDFs can take minutes (add one if it hangs)
                return await asyncio.to_thread(kb.ingest, path)
            except kb.AlreadyIngestedError as e:
                return _err("already_ingested", 409, str(e), tid)
            except ValueError as e:
                return _err("invalid_request", 422, str(e), tid)
    finally:
        limiter.release(key)


@app.get("/v1/health")
async def health():
    return {"status": "ok"}


async def _resolve_service():
    s = app.dependency_overrides.get(get_service, get_service)()
    return await s if inspect.isawaitable(s) else s


mount_a2a(app, _resolve_service)
mount_ui(app)
