"""Gradio chat page at /ui. It calls POST /v1/briefs through the app itself, so auth, rate
limits, sessions and error handling are the API's own: the page adds no second code path."""

from pathlib import Path

import gradio as gr
import httpx


def _reply(r: httpx.Response) -> str:
    if r.status_code != 200:
        err = r.json().get("error", {})
        return f"**Error {r.status_code} `{err.get('code', '')}`:** {err.get('message', r.text)}"
    d = r.json()
    u = d["usage"]
    note = "verified" if d["verified"] else "NOT verified"
    warn = "".join(f"\n- {w}" for w in d["brief"].get("warnings", []))
    return (f"{d['markdown']}\n\n<details><summary>{note} · {u['tokens']:,} tokens · "
            f"${u['cost_usd']:.4f} · {u['latency_ms'] / 1000:.1f}s</summary>"
            f"\n\ntrace `{d['trace_id']}`{(chr(10) + 'Warnings:' + warn) if warn else ''}"
            f"</details>")


def _client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://app",
                             timeout=1800)


def _ingest_msg(r: httpx.Response) -> str:
    if r.status_code != 200:
        err = r.json().get("error", {})
        return f"**Error {r.status_code} `{err.get('code', '')}`:** {err.get('message', r.text)}"
    d = r.json()
    return f"Ingested **{d['file']}** ({d['company']}): {d['pages']} pages, {d['chunks']} chunks."


def build_ui(app) -> gr.Blocks:
    async def ingest(file_path, admin_key):
        if not file_path:
            return "No file uploaded."
        if not admin_key:
            return "Enter an admin key (one of `ADMIN_KEYS` from `.env`) first."
        p = Path(file_path)
        async with _client(app) as c:
            return _ingest_msg(await c.post(
                "/v1/ingest", params={"filename": p.name}, content=p.read_bytes(),
                headers={"Authorization": f"Bearer {admin_key}"}))

    async def chat(message, history, api_key, session_id, request: gr.Request):
        if not api_key:
            return "Enter an API key (one of `API_KEYS` from `.env`) first."
        body = {"request": message,
                "session_id": session_id.strip() or f"ui-{request.session_hash}"}
        async with _client(app) as c:
            return _reply(await c.post("/v1/briefs", json=body,
                                       headers={"Authorization": f"Bearer {api_key}"}))

    chat_ui = gr.ChatInterface(
        chat,
        description="Ask about the ingested 10-Ks. Each answer is a cited, verified brief.",
        additional_inputs=[gr.Textbox(label="API key", type="password"),
                           gr.Textbox(label="Session id (optional)",
                                      placeholder="blank = one per tab")],
        additional_inputs_accordion=gr.Accordion("Settings", open=True))

    with gr.Blocks() as ingest_ui:
        gr.Markdown("### Add a Form 10-K to the knowledge base\nAdmin keys only (`ADMIN_KEYS`). "
                    "The file must be a Form 10-K PDF; duplicates are rejected.")
        admin_key = gr.Textbox(label="Admin key", type="password")
        pdf = gr.File(label="10-K PDF", file_types=[".pdf"], type="filepath")
        status = gr.Markdown()
        gr.Button("Ingest", variant="primary").click(ingest, [pdf, admin_key], status)
    return gr.TabbedInterface([chat_ui, ingest_ui], ["Chat", "Ingest 10-K"],
                              title="10-K Research Brief Agent")


def mount_ui(app):
    return gr.mount_gradio_app(app, build_ui(app), path="/ui")
