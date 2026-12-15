"""Gradio chat page at /ui. It calls POST /v1/briefs through the app itself, so auth, rate
limits, sessions and error handling are the API's own: the page adds no second code path."""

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


def build_ui(app) -> gr.Blocks:
    async def chat(message, history, api_key, session_id, request: gr.Request):
        if not api_key:
            return "Enter an API key (one of `API_KEYS` from `.env`) first."
        body = {"request": message,
                "session_id": session_id.strip() or f"ui-{request.session_hash}"}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://app", timeout=200) as c:
            return _reply(await c.post("/v1/briefs", json=body,
                                       headers={"Authorization": f"Bearer {api_key}"}))

    return gr.ChatInterface(
        chat, title="10-K Research Brief Agent",
        description="Ask about the ingested 10-Ks. Each answer is a cited, verified brief.",
        additional_inputs=[gr.Textbox(label="API key", type="password"),
                           gr.Textbox(label="Session id (optional)",
                                      placeholder="blank = one per tab")],
        additional_inputs_accordion=gr.Accordion("Settings", open=True))


def mount_ui(app):
    return gr.mount_gradio_app(app, build_ui(app), path="/ui")
