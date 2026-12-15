"""10-K knowledge base: PDF -> page chunks -> Jina embeddings -> Qdrant, tagged by company."""

import difflib
import hashlib
import json
import re
import time
import uuid
from pathlib import Path

import httpx
from liteparse import LiteParse
from qdrant_client import QdrantClient, models

from src.config import settings


class AlreadyIngestedError(Exception):
    pass


CLASSIFY_PROMPT = """You classify SEC filings. Given the first pages of a document, decide whether
it is a Form 10-K annual report (amendments, 10-K/A, count; 10-Q, 20-F, 8-K, proxy statements,
glossy annual reports to shareholders and documents that merely discuss a 10-K do not), and name
the filing company by its short common name without suffixes (e.g. "Apple", not "Apple Inc.").
Reply with JSON only: {"is_10k": true or false, "company": "<name>"}"""

SUFFIXES = {"inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "plc", "llc",
            "holdings", "group", "the"}


def _chat(system: str, user: str, temperature: float = 0.1) -> str:
    r = httpx.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {settings.groq_api_key}"},
        json={
            "model": settings.groq_model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        },
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def classify_filing(text: str) -> str | None:
    """Return the company's short name if the opening pages are a Form 10-K, else None."""
    # ponytail: first ~8k chars only (the cover page decides it); send more if covers get missed
    reply = _chat(CLASSIFY_PROMPT, text[:8000], temperature=0)
    m = re.search(r"\{.*\}", reply, re.DOTALL)
    try:
        data = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return None
    company = str(data.get("company") or "").strip()
    return company if data.get("is_10k") is True and company else None


def normalize_company(name: str) -> str:
    words = re.sub(r"[^a-z0-9 ]+", " ", name.lower()).split()
    return " ".join(w for w in words if w not in SUFFIXES)


def match_company(name: str, companies: list[str]) -> str | None:
    """Best stored company for a user-supplied name: exact, word-prefix, then fuzzy."""
    by_norm = {normalize_company(c): c for c in companies}
    n = normalize_company(name)
    if n in by_norm:
        return by_norm[n]
    for k, c in by_norm.items():
        if n.startswith(k + " ") or k.startswith(n + " "):
            return c
    close = difflib.get_close_matches(n, list(by_norm), n=1, cutoff=0.8)
    return by_norm[close[0]] if close else None


def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    """Split text into windows of `size` words, each overlapping the previous by `overlap`."""
    words = text.split()
    step = max(size - overlap, 1)
    return [" ".join(words[i : i + size]) for i in range(0, max(len(words) - overlap, 1), step)]


def _qdrant() -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)


def _embed(texts: list[str], task: str) -> list[list[float]]:
    vectors = []
    for i in range(0, len(texts), 32):
        for attempt in range(6):  # Jina free tier rate-limits bursts: back off on 429
            r = httpx.post(
                settings.jina_embedding_url,
                headers={"Authorization": f"Bearer {settings.jina_api_key}"},
                json={"model": settings.jina_embedding_model, "input": texts[i : i + 32],
                      "task": task},
                timeout=60,
            )
            if r.status_code != 429 or attempt == 5:
                break
            time.sleep(float(r.headers.get("retry-after") or 2 ** (attempt + 1)))
        r.raise_for_status()
        vectors += [d["embedding"] for d in r.json()["data"]]
    return vectors


def _ensure_collection(client: QdrantClient) -> None:
    name = settings.qdrant_collection_name
    if client.collection_exists(name):
        return
    client.create_collection(
        name, vectors_config=models.VectorParams(size=1024, distance=models.Distance.COSINE)
    )
    for field in ("doc_id", "company"):
        client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)


def _match(key: str, value: str) -> models.Filter:
    cond = models.FieldCondition(key=key, match=models.MatchValue(value=value))
    return models.Filter(must=[cond])


def ingest(path: str | Path) -> dict:
    """Parse, chunk, embed and store a 10-K PDF. Rejects non-10-Ks and already-ingested files."""
    path = Path(path)
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Only PDF files are supported, got {path.suffix!r}")
    doc_id = hashlib.sha256(path.read_bytes()).hexdigest()

    client = _qdrant()
    _ensure_collection(client)
    if client.count(settings.qdrant_collection_name, count_filter=_match("doc_id", doc_id)).count:
        raise AlreadyIngestedError(f"{path.name} is already ingested")

    pages = LiteParse(output_format="markdown", ocr_enabled=True, image_mode="off").parse(
        str(path)
    ).pages
    company = classify_filing(" ".join(p.text or p.markdown or "" for p in pages[:3]))
    if not company:
        raise ValueError(f"{path.name} does not look like a Form 10-K annual report")
    chunks = [
        {"doc_id": doc_id, "source": path.name, "page": p.page_num, "company": company, "text": c}
        for p in pages
        for c in chunk_words(
            p.markdown or p.text or "", settings.chunk_size, settings.chunk_overlap
        )
        if c.strip()
    ]
    if not chunks:
        raise ValueError(f"No text extracted from {path.name}")

    vectors = _embed([c["text"] for c in chunks], task="retrieval.passage")
    client.upsert(
        settings.qdrant_collection_name,
        points=[
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{i}")), vector=v, payload=c
            )
            for i, (c, v) in enumerate(zip(chunks, vectors))
        ],
    )
    return {"file": path.name, "company": company, "pages": len(pages), "chunks": len(chunks)}


def list_companies() -> list[str]:
    client = _qdrant()
    if not client.collection_exists(settings.qdrant_collection_name):
        return []
    hits = client.facet(settings.qdrant_collection_name, key="company", limit=1000).hits
    return sorted(str(h.value) for h in hits)


def list_filings() -> list[dict]:
    """One entry per ingested file: company and source filename."""
    client = _qdrant()
    if not client.collection_exists(settings.qdrant_collection_name):
        return []
    hits = client.facet(settings.qdrant_collection_name, key="doc_id", limit=1000).hits
    filings = []
    for h in hits:
        point = client.scroll(
            settings.qdrant_collection_name, scroll_filter=_match("doc_id", str(h.value)),
            limit=1, with_payload=["company", "source"],
        )[0][0]
        filings.append({"company": point.payload["company"], "source": point.payload["source"]})
    return sorted(filings, key=lambda f: (f["company"], f["source"]))


def search(query: str, company: str | None = None, top_k: int | None = None) -> list[dict]:
    """Top-k chunks for the query, optionally limited to one stored company name."""
    hits = _qdrant().query_points(
        settings.qdrant_collection_name,
        query=_embed([query], task="retrieval.query")[0],
        query_filter=_match("company", company) if company else None,
        limit=top_k or settings.top_k,
        with_payload=True,
    ).points
    return [
        {k: h.payload[k] for k in ("source", "page", "company", "text")} for h in hits
    ]
