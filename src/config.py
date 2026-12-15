"""Application configuration via environment variables / .env."""

from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    groq_api_key: str
    groq_model: str = "openai/gpt-oss-120b"
    judge_model: str = "qwen/qwen3.8-27b"
    # USD per million tokens for groq_model, as reported 2026-12-01 (pricingsaas.com);
    # check groq.com/pricing and override via env if it changed.
    price_in_per_m: float = 0.33
    price_out_per_m: float = 0.71

    jina_api_key: str
    jina_embedding_model: str = "jina-embeddings-v3"
    jina_embedding_url: str = "https://api.jina.ai/v1/embeddings"

    qdrant_url: str
    qdrant_api_key: str
    qdrant_collection_name: str = "filings_l3"

    tavily_api_key: str = ""

    # Optional Langfuse tracing (on only when both keys are set)
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    chunk_size: int = 300  # words
    chunk_overlap: int = 50
    top_k: int = 6

    # API
    api_keys: str = ""  # comma-separated
    rate_limit_per_min: int = 10
    request_timeout_s: int = 180
    max_request_chars: int = 2000
    max_body_bytes: int = 16384
    admin_keys: str = ""  # comma-separated; only these may POST /v1/ingest
    max_upload_bytes: int = 26_214_400  # 25 MB PDF

    # Agent limits
    max_delegations: int = 8
    filings_tool_limit: int = 6
    web_tool_limit: int = 4
    max_revisions: int = 1

    sessions_db: str = "data/sessions.db"
    reports_dir: str = "reports"
    logs_dir: str = "logs"

    @property
    def api_key_set(self) -> set[str]:
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}

    @property
    def admin_key_set(self) -> set[str]:
        return {k.strip() for k in self.admin_keys.split(",") if k.strip()}

    # Absolute, so the MCP server finds .env from any cwd (e.g. mounted by another project)
    model_config = {
        "env_file": str(Path(__file__).resolve().parent.parent / ".env"),
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


settings = Settings()
