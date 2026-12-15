"""Pydantic contracts shared by the agents, API and A2A layers."""

import re
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, model_validator

from src.config import settings

FILING_CITATION = r"\[[^\[\]]+\.pdf p\.\d+\]"
URL_CITATION = r"https://\S+"  # both used with re.fullmatch


class BriefRequest(BaseModel):
    request: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=settings.max_request_chars
        ),
    ]
    session_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


class Finding(BaseModel):
    claim: str
    value: str | None = None
    citation: str
    source: Literal["filing", "web"]

    @model_validator(mode="after")
    def _citation_matches_source(self):
        pattern = FILING_CITATION if self.source == "filing" else URL_CITATION
        if not re.fullmatch(pattern, self.citation):
            raise ValueError(f"citation {self.citation!r} invalid for source {self.source}")
        return self


class Findings(BaseModel):
    """Final answer of a research sub-agent: call this tool once when done."""

    findings: list[Finding] = []
    not_found: list[str] = []


class Point(BaseModel):
    text: str
    citations: list[str]


class Section(BaseModel):
    heading: str
    points: list[Point]


class Calculation(BaseModel):
    expression: str
    result: str


class Brief(BaseModel):
    """Final research brief: call this tool once when done."""

    title: str
    summary: str
    sections: list[Section]
    calculations: list[Calculation] = []
    warnings: list[str] = []
    sources: list[str] = []


class Usage(BaseModel):
    tokens: int
    cost_usd: float
    latency_ms: int
    agent_calls: dict[str, int]


class BriefResponse(BaseModel):
    brief: Brief
    markdown: str
    session_id: str
    trace_id: str
    usage: Usage
    verified: bool


class ErrorBody(BaseModel):
    code: str
    message: str
    trace_id: str


def error_body(code: str, message: str, trace_id: str) -> dict:
    return {"error": ErrorBody(code=code, message=message, trace_id=trace_id).model_dump()}


def render_markdown(brief: Brief) -> str:
    out = [f"# {brief.title}", "", brief.summary]
    for s in brief.sections:
        out += ["", f"## {s.heading}"]
        out += [f"- {p.text} {' '.join(p.citations)}".rstrip() for p in s.points]
    if brief.calculations:
        out += ["", "## Calculations"]
        out += [f"- {c.expression} = {c.result}" for c in brief.calculations]
    if brief.warnings:
        out += ["", "## Warnings"] + [f"- {w}" for w in brief.warnings]
    if brief.sources:
        out += ["", "## Sources"] + [f"- {s}" for s in brief.sources]
    return "\n".join(out) + "\n"
