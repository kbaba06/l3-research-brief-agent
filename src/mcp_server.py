"""MCP server (stdio): 10-K knowledge base + task runner (calculator, report writer).

Run standalone: python -m src.mcp_server
"""

import ast
import contextlib
import logging
import operator
import re
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from src import kb
from src.config import settings

ROOT = Path(__file__).resolve().parent.parent

logging.getLogger("httpx").setLevel(logging.WARNING)
mcp = FastMCP("filings", log_level="WARNING")

MAX_EXPRESSION_CHARS = 500
MAX_INT_BITS = 4096  # ~1200 digits: far beyond any financial figure

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def safe_calc(expression: str) -> float:
    """Evaluate plain arithmetic (numbers, + - * / // % **, parentheses). Raises ValueError."""

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and (
                abs(right) > 100
                or isinstance(left, int) and left.bit_length() * abs(right) > MAX_INT_BITS
            ):
                raise ValueError("result too large")
            value = _OPS[type(node.op)](left, right)
            if isinstance(value, complex):
                raise ValueError("complex result")
            if isinstance(value, int) and value.bit_length() > MAX_INT_BITS:
                raise ValueError("result too large")
            return value
        raise ValueError(f"not allowed: {type(node).__name__}")

    if len(expression) > MAX_EXPRESSION_CHARS:
        raise ValueError(f"expression longer than {MAX_EXPRESSION_CHARS} characters")
    try:
        return ev(ast.parse(expression, mode="eval"))
    except (SyntaxError, ZeroDivisionError, OverflowError, TypeError, RecursionError,
            MemoryError) as e:
        raise ValueError(str(e) or type(e).__name__) from e


def report_path(title: str, reports_dir: Path) -> Path:
    """A new .md path inside reports_dir for this title; never an existing file."""
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60].strip("-") or "report"
    path, n = reports_dir / f"{slug}.md", 2
    while path.exists():
        path, n = reports_dir / f"{slug}-{n}.md", n + 1
    return path


@mcp.tool()
def search_filings(query: str, company: str | None = None) -> str:
    """Search ingested Form 10-K filings. Optionally limit to one company (any spelling, e.g.
    "Apple Inc."). Cite results exactly as shown, e.g. [apple-10k.pdf p.42]."""
    try:
        companies = kb.list_companies()
        if not companies:
            return "No filings ingested yet."
        match = None
        if company:
            match = kb.match_company(company, companies)
            if not match:
                return f"No filing for '{company}'. Ingested companies: {', '.join(companies)}."
        hits = kb.search(query, match)
        if not hits:
            return "No matching passages."
        return "\n\n".join(
            f"[{h['source']} p.{h['page']}] ({h['company']})\n{h['text']}" for h in hits
        )
    except Exception as e:
        return f"Error: {e}"


@mcp.tool()
def list_filings() -> str:
    """List the companies and 10-K files in the knowledge base."""
    try:
        filings = kb.list_filings()
        if not filings:
            return "No filings ingested yet."
        return "\n".join(f"{f['company']}: {f['source']}" for f in filings)
    except Exception as e:
        return f"Error: {e}"


@mcp.tool()
def ingest_filing(path: str) -> str:
    """Ingest a local Form 10-K PDF file into the knowledge base."""
    try:
        if not Path(path).is_file():
            return f"Error: no such file: {path}"
        with contextlib.redirect_stdout(sys.stderr):  # stdout is the MCP channel
            r = kb.ingest(path)
        return f"Ingested {r['file']} ({r['company']}): {r['pages']} pages, {r['chunks']} chunks."
    except Exception as e:
        return f"Error: {e}"


@mcp.tool()
def calculate(expression: str) -> str:
    """Evaluate arithmetic, e.g. "(29.9 - 26.3) / 26.3 * 100". Use for every calculation."""
    try:
        return str(round(safe_calc(expression), 6))
    except ValueError as e:
        return f"Error: {e}"


@mcp.tool()
def save_report(title: str, markdown: str) -> str:
    """Save a markdown report to the reports folder. Never overwrites an existing report."""
    try:
        reports = ROOT / settings.reports_dir
        reports.mkdir(parents=True, exist_ok=True)
        path = report_path(title, reports)
        path.write_text(markdown, encoding="utf-8")
        return f"Saved {path.relative_to(ROOT)}"
    except Exception as e:
        return f"Error: {e}"


if __name__ == "__main__":
    mcp.run()
