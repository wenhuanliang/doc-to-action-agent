"""MCP server: use the pipeline from any MCP client, such as an IDE assistant or a chat app.

Run with:  python -m doc_to_action.mcp_server

It talks over stdin/stdout, so nothing here may print to stdout. Reading a page with a local
model takes a minute or more, so the work runs in a thread and the server stays responsive.
"""

from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import anyio.to_thread
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel
from pydantic_ai.exceptions import AgentRunError

from doc_to_action import pipeline
from doc_to_action.agent import issue_lines
from doc_to_action.config import get_settings
from doc_to_action.extract import llm
from doc_to_action.schemas import ExtractionResult, Quote
from doc_to_action.tools.actions import IntegrationError
from doc_to_action.tracing import setup_tracing

server = MCPServer(
    "doc-to-action",
    instructions="Reads German supplier quotes (PDF), checks them and starts follow-up actions.",
)
T = TypeVar("T")


class CheckedQuote(BaseModel):
    """The result without the line items: short enough for a small model, and less data leaves."""

    supplier: str
    document_number: str | None
    net_total: str
    line_items: int
    status: str
    issues: list[str]
    actions_taken: list[str] = []

    @classmethod
    def from_result(cls, result: ExtractionResult, actions_taken: list[str]) -> "CheckedQuote":
        quote = result.document
        return cls(
            supplier=quote.supplier,
            document_number=quote.document_number,
            net_total=f"{quote.net_total} {quote.currency}",
            line_items=len(quote.line_items),
            status=result.status.value,
            issues=issue_lines(result),
            actions_taken=actions_taken,
        )


READ_ONLY = ToolAnnotations(readOnlyHint=True)
WRITES = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=True)


async def _run(work: Callable[[Path], T], path: str) -> T:
    """Run `work` on the PDF in a thread. Only a ToolError shows its message to the client."""
    pdf = Path(path)
    if pdf.suffix.lower() != ".pdf" or not pdf.is_file():
        raise ToolError(f"not a PDF file: {path}")
    try:
        return await anyio.to_thread.run_sync(work, pdf)
    except (AgentRunError, IntegrationError) as error:
        raise ToolError(str(error)) from error


@server.tool(annotations=READ_ONLY)
async def extract_quote(pdf_path: str) -> Quote:
    """Read a supplier quote PDF and return its data. Takes one to several minutes."""
    return (await _run(llm.extract_quote, pdf_path)).quote


@server.tool(annotations=READ_ONLY)
async def validate_quote(pdf_path: str) -> CheckedQuote:
    """Read a supplier quote PDF and check its amounts. Returns the status and every issue."""
    return CheckedQuote.from_result(await _run(pipeline.check_document, pdf_path), [])


@server.tool(annotations=WRITES)
async def process_document(pdf_path: str) -> CheckedQuote:
    """Read and check a quote, then act: creates a ticket or asks the review team on Slack."""
    done = await _run(pipeline.process_document, pdf_path)
    return CheckedQuote.from_result(done.result, done.report.actions_taken)


if __name__ == "__main__":
    setup_tracing(get_settings())
    server.run()
