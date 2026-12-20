import json
from pathlib import Path

import anyio
import pytest
from mcp import Client
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from doc_to_action import mcp_server
from doc_to_action.config import Settings
from doc_to_action.pipeline import process_document
from doc_to_action.schemas import Status

SAMPLES = Path(__file__).parents[1] / "evals" / "samples"


def _vision_model(total: str) -> FunctionModel:
    """A fake vision model that 'reads' a one-line quote."""
    page = {
        "supplier": "Muster Bau GmbH",
        "document_number": "A-1",
        "document_date": "12.03.2026",
        "columns": ["Pos.", "Bezeichnung", "Menge", "Einheit", "Einzelpreis", "Gesamtpreis"],
        "rows": [["01", "Drywall", "10,00", "m2", "25,00 €", total]],
        "net_total": total,
    }
    answer = ModelResponse(parts=[TextPart(json.dumps(page))])
    return FunctionModel(lambda messages, info: answer)


def _action_model(tools: list[str], channel: str) -> FunctionModel:
    """A fake model that calls the given tools once, then answers."""
    args = {"create_ticket": {"summary": "Process it"}, "notify": {"channel": channel}}
    args["notify"]["message"] = "Please look at this"
    turns = iter([[ToolCallPart(tool, args[tool]) for tool in tools], [TextPart("Done.")]])
    return FunctionModel(lambda messages, info: ModelResponse(parts=next(turns)))


@pytest.mark.parametrize(
    ("total", "status", "actions", "tickets"),
    [
        ("250,00 €", Status.accepted, ["create_ticket", "notify"], 1),
        ("260,00 €", Status.needs_review, ["notify"], 0),
    ],
)
def test_pdf_to_action(tmp_path, total, status, actions, tickets):
    settings = Settings(
        _env_file=None, tickets_dir=tmp_path / "tickets", outbox_file=tmp_path / "outbox.jsonl"
    )
    processed = process_document(
        SAMPLES / "clean_digital.pdf",
        settings,
        vision_model=_vision_model(total),
        model=_action_model(actions, "procurement" if tickets else "review"),
    )
    assert processed.result.status == status
    assert len(list(settings.tickets_dir.glob("*.json"))) == tickets


def test_mcp_server_lists_tools_and_rejects_other_files():
    async def talk() -> None:
        async with Client(mcp_server.server) as client:
            tools = (await client.list_tools()).tools
            assert {t.name for t in tools} == {
                "extract_quote",
                "validate_quote",
                "process_document",
            }
            result = await client.call_tool("extract_quote", {"pdf_path": "README.md"})
            assert result.is_error
            assert "not a PDF file" in result.content[0].text

    anyio.run(talk)
