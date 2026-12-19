import json
from decimal import Decimal

from pydantic_ai.models.test import TestModel

from doc_to_action.agent import ActionReport, Deps, agent
from doc_to_action.schemas import LineItem, Quote
from doc_to_action.tools.actions import create_ticket, notify
from doc_to_action.validate.rules import decide


def _quote() -> Quote:
    return Quote(
        supplier="Muster Bau GmbH",
        document_number="A-1",
        line_items=[
            LineItem(
                position="01",
                description="Drywall",
                quantity=Decimal("10"),
                unit="m2",
                unit_price=Decimal("25"),
                total_price=Decimal("250"),
            )
        ],
        net_total=Decimal("250"),
    )


def test_create_ticket_writes_json(tmp_path):
    out = create_ticket(_quote(), "Process quote A-1", tmp_path)
    data = json.loads((tmp_path / f"{out['ticket_id']}.json").read_text(encoding="utf-8"))
    assert data["supplier"] == "Muster Bau GmbH"
    assert data["net_total"] == "250"


def test_notify_appends_line(tmp_path):
    outbox = tmp_path / "data" / "outbox.jsonl"  # folder does not exist yet
    assert notify("procurement", "Ticket T-1", outbox) == {
        "status": "sent",
        "channel": "procurement",
    }
    notify("review", "Summe prüfen", outbox)
    entries = [json.loads(line) for line in outbox.read_text(encoding="utf-8").splitlines()]
    assert [e["channel"] for e in entries] == ["procurement", "review"]
    assert entries[1]["message"] == "Summe prüfen"
    assert all(e["sent_at"] for e in entries)


def test_agent_calls_tools_and_returns_report(tmp_path):
    # TestModel is a fake LLM: no network, it simply calls the listed tools.
    deps = Deps(
        result=decide(_quote(), confidence=0.95, threshold=0.8),
        tickets_dir=tmp_path / "tickets",
        outbox_file=tmp_path / "outbox.jsonl",
    )
    model = TestModel(call_tools=["get_document_status", "create_ticket", "notify"])
    run = agent.run_sync("Handle this document.", deps=deps, model=model)
    assert isinstance(run.output, ActionReport)
    assert len(list((tmp_path / "tickets").glob("*.json"))) == 1
    assert len((tmp_path / "outbox.jsonl").read_text(encoding="utf-8").splitlines()) == 1
