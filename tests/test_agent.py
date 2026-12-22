import json
from decimal import Decimal

import pytest
from pydantic_ai.exceptions import AgentRunError
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.test import TestModel

from doc_to_action.agent import run_actions
from doc_to_action.config import Settings
from doc_to_action.schemas import LineItem, Quote, Status
from doc_to_action.validate.rules import decide


@pytest.fixture
def settings(tmp_path) -> Settings:
    """Local fallbacks only. `_env_file=None` keeps the real Slack and Jira keys out of tests."""
    return Settings(
        _env_file=None, tickets_dir=tmp_path / "tickets", outbox_file=tmp_path / "outbox.jsonl"
    )


def _result(total: str = "250"):
    quote = Quote(
        supplier="Muster Bau GmbH",
        document_number="A-1",
        line_items=[
            LineItem(
                position="01",
                description="Drywall",
                quantity=Decimal("10"),
                unit="m2",
                unit_price=Decimal("25"),
                total_price=Decimal(total),
            )
        ],
        net_total=Decimal(total),
    )
    return decide(quote, confidence=0.95, threshold=0.8)


def _scripted_model(*steps: list[ToolCallPart | TextPart]) -> FunctionModel:
    """A fake model that makes the given tool calls, one list per turn, then answers."""
    turns = iter([*steps, [TextPart("Done.")]])
    return FunctionModel(lambda messages, info: ModelResponse(parts=list(next(turns))))


def _notify(channel: str, message: str = "Please check") -> ToolCallPart:
    return ToolCallPart("notify", {"channel": channel, "message": message})


def _messages(settings: Settings) -> list[dict]:
    if not settings.outbox_file.exists():
        return []
    lines = settings.outbox_file.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_agent_calls_tools_and_returns_report(settings):
    # TestModel is a fake LLM: no network, it simply calls the listed tools.
    model = TestModel(call_tools=["get_document_status", "create_ticket", "notify"])
    report = run_actions(_result(), settings, model)
    assert len(list(settings.tickets_dir.glob("*.json"))) == 1
    assert len(report.actions_taken) == 2
    assert report.summary


def test_repeated_calls_have_one_effect(settings):
    ticket = ToolCallPart("create_ticket", {"summary": "Process quote A-1"})
    model = _scripted_model([ticket], [ticket], [_notify("procurement")], [_notify("procurement")])
    report = run_actions(_result(), settings, model)
    assert len(list(settings.tickets_dir.glob("*.json"))) == 1
    assert len(_messages(settings)) == 1
    assert len(report.actions_taken) == 2


def test_a_second_run_creates_and_sends_nothing_new(settings):
    ticket = ToolCallPart("create_ticket", {"summary": "Process quote A-1"})
    run_actions(_result(), settings, _scripted_model([ticket], [_notify("procurement")]))
    second = run_actions(_result(), settings, _scripted_model([ticket], [_notify("procurement")]))
    assert len(list(settings.tickets_dir.glob("*.json"))) == 1
    assert len(_messages(settings)) == 1
    assert second.actions_taken[0].startswith("found existing ticket")
    assert second.actions_taken[1].startswith("did not notify procurement again")


def test_invented_ticket_id_is_replaced_by_the_real_one(settings):
    ticket = ToolCallPart("create_ticket", {"summary": "Process quote A-1"})
    run_actions(_result(), settings, _scripted_model([ticket, _notify("procurement", "ID 123")]))
    ticket_id = next(settings.tickets_dir.glob("*.json")).stem
    message = _messages(settings)[0]["message"]
    assert message == f"New ticket {ticket_id}: quote A-1 from Muster Bau GmbH, net total 250 EUR"


def test_no_ticket_for_a_document_that_needs_review(settings):
    result = _result(total="260")
    assert result.status == Status.needs_review
    ticket = ToolCallPart("create_ticket", {"summary": "Process quote A-1"})
    report = run_actions(result, settings, _scripted_model([ticket], [_notify("review")]))
    assert not settings.tickets_dir.exists()
    assert report.actions_taken == ["notified review via file"]
    assert (
        "- item 01, total_price: quantity x unit_price = 250" in _messages(settings)[0]["message"]
    )


def test_claimed_but_missing_actions_are_sent_back_to_the_model(settings):
    ticket = ToolCallPart("create_ticket", {"summary": "Process quote A-1"})
    claim = TextPart("I created ticket TICKET-123456.")
    model = _scripted_model([claim], [ticket, _notify("procurement")])
    report = run_actions(_result(), settings, model)
    assert len(report.actions_taken) == 2
    assert report.summary == "Done."


def test_a_model_that_never_acts_is_an_error(settings):
    model = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart("All done!")]))
    with pytest.raises(AgentRunError):
        run_actions(_result(), settings, model)
