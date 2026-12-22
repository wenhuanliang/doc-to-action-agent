"""Pydantic AI agent that decides which follow-up actions to run for a checked document.

The extraction and validation steps produce an `ExtractionResult`. The agent reads it
through tools, decides what to do (open a ticket, notify a team) and writes a short summary.
The model only chooses actions; the tools do the work, enforce the rules that must never be
broken, and keep the record of what really happened.

Try it with a sample quote:  python -m doc_to_action.agent
"""

import re
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.models import Model

from doc_to_action.config import Settings, get_settings
from doc_to_action.models import build_model
from doc_to_action.schemas import ExtractionResult, LineItem, Quote, Status
from doc_to_action.tools import actions
from doc_to_action.validate.rules import decide


@dataclass
class Deps:
    """Everything the tools need for one run, injected instead of using globals."""

    result: ExtractionResult
    settings: Settings
    # What has been done in this run. Models repeat tool calls, the outside world must not see it.
    ticket: dict | None = None
    notified: set[str] = field(default_factory=set)
    actions_taken: list[str] = field(default_factory=list)


class ActionReport(BaseModel):
    actions_taken: list[str] = Field(description="Recorded by the tools, not by the model")
    summary: str = Field(description="One or two sentences written by the model")


INSTRUCTIONS = """\
You handle supplier quotes after they were extracted and checked.
Always call get_document_status first.
- If the status is "accepted": create one ticket for procurement to process the quote.
  Wait for the ticket id, then notify the "procurement" channel with that ticket id.
- If the status is "needs_review": do NOT create a ticket. Notify the "review" channel
  and list every validation issue so a person can check the document.
"accepted" only means that the automatic checks passed. Nobody has approved the quote.
Never invent numbers that are not in the document.
When the actions are done, answer with one or two sentences that say what you did.
"""

agent = Agent(
    output_type=str,
    deps_type=Deps,
    instructions=INSTRUCTIONS,
    retries=2,
    defer_model_check=True,
)


def issue_lines(result: ExtractionResult) -> list[str]:
    """'line_items[6].total_price' means little to a person, so show the item number instead."""

    def name(path: str) -> str:
        match = re.match(r"line_items\[(\d+)\]\.(\w+)", path)
        if not match:
            return path
        return f"item {result.document.line_items[int(match[1])].position}, {match[2]}"

    return [f"- {name(issue.field)}: {issue.message}" for issue in result.issues]


@agent.tool
def get_document_status(ctx: RunContext[Deps]) -> dict:
    """Return the review status, confidence, validation issues and key facts of the document."""
    r = ctx.deps.result
    return {
        "status": r.status.value,
        "confidence": r.confidence,
        "issues": [f"{i.field}: {i.message}" for i in r.issues],
        "supplier": r.document.supplier,
        "document_number": r.document.document_number,
        "net_total": str(r.document.net_total),
        "currency": r.document.currency,
    }


@agent.tool(sequential=True)
def create_ticket(ctx: RunContext[Deps], summary: str) -> dict:
    """Open a follow-up ticket for procurement. Only for accepted documents."""
    deps = ctx.deps
    if deps.result.status != Status.accepted:
        return {"error": "not allowed: the document needs a review, notify 'review' instead"}
    if deps.ticket is None:
        deps.ticket = actions.create_ticket(deps.result.document, summary, deps.settings)
        where = deps.ticket.get("url") or deps.ticket.get("path")
        verb = "found existing ticket" if deps.ticket.get("existing") else "created ticket"
        deps.actions_taken.append(f"{verb} {deps.ticket['ticket_id']} ({where})")
    return deps.ticket


@agent.tool(sequential=True)
def notify(ctx: RunContext[Deps], channel: Literal["procurement", "review"], message: str) -> dict:
    """Send a short message to a team channel. One message per channel is enough."""
    deps = ctx.deps
    if channel in deps.notified:
        return {"status": "already sent", "channel": channel}
    key = actions.quote_key(deps.result.document)
    if actions.already_notified(key, channel, deps.settings):  # in an earlier run
        deps.notified.add(channel)
        deps.actions_taken.append(f"did not notify {channel} again: told earlier about this quote")
        return {"status": "already sent in an earlier run", "channel": channel}
    ticket_id = deps.ticket["ticket_id"] if deps.ticket else None
    if ticket_id and ticket_id not in message:
        # The model wrote this before it saw the ticket, so any id in its text is made up
        doc = deps.result.document
        message = (
            f"New ticket {ticket_id}: quote {doc.document_number} from {doc.supplier}, "
            f"net total {doc.net_total} {doc.currency}"
        )
    if channel == "review":  # the reviewer needs the exact amounts, a model may shorten them
        message = "\n".join([message, *issue_lines(deps.result)])
    sent = actions.notify(channel, message, deps.settings)
    actions.record_notified(key, channel, deps.settings)
    deps.notified.add(channel)
    deps.actions_taken.append(f"notified {channel} via {sent['via']}")
    return sent


@agent.output_validator
def _actions_really_happened(ctx: RunContext[Deps], summary: str) -> str:
    """A model may claim 'ticket created' without calling the tool, so check the record."""
    deps = ctx.deps
    accepted = deps.result.status == Status.accepted
    if accepted and deps.ticket is None:
        raise ModelRetry("No ticket exists yet. Call create_ticket, then notify 'procurement'.")
    channel = "procurement" if accepted else "review"
    if channel not in deps.notified:
        raise ModelRetry(f"No message was sent yet. Call notify with channel '{channel}'.")
    return summary


def run_actions(
    result: ExtractionResult, settings: Settings | None = None, model: Model | str | None = None
) -> ActionReport:
    settings = settings or get_settings()
    deps = Deps(result=result, settings=settings)
    model = model or build_model(settings.llm_model, settings.ollama_base_url)
    run = agent.run_sync("Handle this document.", deps=deps, model=model)
    return ActionReport(actions_taken=deps.actions_taken, summary=run.output)


if __name__ == "__main__":
    sample = Quote(
        supplier="Muster Bau GmbH",
        document_number="A-2026-117",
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
    s = get_settings()
    report = run_actions(decide(sample, confidence=0.95, threshold=s.review_threshold), s)
    print(report.model_dump_json(indent=2))
