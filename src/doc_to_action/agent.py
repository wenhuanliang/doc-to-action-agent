"""Pydantic AI agent that decides which follow-up actions to run for a checked document.

The extraction and validation steps produce an `ExtractionResult`. The agent reads it
through tools, decides what to do (open a ticket, notify a team) and returns a typed
`ActionReport`. The model only chooses actions; the tools do the actual work.

Try it against a local model:  python -m doc_to_action.agent
"""

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext
from pydantic_ai.models import Model
from pydantic_ai.models.ollama import OllamaModel
from pydantic_ai.providers.ollama import OllamaProvider

from doc_to_action.config import Settings, get_settings
from doc_to_action.schemas import ExtractionResult, LineItem, Quote
from doc_to_action.tools import actions
from doc_to_action.validate.rules import decide


@dataclass
class Deps:
    """Everything the tools need for one run, injected instead of using globals."""

    result: ExtractionResult
    tickets_dir: Path
    outbox_file: Path


class ActionReport(BaseModel):
    actions_taken: list[str] = Field(description="One short line per tool call that was made")
    summary: str = Field(description="One or two sentences for the person who reads the log")


INSTRUCTIONS = """\
You handle supplier quotes after they were extracted and checked.
Always call get_document_status first.
- If the status is "accepted": create one ticket for procurement to process the quote,
  then notify the "procurement" channel with the ticket id.
- If the status is "needs_review": do NOT create a ticket. Notify the "review" channel
  and list every validation issue so a person can check the document.
Never invent numbers that are not in the document.
"""

agent = Agent(
    output_type=ActionReport,
    deps_type=Deps,
    instructions=INSTRUCTIONS,
    defer_model_check=True,
)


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


@agent.tool
def create_ticket(ctx: RunContext[Deps], summary: str) -> dict:
    """Open a follow-up ticket for procurement. Only for accepted documents."""
    return actions.create_ticket(ctx.deps.result.document, summary, ctx.deps.tickets_dir)


@agent.tool
def notify(ctx: RunContext[Deps], channel: Literal["procurement", "review"], message: str) -> dict:
    """Send a short message to a team channel."""
    return actions.notify(channel, message, ctx.deps.outbox_file)


def build_model(settings: Settings) -> Model | str:
    """Turn the LLM_MODEL setting into a model; 'ollama:<name>' uses the local Ollama server."""
    if settings.llm_model.startswith("ollama:"):
        name = settings.llm_model.removeprefix("ollama:")
        return OllamaModel(name, provider=OllamaProvider(base_url=settings.ollama_base_url))
    return settings.llm_model


def run_actions(
    result: ExtractionResult, settings: Settings | None = None, model: Model | str | None = None
) -> ActionReport:
    settings = settings or get_settings()
    deps = Deps(result=result, tickets_dir=settings.tickets_dir, outbox_file=settings.outbox_file)
    run = agent.run_sync("Handle this document.", deps=deps, model=model or build_model(settings))
    return run.output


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
