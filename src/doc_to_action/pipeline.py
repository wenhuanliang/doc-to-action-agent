"""The whole way from a PDF to an action: extract -> validate -> act.

python -m doc_to_action.pipeline evals/samples/clean_digital.pdf
"""

import argparse
from pathlib import Path

from pydantic import BaseModel
from pydantic_ai.models import Model

from doc_to_action.agent import ActionReport, run_actions
from doc_to_action.config import Settings, get_settings
from doc_to_action.extract.llm import extract_quote
from doc_to_action.schemas import ExtractionResult
from doc_to_action.validate.rules import decide


class ProcessedDocument(BaseModel):
    result: ExtractionResult
    report: ActionReport


def check_document(
    pdf: Path, settings: Settings | None = None, vision_model: Model | str | None = None
) -> ExtractionResult:
    """Read a PDF and apply the business rules. Has no side effects."""
    settings = settings or get_settings()
    extraction = extract_quote(pdf, settings, vision_model)
    return decide(extraction.quote, extraction.confidence, settings.review_threshold)


def process_document(
    pdf: Path,
    settings: Settings | None = None,
    vision_model: Model | str | None = None,
    model: Model | str | None = None,
) -> ProcessedDocument:
    """Read and check a PDF, then let the agent create a ticket or ask for a review."""
    settings = settings or get_settings()
    result = check_document(pdf, settings, vision_model)
    return ProcessedDocument(result=result, report=run_actions(result, settings, model))


def main() -> None:
    parser = argparse.ArgumentParser(description="Process a supplier quote from a PDF.")
    parser.add_argument("pdf", type=Path)
    processed = process_document(parser.parse_args().pdf)
    result, report = processed.result, processed.report
    quote = result.document
    print(f"{quote.supplier}, {quote.document_number}, net {quote.net_total} {quote.currency}")
    print(f"{len(quote.line_items)} line items, confidence {result.confidence}: {result.status}")
    for issue in result.issues:
        print(f"  issue: {issue.field}: {issue.message}")
    for action in report.actions_taken:
        print(f"  action: {action}")
    print(report.summary)


if __name__ == "__main__":
    main()
