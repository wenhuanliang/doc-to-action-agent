"""The whole way from a PDF to an action: extract -> validate -> act.

python -m doc_to_action.pipeline evals/samples/clean_digital.pdf
"""

import argparse
from pathlib import Path

from pydantic import BaseModel
from pydantic_ai.models import Model

from doc_to_action.agent import ActionReport, issue_lines, run_actions
from doc_to_action.config import Settings, get_settings
from doc_to_action.extract.llm import extract_quote
from doc_to_action.schemas import ExtractionResult
from doc_to_action.tracing import flush, setup_tracing, traced
from doc_to_action.validate.rules import decide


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


class ProcessedDocument(BaseModel):
    result: ExtractionResult
    report: ActionReport


def check_document(
    pdf: Path, settings: Settings | None = None, vision_model: Model | str | None = None
) -> ExtractionResult:
    """Read a PDF and apply the business rules. Has no side effects."""
    settings = settings or get_settings()
    with traced("check_document", pdf=pdf.name) as span:
        extraction = extract_quote(pdf, settings, vision_model)
        result = decide(extraction.quote, extraction.confidence, settings.review_threshold)
        _describe(span, result)
    return result


def _describe(span, result: ExtractionResult) -> None:
    span.update(
        document_number=result.document.document_number,
        status=result.status.value,
        confidence=result.confidence,
        issues=len(result.issues),
    )


def process_document(
    pdf: Path,
    settings: Settings | None = None,
    vision_model: Model | str | None = None,
    model: Model | str | None = None,
) -> ProcessedDocument:
    """Read and check a PDF, then let the agent create a ticket or ask for a review."""
    settings = settings or get_settings()
    with traced("process_document", pdf=pdf.name) as span:
        result = check_document(pdf, settings, vision_model)
        report = run_actions(result, settings, model)
        _describe(span, result)
        span.update(actions=report.actions_taken)
    return ProcessedDocument(result=result, report=report)


def main() -> None:
    parser = argparse.ArgumentParser(description="Process a supplier quote from a PDF.")
    parser.add_argument("pdf", type=Path)
    setup_tracing(get_settings())
    processed = process_document(parser.parse_args().pdf)
    flush()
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
