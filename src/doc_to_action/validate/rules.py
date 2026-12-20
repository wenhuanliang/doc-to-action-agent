"""Business rules that decide whether an extraction can be trusted.

Anything that fails a rule or falls below the confidence threshold goes to a
human instead of triggering an action.
"""

from decimal import ROUND_HALF_UP, Decimal

from doc_to_action.schemas import ExtractionResult, Quote, Status, ValidationIssue

# quantity x unit price can have more than two decimals, but the line total is printed in
# cents. Rounding up, down or to the nearest cent moves it by less than one cent. The printed
# unit price counts as exact, as in German public tenders (VOB/A, section 16c).
CENT = Decimal("0.01")


def check_quote(quote: Quote) -> list[ValidationIssue]:
    """Check the arithmetic of a quote.

    Multiplying may create fractions of a cent, so a line total may differ by less than one
    cent. Adding printed amounts creates none, so the net total must match exactly.
    """
    issues: list[ValidationIssue] = []
    for i, item in enumerate(quote.line_items):
        if item.quantity <= 0:
            issues.append(ValidationIssue(field=f"line_items[{i}].quantity", message="must be > 0"))
        if item.unit_price is not None and item.total_price is not None:
            expected = item.quantity * item.unit_price
            if abs(expected - item.total_price) >= CENT:
                corrected = expected.quantize(CENT, ROUND_HALF_UP)
                issues.append(
                    ValidationIssue(
                        field=f"line_items[{i}].total_price",
                        message=(
                            f"quantity x unit_price = {expected}, document says "
                            f"{item.total_price}. If the unit price is right, the line total "
                            f"is {corrected} (VOB/A section 16c)"
                        ),
                    )
                )
    if quote.net_total is not None:
        totals = [it.total_price for it in quote.line_items if it.total_price is not None]
        if len(totals) == len(quote.line_items):
            s = sum(totals, Decimal(0))
            if s != quote.net_total:  # adding printed amounts involves no rounding
                issues.append(
                    ValidationIssue(
                        field="net_total",
                        message=f"sum of lines = {s}, document says {quote.net_total}",
                    )
                )
    return issues


def decide(quote: Quote, confidence: float, threshold: float) -> ExtractionResult:
    issues = check_quote(quote)
    status = Status.accepted if not issues and confidence >= threshold else Status.needs_review
    return ExtractionResult(document=quote, confidence=confidence, status=status, issues=issues)
