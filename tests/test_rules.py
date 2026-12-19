from decimal import Decimal

from doc_to_action.schemas import LineItem, Quote, Status
from doc_to_action.validate.rules import decide


def _quote(total: str, net: str) -> Quote:
    return Quote(
        supplier="Muster Bau GmbH",
        line_items=[
            LineItem(
                position="01",
                description="Drywall",
                quantity=Decimal("10"),
                unit="m2",
                unit_price=Decimal("25"),
                total_price=Decimal(total),
            ),
        ],
        net_total=Decimal(net),
    )


def test_consistent_quote_is_accepted():
    assert decide(_quote("250", "250"), confidence=0.95, threshold=0.8).status == Status.accepted


def test_wrong_line_total_needs_review():
    result = decide(_quote("260", "260"), confidence=0.95, threshold=0.8)
    assert result.status == Status.needs_review
    assert result.issues[0].field == "line_items[0].total_price"


def test_low_confidence_needs_review():
    assert decide(_quote("250", "250"), confidence=0.5, threshold=0.8).status == Status.needs_review
