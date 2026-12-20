from decimal import ROUND_DOWN, ROUND_HALF_UP, ROUND_UP, Decimal
from pathlib import Path

import pytest

from doc_to_action.schemas import LineItem, Quote, Status
from doc_to_action.validate.rules import check_quote, decide

MESSY = Path(__file__).parents[1] / "evals" / "samples" / "messy.json"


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


def _lines(*rows: tuple[str, str, str], net: str | None = None) -> Quote:
    """A quote with one line per (quantity, unit price, line total)."""
    items = [
        LineItem(
            position=str(n),
            description="Screws",
            quantity=Decimal(quantity),
            unit="Stk",
            unit_price=Decimal(price),
            total_price=Decimal(total),
        )
        for n, (quantity, price, total) in enumerate(rows, start=1)
    ]
    return Quote(supplier="Muster Bau GmbH", line_items=items, net_total=net)


def _flagged(quote: Quote) -> list[str]:
    return [issue.field for issue in check_quote(quote)]


@pytest.mark.parametrize("total", ["0.52", "0.53"])
def test_small_amounts_may_be_rounded_up_or_down(total):
    assert _flagged(_lines(("1.5", "0.35", total))) == []  # exactly 0.525


@pytest.mark.parametrize("total", ["0.36", "0.37"])
def test_a_whole_cent_is_not_rounding(total):
    assert _flagged(_lines(("1", "0.35", total))) == ["line_items[0].total_price"]


def test_message_names_the_corrected_line_total():
    issues = check_quote(_lines(("1.5", "0.35", "0.60")))
    assert "the line total is 0.53 (VOB/A section 16c)" in issues[0].message


def test_printed_unit_price_counts_as_exact():
    assert _flagged(_lines(("1000", "3.5235", "3523.50"))) == []
    assert _flagged(_lines(("1000", "3.52", "3523.50"))) == ["line_items[0].total_price"]


@pytest.mark.parametrize("rounding", [ROUND_HALF_UP, ROUND_UP, ROUND_DOWN])
def test_net_total_of_1000_rounded_lines_must_match_exactly(rounding):
    cent = Decimal("0.01")
    prices = [Decimal("0.35") + n * cent for n in range(1000)]
    totals = [(Decimal("1.5") * price).quantize(cent, rounding) for price in prices]
    rows = [("1.5", str(p), str(t)) for p, t in zip(prices, totals, strict=True)]
    assert _flagged(_lines(*rows, net=str(sum(totals)))) == []
    assert _flagged(_lines(*rows, net=str(sum(totals) + cent))) == ["net_total"]


def test_messy_sample_has_one_wrong_line_and_a_wrong_net_total_is_noticed():
    quote = Quote.model_validate_json(MESSY.read_text(encoding="utf-8"))
    assert _flagged(quote) == ["line_items[6].total_price"]
    wrong = quote.model_copy(update={"net_total": quote.net_total + 90})
    assert _flagged(wrong) == ["line_items[6].total_price", "net_total"]
