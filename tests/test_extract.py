import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic_ai import BinaryContent
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from doc_to_action.extract.llm import (
    Page,
    estimate_confidence,
    extract_quote,
    merge_pages,
    page_lines,
    parse_number,
    render_pages,
)
from doc_to_action.schemas import Quote

SAMPLES = Path(__file__).parents[1] / "evals" / "samples"


def _row(position: str, total: str = "2.500,00 €") -> list[str]:
    return ["100,00", "m2", position, total, "25,00 €", "Drywall"]


COLUMNS = ["Menge", "ME", "OZ", "GP netto", "EP netto", "Leistungsbeschreibung"]
FIRST = {
    "supplier": "Muster Bau GmbH",
    "document_number": "Angebot Nr. A-1",
    "document_date": "12.03.2026",
    "columns": COLUMNS,
    "rows": [["Titel 01: Trockenbau", "", "", "", "", ""], _row("01")],
    "net_total": "null",
}
SECOND = {
    "supplier": None,
    "document_number": None,
    "document_date": None,
    "columns": COLUMNS,
    "rows": [_row("02")],
    "net_total": "5.000,00 €",
}


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        ("1.234,50 €", "1234.50"),
        ("286,50", "286.50"),
        ("1.850", "1850"),
        ("14", "14"),
        ("2.85", "2.85"),
    ],
)
def test_parse_number(printed, expected):
    assert parse_number(printed) == Decimal(expected)


def test_parse_number_rejects_text():
    with pytest.raises(ValueError):
        parse_number("n/a")


def test_page_must_mention_every_header_field():
    assert set(Page.model_json_schema()["required"]) == set(FIRST)


def test_merge_pages_combines_header_lines_and_total():
    quote = merge_pages([Page.model_validate(FIRST), Page.model_validate(SECOND)])
    assert quote.supplier == "Muster Bau GmbH"
    assert quote.document_number == "A-1"
    assert quote.document_date == date(2026, 3, 12)
    assert [line.position for line in quote.line_items] == ["01", "02"]
    assert quote.net_total == Decimal("5000")


def test_columns_are_matched_by_title_not_by_order():
    line = page_lines(Page.model_validate(FIRST))[0]
    assert (line.position, line.description, line.unit) == ("01", "Drywall", "m2")
    assert (line.quantity, line.unit_price, line.total_price) == (100, 25, 2500)


def test_subtotal_rows_of_a_bill_of_quantities_are_skipped():
    subtotal = ["", "", "", "2.500,00 €", "", "Summe Untertitel 01.01"]
    page = Page.model_validate({**FIRST, "rows": [_row("01.01.0010"), subtotal]})
    assert [line.position for line in page_lines(page)] == ["01.01.0010"]


@pytest.mark.parametrize(
    "change",
    [{"columns": ["Menge", "ME", "OZ", "GP", "Foo", "Leistung"]}, {"rows": [_row("01")[:-1]]}],
)
def test_unusable_tables_are_rejected(change):
    with pytest.raises(ValueError):
        page_lines(Page.model_validate({**FIRST, **change}))


def test_confidence_drops_with_contradictions_and_retries():
    good = merge_pages([Page.model_validate(FIRST), Page.model_validate(SECOND)])
    wrong = good.model_copy(deep=True)
    wrong.line_items[0].total_price = Decimal("9000")
    assert estimate_confidence(good, retries=0) == 1
    assert estimate_confidence(good, retries=1) == 0.9
    # 2 of 5 checks fail: the line itself and the net total
    assert estimate_confidence(wrong, retries=0) == 0.6
    assert estimate_confidence(Quote(supplier="", line_items=[]), retries=0) == 0


def test_render_pages_gives_one_png_per_page():
    images = render_pages(SAMPLES / "messy.pdf", dpi=30)
    assert len(images) == 2
    assert all(image.startswith(b"\x89PNG") for image in images)


def test_extract_quote_retries_unreadable_numbers_and_merges_pages():
    bad = {**FIRST, "rows": [_row("01", total="unreadable")]}
    answers = iter([bad, FIRST, SECOND])
    images_seen = 0

    def fake_model(messages, info) -> ModelResponse:
        nonlocal images_seen
        content = messages[0].parts[0].content
        images_seen += any(isinstance(part, BinaryContent) for part in content)
        return ModelResponse(parts=[TextPart(json.dumps(next(answers)))])

    result = extract_quote(SAMPLES / "messy.pdf", model=FunctionModel(fake_model))
    assert images_seen == 3
    assert result.retries == 1
    assert result.confidence == 0.9
    assert result.quote.net_total == Decimal("5000")
