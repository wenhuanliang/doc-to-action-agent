"""Vision-LLM extraction: PDF -> page images -> `Quote`.

Each page is read on its own and the results are merged in code, which keeps the context
small enough for a local model. The model only copies what is printed: column titles, table
rows, numbers and dates. Deciding which column is the unit price and converting '1.234,50' to
1234.50 is done here, because a small model mixes up columns in an unusual order.

Try it against the local model:  python -m doc_to_action.extract.llm evals/samples/clean_digital.pdf
"""

import argparse
import io
import re
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any

import pypdfium2 as pdfium
from pydantic import AfterValidator, BaseModel, BeforeValidator, Field, WithJsonSchema
from pydantic_ai import Agent, BinaryContent, ModelRetry, NativeOutput
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings

from doc_to_action.config import Settings, get_settings
from doc_to_action.models import build_model
from doc_to_action.schemas import LineItem, Quote
from doc_to_action.validate.rules import check_quote

RENDER_DPI = 120
RETRY_PENALTY = 0.1


def parse_number(value: Any) -> Any:
    """'1.234,50 €' -> Decimal('1234.50'). Anything that is not a string passes through."""
    if not isinstance(value, str):
        return value
    text = re.sub(r"[^\d,.\-]", "", value)
    if "," in text:
        text = text.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"-?\d{1,3}(\.\d{3})+", text):  # '1.850' is 1850 in a German document
        text = text.replace(".", "")
    if not re.fullmatch(r"-?\d+(\.\d+)?", text):
        raise ValueError(f"not a number: {value!r}")
    return Decimal(text)


def parse_date(value: Any) -> Any:
    """'12.03.2026' -> date(2026, 3, 12). ISO dates are left to Pydantic."""
    if isinstance(value, str) and re.fullmatch(r"\d{1,2}\.\d{1,2}\.\d{4}", value.strip()):
        return datetime.strptime(value.strip(), "%d.%m.%Y").date()
    return value


def _clean(value: Any) -> Any:
    """Small models write 'null' or '' where JSON null is meant."""
    if isinstance(value, str):
        value = value.strip()
        return None if value.lower() in ("", "null", "none") else value
    return value


def _strip_label(value: str | None) -> str | None:
    """'Angebot Nr. A-1' -> 'A-1'."""
    return re.sub(r"^((angebot|nummer|nr)\b[\s.:]+)+", "", value, flags=re.I) if value else value


AS_PRINTED = WithJsonSchema({"type": "string"})
PrintedNumber = Annotated[Decimal, BeforeValidator(parse_number), AS_PRINTED]
PrintedDate = Annotated[date, BeforeValidator(parse_date), AS_PRINTED]

# Column titles used in German quotes, without additions such as 'netto' or '(EUR)'
COLUMN_TITLES = {
    "position": ("pos", "position", "oz", "ordnungszahl"),
    "description": ("bezeichnung", "beschreibung", "leistungsbeschreibung", "leistung", "artikel"),
    "quantity": ("menge", "anzahl"),
    "unit": ("einheit", "einh", "me", "eh"),
    "unit_price": ("einzelpreis", "einheitspreis", "ep"),
    "total_price": ("gesamtpreis", "gesamt", "gp", "betrag"),
}
FIELD_BY_TITLE = {title: field for field, titles in COLUMN_TITLES.items() for title in titles}


class Page(BaseModel):
    """What one page shows. Fields that are not on the page are null.

    They have no default on purpose: optional fields may be left out of the JSON, and a small
    model then skips them even when they are on the page.
    """

    supplier: Annotated[str | None, BeforeValidator(_clean)] = Field(
        description="Company that sends the quote, not the recipient"
    )
    document_number: Annotated[
        str | None, BeforeValidator(_clean), AfterValidator(_strip_label)
    ] = Field(description="Number of the quote (Angebot Nr.)")
    document_date: Annotated[PrintedDate | None, BeforeValidator(_clean)] = Field(
        description="Date after 'Datum:'"
    )
    columns: list[str] = Field(description="Column titles of the item table, left to right")
    rows: list[list[str]] = Field(
        description="One list per table row with the cells in the same order as `columns`"
    )
    net_total: Annotated[PrintedNumber | None, BeforeValidator(_clean)] = Field(
        description="Nettosumme, before VAT"
    )


def _field_for(title: str) -> str | None:
    words = re.findall(r"[a-zäöüß]+", title.lower())
    return FIELD_BY_TITLE.get(words[0]) if words else None


def page_lines(page: Page) -> list[LineItem]:
    """Turn the copied table into line items, using the column titles to find each field."""
    if not page.rows:
        return []
    fields = [_field_for(title) for title in page.columns]
    missing = set(COLUMN_TITLES) - set(fields)
    if missing:
        raise ValueError(f"no column found for {sorted(missing)} in {page.columns}")
    lines = []
    for row in page.rows:
        cells = [cell.strip() for cell in row]
        if sum(bool(cell) for cell in cells) <= 1 or cells == page.columns:
            continue  # section heading or repeated table header
        if len(cells) != len(fields):
            raise ValueError(f"row has {len(cells)} cells, expected {len(fields)}: {row}")
        values = {field: cell for field, cell in zip(fields, cells, strict=True) if field}
        if not values["position"] and not values["quantity"]:
            continue  # subtotal row of a bill of quantities, e.g. 'Summe Titel 01'
        for field in ("quantity", "unit_price", "total_price"):
            values[field] = parse_number(values[field])
        lines.append(LineItem(**values))
    return lines


@dataclass
class Extraction:
    quote: Quote
    confidence: float
    retries: int


INSTRUCTIONS = """\
You read one page of a German supplier quote (Angebot).
First copy the column titles of the item table from left to right.
Then copy every row. Keep the cells in the same left-to-right order as the column titles.
Section headings ('Titel ...', 'Untertitel ...') are not rows.
Copy text, numbers and dates exactly as printed, e.g. '1.234,50'. Do not calculate, reorder or
correct anything.
Use null for a header field or total that is not on this page.
"""

agent = Agent(
    output_type=NativeOutput(Page),
    instructions=INSTRUCTIONS,
    model_settings=ModelSettings(temperature=0),
    retries=1,
    defer_model_check=True,
)


@agent.output_validator
def _check_table(page: Page) -> Page:
    try:
        page_lines(page)
    except ValueError as error:
        raise ModelRetry(str(error)) from error
    return page


def render_pages(pdf: Path, dpi: int = RENDER_DPI) -> list[bytes]:
    """Render every page of the PDF to a PNG image."""
    images = []
    with pdfium.PdfDocument(pdf) as document:
        for page in document:
            buffer = io.BytesIO()
            page.render(scale=dpi / 72).to_pil().convert("RGB").save(buffer, format="PNG")
            images.append(buffer.getvalue())
    return images


def merge_pages(pages: list[Page]) -> Quote:
    """Header fields come from the first page that has them, the net total from the last one."""

    def first(field: str) -> Any:
        return next((v for p in pages if (v := getattr(p, field)) is not None), None)

    totals = [p.net_total for p in pages if p.net_total is not None]
    return Quote(
        supplier=first("supplier") or "",
        document_number=first("document_number"),
        document_date=first("document_date"),
        line_items=[line for p in pages for line in page_lines(p)],
        net_total=totals[-1] if totals else None,
    )


def estimate_confidence(quote: Quote, retries: int) -> float:
    """Share of consistency checks that pass, minus a penalty per retry.

    This is measured, not asked from the model: a model's own "0.9" says little. It only
    sees contradictions, so a misread description or unit does not lower it. One check per
    line (amounts add up), one each for supplier, document number and net total.
    """
    flagged = {issue.field.split(".")[0] for issue in check_quote(quote)}
    checks = [f"line_items[{i}]" not in flagged for i in range(len(quote.line_items))]
    checks += [
        bool(quote.supplier),
        quote.document_number is not None,
        quote.net_total is not None and bool(quote.line_items) and "net_total" not in flagged,
    ]
    return round(max(0.0, sum(checks) / len(checks) - RETRY_PENALTY * retries), 2)


def extract_quote(
    pdf: Path, settings: Settings | None = None, model: Model | str | None = None
) -> Extraction:
    """Read a PDF quote with a vision model."""
    settings = settings or get_settings()
    model = model or build_model(settings.vision_model, settings.ollama_base_url)
    pages, retries = [], 0
    for image in render_pages(pdf):
        run = agent.run_sync(
            ["Read this page.", BinaryContent(image, media_type="image/png")], model=model
        )
        pages.append(run.output)
        retries += run.usage.requests - 1
    quote = merge_pages(pages)
    return Extraction(quote, estimate_confidence(quote, retries), retries)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract a supplier quote from a PDF.")
    parser.add_argument("pdf", type=Path)
    path = parser.parse_args().pdf
    start = time.perf_counter()
    result = extract_quote(path)
    seconds = time.perf_counter() - start
    print(result.quote.model_dump_json(indent=2))
    print(
        f"{seconds:.1f} s, confidence {result.confidence}, {result.retries} retries",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
