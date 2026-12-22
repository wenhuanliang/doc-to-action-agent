"""Generate synthetic supplier quotes (PDF) with the expected `Quote` next to each one (JSON).

All companies, people, prices and bank details are fictional. The output is reproducible.

    pip install -e ".[evals]"
    python evals/make_samples.py
"""

import io
import random
import time
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from xml.sax.saxutils import escape

import pypdfium2 as pdfium
from PIL import Image, ImageFilter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from doc_to_action.schemas import LineItem, Quote

SAMPLES_DIR = Path(__file__).parent / "samples"
SEED = 42
VAT_RATE = Decimal("0.19")
CENT = Decimal("0.01")
PAPER_GREY = 226  # background of the simulated scans, 0 (black) to 255 (white)

BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=9, leading=12)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=7, leading=9, textColor=colors.dimgrey)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8.5, leading=10.5)
RIGHT = ParagraphStyle("right", parent=CELL, alignment=2)
TITLE = ParagraphStyle("title", parent=BODY, fontName="Helvetica-Bold", fontSize=15, leading=20)
SUPPLIER = ParagraphStyle("supplier", parent=TITLE, fontSize=12, leading=16)


@dataclass(frozen=True)
class Column:
    header: str
    field: str
    width: float  # in mm


@dataclass(frozen=True)
class Layout:
    columns: tuple[Column, ...]
    intro: str
    closing: str
    address: str
    footer: str = ""
    sections: dict[str, str] | None = None  # position prefix -> section heading
    grid: bool = True
    # Bill of quantities (Leistungsverzeichnis) features
    subsections: dict[str, str] | None = None  # e.g. '01.02' -> 'Metallständerwände'
    long_texts: dict[str, str] | None = None  # position -> long text under the short text
    subtotals: bool = False  # 'Summe Titel ...' rows after each section
    title: str = "Angebot"


def money(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def german(value: Decimal, places: int = 2) -> str:
    """Format a number the German way: 1234.5 -> '1.234,50'."""
    return f"{value:,.{places}f}".translate(str.maketrans(",.", ".,"))


def item(position: str, description: str, quantity: str, unit: str, unit_price: str) -> LineItem:
    qty, price = Decimal(quantity), Decimal(unit_price)
    return LineItem(
        position=position,
        description=description,
        quantity=qty,
        unit=unit,
        unit_price=price,
        total_price=money(qty * price),
    )


def quote(supplier: str, number: str, day: date, items: list[LineItem]) -> Quote:
    return Quote(
        supplier=supplier,
        document_number=number,
        document_date=day,
        line_items=items,
        net_total=sum((i.total_price for i in items), Decimal(0)),
    )


def _cell(line: LineItem, field: str, long_text: str | None = None) -> Paragraph:
    value = getattr(line, field)
    if field in ("unit_price", "total_price"):
        return Paragraph(f"{german(value)} €", RIGHT)
    if field == "quantity":
        return Paragraph(german(value), RIGHT)
    if field == "description" and long_text:
        return Paragraph(
            f"<b>{escape(value)}</b><br/><font size=7>{escape(long_text)}</font>", CELL
        )
    return Paragraph(escape(value), CELL)


def _items_table(doc: Quote, layout: Layout) -> Table:
    numeric = ("quantity", "unit_price", "total_price")
    header = [
        Paragraph(f"<b>{c.header}</b>", RIGHT if c.field in numeric else CELL)
        for c in layout.columns
    ]
    rows: list[list] = [header]
    style = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e4e7ea")),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.black),
    ]
    if layout.grid:
        style.append(("GRID", (0, 0), (-1, -1), 0.4, colors.grey))

    def full_width(text: str) -> None:
        style.append(("SPAN", (0, len(rows)), (-1, len(rows))))
        rows.append([Paragraph(text, CELL)] + [""] * (len(layout.columns) - 1))

    def subtotal(label: str, prefix: str) -> None:
        amount = sum(
            (i.total_price for i in doc.line_items if i.position.startswith(prefix + ".")),
            Decimal(0),
        )
        cells = [Paragraph("", CELL) for _ in layout.columns]
        fields = [c.field for c in layout.columns]
        cells[fields.index("description")] = Paragraph(f"<b>{label}</b>", CELL)
        cells[fields.index("total_price")] = Paragraph(f"<b>{german(amount)} €</b>", RIGHT)
        rows.append(cells)

    section = subsection = None
    for line in doc.line_items:
        parts = line.position.split(".")
        prefix, sub = parts[0], ".".join(parts[:2])
        if layout.subtotals and subsection and sub != subsection:
            subtotal(f"Summe Untertitel {subsection}", subsection)
        if layout.subtotals and section and prefix != section:
            subtotal(f"Summe Titel {section}", section)
        if layout.sections and prefix != section:
            section = prefix
            full_width(f"<b>Titel {prefix}: {layout.sections[prefix]}</b>")
        if layout.subsections and sub != subsection:
            subsection = sub
            full_width(f"<b>Untertitel {sub}: {layout.subsections[sub]}</b>")
        long_text = (layout.long_texts or {}).get(line.position)
        rows.append([_cell(line, c.field, long_text) for c in layout.columns])
    if layout.subtotals and subsection:
        subtotal(f"Summe Untertitel {subsection}", subsection)
    if layout.subtotals and section:
        subtotal(f"Summe Titel {section}", section)
    widths = [c.width * mm for c in layout.columns]
    return Table(rows, colWidths=widths, repeatRows=1, style=TableStyle(style))


def _totals_table(net: Decimal) -> Table:
    vat = money(net * VAT_RATE)
    rows = [
        [Paragraph(label, CELL), Paragraph(f"{german(amount)} €", RIGHT)]
        for label, amount in (
            ("Nettosumme", net),
            ("zzgl. 19 % MwSt.", vat),
            ("<b>Gesamtbetrag brutto</b>", net + vat),
        )
    ]
    line = ("LINEABOVE", (0, -1), (-1, -1), 0.8, colors.black)
    return Table(rows, colWidths=[50 * mm, 35 * mm], hAlign="RIGHT", style=TableStyle([line]))


def render_pdf(doc: Quote, layout: Layout) -> bytes:
    def page_frame(canvas, template) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.dimgrey)
        for i, text in enumerate(layout.footer.splitlines()):
            canvas.drawString(20 * mm, (19 - 3.5 * i) * mm, text)
        canvas.drawRightString(190 * mm, 8 * mm, f"Seite {template.page}")
        if template.page > 1:
            header = f"{doc.supplier} | {layout.title} {doc.document_number}"
            canvas.drawString(20 * mm, 285 * mm, header)
        canvas.restoreState()

    story = [
        Paragraph(escape(doc.supplier), SUPPLIER),
        Paragraph(escape(layout.address), SMALL),
        Spacer(1, 10 * mm),
        Paragraph(
            "Beispielbau GmbH<br/>Abteilung Einkauf<br/>Musterweg 12<br/>00000 Musterstadt", BODY
        ),
        Spacer(1, 8 * mm),
        Paragraph(f"{layout.title} Nr. {doc.document_number}", TITLE),
        Paragraph(f"Datum: {doc.document_date:%d.%m.%Y}", BODY),
        Spacer(1, 4 * mm),
        Paragraph(layout.intro, BODY),
        Spacer(1, 4 * mm),
        _items_table(doc, layout),
        Spacer(1, 4 * mm),
        _totals_table(doc.net_total),
        Spacer(1, 6 * mm),
        Paragraph(layout.closing, BODY),
    ]
    buffer = io.BytesIO()
    SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=18 * mm,
        bottomMargin=26 * mm,
        title=f"{layout.title} {doc.document_number}",
        author=doc.supplier,
        invariant=1,
    ).build(story, onFirstPage=page_frame, onLaterPages=page_frame)
    return buffer.getvalue()


def scan(pdf: bytes, rng: random.Random, dpi: int = 150) -> bytes:
    """Turn a PDF into an image-only PDF that looks like an office scan."""
    pages = []
    source = pdfium.PdfDocument(pdf)
    for page in source:
        image = page.render(scale=dpi / 72).to_pil().convert("L")
        image = image.point(lambda v: 35 + v * (PAPER_GREY - 35) // 255)
        angle = rng.choice((-1, 1)) * rng.uniform(0.7, 1.4)
        image = image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=PAPER_GREY)
        image = image.filter(ImageFilter.GaussianBlur(0.7))
        noise = Image.frombytes("L", image.size, rng.randbytes(image.width * image.height))
        pages.append(Image.blend(image, noise, 0.12))
    source.close()
    buffer = io.BytesIO()
    stamp = time.gmtime(0)
    pages[0].save(
        buffer,
        format="PDF",
        save_all=True,
        append_images=pages[1:],
        resolution=dpi,
        quality=70,
        creationDate=stamp,
        modDate=stamp,
    )
    return buffer.getvalue()


STANDARD_COLUMNS = (
    Column("Pos.", "position", 22),
    Column("Bezeichnung", "description", 66),
    Column("Menge", "quantity", 19),
    Column("Einheit", "unit", 15),
    Column("Einzelpreis", "unit_price", 23),
    Column("Gesamtpreis", "total_price", 25),
)


def clean_digital() -> tuple[Quote, bytes]:
    doc = quote(
        "Muster Trockenbau GmbH",
        "AN-2026-0417",
        date(2026, 3, 12),
        [
            item("01.01.0010", "Baustelleneinrichtung, vorhalten und räumen", "1", "Stk", "1850"),
            item(
                "01.02.0010", "Metallständerwand CW 75, beidseitig beplankt", "286.5", "m2", "58.40"
            ),
            item("01.02.0020", "Mineralwolle-Dämmung 60 mm einbauen", "286.5", "m2", "11.75"),
            item("01.02.0030", "Türöffnung herstellen, 88,5 x 213,5 cm", "14", "Stk", "74.90"),
            item("01.03.0010", "Abgehängte Gipskartondecke, einlagig", "172.25", "m2", "49.80"),
            item("01.03.0020", "Anschlussfuge mit Trennstreifen", "318", "m", "4.35"),
            item("01.04.0010", "Stundenlohnarbeiten Facharbeiter", "24", "h", "62.50"),
        ],
    )
    layout = Layout(
        columns=STANDARD_COLUMNS,
        address="Musterstraße 1, 00000 Musterstadt",
        intro="Sehr geehrte Damen und Herren,<br/>vielen Dank für Ihre Anfrage. "
        "Wir bieten Ihnen folgende Leistungen an:",
        closing="Dieses Angebot ist 30 Tage gültig.<br/><br/>Mit freundlichen Grüßen<br/>E. Muster",
    )
    return doc, render_pdf(doc, layout)


def scanned(rng: random.Random) -> tuple[Quote, bytes]:
    doc = quote(
        "Beispiel Elektrotechnik e.K.",
        "2026/0893",
        date(2026, 4, 2),
        [
            item("02.01.0010", "Mantelleitung NYM-J 3x1,5 mm2 verlegen", "1240", "m", "2.85"),
            item("02.01.0020", "Mantelleitung NYM-J 5x2,5 mm2 verlegen", "410.5", "m", "5.60"),
            item("02.02.0010", "Steckdose, unter Putz, reinweiß", "96", "Stk", "18.45"),
            item("02.02.0020", "Wechselschalter, unter Putz, reinweiß", "38", "Stk", "19.90"),
            item("02.03.0010", "Unterverteilung, 4-reihig, bestückt", "3", "Stk", "1164.75"),
            item("02.04.0010", "Prüfung der Anlage mit Protokoll", "16", "h", "71"),
        ],
    )
    layout = Layout(
        columns=STANDARD_COLUMNS,
        address="Beispielallee 7, 00000 Beispielstadt",
        intro="Gemäß Ihrer Anfrage unterbreiten wir Ihnen folgendes Angebot:",
        closing="Zahlbar innerhalb von 14 Tagen ohne Abzug.",
        grid=False,
    )
    return doc, scan(render_pdf(doc, layout), rng)


def messy() -> tuple[Quote, bytes]:
    items = [
        item("01.01.0010", "Baustelle einrichten und räumen", "1", "Stk", "4200"),
        item("01.01.0020", "Bauzaun aufstellen und vorhalten", "145", "m", "9.80"),
        item("01.01.0030", "Baustrom- und Bauwasseranschluss herstellen", "2", "Stk", "685"),
        item("01.01.0040", "Schutzabdeckung vorhandener Bodenflächen", "320", "m2", "3.15"),
        item("02.01.0010", "Oberboden abtragen und seitlich lagern", "415.5", "m2", "4.90"),
        item("02.01.0020", "Planum herstellen und verdichten", "415.5", "m2", "3.65"),
        item("02.02.0010", "Fundamentgraben ausheben, Tiefe bis 1,25 m", "86.4", "m", "38.70"),
        item("02.02.0020", "Grundleitung DN 100 verlegen", "64", "m", "27.35"),
        item("02.02.0030", "Kontrollschacht DN 400 setzen", "3", "Stk", "412.50"),
        item("03.01.0010", "Sauberkeitsschicht C12/15, Dicke 5 cm", "118.75", "m2", "12.60"),
        item("03.01.0020", "Streifenfundament schalen", "172.8", "m2", "44.20"),
        item("03.01.0030", "Bodenplatte Stahlbeton C25/30, Dicke 20 cm", "236", "m2", "78.90"),
        item("03.02.0010", "Mauerwerk Kalksandstein, Dicke 17,5 cm", "304.2", "m2", "83.45"),
        item("03.02.0020", "Mauerwerk Kalksandstein, Dicke 11,5 cm", "96.8", "m2", "66.10"),
        item("03.02.0030", "Fertigteilsturz einbauen, Länge bis 1,50 m", "18", "Stk", "47.25"),
        item("03.03.0010", "Filigrandecke liefern und verlegen, 20 cm", "228.5", "m2", "94.30"),
        item("03.03.0020", "Ringanker schalen, bewehren und betonieren", "88", "m", "52.75"),
        item("03.03.0030", "Ortbetontreppe, 16 Steigungen, herstellen", "2", "Stk", "2875"),
        item("03.03.0040", "Deckenaussparung herstellen, bis 40 x 40 cm", "11", "Stk", "58.60"),
        item("04.01.0010", "Perimeterdämmung 120 mm anbringen", "74.6", "m2", "41.85"),
        item("04.01.0020", "Bitumendickbeschichtung, zweilagig", "74.6", "m2", "33.20"),
        item("04.01.0030", "Noppenbahn als Schutzschicht anbringen", "74.6", "m2", "9.45"),
        item("04.02.0010", "Fugenband in Arbeitsfuge einlegen", "92.5", "m", "17.80"),
        item("04.02.0020", "Rohrdurchführung DN 100 abdichten", "7", "Stk", "134.90"),
        item("05.01.0010", "Facharbeiter im Stundenlohn", "40", "h", "64.50"),
        item("05.01.0020", "Bauhelfer im Stundenlohn", "40", "h", "51"),
        item("05.01.0030", "Minibagger mit Fahrer, 1,8 t", "12", "h", "89.50"),
    ]
    # Supplier mistake: the printed total of this line has swapped digits (3.343,68 -> 3.433,68).
    # The printed net total was summed from the printed lines, so only this line is inconsistent.
    items[6].total_price = Decimal("3433.68")
    doc = quote(
        "Fiktiva Hoch- und Tiefbau GmbH & Co. KG", "FHT-26-1108-B", date(2026, 5, 19), items
    )
    layout = Layout(
        columns=(
            Column("Menge", "quantity", 19),
            Column("ME", "unit", 11),
            Column("OZ", "position", 22),
            Column("GP netto", "total_price", 25),
            Column("EP netto", "unit_price", 22),
            Column("Leistungsbeschreibung", "description", 71),
        ),
        address="Hauptverwaltung: Erfundener Ring 99, 00000 Musterstadt | Tel. 00000 / 000-0 | "
        "Fax 00000 / 000-99 | info@fiktiva.example | www.fiktiva.example",
        intro="Ihr Zeichen: EK-77/B | Unser Zeichen: kl-ho | Kundennr.: 100482 | "
        "Projekt-Nr.: 26-0331<br/>Bauvorhaben: Neubau Bürogebäude, Los 2 Rohbau<br/>"
        "Wir danken für Ihre Anfrage vom 04.05.2026 und bieten freibleibend an wie folgt:",
        closing="<b>Zahlungsbedingungen:</b> 10 Tage 2 % Skonto, 30 Tage netto. Abschlagszahlungen "
        "nach Baufortschritt, Sicherheitseinbehalt 5 %. Bindefrist bis 30.06.2026. Mehr- und "
        "Mindermengen über 10 % berechtigen zur Anpassung der Einheitspreise.",
        footer="Fiktiva Hoch- und Tiefbau GmbH & Co. KG | Sitz: Musterstadt | HRA 00000 | "
        "USt-IdNr. DE000000000 | Geschäftsführung: A. Beispiel, B. Muster\n"
        "Musterbank | IBAN DE00 0000 0000 0000 0000 00 | BIC XXXXDEXXXXX\n"
        "Es gelten unsere Allgemeinen Geschäftsbedingungen, Stand 01/2026.",
        sections={
            "01": "Baustelleneinrichtung",
            "02": "Erdarbeiten",
            "03": "Beton- und Mauerarbeiten",
            "04": "Abdichtung und Dämmung",
            "05": "Stundenlohnarbeiten",
        },
        grid=False,
    )
    return doc, render_pdf(doc, layout)


def priced_bill_of_quantities() -> tuple[Quote, bytes]:
    """A bill of quantities (Leistungsverzeichnis) from the client, priced by the bidder.

    Structure as in GAEB-style LVs: Los -> Titel -> Untertitel -> Position, each position with
    a short text (Kurztext) and a long text (Langtext), and subtotals per Untertitel and Titel.
    """
    items = [
        item("01.01.0010", "Wandöffnung in Mauerwerk herstellen", "6", "Stk", "245"),
        item("01.01.0020", "Nichttragende Innenwand abbrechen", "38.4", "m2", "31.50"),
        item("01.01.0030", "Bauschutt entsorgen, Container 7 m3", "3", "Stk", "468"),
        item("01.02.0010", "Metallständerwand CW 100, doppelt beplankt", "212.75", "m2", "67.80"),
        item("01.02.0020", "Vorsatzschale CW 50, einfach beplankt", "84.5", "m2", "42.30"),
        item("01.02.0030", "Revisionsöffnung 30 x 30 cm", "9", "Stk", "86.40"),
        item("02.01.0010", "Abgehängte Mineralfaserdecke 62,5 x 62,5", "318.6", "m2", "39.90"),
        item("02.01.0020", "Deckenrandwinkel montieren", "264", "m", "6.85"),
        item("02.02.0010", "Kalkzement-Innenputz, zweilagig", "455.25", "m2", "24.70"),
        item("02.02.0020", "Kantenschutzprofil einputzen", "132", "m", "7.95"),
        item("02.02.0030", "Malervlies kleben und streichen", "455.25", "m2", "13.60"),
    ]
    long_texts = {
        "01.01.0010": "Öffnung bis 1,01 x 2,13 m in Kalksandstein-Mauerwerk, d = 17,5 cm, "
        "einschl. Sturz und Laibungen beiputzen. Abrechnung nach Stück.",
        "01.01.0020": "Wand aus Gipskarton auf Metallunterkonstruktion, d bis 12,5 cm, "
        "einschl. Dämmung, Material in Container laden.",
        "01.01.0030": "Gemischter Bauschutt ohne Schadstoffe, Gestellung, Abfuhr und Gebühren.",
        "01.02.0010": "Nach DIN 18340, Profile CW/UW 100, Beplankung je Seite 2 x 12,5 mm GKB, "
        "Mineralwolle 80 mm, Qualitätsstufe Q2.",
        "01.02.0020": "Freistehend vor Bestandswand, Profile CW 50, 1 x 12,5 mm GKB, Q2.",
        "01.02.0030": "Feuerschutz nicht erforderlich, Rahmen weiß, einschl. Ausschnitt.",
        "02.01.0010": "Rastermaß 62,5 x 62,5 cm, Abhängehöhe bis 50 cm, Kante SK, weiß, "
        "Brandverhalten A2.",
        "02.01.0020": "Stahlwinkel weiß, an Wänden dübeln, Stöße stumpf.",
        "02.02.0010": "Putzgrund Mauerwerk, Dicke ca. 15 mm, Oberfläche geglättet, Q2.",
        "02.02.0020": "Verzinkt, an allen Außenkanten, lot- und fluchtgerecht.",
        "02.02.0030": "Vlies 150 g/m2, zweimal Dispersionsfarbe weiß, Nassabrieb Klasse 2.",
    }
    doc = quote("Exempla Ausbau GmbH", "LV-26-118-EA", date(2026, 6, 8), items)
    layout = Layout(
        columns=(
            Column("OZ", "position", 20),
            Column("Leistungsbeschreibung", "description", 76),
            Column("Menge", "quantity", 17),
            Column("Einheit", "unit", 13),
            Column("EP", "unit_price", 21),
            Column("GP", "total_price", 23),
        ),
        address="Probeweg 3, 00000 Probestadt | Tel. 00000 / 1234-0 | angebot@exempla.example",
        intro="Bauvorhaben: Umbau Verwaltungsgebäude, Los 3 Innenausbau<br/>"
        "Leistungsverzeichnis des Auftraggebers vom 20.05.2026, mit unseren Preisen ausgefüllt. "
        "Alle Preise netto in Euro.",
        closing="Die Preise gelten bis 31.08.2026. Es gilt die VOB/B. "
        "Nebenangebote sind nicht enthalten.",
        footer="Exempla Ausbau GmbH | Sitz: Probestadt | HRB 00000 | USt-IdNr. DE000000001",
        sections={"01": "Rohbau- und Trockenbauarbeiten", "02": "Decken, Putz und Maler"},
        subsections={
            "01.01": "Abbruch und Öffnungen",
            "01.02": "Metallständerwände",
            "02.01": "Unterdecken",
            "02.02": "Putz- und Malerarbeiten",
        },
        long_texts=long_texts,
        subtotals=True,
        title="Angebots-LV",
    )
    return doc, render_pdf(doc, layout)


def main() -> None:
    samples = {
        "clean_digital": clean_digital(),
        "scanned": scanned(random.Random(SEED)),
        "messy": messy(),
        "priced_lv": priced_bill_of_quantities(),
    }
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    for name, (expected, pdf) in samples.items():
        (SAMPLES_DIR / f"{name}.pdf").write_bytes(pdf)
        text = expected.model_dump_json(indent=2) + "\n"
        (SAMPLES_DIR / f"{name}.json").write_text(text, encoding="utf-8", newline="\n")
        print(f"{name}: {len(expected.line_items)} line items, net {expected.net_total} EUR")


if __name__ == "__main__":
    main()
