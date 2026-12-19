"""OCR backend (PaddleOCR). Install with: pip install -e '.[ocr]'

TODO: implement `ocr_pdf` so it returns the page texts.
"""


def ocr_pdf(path: str) -> list[str]:
    """Return one string per page."""
    raise NotImplementedError("TODO: render pages with pdf2image and run PaddleOCR")
