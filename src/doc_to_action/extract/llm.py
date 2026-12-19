"""LLM extraction: OCR text (or page images for a vision model) -> Quote.

TODO: use a Pydantic AI agent with `output_type=Quote` so the
model is forced to return the schema, and estimate a confidence score.
"""

from doc_to_action.schemas import Quote


def extract_quote(pages: list[str]) -> tuple[Quote, float]:
    """Return the parsed quote and a confidence between 0 and 1."""
    raise NotImplementedError("TODO: Pydantic AI agent with structured output")
