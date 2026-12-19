"""Domain models shared by extraction, validation, tools, API and MCP server."""

from datetime import date
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, Field


class LineItem(BaseModel):
    position: str = Field(description="Position number as printed, e.g. '01.02.0030'")
    description: str
    quantity: Decimal
    unit: str = Field(description="Unit as printed, e.g. 'm2', 'Stk', 'h'")
    unit_price: Decimal | None = None
    total_price: Decimal | None = None


class Quote(BaseModel):
    """A supplier quote or bill of quantities (Leistungsverzeichnis / Angebot)."""

    supplier: str
    document_number: str | None = None
    document_date: date | None = None
    currency: str = "EUR"
    line_items: list[LineItem]
    net_total: Decimal | None = None


class Status(StrEnum):
    accepted = "accepted"
    needs_review = "needs_review"
    rejected = "rejected"


class ValidationIssue(BaseModel):
    field: str
    message: str


class ExtractionResult(BaseModel):
    document: Quote
    confidence: float = Field(ge=0, le=1)
    status: Status
    issues: list[ValidationIssue] = []
