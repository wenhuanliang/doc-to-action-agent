"""Actions the agent can take after a document has been checked.

The same functions are registered as tools on the Pydantic AI agent and
exposed through the MCP server. For now they write to local files; swapping
in a real ticket system or Slack only changes the body of these functions.
"""

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

from doc_to_action.schemas import Quote


def create_ticket(quote: Quote, summary: str, tickets_dir: Path) -> dict:
    """Create a follow-up ticket for a quote and return its id and location."""
    tickets_dir.mkdir(parents=True, exist_ok=True)
    ticket_id = f"T-{uuid.uuid4().hex[:8]}"
    ticket = {
        "id": ticket_id,
        "created_at": datetime.now(UTC).isoformat(),
        "summary": summary,
        "supplier": quote.supplier,
        "document_number": quote.document_number,
        "net_total": str(quote.net_total) if quote.net_total is not None else None,
        "currency": quote.currency,
    }
    path = tickets_dir / f"{ticket_id}.json"
    path.write_text(json.dumps(ticket, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"ticket_id": ticket_id, "path": str(path)}


def notify(channel: str, message: str, outbox_file: Path) -> dict:
    """Send a notification to a team channel.

    For now a notification is one JSON line appended to `outbox_file`
    (fields: sent_at, channel, message). Return {"status": "sent", "channel": channel}.
    """
    outbox_file.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "sent_at": datetime.now(UTC).isoformat(),
        "channel": channel,
        "message": message,
    }
    with outbox_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return {"status": "sent", "channel": channel}
