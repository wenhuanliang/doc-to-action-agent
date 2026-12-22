"""Actions the agent can take after a document has been checked.

`create_ticket` opens a Jira issue and `notify` posts to Slack when these are configured in
the settings. Without them, both write to local files, so the project runs without accounts.

Both are idempotent across runs: the same quote processed twice gets the ticket from the first
run back, and a team is told about a quote only once. `quote_key()` says what "the same quote"
means.
"""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import httpx

from doc_to_action.config import Settings
from doc_to_action.schemas import Quote

TIMEOUT_SECONDS = 15


class IntegrationError(RuntimeError):
    """Jira or Slack could not be reached or refused the request."""


def send_request(
    service: str, method: str, url: str, client: httpx.Client | None, **kwargs
) -> httpx.Response:
    """Send a request and turn every failure into an IntegrationError.

    The URL is left out of the messages on purpose: a Slack webhook URL is a secret.
    """
    own_client = client is None
    client = client or httpx.Client(timeout=TIMEOUT_SECONDS)
    try:
        response = client.request(method, url, **kwargs)
    except httpx.HTTPError as error:
        raise IntegrationError(f"{service} not reachable: {type(error).__name__}") from None
    finally:
        if own_client:
            client.close()
    if not response.is_success:
        raise IntegrationError(
            f"{service} answered {response.status_code}: {response.text[:300] or 'no details'}"
        )
    return response


def quote_key(quote: Quote) -> str:
    """One key per quote: supplier, document number and net total, normalized.

    The key comes from the content, not from the file, so a second scan of the same paper
    quote is recognised too. A revised quote with a new total gets a new key on purpose.
    """
    parts = (
        " ".join(quote.supplier.lower().split()),
        (quote.document_number or "").strip().lower(),
        str(quote.net_total),
    )
    return "d2a-" + hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]


def _paragraph(text: str) -> dict:
    return {"type": "paragraph", "content": [{"type": "text", "text": text}]}


def jira_auth(settings: Settings) -> tuple[str, str]:
    return settings.jira_email, settings.jira_api_token.get_secret_value()


def check_jira_login(settings: Settings, client: httpx.Client | None = None) -> None:
    """Raise an IntegrationError if the email or the API token is wrong.

    Jira treats a wrong login like an anonymous visitor, so creating an issue would fail
    with "the project doesn't exist", which hides the real reason.
    """
    url = f"{settings.jira_url}/rest/api/3/myself"
    try:
        send_request("Jira", "GET", url, client, auth=jira_auth(settings))
    except IntegrationError as error:
        raise IntegrationError(f"login: {error} (check JIRA_EMAIL and JIRA_API_TOKEN)") from None


def find_jira_issue(
    label: str, settings: Settings, client: httpx.Client | None = None
) -> dict | None:
    """Return the oldest issue in the project with this label, or None."""
    response = send_request(
        "Jira",
        "GET",
        f"{settings.jira_url}/rest/api/3/search/jql",
        client,
        params={
            "jql": f'project = "{settings.jira_project_key}" AND labels = "{label}" '
            "ORDER BY created ASC",
            "fields": "summary",
            "maxResults": 1,
        },
        auth=jira_auth(settings),
    )
    issues = response.json()["issues"]
    if not issues:
        return None
    key = issues[0]["key"]
    return {"ticket_id": key, "url": f"{settings.jira_url}/browse/{key}"}


def create_jira_issue(
    summary: str,
    details: list[str],
    settings: Settings,
    client: httpx.Client | None = None,
    labels: list[str] | None = None,
) -> dict:
    """Create a Jira Cloud issue. The description has one paragraph per entry in `details`."""
    fields = {
        "project": {"key": settings.jira_project_key},
        "issuetype": {"name": settings.jira_issue_type},
        "labels": labels or [],
        "summary": " ".join(summary.split())[:255],  # Jira: one line, at most 255 characters
        "description": {
            "type": "doc",
            "version": 1,
            "content": [_paragraph(text) for text in details],
        },
    }
    response = send_request(
        "Jira",
        "POST",
        f"{settings.jira_url}/rest/api/3/issue",
        client,
        json={"fields": fields},
        auth=jira_auth(settings),
    )
    key = response.json()["key"]
    return {"ticket_id": key, "url": f"{settings.jira_url}/browse/{key}"}


def create_ticket(
    quote: Quote, summary: str, settings: Settings, client: httpx.Client | None = None
) -> dict:
    """Create a follow-up ticket for a quote and return its id and location.

    If this quote already has a ticket, that one is returned with `existing: True`.
    """
    key = quote_key(quote)
    net_total = str(quote.net_total) if quote.net_total is not None else None
    if settings.jira_configured:
        found = find_jira_issue(key, settings, client)
        if found:
            return {**found, "existing": True}
        details = [
            summary,
            f"Supplier: {quote.supplier}",
            f"Document number: {quote.document_number or 'unknown'}",
            f"Net total: {net_total or 'unknown'} {quote.currency}",
        ]
        return create_jira_issue(summary, details, settings, client, labels=[key])

    ticket_id = f"T-{key.removeprefix('d2a-')}"
    path = settings.tickets_dir / f"{ticket_id}.json"
    if path.exists():
        return {"ticket_id": ticket_id, "path": str(path), "existing": True}
    settings.tickets_dir.mkdir(parents=True, exist_ok=True)
    ticket = {
        "id": ticket_id,
        "created_at": datetime.now(UTC).isoformat(),
        "summary": summary,
        "supplier": quote.supplier,
        "document_number": quote.document_number,
        "net_total": net_total,
        "currency": quote.currency,
    }
    path.write_text(json.dumps(ticket, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"ticket_id": ticket_id, "path": str(path)}


def notify(
    channel: str, message: str, settings: Settings, client: httpx.Client | None = None
) -> dict:
    """Send a notification to a team channel.

    A Slack webhook always posts to the one channel it was created for, so the team name is
    part of the text.
    """
    if settings.slack_webhook_url:
        escaped = message.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        send_request(
            "Slack",
            "POST",
            settings.slack_webhook_url.get_secret_value(),
            client,
            json={"text": f"[{channel}] {escaped}"},
        )
        return {"status": "sent", "channel": channel, "via": "slack"}

    settings.outbox_file.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "sent_at": datetime.now(UTC).isoformat(),
        "channel": channel,
        "message": message,
    }
    with settings.outbox_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return {"status": "sent", "channel": channel, "via": "file"}


def _sent_record(settings: Settings) -> Path:
    """Which teams were told about which quote. Kept next to the outbox."""
    return settings.outbox_file.with_name("notified.json")


def already_notified(key: str, channel: str, settings: Settings) -> bool:
    record = _sent_record(settings)
    if not record.exists():
        return False
    return channel in json.loads(record.read_text(encoding="utf-8")).get(key, [])


def record_notified(key: str, channel: str, settings: Settings) -> None:
    record = _sent_record(settings)
    sent = json.loads(record.read_text(encoding="utf-8")) if record.exists() else {}
    sent.setdefault(key, [])
    if channel not in sent[key]:
        sent[key].append(channel)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(sent, indent=2), encoding="utf-8")
