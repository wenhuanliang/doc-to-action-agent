import base64
import json
from decimal import Decimal

import httpx
import pytest
from pydantic import ValidationError

from doc_to_action.config import Settings
from doc_to_action.schemas import Quote
from doc_to_action.tools.actions import IntegrationError, create_ticket, notify, quote_key
from doc_to_action.tools.check_integrations import check

SLACK_URL = "https://hooks.slack.example/services/fake-webhook"
QUOTE = Quote(
    supplier="Muster Bau GmbH", document_number="A-1", line_items=[], net_total=Decimal("250.00")
)


def _settings(tmp_path, **values) -> Settings:
    return Settings(
        _env_file=None,
        tickets_dir=tmp_path / "tickets",
        outbox_file=tmp_path / "data" / "outbox.jsonl",  # folder does not exist yet
        **values,
    )


def _connected(tmp_path) -> Settings:
    return _settings(
        tmp_path,
        slack_webhook_url=SLACK_URL,
        jira_url="https://example.atlassian.net/jira/software/projects/KAN/boards/1",
        jira_email="buyer@example.com",
        jira_api_token="fake-token",
        jira_project_key="KAN",
    )


def _client(requests: list[httpx.Request], status: int = 200, **response) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, **response)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_ticket_is_a_local_file_without_jira(tmp_path):
    settings = _settings(tmp_path)
    out = create_ticket(QUOTE, "Process quote A-1", settings)
    path = settings.tickets_dir / f"{out['ticket_id']}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["supplier"] == "Muster Bau GmbH"
    assert data["net_total"] == "250.00"


def test_notify_appends_line_without_slack(tmp_path):
    settings = _settings(tmp_path)
    notify("procurement", "Ticket T-1", settings)
    notify("review", "Summe prüfen", settings)
    lines = settings.outbox_file.read_text(encoding="utf-8").splitlines()
    entries = [json.loads(line) for line in lines]
    assert [e["channel"] for e in entries] == ["procurement", "review"]
    assert entries[1]["message"] == "Summe prüfen"


def _jira(requests: list[httpx.Request], existing: list[str]) -> httpx.Client:
    """A fake Jira that knows the issues in `existing` and creates KAN-7."""

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/search/jql"):
            return httpx.Response(200, json={"issues": [{"key": k} for k in existing]})
        return httpx.Response(201, json={"key": "KAN-7"})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_ticket_becomes_a_jira_issue(tmp_path):
    requests: list[httpx.Request] = []
    out = create_ticket(QUOTE, "Process\nquote A-1", _connected(tmp_path), _jira(requests, []))
    assert out == {"ticket_id": "KAN-7", "url": "https://example.atlassian.net/browse/KAN-7"}
    search, request = requests
    assert f'labels = "{quote_key(QUOTE)}"' in search.url.params["jql"]
    assert str(request.url) == "https://example.atlassian.net/rest/api/3/issue"
    credentials = base64.b64encode(b"buyer@example.com:fake-token").decode()
    assert request.headers["Authorization"] == f"Basic {credentials}"
    fields = json.loads(request.content)["fields"]
    assert fields["project"] == {"key": "KAN"}
    assert fields["issuetype"] == {"name": "Task"}
    assert fields["summary"] == "Process quote A-1"
    assert "Net total: 250.00 EUR" in json.dumps(fields["description"])
    assert fields["labels"] == [quote_key(QUOTE)]


def test_a_quote_with_a_jira_issue_gets_it_back(tmp_path):
    requests: list[httpx.Request] = []
    out = create_ticket(
        QUOTE, "Process quote A-1", _connected(tmp_path), _jira(requests, ["KAN-3"])
    )
    assert out["ticket_id"] == "KAN-3" and out["existing"] is True
    assert len(requests) == 1  # only the search, nothing created


def test_the_same_quote_gets_one_local_ticket(tmp_path):
    settings = _settings(tmp_path)
    first = create_ticket(QUOTE, "Process quote A-1", settings)
    rescanned = QUOTE.model_copy(update={"supplier": "  muster  BAU gmbh "})
    second = create_ticket(rescanned, "Process it again", settings)
    assert second == {**first, "existing": True}
    assert len(list(settings.tickets_dir.glob("*.json"))) == 1


def test_a_revised_quote_is_a_new_quote():
    revised = QUOTE.model_copy(update={"net_total": Decimal("260.00")})
    assert quote_key(revised) != quote_key(QUOTE)


def test_notify_posts_to_slack(tmp_path):
    requests: list[httpx.Request] = []
    settings = _connected(tmp_path)
    notify("review", "250 < 260", settings, _client(requests, text="ok"))
    assert json.loads(requests[0].content) == {"text": "[review] 250 &lt; 260"}
    assert not settings.outbox_file.exists()


def test_errors_are_clear_and_do_not_leak_the_webhook(tmp_path):
    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"cannot connect to {request.url}", request=request)

    settings = _connected(tmp_path)
    with pytest.raises(IntegrationError, match="Slack answered 403: invalid_token") as refused:
        notify("review", "Hi", settings, _client([], 403, text="invalid_token"))
    with pytest.raises(IntegrationError, match="Slack not reachable") as offline:
        notify("review", "Hi", settings, httpx.Client(transport=httpx.MockTransport(unreachable)))
    assert "fake-webhook" not in f"{refused.value}{offline.value}{settings!r}"


def test_jira_url_must_be_https(tmp_path):
    with pytest.raises(ValidationError):
        _settings(tmp_path, jira_url="example.atlassian.net")


def test_empty_values_in_env_file_count_as_not_set(tmp_path, monkeypatch):
    for name in ("SLACK_WEBHOOK_URL", "JIRA_URL"):
        monkeypatch.delenv(name, raising=False)
    env = tmp_path / ".env"
    env.write_text("SLACK_WEBHOOK_URL=\nJIRA_URL=\n", encoding="utf-8")
    settings = Settings(_env_file=env)
    assert settings.slack_webhook_url is None
    assert not settings.jira_configured


def test_check_skips_what_is_not_configured(tmp_path, capsys):
    assert check(_settings(tmp_path, jira_email="buyer@example.com"))
    out = capsys.readouterr().out
    assert "Slack: skipped, not set in .env: SLACK_WEBHOOK_URL" in out
    assert "JIRA_URL, JIRA_API_TOKEN, JIRA_PROJECT_KEY" in out


def test_check_contacts_both_services(tmp_path, capsys):
    requests: list[httpx.Request] = []
    assert check(_connected(tmp_path), _client(requests, 201, json={"key": "KAN-8"}))
    assert [r.url.path.split("/")[-1] for r in requests] == ["fake-webhook", "myself", "issue"]
    assert "browse/KAN-8" in capsys.readouterr().out


def test_check_reports_a_wrong_key(tmp_path, capsys):
    requests: list[httpx.Request] = []
    assert not check(_connected(tmp_path), _client(requests, 401, text="Unauthorized"))
    out = capsys.readouterr().out
    assert "Jira: FAILED, login: Jira answered 401" in out
    assert "JIRA_EMAIL" in out
    assert not any(r.url.path.endswith("/issue") for r in requests)
