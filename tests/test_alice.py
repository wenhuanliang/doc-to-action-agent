import asyncio
import json
from pathlib import Path

import httpx
import pytest
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import SecretStr
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from doc_to_action import alice
from doc_to_action.config import Settings
from doc_to_action.jira_server import find_tickets

ROOT = Path(__file__).parents[1]
PDF_FILE = {
    "id": "F123",
    "filetype": "pdf",
    "url_private_download": "https://files.slack.com/files-pri/T1-F123/download/quote.pdf",
}


def _client(requests: list[httpx.Request], **response) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, **response)

    return httpx.Client(transport=httpx.MockTransport(handler))


def _bot(tmp_path, monkeypatch, reply="Done.") -> tuple[alice.Alice, list, list[str]]:
    """Alice without Slack and without a model. Returns her, the questions and what she says."""
    settings = Settings(
        _env_file=None, slack_bot_token=SecretStr("xoxb-fake"), inbox_dir=tmp_path / "inbox"
    )
    bot, questions, said = alice.Alice(settings), [], []

    def answer(question, pdf):
        questions.append((question, pdf))
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(bot, "answer", answer)
    monkeypatch.setattr(alice, "download_pdf", lambda file, folder, token: folder / "F123.pdf")
    return bot, questions, said


def test_tools_come_from_the_servers_and_are_named_in_the_answer():
    orders = MCPServer("orders")

    @orders.tool()
    def last_price(item: str) -> str:
        return f"{item}: 12 EUR"

    seen = []

    def model(messages, info):
        seen.append([tool.name for tool in info.function_tools])
        if len(seen) == 1:
            return ModelResponse(parts=[ToolCallPart("erp_last_price", {"item": "Drywall"})])
        return ModelResponse(parts=[TextPart("12 EUR <last year>")])

    toolsets = [MCPToolset(orders).prefixed("erp")]
    reply = asyncio.run(alice.ask("Price?", None, FunctionModel(model), toolsets))
    assert seen[0] == ["erp_last_price"]
    assert reply == "12 EUR &lt;last year&gt;\n\n_Tools used: erp_last_price_"


def _quotes_server() -> MCPServer:
    quotes = MCPServer("quotes")

    @quotes.tool()
    def process_document(pdf_path: str) -> dict:
        if pdf_path == "broken.pdf":
            raise ToolError("Exceeded maximum output retries (2)")
        return {"status": "accepted", "actions_taken": ["found existing ticket PROC-6 (url)"]}

    return quotes


def _ask_once(pdf_path: str, claim: str) -> str:
    def model(messages, info):
        if len(messages) == 1:
            call = ToolCallPart("quotes_process_document", {"pdf_path": pdf_path})
            return ModelResponse(parts=[call])
        return ModelResponse(parts=[TextPart(claim)])

    toolsets = [MCPToolset(_quotes_server()).prefixed("quotes")]
    return asyncio.run(alice.ask("Process it", None, FunctionModel(model), toolsets))


def test_ticket_facts_come_from_the_tool_result():
    reply = _ask_once("quote.pdf", "Done.")
    assert reply.endswith("_What really happened:_\n• found existing ticket PROC-6 (url)")


def test_a_failed_tool_is_named_even_if_the_model_claims_success():
    reply = _ask_once("broken.pdf", "A ticket has been created: PROC-6.")
    assert "quotes_process_document failed, so it did nothing" in reply
    assert "Exceeded maximum output retries" in reply


def test_markdown_becomes_slack_format():
    text = "**Open:** [PROC-5](https://example.com/PROC-5) & [none]"
    assert alice.to_slack(text) == "*Open:* <https://example.com/PROC-5|PROC-5> &amp; [none]"


def test_invented_numbers_are_found():
    source = '{"net_total": "125534.64 EUR", "issues": ["= 3343.680, document says 3433.68"]}'
    answer = "Total 125.534,64 EUR, 27 items. 3,343.68 and not 3,433.68, so 100 EUR too high."
    assert alice.invented_numbers(answer, source) == ["100"]


def test_answer_without_a_tool_says_so():
    model = FunctionModel(lambda m, i: ModelResponse(parts=[TextPart("I created ticket 123.")]))
    assert "Tools used: none" in asyncio.run(alice.ask("Process it", None, model, []))


def test_one_more_server_is_one_more_entry(tmp_path):
    config = json.loads((ROOT / "alice_mcp.json").read_text(encoding="utf-8"))
    assert list(config["mcpServers"]) == ["quotes", "jira"]
    config["mcpServers"]["erp"] = {"url": "https://erp.example.com/mcp"}
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    assert [t.prefix for t in alice.load_toolsets(path)] == ["quotes", "jira", "erp"]


def test_alice_does_not_import_the_tools():
    source = Path(alice.__file__).read_text(encoding="utf-8")
    own_imports = [line for line in source.splitlines() if line.startswith("from doc_to_action")]
    assert [line.split()[1] for line in own_imports] == [
        "doc_to_action.config",
        "doc_to_action.models",
        "doc_to_action.tracing",
    ]


def test_download_saves_a_pdf(tmp_path):
    requests: list[httpx.Request] = []
    client = _client(requests, content=b"%PDF-1.7 data")
    path = alice.download_pdf(PDF_FILE, tmp_path / "inbox", "xoxb-fake", client)
    assert path.name == "F123.pdf"
    assert path.read_bytes() == b"%PDF-1.7 data"
    assert requests[0].headers["Authorization"] == "Bearer xoxb-fake"


@pytest.mark.parametrize(
    "change",
    [{"filetype": "png"}, {"url_private_download": "https://slack.com.example.org/quote.pdf"}],
)
def test_download_never_sends_the_token_elsewhere(tmp_path, change):
    requests: list[httpx.Request] = []
    client = _client(requests, content=b"%PDF-1.7")
    assert alice.download_pdf(PDF_FILE | change, tmp_path, "xoxb-fake", client) is None
    assert requests == []


def test_login_page_instead_of_a_pdf_is_rejected(tmp_path):
    client = _client([], text="<html>Sign in</html>")
    assert alice.download_pdf(PDF_FILE, tmp_path, "xoxb-fake", client) is None


def test_message_with_a_pdf_and_a_follow_up(tmp_path, monkeypatch):
    bot, questions, said = _bot(tmp_path, monkeypatch)
    first = {
        "ts": "1",
        "channel": "D1",
        "subtype": "file_share",
        "files": [PDF_FILE],
        "text": "Ok?",
    }
    bot.on_message(first, said.append)
    bot.on_message(first, said.append)  # delivered twice
    bot.on_message({"ts": "2", "channel": "D1", "text": "Process it"}, said.append)
    pdf = tmp_path / "inbox" / "F123.pdf"
    assert questions == [("Ok?", pdf), ("Process it", pdf)]
    assert said[1::2] == ["Done.", "Done."]


def test_alice_ignores_bots_and_edits(tmp_path, monkeypatch):
    bot, questions, said = _bot(tmp_path, monkeypatch)
    bot.on_message({"ts": "1", "channel": "D1", "text": "Hi", "bot_id": "B1"}, said.append)
    bot.on_message({"ts": "2", "channel": "D1", "subtype": "message_changed"}, said.append)
    assert questions == said == []


def test_failure_is_answered(tmp_path, monkeypatch):
    bot, _, said = _bot(tmp_path, monkeypatch, reply=RuntimeError("model is down"))
    bot.on_message({"ts": "1", "channel": "D1", "text": "Hi"}, said.append)
    assert said[-1] == alice.FAILED


def test_find_tickets():
    settings = Settings(
        _env_file=None,
        jira_url="https://example.atlassian.net",
        jira_email="buyer@example.com",
        jira_api_token="fake-token",
        jira_project_key="PROC",
    )
    fields = {
        "summary": "Quote A-1",
        "status": {"name": "To do"},
        "created": "2026-03-12T10:00:00.000+0100",
    }
    requests: list[httpx.Request] = []
    client = _client(requests, json={"issues": [{"key": "PROC-5", "fields": fields}]})
    ticket = find_tickets("open", settings, client)[0]
    assert ticket.url == "https://example.atlassian.net/browse/PROC-5"
    assert (ticket.status, ticket.created) == ("To do", "2026-03-12")
    jql = requests[0].url.params["jql"]
    assert jql == 'project = "PROC" AND statusCategory != Done ORDER BY created DESC'
