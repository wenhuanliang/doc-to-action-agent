"""Alice, a Slack bot that works only through MCP.

Run with:  python -m doc_to_action.alice

Alice does not import the pipeline or the Jira code. She reads a list of MCP servers from
alice_mcp.json, asks each one which tools it has, and lets the model choose. Connecting one
more system means one more entry in that file and no change here.
"""

import asyncio
import html
import json
import logging
import re
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from fastmcp.client.transports import StdioTransport
from pydantic_ai import Agent
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import RetryPromptPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models import Model
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.usage import UsageLimits

from doc_to_action.config import Settings, get_settings
from doc_to_action.models import build_model
from doc_to_action.tracing import setup_tracing, traced

log = logging.getLogger("alice")

START_SECONDS = 60
# Reading a long PDF with a local model takes several minutes
TOOL_SECONDS = 30 * 60
MAX_TOOL_CALLS = 5

FAILED = (
    "Sorry, that did not work. The details are in my log. "
    "Before you try again, please look in Jira: a ticket may already exist."
)
INSTRUCTIONS = """\
You are Alice, a friendly assistant in a company chat. Your colleagues do not write code.
Use your tools to answer. Call a tool once and wait for its result.
- If a colleague only wants a quote checked, use the tool that validates. It changes nothing.
- If they want it processed or want a ticket, use the tool that processes the document.
- Never say that something was done unless a tool result says so.
- Copy amounts and problems exactly as the tool gives them. Never calculate yourself.
- If no tool fits, say what you can do.
Answer in the language of the colleague, in a few short sentences. Give ticket links.
"""


def load_toolsets(config: Path) -> list[AbstractToolset]:
    """One toolset per MCP server in the file. The server name becomes a prefix of its tools."""
    toolsets = []
    for name, server in json.loads(config.read_text(encoding="utf-8"))["mcpServers"].items():
        if "url" in server:
            client = server["url"]
        else:
            # "python" means the environment Alice runs in, whatever is first on the PATH
            command = sys.executable if server["command"] == "python" else server["command"]
            client = StdioTransport(command=command, args=server.get("args", []))
        toolset = MCPToolset(client, init_timeout=START_SECONDS, read_timeout=TOOL_SECONDS)
        toolsets.append(toolset.prefixed(name))
    return toolsets


def to_slack(text: str) -> str:
    """Models write Markdown, but Slack has its own format for links and bold text."""
    text = html.escape(text, quote=False)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^\s)]+)\)", r"<\2|\1>", text)
    return re.sub(r"\*\*(.+?)\*\*", r"*\1*", text)


def _numbers(text: str) -> dict[str, str]:
    """Numbers with three or more digits, keyed so that 3,433.68 equals 3.433,680."""
    found = re.findall(r"\d+(?:[.,]\d+)*", text)
    return {re.sub(r"\D", "", n).rstrip("0"): n for n in found if len(re.sub(r"\D", "", n)) > 2}


def invented_numbers(answer: str, sources: str) -> list[str]:
    """Numbers in the answer that are in no tool result. Small models like to calculate."""
    known = _numbers(sources)
    return [number for key, number in _numbers(answer).items() if key not in known]


def _content(part: ToolReturnPart) -> object:
    if isinstance(part.content, str):
        try:
            return json.loads(part.content)
        except ValueError:
            return part.content
    return part.content


def what_happened(parts: list) -> list[str]:
    """The facts behind the answer, taken from the tool results and not from the model.

    A tool that acts lists its effects in `actions_taken`. A model may still claim that a
    failed tool worked, so a failure is named too.
    """
    facts = []
    for part in parts:
        if isinstance(part, ToolReturnPart) and part.outcome != "success":
            facts.append(f"{part.tool_name} failed, so it did nothing: {str(part.content)[:200]}")
        elif isinstance(part, ToolReturnPart):
            content = _content(part)
            if isinstance(content, dict):
                facts += [str(action) for action in content.get("actions_taken", [])]
        elif isinstance(part, RetryPromptPart) and part.tool_name:
            facts.append(f"{part.tool_name} was called wrongly, so it did nothing")
    return facts


async def ask(
    question: str, pdf: Path | None, model: Model | str, toolsets: list[AbstractToolset]
) -> str:
    """Let the model answer with its tools, and add which tools were really called."""
    agent = Agent(model, instructions=INSTRUCTIONS, toolsets=toolsets, retries=2)
    if pdf:
        question += f"\n\n(The last PDF in this chat is {pdf.as_posix()})"
    limits = UsageLimits(tool_calls_limit=MAX_TOOL_CALLS)
    run = await agent.run(question, usage_limits=limits)
    parts = [part for message in run.all_messages() for part in message.parts]
    calls = [part.tool_name for part in parts if isinstance(part, ToolCallPart)]
    results = [part.model_response_str() for part in parts if isinstance(part, ToolReturnPart)]
    notes = f"_Tools used: {', '.join(calls) or 'none'}_"
    if facts := what_happened(parts):
        notes += "\n_What really happened:_\n" + "\n".join(
            f"• {html.escape(f, quote=False)}" for f in facts
        )
    if invented := invented_numbers(run.output, " ".join([question, *results])):
        notes += f"\n:warning: _Not from a tool, please check: {', '.join(invented)}_"
    return f"{to_slack(run.output)}\n\n{notes}"


def download_pdf(
    file: dict, folder: Path, token: str, client: httpx.Client | None = None
) -> Path | None:
    """Save a PDF that was shared in Slack. Returns None if the file is not a PDF."""
    url = file.get("url_private_download", "")
    host = urlsplit(url).hostname or ""
    if file.get("filetype") != "pdf" or not host.endswith(".slack.com"):
        return None
    get = client.get if client else httpx.get
    response = get(url, headers={"Authorization": f"Bearer {token}"}, timeout=60)
    if not response.is_success or not response.content.startswith(b"%PDF"):
        return None
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{re.sub(r'[^A-Za-z0-9]', '', file['id'])}.pdf"
    path.write_bytes(response.content)
    return path


@dataclass
class Alice:
    settings: Settings
    last_pdf: dict[str, Path] = field(default_factory=dict)
    seen: set[str] = field(default_factory=set)
    # A local model handles one question at a time
    busy: threading.Lock = field(default_factory=threading.Lock)

    def answer(self, question: str, pdf: Path | None) -> str:
        model = build_model(self.settings.llm_model, self.settings.ollama_base_url)
        toolsets = load_toolsets(self.settings.alice_mcp_file)
        return asyncio.run(ask(question, pdf, model, toolsets))

    def on_message(self, event: dict, say) -> None:
        """Handle one direct message. Slack may deliver the same message twice."""
        if event.get("bot_id") or event.get("subtype") not in (None, "file_share"):
            return
        if event["ts"] in self.seen:
            return
        self.seen.add(event["ts"])
        channel = event["channel"]
        for file in event.get("files", []):
            pdf = download_pdf(
                file, self.settings.inbox_dir, self.settings.slack_bot_token.get_secret_value()
            )
            if pdf is None:
                say("I can only read PDF files. Please send the quote as a PDF.")
                return
            self.last_pdf[channel] = pdf
        question = event.get("text") or "Please check this quote."
        say("I'm working on it. Reading a PDF takes me a few minutes.")
        with self.busy:
            try:
                pdf = self.last_pdf.get(channel)
                # One trace per question; the session groups a whole chat in Langfuse
                with traced("alice", session_id=channel, pdf=pdf.name if pdf else "-") as span:
                    reply = self.answer(question, pdf)
                    span.update(tools=reply.rsplit("_Tools used: ", 1)[-1].split("_")[0])
            except Exception:
                log.exception("could not answer")
                reply = FAILED
        say(reply)


def main() -> None:
    from slack_bolt import App
    from slack_bolt.adapter.socket_mode import SocketModeHandler

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = get_settings()
    if setup_tracing(settings):
        log.info("Tracing to Langfuse is on.")
    if missing := settings.missing("slack_bot_token", "slack_app_token"):
        sys.exit(f"not set in .env: {', '.join(missing)}")
    app = App(token=settings.slack_bot_token.get_secret_value())
    app.event("message")(Alice(settings).on_message)
    log.info("Alice is online. Write to her in Slack. Stop with Ctrl+C.")
    SocketModeHandler(app, settings.slack_app_token.get_secret_value()).start()


if __name__ == "__main__":
    main()
