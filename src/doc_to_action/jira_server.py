"""MCP server with read-only access to the Jira project.

Run with:  python -m doc_to_action.jira_server
"""

from typing import Literal

import anyio.to_thread
import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel

from doc_to_action.config import Settings, get_settings
from doc_to_action.tools.actions import IntegrationError, jira_auth, send_request

MAX_TICKETS = 15  # keeps the answer short enough for a small local model
FILTERS = {"open": " AND statusCategory != Done", "done": " AND statusCategory = Done", "all": ""}

server = MCPServer("jira", instructions="Looks up tickets in the team's Jira project.")


class Ticket(BaseModel):
    key: str
    summary: str
    status: str
    created: str
    url: str


def find_tickets(
    status: str, settings: Settings, client: httpx.Client | None = None
) -> list[Ticket]:
    if not settings.jira_configured:
        raise IntegrationError("Jira is not configured in .env")
    project = settings.jira_project_key
    response = send_request(
        "Jira",
        "GET",
        f"{settings.jira_url}/rest/api/3/search/jql",
        client,
        params={
            "jql": f'project = "{project}"{FILTERS[status]} ORDER BY created DESC',
            "fields": "summary,status,created",
            "maxResults": MAX_TICKETS,
        },
        auth=jira_auth(settings),
    )
    return [
        Ticket(
            key=issue["key"],
            summary=issue["fields"]["summary"],
            status=issue["fields"]["status"]["name"],
            created=issue["fields"]["created"][:10],
            url=f"{settings.jira_url}/browse/{issue['key']}",
        )
        for issue in response.json()["issues"]
    ]


@server.tool(annotations=ToolAnnotations(readOnlyHint=True))
async def list_tickets(status: Literal["open", "done", "all"] = "open") -> list[Ticket]:
    """List the newest tickets in Jira, at most 15. Use it for questions about tickets."""
    try:
        return await anyio.to_thread.run_sync(find_tickets, status, get_settings())
    except IntegrationError as error:
        raise ToolError(str(error)) from error


if __name__ == "__main__":
    server.run()
