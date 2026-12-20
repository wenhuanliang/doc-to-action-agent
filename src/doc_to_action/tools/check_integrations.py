"""Send one test message to Slack and create one test issue in Jira.

Run it after filling in .env:  python -m doc_to_action.tools.check_integrations

Only configured services are contacted. Secret values are never printed.
"""

import sys
from collections.abc import Callable

import httpx

from doc_to_action.config import Settings, get_settings
from doc_to_action.tools.actions import (
    IntegrationError,
    check_jira_login,
    create_jira_issue,
    notify,
)


def _check(name: str, missing: list[str], call: Callable[[], str]) -> bool:
    """Print one result line. Return False only if a configured service failed."""
    if missing:
        print(f"{name}: skipped, not set in .env: {', '.join(missing)}")
        return True
    try:
        print(f"{name}: OK, {call()}")
    except IntegrationError as error:
        print(f"{name}: FAILED, {error}")
        return False
    return True


def check(settings: Settings, client: httpx.Client | None = None) -> bool:
    def slack() -> str:
        notify("test", "doc-to-action-agent can post to this channel.", settings, client)
        return "test message sent"

    def jira() -> str:
        check_jira_login(settings, client)
        issue = create_jira_issue(
            "Test issue from doc-to-action-agent",
            ["The connection works. This issue can be deleted."],
            settings,
            client,
        )
        return f"test issue created: {issue['url']}"

    slack_ok = _check("Slack", settings.missing("slack_webhook_url"), slack)
    jira_ok = _check("Jira", settings.missing(*Settings.JIRA_FIELDS), jira)
    return slack_ok and jira_ok


if __name__ == "__main__":
    sys.exit(0 if check(get_settings()) else 1)
