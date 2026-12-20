from functools import lru_cache
from pathlib import Path
from typing import ClassVar
from urllib.parse import urlsplit

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # An empty value in .env counts as "not set"
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    JIRA_FIELDS: ClassVar = ("jira_url", "jira_email", "jira_api_token", "jira_project_key")

    api_key: str = "change-me"
    llm_model: str = "ollama:qwen2.5:7b"
    # Reads page images; must support vision
    vision_model: str = "ollama:qwen2.5vl:7b"
    ollama_base_url: str = "http://localhost:11434/v1"
    review_threshold: float = 0.8

    # Optional integrations. Without them, tickets and messages are written to local files.
    slack_webhook_url: SecretStr | None = None
    jira_url: str | None = None
    jira_email: str | None = None
    jira_api_token: SecretStr | None = None
    jira_project_key: str | None = None
    jira_issue_type: str = "Task"

    # Optional tracing with Langfuse (EU cloud by default)
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    # LANGFUSE_HOST is the older name of the same setting
    langfuse_base_url: str = Field(
        "https://cloud.langfuse.com",
        validation_alias=AliasChoices("langfuse_base_url", "langfuse_host"),
    )

    # Alice, the Slack bot
    slack_bot_token: SecretStr | None = None
    slack_app_token: SecretStr | None = None
    alice_mcp_file: Path = Path("alice_mcp.json")
    inbox_dir: Path = Path("data/inbox")

    # Where the local fallbacks write their output
    tickets_dir: Path = Path("data/tickets")
    outbox_file: Path = Path("data/outbox.jsonl")

    @field_validator("jira_url")
    @classmethod
    def _site_only(cls, value: str | None) -> str | None:
        """Keep 'https://name.atlassian.net', also when a longer page address was pasted."""
        if value is None:
            return None
        parts = urlsplit(value.strip())
        if parts.scheme != "https" or not parts.hostname:
            raise ValueError("must look like https://your-name.atlassian.net")
        return f"https://{parts.hostname}"

    def missing(self, *fields: str) -> list[str]:
        """Names of the given settings that have no value, as they are written in .env."""
        return [name.upper() for name in fields if getattr(self, name) is None]

    @property
    def jira_configured(self) -> bool:
        return not self.missing(*self.JIRA_FIELDS)


@lru_cache
def get_settings() -> Settings:
    return Settings()
