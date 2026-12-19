from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    api_key: str = "change-me"
    llm_model: str = "ollama:qwen2.5:7b"
    ollama_base_url: str = "http://localhost:11434/v1"
    review_threshold: float = 0.8
    # Where the local action backends write their output
    tickets_dir: Path = Path("data/tickets")
    outbox_file: Path = Path("data/outbox.jsonl")


@lru_cache
def get_settings() -> Settings:
    return Settings()
