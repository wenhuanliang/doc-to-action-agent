"""Turn a model setting such as 'ollama:qwen2.5:7b' into a Pydantic AI model."""

from pydantic_ai.models import Model
from pydantic_ai.models.ollama import OllamaModel
from pydantic_ai.providers.ollama import OllamaProvider


def build_model(name: str, ollama_base_url: str) -> Model | str:
    """'ollama:<name>' uses the local Ollama server; other names go to the hosted provider."""
    if name.startswith("ollama:"):
        provider = OllamaProvider(base_url=ollama_base_url)
        return OllamaModel(name.removeprefix("ollama:"), provider=provider)
    return name
