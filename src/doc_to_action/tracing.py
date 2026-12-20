"""Optional tracing with Langfuse.

With LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY in .env, every model call, tool call and
document is sent to Langfuse as a trace. Without them, nothing here does anything.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from pydantic_ai import Agent
from pydantic_ai.models.instrumented import InstrumentationSettings

from doc_to_action.config import Settings

_langfuse: Any = None  # the Langfuse client, once tracing is on


class _Span:
    """What `traced` yields: `update()` adds results to the trace, or does nothing."""

    def __init__(self, observation: Any = None) -> None:
        self._observation = observation

    def update(self, **metadata: Any) -> None:
        if self._observation is not None:
            self._observation.update(metadata={k: str(v) for k, v in metadata.items()})


def setup_tracing(settings: Settings) -> bool:
    """Turn tracing on if the keys are set. Returns whether it is on."""
    global _langfuse
    if _langfuse is not None:
        return True
    if settings.missing("langfuse_public_key", "langfuse_secret_key"):
        return False
    from langfuse import Langfuse

    _langfuse = Langfuse(
        public_key=settings.langfuse_public_key.get_secret_value(),
        secret_key=settings.langfuse_secret_key.get_secret_value(),
        base_url=settings.langfuse_base_url,
    )
    # Page images are large and add nothing to a trace, the text of the answers does
    Agent.instrument_all(InstrumentationSettings(include_binary_content=False))
    return True


@contextmanager
def traced(name: str, session_id: str | None = None, **metadata: Any) -> Iterator[_Span]:
    """Group everything that happens inside into one trace with this name."""
    if _langfuse is None:
        yield _Span()
        return
    from langfuse import propagate_attributes

    values = {k: str(v)[:200] for k, v in metadata.items()}  # Langfuse limit per value
    with (
        _langfuse.start_as_current_observation(name=name, metadata=values) as observation,
        propagate_attributes(trace_name=name, session_id=session_id, metadata=values),
    ):
        yield _Span(observation)


def flush() -> None:
    """Send what is still waiting. Short programs end before the background sender runs."""
    if _langfuse is not None:
        _langfuse.flush()
