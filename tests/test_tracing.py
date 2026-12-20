import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import SecretStr
from pydantic_ai import Agent
from test_pipeline import _vision_model

from doc_to_action import tracing
from doc_to_action.config import Settings
from doc_to_action.pipeline import check_document

SAMPLES = Path(__file__).parents[1] / "evals" / "samples"


@pytest.fixture
def fake_langfuse(monkeypatch):
    """Record what would go to Langfuse, without the package or a network."""
    sent: dict = {"observations": [], "attributes": [], "instrumented": []}

    class Observation:
        def __init__(self, name, metadata):
            self.record = {"name": name, "metadata": dict(metadata)}
            sent["observations"].append(self.record)

        def update(self, metadata):
            self.record["metadata"].update(metadata)

    class Langfuse:
        def __init__(self, **options):
            sent["options"] = options

        @contextmanager
        def start_as_current_observation(self, name, metadata):
            yield Observation(name, metadata)

        def flush(self):
            sent["flushed"] = True

    @contextmanager
    def propagate_attributes(**attributes):
        sent["attributes"].append(attributes)
        yield

    module = SimpleNamespace(Langfuse=Langfuse, propagate_attributes=propagate_attributes)
    monkeypatch.setitem(sys.modules, "langfuse", module)
    monkeypatch.setattr(tracing, "_langfuse", None)
    monkeypatch.setattr(Agent, "instrument_all", sent["instrumented"].append)
    return sent


def _settings(**values) -> Settings:
    return Settings(_env_file=None, **values)


def test_without_keys_nothing_happens(fake_langfuse):
    assert not tracing.setup_tracing(_settings())
    with tracing.traced("anything", pdf="a.pdf") as span:
        span.update(status="accepted")
    tracing.flush()
    assert fake_langfuse["observations"] == fake_langfuse["instrumented"] == []


def test_keys_turn_on_tracing_without_page_images(fake_langfuse):
    keys = {"langfuse_public_key": SecretStr("pk-lf-1"), "langfuse_secret_key": "sk-lf-1"}
    assert tracing.setup_tracing(_settings(**keys))
    assert fake_langfuse["options"] == {
        "public_key": "pk-lf-1",
        "secret_key": "sk-lf-1",
        "base_url": "https://cloud.langfuse.com",
    }
    assert fake_langfuse["instrumented"][0].include_binary_content is False
    tracing.flush()
    assert fake_langfuse["flushed"]


def test_langfuse_host_is_accepted(tmp_path):
    env = tmp_path / ".env"
    env.write_text("LANGFUSE_HOST=https://us.cloud.langfuse.com\n", encoding="utf-8")
    assert Settings(_env_file=env).langfuse_base_url == "https://us.cloud.langfuse.com"


def test_a_checked_document_carries_its_result(fake_langfuse):
    tracing.setup_tracing(_settings(langfuse_public_key="pk", langfuse_secret_key="sk"))
    result = check_document(SAMPLES / "clean_digital.pdf", _settings(), _vision_model("250,00 €"))
    assert fake_langfuse["observations"] == [
        {
            "name": "check_document",
            "metadata": {
                "pdf": "clean_digital.pdf",
                "document_number": "A-1",
                "status": "accepted",
                "confidence": str(result.confidence),
                "issues": "0",
            },
        }
    ]
    assert fake_langfuse["attributes"][0]["trace_name"] == "check_document"


def test_long_values_are_cut_to_the_langfuse_limit(fake_langfuse):
    tracing.setup_tracing(_settings(langfuse_public_key="pk", langfuse_secret_key="sk"))
    with tracing.traced("alice", session_id="D1", question="x" * 500):
        pass
    attributes = fake_langfuse["attributes"][0]
    assert attributes["session_id"] == "D1"
    assert len(attributes["metadata"]["question"]) == 200
