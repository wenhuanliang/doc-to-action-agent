from fastapi.testclient import TestClient
from test_pipeline import SAMPLES, _vision_model

from doc_to_action import api
from doc_to_action.config import Settings, get_settings
from doc_to_action.pipeline import ProcessedDocument

KEY = {"X-API-Key": "test-key"}
PDF = (SAMPLES / "clean_digital.pdf").read_bytes()


def _client(tmp_path, monkeypatch, api_key="test-key"):
    settings = Settings(
        _env_file=None,
        api_key=api_key,
        inbox_dir=tmp_path / "inbox",
        tickets_dir=tmp_path / "tickets",
        outbox_file=tmp_path / "outbox.jsonl",
    )
    api.app.dependency_overrides[get_settings] = lambda: settings
    monkeypatch.setattr(api, "jobs", {})
    return TestClient(api.app)


def _upload(client, content=PDF, mode="check", headers=KEY):
    files = {"file": ("quote.pdf", content, "application/pdf")}
    return client.post("/webhook/document", files=files, data={"mode": mode}, headers=headers)


def test_health(tmp_path, monkeypatch):
    assert _client(tmp_path, monkeypatch).get("/health").json()["status"] == "ok"


def test_webhook_needs_the_right_key(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    assert _upload(client, headers={}).status_code == 401
    assert _upload(client, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/jobs/abc", headers={"X-API-Key": "wrong"}).status_code == 401


def test_the_example_key_is_refused(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch, api_key="change-me")
    assert _upload(client, headers={"X-API-Key": "change-me"}).status_code == 503


def test_only_pdfs_are_accepted(tmp_path, monkeypatch):
    response = _upload(_client(tmp_path, monkeypatch), content=b"<html>not a pdf</html>")
    assert response.status_code == 415
    assert not (tmp_path / "inbox").exists()


def test_a_checked_pdf_ends_as_a_done_job(tmp_path, monkeypatch):
    real_check = api.pipeline.check_document

    def check(pdf, settings):  # the real check, with a fake vision model
        return real_check(pdf, settings, _vision_model("250,00 €"))

    monkeypatch.setattr(api.pipeline, "check_document", check)
    client = _client(tmp_path, monkeypatch)

    queued = _upload(client)
    assert queued.status_code == 202
    job_id = queued.json()["id"]
    # TestClient runs background tasks before it returns, so the job is finished here
    job = client.get(f"/jobs/{job_id}", headers=KEY).json()
    assert job["status"] == "done", job
    assert job["result"]["document_number"] == "A-1"
    assert job["result"]["status"] == "accepted"
    assert job["result"]["actions_taken"] == []
    assert (tmp_path / "inbox" / f"job-{job_id}.pdf").read_bytes() == PDF


def test_process_mode_reports_the_actions(tmp_path, monkeypatch):
    real_check = api.pipeline.check_document

    def process(pdf, settings):
        result = real_check(pdf, settings, _vision_model("250,00 €"))
        report = api.pipeline.ActionReport(actions_taken=["created ticket T-1"], summary="ok")
        return ProcessedDocument(result=result, report=report)

    monkeypatch.setattr(api.pipeline, "process_document", process)
    client = _client(tmp_path, monkeypatch)
    job_id = _upload(client, mode="process").json()["id"]
    assert client.get(f"/jobs/{job_id}", headers=KEY).json()["result"]["actions_taken"] == [
        "created ticket T-1"
    ]


def test_a_failing_job_says_why(tmp_path, monkeypatch):
    def broken(pdf, settings):
        raise ConnectionError("Ollama is not running")

    monkeypatch.setattr(api.pipeline, "check_document", broken)
    client = _client(tmp_path, monkeypatch)
    job_id = _upload(client).json()["id"]
    job = client.get(f"/jobs/{job_id}", headers=KEY).json()
    assert job["status"] == "failed"
    assert job["error"] == "ConnectionError: Ollama is not running"


def test_unknown_job(tmp_path, monkeypatch):
    assert _client(tmp_path, monkeypatch).get("/jobs/nope", headers=KEY).status_code == 404
