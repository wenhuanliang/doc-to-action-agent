from fastapi.testclient import TestClient

from doc_to_action.api import app
from doc_to_action.config import Settings, get_settings

app.dependency_overrides[get_settings] = lambda: Settings(api_key="test-key")
client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_webhook_rejects_missing_key():
    assert client.post("/webhook/document", json={}).status_code == 401


def test_webhook_rejects_wrong_key():
    r = client.post("/webhook/document", json={}, headers={"X-API-Key": "wrong"})
    assert r.status_code == 401
