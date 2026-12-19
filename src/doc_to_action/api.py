"""HTTP API: health check, extraction endpoint and an authenticated webhook for n8n."""

from fastapi import Depends, FastAPI, Header, HTTPException, status

from doc_to_action import __version__
from doc_to_action.config import Settings, get_settings

app = FastAPI(title="doc-to-action-agent", version=__version__)


def require_api_key(
    x_api_key: str | None = Header(default=None), settings: Settings = Depends(get_settings)
) -> None:
    if x_api_key != settings.api_key:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid API key")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/webhook/document", dependencies=[Depends(require_api_key)])
def document_webhook(payload: dict) -> dict:
    """TODO: download the document from payload['url'], extract, validate, act."""
    raise HTTPException(status_code=501, detail="not implemented yet")
