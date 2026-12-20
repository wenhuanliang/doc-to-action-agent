"""HTTP API for n8n and other workflow tools.

Start with:  python -m uvicorn doc_to_action.api:app --port 8000

POST /webhook/document takes a PDF and answers at once with a job id, because reading a
quote with a local model takes minutes. GET /jobs/{id} tells whether the job is done.
Jobs live in memory, so they are gone when the server restarts.
"""

import secrets
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from fastapi import BackgroundTasks, Depends, FastAPI, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel

from doc_to_action import __version__, pipeline
from doc_to_action.config import Settings, get_settings
from doc_to_action.pipeline import CheckedQuote
from doc_to_action.tracing import flush, setup_tracing

MAX_PDF_BYTES = 20 * 1024 * 1024


@asynccontextmanager
async def lifespan(_: FastAPI):
    setup_tracing(get_settings())
    yield
    flush()


app = FastAPI(title="doc-to-action-agent", version=__version__, lifespan=lifespan)


class JobStatus(StrEnum):
    queued = "queued"
    running = "running"
    done = "done"
    failed = "failed"


class Job(BaseModel):
    id: str
    file_name: str
    mode: Literal["check", "process"]
    status: JobStatus = JobStatus.queued
    created: datetime
    result: CheckedQuote | None = None
    error: str | None = None


jobs: dict[str, Job] = {}
_one_at_a_time = threading.Lock()  # one local model cannot read two quotes at once


def require_api_key(
    x_api_key: str | None = Header(default=None), settings: Settings = Depends(get_settings)
) -> None:
    if settings.api_key in ("", "change-me"):
        raise HTTPException(503, "Set a real API_KEY in .env first")
    if x_api_key is None or not secrets.compare_digest(x_api_key, settings.api_key):
        raise HTTPException(401, "invalid API key")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/webhook/document", status_code=202, dependencies=[Depends(require_api_key)])
async def document_webhook(
    background: BackgroundTasks,
    file: UploadFile,
    mode: Literal["check", "process"] = Form("check"),
    settings: Settings = Depends(get_settings),
) -> Job:
    """Queue a PDF. mode=check only reads and checks it; mode=process also lets the agent
    create the ticket and send the notification."""
    content = await file.read(MAX_PDF_BYTES + 1)
    if len(content) > MAX_PDF_BYTES:
        raise HTTPException(413, "PDF is larger than 20 MB")
    if not content.startswith(b"%PDF"):
        raise HTTPException(415, "only PDF files are accepted")
    job = Job(
        id=uuid.uuid4().hex[:12],
        file_name=file.filename or "upload.pdf",
        mode=mode,
        created=datetime.now(UTC),
    )
    settings.inbox_dir.mkdir(parents=True, exist_ok=True)
    pdf = settings.inbox_dir / f"job-{job.id}.pdf"  # our own name, never the uploaded one
    pdf.write_bytes(content)
    jobs[job.id] = job
    background.add_task(run_job, job, pdf, settings)
    return job


@app.get("/jobs/{job_id}", dependencies=[Depends(require_api_key)])
def get_job(job_id: str) -> Job:
    if job_id not in jobs:
        raise HTTPException(404, "no such job (jobs are lost when the server restarts)")
    return jobs[job_id]


def run_job(job: Job, pdf, settings: Settings) -> None:
    """Runs in FastAPI's thread pool after the answer was sent."""
    with _one_at_a_time:
        job.status = JobStatus.running
        try:
            if job.mode == "process":
                processed = pipeline.process_document(pdf, settings)
                job.result = CheckedQuote.from_result(
                    processed.result, processed.report.actions_taken
                )
            else:
                job.result = CheckedQuote.from_result(pipeline.check_document(pdf, settings), [])
            job.status = JobStatus.done
        except Exception as error:  # the job must end, whatever went wrong
            job.error = f"{type(error).__name__}: {error}"[:500]
            job.status = JobStatus.failed
