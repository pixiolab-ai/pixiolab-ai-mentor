import os
from uuid import UUID

import psycopg
from fastapi import Depends, FastAPI, HTTPException
from prometheus_client import CollectorRegistry, make_asgi_app
from prometheus_client.core import GaugeMetricFamily
from prometheus_client.multiprocess import MultiProcessCollector
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from app.auth import current_user
from app.config import DATABASE_URL
from app.queue.worker import run_job

MAX_QUEUE = int(os.getenv("MAX_QUEUE_DEPTH", "500"))


def waiting_jobs() -> int:
    """Count rows, not the Redis list: workers take delayed jobs out of it."""
    with psycopg.connect(DATABASE_URL) as conn:
        return conn.execute("SELECT count(*) FROM jobs"
                            " WHERE status = 'queued'").fetchone()[0]


class QueueDepth:  # asked by Prometheus at every scrape
    def collect(self):
        yield GaugeMetricFamily("llm_queue_depth", "Jobs waiting",
                                value=waiting_jobs())


registry = CollectorRegistry()
registry.register(QueueDepth())
if os.getenv("PROMETHEUS_MULTIPROC_DIR"):  # the workers' counters, too
    MultiProcessCollector(registry)
api = FastAPI()
api.mount("/metrics", make_asgi_app(registry=registry))


class GenerateRequest(BaseModel):  # bounded: cost is set by the client
    prompt: str = Field(min_length=1, max_length=20_000)
    max_tokens: int = Field(default=2048, ge=1, le=4096)


def enqueue(owner_id: str, kind: str, payload: dict) -> dict:
    if waiting_jobs() >= MAX_QUEUE:  # refuse before the wait gets too long
        raise HTTPException(503, "Busy, try again shortly",
                            headers={"Retry-After": "30"})
    with psycopg.connect(DATABASE_URL) as conn:
        job_id = conn.execute(
            "INSERT INTO jobs (owner_id, kind, payload)"
            " VALUES (%s, %s, %s) RETURNING id",
            (owner_id, kind, Jsonb(payload))).fetchone()[0]
    run_job.delay(str(job_id))  # after the commit, so the row exists
    return {"job_id": str(job_id), "status_url": f"/jobs/{job_id}"}


@api.post("/jobs", status_code=202)
def create_job(req: GenerateRequest, user: dict = Depends(current_user)):
    return enqueue(user["id"], "generate", req.model_dump())


@api.get("/jobs/{job_id}")
def get_job(job_id: UUID, user: dict = Depends(current_user)):
    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute(
            "SELECT status, result, error FROM jobs"
            " WHERE id = %s AND owner_id = %s",
            (job_id, user["id"])).fetchone()
    if row is None:  # unknown, or someone else's: same answer
        raise HTTPException(404, "No such job")
    return dict(zip(("status", "result", "error"), row))


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4_000)


@api.post("/ask", status_code=202)
def ask(body: AskRequest, user: dict = Depends(current_user)):
    # Groups come from the verified token, captured right now. Nothing
    # the client sends can change them.
    return enqueue(user["id"], "ask",
                   {"question": body.question, "groups": user["groups"]})
