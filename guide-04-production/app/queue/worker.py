import logging

import psycopg
from psycopg.types.json import Jsonb

from app.config import DATABASE_URL
from app.cost.tracking import tracked_generate
from app.jobs.celery_app import app
from app.llm.client import LLMUnavailable, provider_failed
from app.llm.text import NoText
from app.queue.limiter import wait_needed

log = logging.getLogger("queue")
HANDLERS = {}  # job kind -> function(owner_id, payload) -> result dict
# Nobody holds a connection open for a queued job, so long answers may
# take their time. Together this stays below the 10-minute task limit.
PATIENT = {"attempt_timeout_s": 120.0, "budget_s": 240.0}


def handler(kind: str):
    def register(fn):
        HANDLERS[kind] = fn
        return fn
    return register


@handler("generate")
def handle_generate(owner_id: str, payload: dict) -> dict:
    r = tracked_generate(owner_id, "generate",
                         [{"role": "user", "content": payload["prompt"]}],
                         max_tokens=payload["max_tokens"], **PATIENT)
    return {"text": r.text, "model": r.model, "fallback": r.fallback}


# At-least-once delivery: let exactly one worker in. The lease (11 min)
# outlives the hard time limit (10 min), so an older "running" row
# belongs to a worker that died.
CLAIM = """
UPDATE jobs SET status = 'running', attempts = attempts + 1,
                updated_at = now()
 WHERE id = %s
   AND (status = 'queued' OR (status = 'running'
        AND updated_at < now() - interval '11 minutes'
        AND created_at > now() - interval '2 hours'))
RETURNING owner_id, kind, payload
"""


def set_job(job_id: str, status: str, result=None, error=None) -> None:
    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute(
            "UPDATE jobs SET status = %s, result = %s, error = %s,"
            " updated_at = now() WHERE id = %s",
            (status, Jsonb(result) if result else None, error, job_id))


def job_status(job_id: str) -> str | None:
    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute("SELECT status FROM jobs WHERE id = %s",
                           (job_id,)).fetchone()
    return row[0] if row else None


@app.task(name="llm.run_job", bind=True, max_retries=5,
          autoretry_for=(psycopg.OperationalError,), retry_backoff=10)
def run_job(self, job_id: str) -> None:
    again = {"args": (job_id,), "retries": self.request.retries}
    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute(CLAIM, (job_id,)).fetchone()
    if row is None:  # finished, or another worker holds the lease
        if job_status(job_id) == "running":  # check again until it ends
            run_job.apply_async(countdown=60, **again)
        return
    owner_id, kind, payload = row
    # Rough input estimate: ~4 characters a token, plus retrieved context.
    wait = wait_needed(len(str(payload)) // 4 + 2_000)
    if wait:  # over the shared limit: requeue without counting a retry
        set_job(job_id, "queued")
        run_job.apply_async(countdown=wait, **again)
        return
    try:
        result = HANDLERS[kind](owner_id, payload)
    except psycopg.OperationalError:  # our database: Celery tries again
        last = self.request.retries >= self.max_retries
        set_job(job_id, "failed" if last else "queued",
                error="database unavailable" if last else None)
        raise
    except Exception as exc:
        down = isinstance(exc, LLMUnavailable) or provider_failed(exc)
        if down and self.request.retries < self.max_retries:
            set_job(job_id, "queued")     # a provider is down: retry later
            asked = getattr(exc, "retry_after", None)
            delay = asked or 30 * 2 ** self.request.retries
            raise self.retry(countdown=min(delay, 600))  # < visibility
        log.exception("job %s failed", job_id)  # details stay in the log
        reason = ("model providers unavailable" if down else
                  f"no answer: {exc.reason}" if isinstance(exc, NoText)
                  else "internal error")
        set_job(job_id, "failed", error=reason)
        return
    set_job(job_id, "done", result=result)


# A message can get lost: Redis restarts, or the API stops between its
# two steps. Beat runs this every 10 minutes. A second message for a job
# does no harm, because only one worker can claim it. A job that kills
# its worker every time would run forever, so it gets two hours.
LOST = """
UPDATE jobs SET updated_at = now(),
  status = CASE WHEN status = 'running'
                 AND created_at < now() - interval '2 hours'
                THEN 'failed' ELSE 'queued' END,
  error = CASE WHEN status = 'running'
                AND created_at < now() - interval '2 hours'
               THEN 'gave up after 2 hours' END
 WHERE status IN ('queued', 'running')
   AND updated_at < now() - interval '15 minutes'
RETURNING id, status
"""


@app.task(name="queue.requeue_lost")
def requeue_lost() -> int:
    with psycopg.connect(DATABASE_URL) as conn:
        rows = conn.execute(LOST).fetchall()
    for job_id, status in rows:
        if status == "queued":
            run_job.delay(str(job_id))
    return len(rows)
