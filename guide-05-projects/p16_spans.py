import functools
import time
import uuid

SPANS: list[dict] = []   # swap for an OpenTelemetry exporter in production


def span(step: str):
    """Record one pipeline step: input, output, latency and any error."""
    def wrap(fn):
        @functools.wraps(fn)
        def inner(*args, trace_id: str, **kwargs):
            rec = {"trace_id": trace_id, "span_id": uuid.uuid4().hex,
                   "step": step, "input": repr((args, kwargs))}
            t0 = time.perf_counter()
            try:
                out = fn(*args, **kwargs)
                rec["output"] = repr(out)
                return out
            except Exception as exc:
                rec["error"] = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                rec["latency_ms"] = round((time.perf_counter() - t0) * 1000)
                SPANS.append(rec)
        return inner
    return wrap
