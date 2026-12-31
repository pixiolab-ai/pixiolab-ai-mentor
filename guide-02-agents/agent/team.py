import asyncio
from typing import Literal

from pydantic import BaseModel

class Delegation(BaseModel):
    worker: Literal["researcher", "analyst", "support"]
    brief: str                   # self-contained: goal, context, limits
    expected_output: str         # a format the synthesizer can merge

class SupervisorDecision(BaseModel):
    delegations: list[Delegation]

async def run_team(task, supervise, workers, synthesize, retries=1,
                   timeout_s=300):
    decision = await supervise(task)          # -> SupervisorDecision
    pending, done = list(decision.delegations), []
    for _ in range(retries + 1):
        outs = await asyncio.gather(
            *(asyncio.wait_for(
                workers[d.worker](d.brief, d.expected_output), timeout_s)
              for d in pending),
            return_exceptions=True)           # one failure keeps the rest
        failed = []
        for d, out in zip(pending, outs):
            if isinstance(out, BaseException):    # name only (Chapter 02)
                failed.append(d.model_copy(update={
                    "brief": f"{d.brief}\n\nThe last try failed: "
                             f"{type(out).__name__}"}))
            else:
                done.append({"worker": d.worker, "output": out})
        pending = failed
        if not pending:
            break
    missing = [d.model_dump() for d in pending]    # worker and brief
    return await synthesize(task, done, missing)
