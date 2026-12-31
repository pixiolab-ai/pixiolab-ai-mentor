import time
from dataclasses import dataclass, field

@dataclass
class Breaker:
    """One per provider+model: closed -> open -> half_open -> closed.
    In-process: with several replicas, keep this state in Redis."""
    error_rate: float = 0.5      # trip when this share of recent calls fail
    min_calls: int = 20          # ...but never on a tiny sample
    window_s: float = 15.0       # short, so it trips within seconds
    cooldown_s: float = 30.0
    state: str = "closed"
    changed_at: float = 0.0
    calls: list[tuple[float, bool]] = field(default_factory=list)

    def allow(self) -> bool:
        now = time.monotonic()
        if self.state == "closed":
            return True
        if now - self.changed_at >= self.cooldown_s:  # open, or lost probe
            self.state, self.changed_at = "half_open", now
            return True                               # exactly one probe
        return False

    def record(self, ok: bool) -> None:
        now = time.monotonic()
        if self.state == "half_open":
            self.state = "closed" if ok else "open"
            self.changed_at, self.calls = now, []
            return
        self.calls = [(t, o) for t, o in self.calls if now - t < self.window_s]
        self.calls.append((now, ok))
        fails = sum(1 for _, o in self.calls if not o)
        if (len(self.calls) >= self.min_calls
                and fails / len(self.calls) >= self.error_rate):
            self.state, self.changed_at = "open", now
