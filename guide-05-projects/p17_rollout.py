import hashlib
import math

from scipy.stats import norm


def bucket(unit_id: str, salt: str, n_buckets: int = 10_000) -> int:
    """Same unit and salt, same bucket, in any process. Candidate if
    bucket < pct * 100, so raising pct only adds units."""
    digest = hashlib.sha256(f"{salt}:{unit_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % n_buckets


def non_inferior(x_new, n_new, x_old, n_old, margin, alpha=0.05):
    """One-sided: is the new rate at most `margin` below the old one?"""
    p_new, p_old = x_new / n_new, x_old / n_old
    se = math.sqrt(p_new * (1 - p_new) / n_new
                   + p_old * (1 - p_old) / n_old)
    lower = (p_new - p_old) - norm.ppf(1 - alpha) * se
    return bool(lower > -margin), round(float(lower), 4)
