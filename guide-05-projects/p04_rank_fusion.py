from collections import defaultdict

def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal rank fusion: uses ranks only, never raw scores."""
    fused: dict[str, float] = defaultdict(float)
    for ranked_ids in rankings:
        for rank, chunk_id in enumerate(ranked_ids, start=1):
            fused[chunk_id] += 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda kv: kv[1], reverse=True)

def linear_fusion(dense: dict[str, float], sparse: dict[str, float],
                  alpha: float = 0.7) -> list[tuple[str, float]]:
    """Weighted score fusion: min-max normalize each list, then blend."""
    def norm(scores: dict[str, float]) -> dict[str, float]:
        lo, hi = min(scores.values()), max(scores.values())
        return {c: (s - lo) / (hi - lo) if hi > lo else 1.0
                for c, s in scores.items()}
    d, s = norm(dense), norm(sparse)
    blended = {c: alpha * d.get(c, 0.0) + (1 - alpha) * s.get(c, 0.0)
               for c in d.keys() | s.keys()}
    return sorted(blended.items(), key=lambda kv: kv[1], reverse=True)
