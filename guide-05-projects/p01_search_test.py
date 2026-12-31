import random

def covers(chunk: dict, span: dict) -> bool:
    """A chunk counts if it overlaps a gold span in the same document."""
    return (chunk["doc_id"] == span["doc_id"]
            and chunk["start"] < span["end"] and span["start"] < chunk["end"])

def recall_at_k(ranked: list[dict], gold: list[dict], k: int = 10) -> float:
    """Share of gold spans touched by the top-k chunks."""
    found = sum(any(covers(c, s) for c in ranked[:k]) for s in gold)
    return found / len(gold)

def paired_bootstrap(base: list[float], new: list[float],
                     n_boot: int = 10_000, seed: int = 7):
    """Mean of (new - base) over the same queries, with a 95% interval."""
    rng = random.Random(seed)
    diffs = [b - a for a, b in zip(base, new)]
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs)
                   for _ in range(n_boot))
    mean = sum(diffs) / len(diffs)
    return mean, means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]
