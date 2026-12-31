from scipy.stats import binomtest

def gate(base: dict[str, bool], cand: dict[str, bool], critical: set[str],
         alpha: float = 0.05, min_net: int = 3) -> tuple[str, dict]:
    # A case without a new result counts as broken, never as skipped.
    broke = sorted(i for i in base if base[i] and not cand.get(i))
    fixed = sorted(i for i in base if not base[i] and cand.get(i))
    b, c = len(broke), len(fixed)
    p = 1.0
    if b + c:  # exact McNemar: each flip is a coin toss under "no change"
        p = binomtest(b, b + c, 0.5, alternative="greater").pvalue
    report = {"broke": broke, "fixed": fixed, "p_value": round(p, 4)}
    if set(broke) & critical:
        return "fail", report   # critical cases may never regress
    if b - c >= min_net and p < alpha:
        return "fail", report   # a regression, not noise
    if b > c:
        return "warn", report   # worse, but within noise: read the cases
    return "pass", report
