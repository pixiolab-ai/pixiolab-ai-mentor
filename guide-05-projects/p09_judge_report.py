import random
from sklearn.metrics import cohen_kappa_score, confusion_matrix

def judge_report(human: list[int], judge: list[int]) -> dict:
    """1 = pass, 0 = fail. Human labels are the reference."""
    tn, fp, fn, tp = confusion_matrix(human, judge, labels=[0, 1]).ravel()
    return {"n": len(human), "human_fails": int(tn + fp),
            "tpr": tp / (tp + fn),       # passes what humans pass
            "tnr": tn / (tn + fp),       # fails what humans fail
            "kappa": cohen_kappa_score(human, judge)}

def bootstrap_ci(human, judge, metric, n_boot=2000, seed=0):
    """95% CI for any report field, resampling items with replacement."""
    rng, n, vals = random.Random(seed), len(human), []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        h, j = [human[i] for i in idx], [judge[i] for i in idx]
        if 0 < sum(h) < n:               # need both classes present
            vals.append(judge_report(h, j)[metric])
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]

def corrected_pass_rate(observed: float, tpr: float, tnr: float) -> float:
    """Rogan-Gladen: estimate the true pass rate from the judge's rate."""
    if tpr + tnr <= 1:
        raise ValueError("judge is no better than chance")
    est = (observed + tnr - 1) / (tpr + tnr - 1)
    return min(1.0, max(0.0, est))
