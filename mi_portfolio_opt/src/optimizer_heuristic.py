"""
optimizer_heuristic.py

Improved heuristic:
 - computes per-asset risk-adjusted score using mean / (abs(CVaR)+eps)
 - greedy selection with local weight rebalancing
 - returns dict {"w": {asset:weight}, "z": {asset:0/1}, "selected": [...]} compatible with MILP solver output
"""
import numpy as np, pandas as pd

def sample_cvar(series, alpha=0.95):
    r = series.dropna().values
    if r.size == 0:
        return np.nan
    q = np.quantile(r, 1-alpha)
    tail = r[r <= q]
    return np.mean(tail) if tail.size > 0 else q

def greedy_select(returns_df, k=10, alpha=0.95, max_weight=0.3):
    assets = returns_df.columns.tolist()
    means = returns_df.mean(axis=0)
    cvars = returns_df.apply(lambda s: sample_cvar(s, alpha=alpha))
    score = means / (np.abs(cvars) + 1e-9)
    selected = score.nlargest(k).index.tolist()
    # assign equal weights, cap and renormalize
    w = {a: 0.0 for a in assets}
    base = 1.0 / len(selected)
    capped = {a: min(base, max_weight) for a in selected}
    total = sum(capped.values())
    if total == 0:
        # distribute evenly within cap
        for a in selected:
            capped[a] = max_weight
        total = sum(capped.values())
    for a in selected:
        w[a] = capped[a] / total
    z = {a: (1 if a in selected else 0) for a in assets}
    return {"w": w, "z": z, "selected": selected}
