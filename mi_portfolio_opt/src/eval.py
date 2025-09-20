"""
eval.py

Performance metrics and helpers.
"""
import numpy as np, pandas as pd

def performance_stats(returns, risk_free=0.0, annualize_factor=252):
    if returns.empty:
        return {}
    mean_daily = returns.mean()
    std_daily = returns.std()
    ann_return = (1 + mean_daily) ** annualize_factor - 1
    ann_vol = std_daily * np.sqrt(annualize_factor)
    sharpe = (ann_return - risk_free) / ann_vol if ann_vol != 0 else np.nan
    cum = (1 + returns).cumprod()
    peak = cum.cummax()
    drawdown = (cum - peak) / peak
    max_drawdown = drawdown.min()
    total_return = cum.iloc[-1] - 1
    # turnover: not tracked here (backtest should output)
    return {"ann_return": ann_return, "ann_vol": ann_vol, "sharpe": sharpe, "max_drawdown": max_drawdown, "total_return": total_return}
