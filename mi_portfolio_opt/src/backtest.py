"""
backtest.py

Functions:
 - run_walkforward_backtest: performs rolling walk-forward optimization + monthly rebalancing
 - supports optimizer_func which accepts returns_df and returns {'w':..., 'z':...}
"""
import pandas as pd
import numpy as np

def run_walkforward_backtest(price_df, universe, optimizer_func,
                             lookback_days=252, rebalance='M', k=10, alpha=0.95,
                             mu_target=None, max_weight=0.3, fee_rate=0.0005, min_history=60):
    """
    price_df: DataFrame indexed by date with Adj Close prices for tickers
    optimizer_func: function(returns_window, **kwargs) -> {'w':..., 'z':...}
    Returns: daily portfolio returns (Series)
    """
    ret = price_df[universe].pct_change().dropna()
    if ret.empty:
        return pd.Series(dtype=float)
    rebalance_dates = ret.resample(rebalance).first().index
    portfolio_returns = []
    w_prev = None

    for i in range(len(rebalance_dates)-1):
        reb_date = rebalance_dates[i]
        next_date = rebalance_dates[i+1]
        window_end = reb_date - pd.Timedelta(days=1)
        window_start = window_end - pd.Timedelta(days=lookback_days)
        window = ret.loc[window_start:window_end].dropna()
        if window.shape[0] < min_history:
            continue
        sol = optimizer_func(window, k=k, alpha=alpha, mu_target=mu_target, max_weight=max_weight)
        # ensure ordering
        w_vec = np.array([sol['w'].get(t, 0.0) for t in universe], dtype=float)
        # apply to period
        period = ret.loc[reb_date: next_date - pd.Timedelta(days=1)]
        if period.empty:
            continue
        daily_port = period.dot(w_vec)
        # first-day transaction cost due to turnover
        if w_prev is not None:
            turnover = np.sum(np.abs(w_vec - w_prev))
            first_day = daily_port.index[0]
            daily_port.loc[first_day] = daily_port.loc[first_day] - turnover * fee_rate
        w_prev = w_vec
        portfolio_returns.append(daily_port)
    if not portfolio_returns:
        return pd.Series(dtype=float)
    all_returns = pd.concat(portfolio_returns).sort_index()
    return all_returns
