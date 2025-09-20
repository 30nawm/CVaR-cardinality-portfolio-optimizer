"""
demo_real.py

Replace tickers with your desired universe. This script uses yfinance to download
adjusted close prices, then runs the full pipeline.

Requirements:
 - pip install yfinance scikit-learn (if not installed)
 - If you want exact MILP: install gurobipy or pulp
"""
from src.data_loader import load_yahoo_prices, compute_returns, reduce_scenarios_pca
from src.optimizer_milp import solve_cvar_cardinality
from src.optimizer_heuristic import greedy_select
from src.backtest import run_walkforward_backtest
from src.eval import performance_stats
import matplotlib.pyplot as plt, os

def main():
    os.makedirs("outputs", exist_ok=True)
    # example universe (replace with your list)
    tickers = ["AAPL","MSFT","AMZN","NVDA","GOOGL","META","TSLA","JPM","BAC","WMT","DIS","NFLX"]
    prices = load_yahoo_prices(tickers, start="2016-01-01")
    # optional scenario reduction (reduce heavy T to speed MILP)
    returns = compute_returns(prices)
    approx_returns, pca = reduce_scenarios_pca(returns, n_components=0.7)
    # Use heuristic to show pipeline if gurobi/pulp not available:
    def opt_func(window, **kwargs):
        try:
            # try MILP (more accurate)
            return solve_cvar_cardinality(window, **kwargs)
        except Exception:
            return greedy_select(window, **kwargs)

    port_rets = run_walkforward_backtest(prices, list(prices.columns), optimizer_func=opt_func,
                                         lookback_days=252, rebalance='M', k=8, alpha=0.95, max_weight=0.25)
    stats = performance_stats(port_rets)
    print("Performance (real data):", stats)
    if not port_rets.empty:
        cum = (1 + port_rets).cumprod()
        plt.figure(figsize=(10,5)); plt.plot(cum.index, cum.values)
        plt.title("Equity curve (real demo)")
        plt.savefig("outputs/equity_real.png")
        print("Saved outputs/equity_real.png")

if __name__ == "__main__":
    main()
