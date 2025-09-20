"""
demo_synthetic.py

Quick run: generate synthetic prices, compute returns, run heuristic optimizer,
backtest and save report + equity plot.
"""
import os, matplotlib.pyplot as plt
from src.data_loader import generate_synthetic_prices, compute_returns
from src.optimizer_heuristic import greedy_select
from src.backtest import run_walkforward_backtest
from src.eval import performance_stats

def main():
    os.makedirs("outputs", exist_ok=True)
    prices = generate_synthetic_prices(n_assets=60, n_days=900, seed=123)
    universe = prices.columns.tolist()
    returns = run_walkforward_backtest(prices, universe, optimizer_func=greedy_select,
                                       lookback_days=252, rebalance='M', k=12, alpha=0.95, max_weight=0.25)
    stats = performance_stats(returns)
    print("Performance (synthetic):", stats)
    if not returns.empty:
        cum = (1 + returns).cumprod()
        plt.figure(figsize=(10,5))
        plt.plot(cum.index, cum.values)
        plt.title("Equity curve (synthetic demo)")
        plt.savefig("outputs/equity_synthetic.png")
        print("Saved outputs/equity_synthetic.png")

if __name__ == "__main__":
    main()
