# Mixed-Integer Portfolio Optimization

This project demonstrates a **cutting-edge portfolio optimizer** using Mixed-Integer Programming (MIP).
It:
- Fetches **real market data** from Yahoo Finance (`yfinance`) or uses **synthetic data**.
- Solves for **optimal asset allocation** with realistic constraints:
  - Cardinality limit (max number of assets)
  - Sector exposure bounds
  - Turnover control (limits changes between periods)
  - Transaction cost approximation
- Evaluates out-of-sample performance and plots an equity curve.

## How to run
```bash
pip install -r requirements.txt
python demo.py --tickers AAPL MSFT GOOG AMZN META --period 2y --cardinality 3
