"""
data_loader.py

Provides:
 - synthetic price generator for offline testing
 - Yahoo Finance loader (yfinance) for real data
 - returns computation and scenario reduction via PCA

Usage:
  from src.data_loader import load_yahoo_prices, generate_synthetic_prices, compute_returns, reduce_scenarios_pca
"""
import numpy as np
import pandas as pd

def generate_synthetic_prices(n_assets=50, n_days=800, seed=42, start_price=100.0):
    """
    Fast vectorized geometric-return synthetic price generator.
    Designed to produce realistic variation in mu and sigma across assets.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp.today(), periods=n_days)
    mu_annual = rng.normal(0.06, 0.03, size=n_assets)
    vol_annual = rng.uniform(0.12, 0.45, size=n_assets)
    dt = 1/252.0
    # vectorized increment generation
    eps = rng.normal(size=(n_days, n_assets))
    drifts = (mu_annual * dt).reshape(1, n_assets)
    sigs = (vol_annual * np.sqrt(dt)).reshape(1, n_assets)
    returns = drifts + sigs * eps
    prices = start_price * np.exp(np.cumsum(returns, axis=0))
    cols = [f"AST{i:03d}" for i in range(n_assets)]
    return pd.DataFrame(prices, index=dates, columns=cols)

def compute_returns(price_df, kind='simple'):
    """
    Compute daily returns. 'simple' -> pct_change, 'log' -> log returns.
    Drops NA.
    """
    if kind == 'log':
        r = np.log(price_df).diff().dropna()
    else:
        r = price_df.pct_change().dropna()
    return r

def load_yahoo_prices(tickers, start, end=None, adjusted=True):
    """
    Fetch prices using yfinance. Minimal wrapper.
    Note: install yfinance and ensure internet connection.
    """
    import yfinance as yf
    if isinstance(tickers, str):
        tickers = [tickers]
    df = yf.download(tickers, start=start, end=end, progress=False)['Adj Close']
    if isinstance(df, pd.Series):
        df = df.to_frame()
    return df.dropna(axis=1, how='all')

def reduce_scenarios_pca(returns_df, n_components=0.5, center=True):
    """
    Scenario reduction using PCA: keep either float fraction (0<x<1) of variance or int components.
    Returns: projected_returns (T x k) which can be used as scenario matrix.
    This reduces number of u_t variables in MILP dramatically.
    """
    from sklearn.decomposition import PCA
    X = returns_df.values
    if center:
        X = X - X.mean(axis=0, keepdims=True)
    if 0 < n_components < 1:
        pca = PCA(n_components=n_components)
    else:
        pca = PCA(n_components=int(n_components))
    transformed = pca.fit_transform(X)  # T x k
    # Map back to approximate scenario returns by inverse_transform if needed
    approx = pca.inverse_transform(transformed)
    approx_df = pd.DataFrame(approx, index=returns_df.index, columns=returns_df.columns)
    return approx_df, pca
