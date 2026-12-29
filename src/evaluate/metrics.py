"""
metrics.py
----------
Metrics for a series of daily returns.
"""

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def total_return(returns: pd.Series) -> float:
    """Compounded return, 0.10 = 10%."""
    return float((1 + returns).prod() - 1)


def annual_volatility(returns: pd.Series) -> float:
    """Annualized standard deviation."""
    return float(returns.std() * np.sqrt(TRADING_DAYS))


def sharpe_ratio(returns: pd.Series) -> float:
    """Annualized Sharpe with a zero risk-free rate."""
    std = returns.std()
    if not std > 0:
        return float("nan")
    return float(returns.mean() / std * np.sqrt(TRADING_DAYS))


def max_drawdown(returns: pd.Series) -> float:
    """Biggest drop from a previous peak, -0.25 = -25%."""
    equity = (1 + returns).cumprod()
    peak = equity.cummax().clip(lower=1.0)  # start counts as a peak
    return float((equity / peak - 1).min())


def summarize_returns(returns: pd.Series) -> dict:
    return {
        "total_return": total_return(returns),
        "annual_volatility": annual_volatility(returns),
        "sharpe": sharpe_ratio(returns),
        "max_drawdown": max_drawdown(returns),
    }
