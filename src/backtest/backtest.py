"""
backtest.py
-----------
Long-only backtest on daily prices for one stock.

Signals come from the close and fill at the next day's open. It's all in or
all cash, no shorting or leverage. cost_bps is charged on every buy and sell
(1 bp = 0.01%). An open position is valued at the last close.

Usage:
    result = run_backtest(df, ma_crossover_signals(df))
    result.summary
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.evaluate.metrics import summarize_returns


@dataclass
class BacktestResult:
    daily: pd.DataFrame    # position, returns and balance per day
    trades: pd.DataFrame   # returns are after costs
    summary: pd.DataFrame  # strategy vs buy and hold


def run_backtest(df: pd.DataFrame,
                 signals: pd.Series,
                 cost_bps: float = 10.0,
                 initial_capital: float = 10_000.0) -> BacktestResult:
    """
    Run the signals on df and compare with buy and hold over the same days.

    Args:
        df (pd.DataFrame): Daily prices with Date, Open and Close, oldest first.
        signals (pd.Series): 1 buy, -1 sell, 0 hold, NaN during warm-up. Same index as df.
        cost_bps (float): Cost per buy and per sell, in basis points.
        initial_capital (float): Starting balance.

    Returns:
        BacktestResult: daily, trades and summary tables.
    """
    _check_inputs(df, signals, cost_bps)

    first = signals.first_valid_index()
    prices = df.loc[first:, ["Date", "Open", "Close"]].reset_index(drop=True)
    signals = signals.loc[first:].reset_index(drop=True)

    # position after each open = last buy/sell signal up to the day before
    position = (signals.replace(0, np.nan).ffill().shift(1) == 1).astype(int)
    always_in = pd.Series(1, index=prices.index)
    always_in.iloc[0] = 0

    cost = cost_bps / 10_000
    daily = prices.copy()
    daily["signal"] = signals
    daily["position"] = position
    daily["strategy_return"] = _daily_returns(prices, position, cost)
    daily["hold_return"] = _daily_returns(prices, always_in, cost)
    daily["strategy_balance"] = initial_capital * (1 + daily["strategy_return"]).cumprod()
    daily["hold_balance"] = initial_capital * (1 + daily["hold_return"]).cumprod()

    trades = _list_trades(prices, position, cost)
    return BacktestResult(daily, trades, _summarize(daily, trades))


def _check_inputs(df: pd.DataFrame, signals: pd.Series, cost_bps: float) -> None:
    missing = {"Date", "Open", "Close"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if not (df["Date"].is_monotonic_increasing and df["Date"].is_unique):
        raise ValueError("Dates must be in order, with no duplicates.")
    days = df["Date"].dt.normalize()
    if (days.diff().dt.days > 7).any():
        raise ValueError("There is a gap in the dates, use after_last_gap() first.")
    if not (df[["Open", "Close"]] > 0).all().all():
        raise ValueError("Open and Close must be positive, with no missing values.")
    if not (df.index.is_unique and signals.index.equals(df.index)):
        raise ValueError("signals must have the same index as df, with no duplicates.")
    if not signals.dropna().isin([-1, 0, 1]).all():
        raise ValueError("Signals must be 1, 0 or -1.")
    if signals.notna().sum() < 2:
        raise ValueError("Not enough history: at least two days with a signal value are needed.")
    if not 0 <= cost_bps < 10_000:
        raise ValueError("cost_bps must be between 0 and 10,000.")


def _daily_returns(prices: pd.DataFrame, position: pd.Series, cost: float) -> pd.Series:
    """Daily returns when position changes fill at the open."""
    before_open = position.shift(1, fill_value=0)
    overnight = (prices["Open"] / prices["Close"].shift(1) - 1).fillna(0.0)
    intraday = prices["Close"] / prices["Open"] - 1
    traded = (position != before_open).astype(int)
    return (1 + before_open * overnight) * (1 - cost * traded) * (1 + position * intraday) - 1


def _list_trades(prices: pd.DataFrame, position: pd.Series, cost: float) -> pd.DataFrame:
    change = position.diff().fillna(0)
    entries = list(prices.index[change == 1])
    exits = list(prices.index[change == -1])

    rows = []
    for n, entry in enumerate(entries):
        is_open = n >= len(exits)
        end = prices.index[-1] if is_open else exits[n]
        entry_price = prices.at[entry, "Open"]
        exit_price = prices.at[end, "Close" if is_open else "Open"]
        sides = 1 if is_open else 2
        rows.append({
            "entry_date": prices.at[entry, "Date"],
            "entry_price": entry_price,
            "exit_date": pd.NaT if is_open else prices.at[end, "Date"],
            "exit_price": exit_price,  # last close if still open
            "return": exit_price / entry_price * (1 - cost) ** sides - 1,
            "still_open": is_open,
        })
    return pd.DataFrame(rows, columns=["entry_date", "entry_price", "exit_date",
                                       "exit_price", "return", "still_open"])


def _summarize(daily: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    closed = trades.loc[~trades["still_open"].astype(bool), "return"]
    strategy = summarize_returns(daily["strategy_return"])
    strategy["days_in_market"] = float(daily["position"].mean())
    strategy["trades"] = len(trades)
    strategy["win_rate"] = float((closed > 0).mean()) if len(closed) else float("nan")

    hold = summarize_returns(daily["hold_return"])
    hold["days_in_market"] = float((len(daily) - 1) / len(daily))
    hold["trades"] = 1
    hold["win_rate"] = float("nan")
    return pd.DataFrame({"strategy": strategy, "buy_and_hold": hold})
