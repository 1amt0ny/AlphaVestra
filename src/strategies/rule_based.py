"""
rule_based.py
-------------
Rule-based strategies. Signals per day: 1 buy, -1 sell, 0 hold,
NaN while there isn't enough history yet.
"""

import pandas as pd


def ma_crossover_signals(df: pd.DataFrame, short: int = 20, long: int = 50) -> pd.Series:
    """
    Buy when the short MA crosses above the long MA, sell when it crosses below.

    Args:
        df (pd.DataFrame): Daily prices with a Close column, oldest first.
        short (int): Short MA window in days.
        long (int): Long MA window in days.

    Returns:
        pd.Series: Signals, same index as df.
    """
    if not 0 < short < long:
        raise ValueError("short must be positive and smaller than long.")

    ma_short = df["Close"].rolling(short).mean()
    ma_long = df["Close"].rolling(long).mean()

    cross_up = (ma_short > ma_long) & (ma_short.shift(1) <= ma_long.shift(1))
    cross_down = (ma_short < ma_long) & (ma_short.shift(1) >= ma_long.shift(1))

    signals = pd.Series(0.0, index=df.index, name="signal")
    signals[cross_up] = 1.0
    signals[cross_down] = -1.0
    signals[ma_long.isna()] = float("nan")
    return signals
