import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backtest.backtest import run_backtest
from src.evaluate.metrics import max_drawdown, sharpe_ratio
from src.strategies.rule_based import ma_crossover_signals


def make_prices(opens, closes):
    dates = pd.date_range("2024-01-01", periods=len(opens), freq="D")
    return pd.DataFrame({"Date": dates, "Open": opens, "Close": closes})


def load(ticker):
    return pd.read_csv(ROOT / "data" / "raw" / f"{ticker}.csv", parse_dates=["Date"])


def test_trades_at_the_next_open():
    df = make_prices([10, 20, 25, 40, 50], [10, 22, 30, 44, 60])
    # buy fills at 20, sell fills at 40
    result = run_backtest(df, pd.Series([1, 0, -1, 0, 0]), cost_bps=0, initial_capital=100)

    assert result.daily["position"].tolist() == [0, 1, 1, 0, 0]
    assert result.daily["strategy_balance"].tolist() == pytest.approx([100, 110, 150, 200, 200])
    assert result.daily["hold_balance"].iloc[-1] == pytest.approx(100 * 60 / 20)

    trade = result.trades.iloc[0]
    assert (trade["entry_price"], trade["exit_price"]) == (20, 40)
    assert trade["return"] == pytest.approx(1.0)


def test_each_side_pays_the_cost():
    df = make_prices([10, 10, 10, 10], [10, 10, 10, 10])
    result = run_backtest(df, pd.Series([1, 0, -1, 0]), cost_bps=100, initial_capital=100)
    assert result.daily["strategy_balance"].iloc[-1] == pytest.approx(100 * 0.99 * 0.99)
    assert result.daily["hold_balance"].iloc[-1] == pytest.approx(100 * 0.99)
    assert result.trades["return"].iloc[0] == pytest.approx(0.99 * 0.99 - 1)


def test_signal_on_the_last_day_is_not_traded():
    df = make_prices([10, 11, 12], [10, 11, 12])
    result = run_backtest(df, pd.Series([0, 0, 1]))
    assert result.trades.empty
    assert result.summary.loc["total_return", "strategy"] == 0
    assert np.isnan(result.summary.loc["win_rate", "strategy"])


def test_open_trade_is_valued_at_the_last_close():
    df = make_prices([10, 10, 12], [10, 11, 15])
    result = run_backtest(df, pd.Series([1, 0, 0]), cost_bps=0)
    trade = result.trades.iloc[0]
    assert trade["still_open"] and trade["exit_price"] == 15
    assert trade["return"] == pytest.approx(0.5)


@pytest.mark.parametrize("ticker", ["JOBY", "TSLA", "PLTR", "GOOG", "UNH"])
def test_no_lookahead(ticker):
    df = load(ticker)
    cut = len(df) - 15
    full = run_backtest(df, ma_crossover_signals(df)).daily
    short_df = df.iloc[:cut]
    short = run_backtest(short_df, ma_crossover_signals(short_df)).daily
    pd.testing.assert_frame_equal(full.iloc[:len(short)], short)


@pytest.mark.parametrize("ticker", ["JOBY", "TSLA", "PLTR", "GOOG", "UNH"])
def test_trades_add_up_to_total_return(ticker):
    df = load(ticker)
    result = run_backtest(df, ma_crossover_signals(df))
    compounded = (1 + result.trades["return"]).prod() - 1
    assert result.summary.loc["total_return", "strategy"] == pytest.approx(compounded)


@pytest.mark.parametrize("ticker, expected", [("JOBY", -0.202), ("TSLA", 1.058), ("PLTR", 2.250),
                                              ("GOOG", 0.132), ("UNH", -0.238)])
def test_matches_notebook_02(ticker, expected):
    # notebook 02 fills at the signal day's close with no costs
    df = load(ticker)
    df["Open"] = df["Close"].shift(1).fillna(df["Close"])
    result = run_backtest(df, ma_crossover_signals(df), cost_bps=0)
    assert result.summary.loc["total_return", "strategy"] == pytest.approx(expected, abs=0.0006)


def test_crossover_signals():
    df = pd.DataFrame({"Close": [5, 4, 3, 6, 9, 3, 1]})
    signals = ma_crossover_signals(df, short=1, long=2)
    assert np.isnan(signals.iloc[0])
    assert signals.iloc[1:].tolist() == [0, 0, 1, 0, -1, 0]


def test_drawdown_counts_the_starting_balance():
    assert max_drawdown(pd.Series([-0.10, 0.05])) == pytest.approx(-0.10)
    assert max_drawdown(pd.Series([0.5, -0.5, 0.1])) == pytest.approx(-0.5)


def test_sharpe_is_nan_without_any_risk():
    assert np.isnan(sharpe_ratio(pd.Series([0.0, 0.0, 0.0])))


@pytest.mark.parametrize("change, message", [
    (lambda df, s: (df.drop(columns="Open"), s), "Missing columns"),
    (lambda df, s: (df.iloc[::-1], s.iloc[::-1]), "in order"),
    (lambda df, s: (df.assign(Open=[10, np.nan, 12]), s), "positive"),
    (lambda df, s: (df, s.iloc[:2]), "same index"),
    (lambda df, s: (df, s * 2), "1, 0 or -1"),
    (lambda df, s: (df, s * np.nan), "Not enough history"),
])
def test_bad_input_is_rejected(change, message):
    df, signals = change(make_prices([10, 11, 12], [10, 11, 12]), pd.Series([1.0, 0.0, 0.0]))
    with pytest.raises(ValueError, match=message):
        run_backtest(df, signals)
