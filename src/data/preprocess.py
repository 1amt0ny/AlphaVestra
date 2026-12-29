"""Data cleaning."""

import pandas as pd


def after_last_gap(df: pd.DataFrame, max_gap_days: int = 7) -> pd.DataFrame:
    """Rows after the last hole in the data, so the hole doesn't look like a one-day move."""
    gap = df["Date"].dt.normalize().diff().dt.days > max_gap_days
    return df[gap.cumsum() == gap.sum()].reset_index(drop=True)
