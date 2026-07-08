"""Cross-sectional momentum signals and portfolio construction.

Classic 12-1 momentum: rank stocks by their return over the past
`lookback_months`, excluding the most recent `skip_months` (short-term
reversal). Hold the top N equal-weighted; optionally go to cash when the
market index is below its long-term moving average (regime filter).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import StrategyParams


def monthly_closes(close: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Close prices sampled at the given dates.

    The short ffill bridges brief trading halts without resurrecting
    long-delisted tickers, which would inflate momentum scores.
    """
    return close.ffill(limit=5).reindex(dates)


def momentum_scores(monthly: pd.DataFrame, lookback: int, skip: int) -> pd.DataFrame:
    """Return over months [t-lookback, t-skip], per ticker. NaN if history missing."""
    if lookback <= skip:
        raise ValueError("lookback_months must be greater than skip_months")
    return monthly.shift(skip) / monthly.shift(lookback) - 1


def stock_volatility(close: pd.DataFrame, dates: pd.DatetimeIndex,
                     window_days: int = 126) -> pd.DataFrame:
    """Annualized daily-return volatility per stock, sampled at `dates`."""
    vol = (close.pct_change(fill_method=None)
           .rolling(window_days, min_periods=window_days // 2).std()
           * np.sqrt(252))
    return vol.reindex(dates)


def regime_series(benchmark: pd.Series, dates: pd.DatetimeIndex, sma_days: int) -> pd.Series:
    """True when the benchmark closes above its SMA — risk-on."""
    ok = (benchmark > benchmark.rolling(sma_days, min_periods=sma_days // 2).mean())
    return ok.astype(float).reindex(dates, method="ffill").fillna(0.0) > 0.5


def target_weights(scores: pd.DataFrame, eligible: pd.DataFrame,
                   params: StrategyParams,
                   regime: pd.Series | None = None,
                   vols: pd.DataFrame | None = None) -> pd.DataFrame:
    """Top-N portfolio per rebalance date.

    Weighting is equal or inverse-volatility (calmer stocks get more capital).
    With `require_positive`, downtrending stocks are never bought even if they
    rank in the top N — the unfilled slots stay in cash. Rows where the regime
    filter is off go fully to cash (all zeros).
    """
    valid = scores.where(eligible.reindex_like(scores).isin([True]))
    if params.require_positive:
        valid = valid.where(valid > 0)
    rank = valid.rank(axis=1, ascending=False, method="first")
    selected = rank <= params.top_n

    if params.weighting == "inv_vol" and vols is not None:
        # Stocks missing a vol estimate get the date's average inverse vol.
        iv = 1.0 / vols.reindex_like(scores)
        iv = iv.T.fillna(iv.mean(axis=1)).T.where(selected)
        weights = iv.div(iv.sum(axis=1).replace(0, np.nan), axis=0)
        # Cash the unfilled slots: scale down by filled fraction of top_n.
        weights = weights.mul(selected.sum(axis=1).clip(upper=params.top_n)
                              / params.top_n, axis=0)
    else:
        weights = selected.astype(float) / params.top_n

    if params.regime_filter and regime is not None:
        weights = weights.mul(regime.reindex(weights.index).isin([True]).astype(float), axis=0)
    return weights.fillna(0.0)
