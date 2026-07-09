"""Universe helpers: frame/benchmark loading and eligibility filters.

Eligibility keeps the backtest to stocks that were actually tradeable at
each rebalance: a price floor (no penny stocks), a median daily turnover
floor (liquidity), and a minimum listed history (the momentum score needs
13 months of prices anyway). A ticker that stops printing (delisting,
long suspension) drops out on its own: the short ffill window runs dry
and the rolling turnover median decays to NaN.
"""
from __future__ import annotations

import pandas as pd

from config import MarketConfig, StrategyParams
from src.data import yahoo

TURNOVER_WINDOW = 60        # days for the median-turnover liquidity filter
TURNOVER_MIN_PERIODS = 40   # matches the screener's turnover column
TRADING_DAYS_PER_MONTH = 21


def load_frames(market: str) -> dict[str, pd.DataFrame]:
    """Cached price frames for a market: {close, open, turnover}."""
    return yahoo.load_prices(market)


def load_benchmark(market: str) -> pd.Series:
    """Benchmark close series (auto-refreshed from Yahoo when stale)."""
    return yahoo.load_benchmark(market)


def month_end_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each calendar month present in `index`."""
    s = index.to_series()
    return pd.DatetimeIndex(s.groupby(index.to_period("M")).max().values)


def eligibility(frames: dict, cfg: MarketConfig, params: StrategyParams,
                dates: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Boolean frame (dates x tickers): tradeable at that rebalance?"""
    close = frames["close"]
    if dates is None:
        dates = month_end_dates(close.index)

    price_ok = close.ffill(limit=5) >= cfg.min_price
    med_turnover = (frames["turnover"]
                    .rolling(TURNOVER_WINDOW, min_periods=TURNOVER_MIN_PERIODS)
                    .median())
    turnover_ok = med_turnover >= cfg.min_median_turnover
    history_ok = (close.notna().cumsum()
                  >= params.min_history_months * TRADING_DAYS_PER_MONTH)

    elig = price_ok & turnover_ok & history_ok
    if cfg.universe_top_k:
        liq_rank = med_turnover.rank(axis=1, ascending=False)
        elig &= liq_rank <= cfg.universe_top_k
    return elig.reindex(dates, fill_value=False)
