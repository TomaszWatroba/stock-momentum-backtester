"""Glue: run the full signal -> weights -> backtest chain for a market."""
from __future__ import annotations

import pandas as pd

from config import BACKTEST_START, MARKETS, StrategyParams
from src.backtest import engine, metrics
from src.data import universe
from src.strategy import momentum


def build_weights(frames: dict, benchmark: pd.Series, market: str,
                  params: StrategyParams) -> pd.DataFrame:
    """Month-end target weights for the momentum strategy."""
    cfg = MARKETS[market]
    close = frames["close"]
    m_ends = universe.month_end_dates(close.index)

    elig = universe.eligibility(frames, cfg, params)
    monthly = momentum.monthly_closes(close, m_ends)
    scores = momentum.momentum_scores(monthly, params.lookback_months, params.skip_months)
    vols = momentum.stock_volatility(close, m_ends, params.stock_vol_days)
    if params.vol_adjusted:
        scores = scores / vols
    regime = momentum.regime_series(benchmark, m_ends, params.regime_sma_days)
    return momentum.target_weights(scores, elig, params, regime, vols)


def run(frames: dict, benchmark: pd.Series, market: str, params: StrategyParams,
        start: str = BACKTEST_START, end: str | None = None,
        tax_rate: float | None = None, capital: float | None = None):
    """Backtest one market. Returns (BacktestResult, benchmark_equity).

    `capital` (in market currency) activates per-order minimum commissions —
    without it only the percentage rate applies.
    """
    cfg = MARKETS[market]
    close, open_ = frames["close"], frames["open"]
    if end is not None:
        close = close.loc[:end]
        open_ = open_.loc[:end]
    weights = build_weights(
        {**frames, "close": close, "turnover": frames["turnover"].loc[:end] if end else frames["turnover"]},
        benchmark, market, params)
    result = engine.run_backtest(close, open_, weights, cfg.fee_rate,
                                 start=start, vol_target=params.vol_target,
                                 tax_rate=tax_rate, fee_min=cfg.fee_min,
                                 capital=capital)
    bench_eq = engine.benchmark_equity(benchmark, result.equity)
    return result, bench_eq
