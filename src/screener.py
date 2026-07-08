"""Today's picks: run the momentum ranking on the latest cached data."""
from __future__ import annotations

import pandas as pd

from config import MARKETS, StrategyParams
from src.data import universe
from src.strategy import momentum


def current_picks(frames: dict, benchmark: pd.Series, market: str,
                  params: StrategyParams) -> tuple[pd.DataFrame, bool, pd.Timestamp]:
    """Top-N momentum stocks as of the latest data date.

    Returns (picks table, regime_on, as_of_date).
    """
    cfg = MARKETS[market]
    close = frames["close"]
    as_of = close.index[-1]

    # Evaluate on the month-end grid plus today, so score shifts still
    # step in ~1-month increments.
    m_ends = universe.month_end_dates(close.index)
    dates = m_ends if as_of in m_ends else m_ends.append(pd.DatetimeIndex([as_of]))

    elig = universe.eligibility(frames, cfg, params, dates=dates)
    monthly = momentum.monthly_closes(close, dates)
    raw = momentum.momentum_scores(monthly, params.lookback_months, params.skip_months)
    vols = momentum.stock_volatility(close, dates, params.stock_vol_days)
    scores = raw / vols if params.vol_adjusted else raw

    # Same construction as the backtest, evaluated for today only (regime is
    # reported separately so the ranking stays visible even when risk-off).
    weights = momentum.target_weights(scores.loc[[as_of]], elig.loc[[as_of]],
                                      params, regime=None, vols=vols.loc[[as_of]])
    top = weights.loc[as_of]
    top = top[top > 0].sort_values(ascending=False)

    last_close = close.ffill(limit=5).loc[as_of, top.index]
    high_52w = close.rolling(252, min_periods=100).max().loc[as_of, top.index]
    med_turnover = frames["turnover"].rolling(60, min_periods=40).median().loc[as_of, top.index]

    picks = pd.DataFrame({
        "Weight": top,
        "Momentum (12-1)": raw.loc[as_of, top.index],
        "Volatility (ann.)": vols.loc[as_of, top.index],
        "Last price": last_close,
        "% off 52w high": last_close / high_52w - 1,
        f"Median daily turnover ({cfg.currency})": med_turnover,
    })
    picks.index.name = "Ticker"

    regime_on = bool(momentum.regime_series(
        benchmark, pd.DatetimeIndex([as_of]), params.regime_sma_days).iloc[0])
    return picks, regime_on, as_of


def rebalance_plan(picks: pd.DataFrame, held: list[str], capital: float,
                   fee_rate: float, fee_min: float = 0.0) -> pd.DataFrame:
    """Action list to move from currently held tickers to today's targets.

    KEEP positions are left untouched (small weight drift is cheaper than the
    fees to fix it); SELL rows show no amount because the user's position
    size isn't known here. Fee estimates apply the broker's per-order
    minimum: max(rate x amount, fee_min).
    """
    held = [h.strip().upper() for h in held]
    rows = []
    for tkr in [t for t in held if t not in picks.index]:
        rows.append({"Action": "SELL", "Ticker": tkr, "Target amount": None,
                     "Shares ≈": None, "Est. fee": None})
    for tkr, row in picks.iterrows():
        action = "KEEP" if tkr in held else "BUY"
        target = row["Weight"] * capital
        price = row["Last price"]
        rows.append({
            "Action": action,
            "Ticker": tkr,
            "Target amount": target,
            "Shares ≈": int(target // price) if price and price > 0 else None,
            "Est. fee": max(target * fee_rate, fee_min) if action == "BUY" else 0.0,
        })
    plan = pd.DataFrame(rows)
    order = pd.Categorical(plan["Action"], ["SELL", "KEEP", "BUY"], ordered=True)
    return plan.assign(_o=order).sort_values(["_o", "Ticker"]).drop(columns="_o")
